"""Runs whole jobs: a picture, or a clip from decoder to encoder."""

from __future__ import annotations

import functools
import io
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np
from PIL import Image, ImageCms, ImageOps

from . import media, models
from .engine import Interpolator, Upscaler
from .errors import EnhancerError
from .gpu import Gpu
from .neural_render import NeuralRenderer
from .settings import Settings

Image.MAX_IMAGE_PIXELS = 32768 * 32768 // 4
Report = Callable[[int, int, str], None]  # done, total, unit


class Cancelled(Exception):
    pass


@dataclass
class Result:
    output: Path
    seconds: float
    size: tuple[int, int]
    frames: int = 1
    encoder: str = ""
    warnings: list[str] = field(default_factory=list)


def is_image(path: Path) -> bool:
    return path.suffix.lower() in media.IMAGE_TYPES


def is_video(path: Path) -> bool:
    return path.suffix.lower() in media.VIDEO_TYPES


def default_output(source: Path, settings: Settings, folder: Path | None = None) -> Path:
    """`name_enhanced.ext` beside the source (or in `folder`), numbered if it is already taken."""
    if is_image(source):
        suffix = ".png" if source.suffix.lower() == ".bmp" else source.suffix
    else:
        suffix = ".mkv" if source.suffix.lower() in (".mkv", ".webm") or settings.codec == "ffv1" else ".mp4"
    base = (folder or source.parent) / f"{source.stem}_enhanced"
    candidate, n = base.with_name(base.name + suffix), 2
    while candidate.exists():
        candidate, n = base.with_name(f"{base.name}_{n}{suffix}"), n + 1
    return candidate


def interpolate(frames: Iterable[np.ndarray], step: Fraction, blend, is_cut) -> Iterator[np.ndarray]:
    """Resample frames in time. `step` is source frames per output frame (1/2 doubles the rate).

    Each output frame is either a source frame or `blend(before, after, t)`. Across a scene cut
    the nearest frame is repeated. The clip keeps its exact duration.
    """
    before, position, index = None, Fraction(0), 0
    for frame in frames:
        if before is not None:
            cut = is_cut(index)
            while position < index:
                t = position - (index - 1)
                if t == 0:
                    yield before
                elif cut:
                    yield before if t < Fraction(1, 2) else frame
                else:
                    yield blend(before, frame, float(t))
                position += step
        before, index = frame, index + 1
    while before is not None and position < index:
        yield before
        position += step


def place(frames: Iterable[np.ndarray], times, step: Fraction, blend, is_cut) -> Iterator[np.ndarray]:
    """Film pictures at their own times -> a constant frame rate. `step` is fields per output frame.

    `times()` gives the (start, middle) of each picture, and the number of fields after the last one. Without `blend`
    every picture stays until the next one starts, as in the recording.
    """
    before, position, index, since = None, Fraction(0), 0, 0.0
    for frame in frames:
        start, middle = times()
        if before is not None:
            hold = blend is None or is_cut(index)
            while position < (start if hold else middle):
                t = 0.0 if hold else (float(position) - since) / (middle - since)
                yield before if t < 0.02 else frame if t > 0.98 else blend(before, frame, t)
                position += step
        before, since, index = frame, middle, index + 1
    end = times() if before is not None else 0
    while position < end:
        yield before
        position += step


class CutDetector:
    """Marks hard cuts from the source frames (small and before any AI, so cheap and stable)."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self._last: np.ndarray | None = None
        self._last_change = 0.0
        self.cuts: set[int] = set()  # n means: a cut between frame n-1 and frame n
        self._index = 0

    def feed(self, frame: np.ndarray) -> None:
        thumb = frame[:, ::8, ::8].copy()
        change = 0.0 if self._last is None else float(np.abs(thumb - self._last).mean())
        # Compared with the previous change as well, so that fast motion is not taken for a cut.
        if self.threshold and min(change, abs(change - self._last_change)) > self.threshold:
            self.cuts.add(self._index)
        self._last, self._last_change = thumb, change
        self._index += 1


class _Reader:
    """Runs an iterator in its own thread, with a short queue so few frames are held in memory."""

    _END = object()

    def __init__(self, source: Iterable):
        self._queue: queue.Queue = queue.Queue(2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(source,), daemon=True)
        self._thread.start()

    def _put(self, item) -> None:
        while not self._stop.is_set():
            try:
                return self._queue.put(item, timeout=0.1)
            except queue.Full:
                continue

    def _run(self, source) -> None:
        try:
            for item in source:
                self._put(item)
                if self._stop.is_set():
                    return
            self._put(self._END)
        except Exception as error:  # handed over to the consumer
            self._put(error)

    def __iter__(self):
        while (item := self._queue.get()) is not self._END:
            if isinstance(item, Exception):
                raise item
            yield item

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10)


class _Sink:
    """Feeds the encoder from its own thread, so the GPU does not wait for it."""

    def __init__(self, write: Callable[[np.ndarray], None]):
        self._queue: queue.Queue = queue.Queue(2)
        self._error: Exception | None = None
        self._write = write
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while (frame := self._queue.get()) is not None:
            if self._error is None:  # after an error keep emptying the queue, so put() never blocks
                try:
                    self._write(frame)
                except Exception as error:
                    self._error = error

    def put(self, frame: np.ndarray) -> None:
        if self._error:
            raise self._error
        self._queue.put(frame)

    def finish(self) -> None:
        self._queue.put(None)
        self._thread.join()
        if self._error:
            raise self._error


class Enhancer:
    def __init__(self, gpu: Gpu, on_download: models.Progress | None = None):
        self.gpu = gpu
        self._on_download = on_download
        self._upscaler: Upscaler | None = None
        self._upscaler_key: tuple | None = None
        self._interpolator: Interpolator | None = None
        self._neural: NeuralRenderer | None = None
        self.cancel = threading.Event()

    def _check(self, *_) -> None:
        if self.cancel.is_set():
            raise Cancelled

    def upscaler(self, settings: Settings, scale: int) -> Upscaler:
        key = (settings.model, scale, settings.strength, settings.network_denoise, settings.tile)
        if key != self._upscaler_key:
            self._upscaler = None  # free the old one first
            self._upscaler = Upscaler(*key[:4], self.gpu, settings.tile, self._on_download)
            self._upscaler_key = key
        return self._upscaler

    def interpolator(self) -> Interpolator:
        if self._interpolator is None:
            self._interpolator = Interpolator(self.gpu, self._on_download)
        return self._interpolator

    def neural(self, frame: np.ndarray, settings: Settings) -> np.ndarray:
        if not settings.neural:
            return frame
        if self._neural is None:
            self._neural = NeuralRenderer(self.gpu)
        return self._neural(frame, settings.neural, settings.neural_color, settings.neural_style, settings.neural_size)

    # -- pictures ---------------------------------------------------------------------------

    def frame(self, frame: np.ndarray, settings: Settings, report: Report | None = None) -> np.ndarray:
        """Everything that applies to a single frame."""
        _, h, w = frame.shape
        out_size = settings.output_size(w, h)

        def on_tile(done, total):
            self._check()
            if report:
                report(done, total, "tiles")

        if settings.filter_denoise:
            frame = media.filter_frame(frame, [media.noise_filter(settings.filter_denoise)], (w, h), self.gpu)
        if settings.model != "none":
            frame = self.upscaler(settings, settings.network_scale(w, h))(frame, on_tile)
        self._check()
        frame = self.neural(frame, settings)
        self._check()
        size = (frame.shape[2], frame.shape[1])
        if size != out_size or settings.lut or settings.deband or media.build(settings):
            frame = media.finish_image(frame, settings, out_size, self.gpu)
        return frame

    def image(self, source: Path, output: Path, settings: Settings, report: Report | None = None) -> Result:
        started = time.monotonic()
        _check_paths(source, output, media.IMAGE_TYPES, settings)
        frame, alpha, extra = load_image(source)
        result = self.frame(frame, settings, report)
        with _partial(output) as partial:
            save_image(result, alpha, extra, partial, settings.image_quality)
        return Result(output, time.monotonic() - started, (result.shape[2], result.shape[1]))

    # -- clips ------------------------------------------------------------------------------

    def video(self, source: Path, output: Path, settings: Settings, report: Report | None = None,
              start: float = 0.0, length: float = 0.0) -> Result:  # fmt: skip
        started = time.monotonic()
        allowed = {".mkv"} if settings.codec == "ffv1" else media.VIDEO_OUTPUTS
        _check_paths(source, output, allowed, settings)
        info = media.probe(source).for_settings(settings)
        film = info.deinterlace == "film"
        out_fps = info.fps * settings.multiplier
        if settings.fps:
            out_fps = _nice_rate(settings.fps)
        scale = settings.network_scale(info.width, info.height) if settings.model != "none" else 1
        upscaler = self.upscaler(settings, scale) if settings.model != "none" else None
        blend = self.interpolator() if out_fps != info.fps or (film and settings.fps) else None
        seconds = max(0.0, (info.duration or 0) - start)
        if length:
            seconds = min(seconds, length) if info.duration else length
        total = round(seconds * out_fps)
        cuts = CutDetector(settings.scene_cut)

        def enlarged(frames):
            for frame in frames:
                self._check()
                cuts.feed(frame)
                yield self.neural(upscaler(frame, self._check) if upscaler else frame, settings)

        frames = 0
        warnings = []
        with _partial(output) as partial:
            writer = media.Writer(
                info, partial, (info.width * scale, info.height * scale), out_fps, settings, self.gpu, start, length
            )
            decoder = media.Decoder(info, self.gpu, settings.filter_denoise, start, length, settings.projector_flicker)
            reader, sink = _Reader(decoder), _Sink(writer.write)
            stream = enlarged(reader)
            if film:
                times = functools.partial(decoder.times.get, timeout=60)
                stream = place(stream, times, info.fps / out_fps, blend, cuts.cuts.__contains__)
            elif blend:
                stream = interpolate(stream, info.fps / out_fps, blend, cuts.cuts.__contains__)
            try:
                for frame in stream:
                    self._check()
                    sink.put(frame)
                    frames += 1
                    if report:
                        report(frames, max(total, frames), "frames")
                sink.finish()
                writer.finish()
            finally:
                decoder.close()
                writer.close()
                reader.close()
            if not frames:
                raise EnhancerError(f"{source.name} has no frames in the chosen range")
            made = media.probe(partial)
            if (made.width, made.height) != writer.size:
                warnings.append(f"The encoder stored {made.width}x{made.height} instead of "
                                f"{writer.size[0]}x{writer.size[1]}; try --encoder cpu.")  # fmt: skip
            if info.hdr:
                warnings.append("HDR input was tone-mapped: the output is SDR.")
        return Result(output, time.monotonic() - started, writer.size, frames, writer.encoder.name,
                      warnings + writer.warnings)  # fmt: skip


# -- files ------------------------------------------------------------------------------------


def _nice_rate(fps: float) -> Fraction:
    """59.94 means 60000/1001."""
    for whole in (24, 30, 48, 60, 120, 240):
        if abs(fps - whole / 1.001) < 0.006:
            return Fraction(whole * 1000, 1001)
    return Fraction(fps).limit_denominator(1000)


def _check_paths(source: Path, output: Path, allowed: set[str], settings: Settings) -> None:
    if not source.is_file():
        raise EnhancerError(f"{source} does not exist")
    if output.suffix.lower() not in allowed:
        raise EnhancerError(f"Cannot write {output.suffix or 'a file without extension'} here."
                            f" Use {', '.join(sorted(allowed))}.")  # fmt: skip
    if output.exists() and output.samefile(source):
        raise EnhancerError("The output would overwrite the source file.")
    if settings.lut and not Path(settings.lut).expanduser().is_file():
        raise EnhancerError(f"LUT {settings.lut} does not exist")
    output.parent.mkdir(parents=True, exist_ok=True)


class _partial:
    """Write under a temporary name; the real name only ever holds a complete file."""

    def __init__(self, output: Path):
        self.output = output
        self.path = output.with_name(f".{output.stem}.{os.getpid()}.partial{output.suffix}")

    def __enter__(self) -> Path:
        return self.path

    def __exit__(self, kind, *_) -> None:
        if kind is None:
            os.replace(self.path, self.output)
        else:
            self.path.unlink(missing_ok=True)


def load_image(path: Path) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """RGB as float, the alpha channel if there is one, and the metadata worth keeping."""
    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened)
            image.load()
    except (OSError, Image.DecompressionBombError) as error:
        raise EnhancerError(f"Cannot read {path.name}: {error}") from error
    alpha = None
    if image.has_transparency_data:
        image = image.convert("RGBA")
        alpha = np.asarray(image.getchannel("A"))
    if profile := image.info.get("icc_profile"):
        try:
            source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            image = ImageCms.profileToProfile(image, source, ImageCms.createProfile("sRGB"), outputMode="RGB")
        except ImageCms.PyCMSError:
            pass  # unusable profile: treat the picture as sRGB
    if image.mode.startswith("I;16"):
        grey = np.asarray(image).astype(np.float32) / 65535
        return np.repeat(grey[None], 3, axis=0), None, {}
    pixels = np.asarray(image.convert("RGB")).transpose(2, 0, 1).astype(np.float32) / np.float32(255)
    return pixels, alpha, {"exif": image.getexif().tobytes()} if image.getexif() else {}


def save_image(frame: np.ndarray, alpha: np.ndarray | None, extra: dict, path: Path, quality: int) -> None:
    pixels = (frame.transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8)
    image = Image.fromarray(pixels)
    suffix = path.suffix.lower()
    if alpha is not None and suffix not in (".jpg", ".jpeg", ".bmp"):
        image.putalpha(Image.fromarray(alpha).resize(image.size, Image.Resampling.LANCZOS))
    options = {
        ".png": {"compress_level": 4},
        ".jpg": {"quality": quality, "subsampling": 0 if quality >= 90 else 2},
        ".jpeg": {"quality": quality, "subsampling": 0 if quality >= 90 else 2},
        ".webp": {"quality": quality, "method": 4},
        ".avif": {"quality": quality},
        ".tif": {"compression": "tiff_deflate"},
        ".tiff": {"compression": "tiff_deflate"},
    }.get(suffix, {})
    if suffix == ".bmp":
        extra = {}
    try:
        image.save(path, **options, **extra)
    except (OSError, ValueError) as error:
        raise EnhancerError(f"Cannot write {path.name}: {error}") from error
