"""Everything that talks to ffmpeg: probing, decoding, finishing filters and encoding."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import queue
import re
import shutil
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import film, flicker
from .errors import EnhancerError
from .gpu import Gpu, ffmpeg_env, render_node
from .settings import Settings
from .shaders import build

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".avif", ".tif", ".tiff", ".bmp"}
VIDEO_TYPES = {
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".avi",
    ".m4v",
    ".ts",
    ".mts",
    ".m2ts",
    ".wmv",
    ".flv",
    ".mpg",
    ".mpeg",
    ".dv",
    ".vob",
}
VIDEO_OUTPUTS = {".mp4", ".mkv", ".mov"}
MP4_AUDIO = {"aac", "ac3", "eac3", "mp3", "opus", "flac", "alac"}
DISC_AUDIO = {"pcm_dvd", "pcm_bluray"}  # only discs can hold these
TEXT_SUBTITLES = {"subrip", "ass", "ssa", "mov_text", "webvtt", "text"}
HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}
MAX_TEXTURE = 16384


def tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise EnhancerError(f"{name} is not installed. On CachyOS: sudo pacman -S ffmpeg")
    return path


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    width: int  # after rotation and with square pixels
    height: int
    fps: Fraction
    duration: float
    bits: int
    matrix: str
    hdr: bool
    interlaced: bool
    audio: tuple[str, ...]
    subtitles: tuple[str, ...]
    pix_fmt: str = ""
    coded: tuple[int, int] = (0, 0)  # as stored, after rotation
    order: str = ""  # of an interlaced clip: tff or bff, whichever field comes first
    marked: bool = True  # False: the file claims to be progressive
    deinterlace: str = ""  # bwdif mode or film, chosen by for_settings()

    def for_settings(self, settings: Settings) -> VideoInfo:
        """The clip as it will be processed: an interlaced one can give a full frame for each of its fields."""
        if not self.interlaced and settings.deinterlace != "off" and (order := hidden_fields(self)):
            self = dataclasses.replace(self, interlaced=True, order=order, marked=False)
        if not self.interlaced or settings.deinterlace == "off":
            return self
        if settings.deinterlace == "single":
            return dataclasses.replace(self, deinterlace="send_frame")
        how = "film" if settings.deinterlace == "film" else "send_field"
        return dataclasses.replace(self, deinterlace=how, fps=self.fps * 2)


def probe(path: Path) -> VideoInfo:
    command = [tool("ffprobe"), "-v", "error", "-of", "json", "-show_streams", "-show_format", str(path)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise EnhancerError(f"Cannot read {path.name}: {result.stderr.strip()[-300:]}")
    data = json.loads(result.stdout)
    if any(s["codec_type"] == "video" and s.get("field_order") != "progressive" for s in data.get("streams", [])):
        # DV and some others only say in the frames themselves that they are interlaced.
        command = [tool("ffprobe"), "-v", "error", "-of", "json", "-select_streams", "V:0", "-read_intervals", "%+#5",
                   "-show_entries", "frame=interlaced_frame,top_field_first", str(path)]  # fmt: skip
        frames = subprocess.run(command, capture_output=True, text=True)
        if frames.returncode == 0:
            data["frames"] = json.loads(frames.stdout).get("frames", [])
    return parse_probe(path, data)


def hidden_fields(info: VideoInfo) -> str:
    """tff or bff if the clip is interlaced although it is not marked so, as many re-encoded tapes are."""
    if info.coded[1] not in (480, 486, 576, 1080) or info.fps > 30 or info.hdr:
        return ""
    return _hidden_fields(info.path, info.path.stat().st_mtime_ns, info.duration)


@functools.lru_cache(maxsize=64)
def _hidden_fields(path: Path, _changed: int, duration: float) -> str:
    def look(at: float) -> dict[str, int]:
        command = [tool("ffmpeg"), "-hide_banner", "-nostdin", "-ss", f"{at:.3f}", "-t", "2", "-i", str(path),
                   "-map", "0:V:0", "-vf", "idet", "-f", "null", "-"]  # fmt: skip
        text = subprocess.run(command, capture_output=True, text=True, errors="replace").stderr
        found = re.findall(r"Multi frame detection: *TFF: *(\d+) *BFF: *(\d+) *Progressive: *(\d+)", text)
        return dict(zip(("tff", "bff", "progressive"), map(int, found[-1]))) if found else {}

    with ThreadPoolExecutor(4) as pool:
        looks = list(pool.map(look, [duration * part for part in (0.08, 0.2, 0.32, 0.44, 0.56, 0.68, 0.8, 0.92)]))
    return field_order(*(sum(one.get(name, 0) for one in looks) for name in ("tff", "bff", "progressive")))


def field_order(tff: int, bff: int, progressive: int) -> str:
    """Judges idet's frame counts. Frames where film pictures blend get the wrong order, but still count as interlaced."""
    # Still pictures say nothing, so a second of clear evidence is needed.
    if tff + bff < 25 or tff + bff < 4 * progressive:
        return ""
    return "tff" if tff >= bff else "bff"


def _rate(text: str) -> Fraction:
    a, _, b = text.partition("/")
    return Fraction(int(a), int(b or 1)) if int(b or 1) else Fraction(0)


def parse_probe(path: Path, data: dict) -> VideoInfo:
    streams = data.get("streams", [])
    videos = [s for s in streams if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")]
    if not videos:
        raise EnhancerError(f"{path.name} has no video stream")
    v = videos[0]
    width, height = v["width"], v["height"]
    num, _, den = v.get("sample_aspect_ratio", "1:1").partition(":")
    if num.isdigit() and den.isdigit() and int(num) and int(den) and num != den:
        width = max(1, round(width * int(num) / int(den)))
    rotation = next((int(d["rotation"]) for d in v.get("side_data_list", []) if "rotation" in d), 0)
    coded = (v["width"], v["height"])
    if rotation % 180:
        width, height, coded = height, width, coded[::-1]
    average, base = (_rate(v.get(key, "0/0")) for key in ("avg_frame_rate", "r_frame_rate"))
    # The average cannot be above the base rate; for DV files ffprobe reports thousands of frames per second.
    fps = base if base and not 0 < average <= base else average
    if not 0 < fps <= 1000:
        raise EnhancerError(f"{path.name} has no usable frame rate")
    fps = fps.limit_denominator(1001)
    matrix = v.get("color_space", "unknown")
    if matrix in ("unknown", "reserved", "gbr"):
        matrix = "bt709" if v["height"] >= 720 else "smpte170m"
    pix_fmt = v.get("pix_fmt", "")
    frames = data.get("frames", [])
    if any(f.get("interlaced_frame") for f in frames):
        order = "tff" if any(f.get("top_field_first") for f in frames) else "bff"
    else:
        order = "bff" if v.get("field_order") in ("bb", "tb") else "tff"
    return VideoInfo(
        path, width, height, fps,
        duration=float(v.get("duration") or data.get("format", {}).get("duration") or 0),
        bits=10 if any(x in pix_fmt for x in ("10", "12", "14", "16")) and "nv12" not in pix_fmt else 8,
        matrix=matrix,
        hdr=v.get("color_transfer") in HDR_TRANSFERS,
        interlaced=v.get("field_order", "progressive") not in ("progressive", "unknown")
        or any(f.get("interlaced_frame") for f in frames),
        pix_fmt=pix_fmt, coded=coded, order=order,
        audio=tuple(s.get("codec_name", "") for s in streams if s["codec_type"] == "audio"),
        subtitles=tuple(s.get("codec_name", "") for s in streams if s["codec_type"] == "subtitle"),
    )  # fmt: skip


def to_planes(frame: np.ndarray, bits: int) -> bytes:
    """(3, H, W) RGB float -> planar G, B, R bytes, as ffmpeg's gbrp formats want it."""
    peak, dtype = (65535, "<u2") if bits > 8 else (255, "u1")
    return (frame[[1, 2, 0]] * peak + 0.5).astype(dtype).tobytes()


def from_planes(data, width: int, height: int, bits: int) -> np.ndarray:
    peak, dtype = (65535, "<u2") if bits > 8 else (255, "u1")
    planes = np.frombuffer(data, dtype).reshape(3, height, width)
    return planes[[2, 0, 1]].astype(np.float32) / np.float32(peak)


def noise_filter(amount: float) -> str:
    return f"hqdn3d={6 * amount:.2f}:{5 * amount:.2f}:{8 * amount:.2f}:{7 * amount:.2f}"


def raw_format(bits: int) -> str:
    return "gbrp16le" if bits > 8 else "gbrp"


class Decoder:
    """Iterates over a clip's frames at a constant frame rate, lined up with time zero of the audio."""

    def __init__(self, info: VideoInfo, gpu: Gpu, denoise: float = 0.0, start: float = 0.0, length: float = 0.0,
                 even: float = 0.0):  # fmt: skip
        self.info = info
        self._first = self._pump = None
        self.film = info.deinterlace == "film"
        # With film, one frame is one film picture: (start, middle) of each, in fields; at the end the number of fields.
        self.times: queue.SimpleQueue = queue.SimpleQueue()
        if (even or self.film) and info.hdr:
            raise EnhancerError("The projector flicker correction and the film mode do not support HDR clips.")
        filters = []
        if self.film:
            pass
        elif info.deinterlace and (even or not info.marked):
            filters.append(f"setfield={info.order},bwdif=mode={info.deinterlace}:deint=all")
        elif info.deinterlace:
            filters.append(f"bwdif=mode={info.deinterlace}:deint=interlaced")
        filters.append(f"fps={info.fps}:start_time=0")
        if info.hdr:
            filters.append("libplacebo=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
                           ":tonemapping=bt.2390:format=yuv444p10le")  # fmt: skip
        if denoise:
            filters.append(noise_filter(denoise))
        matrix = "bt709" if info.hdr else info.matrix
        filters.append(f"scale={info.width}:{info.height}:flags=lanczos+accurate_rnd+full_chroma_int"
                       f":in_color_matrix={SWS_MATRIX.get(matrix, 'bt709')}")  # fmt: skip
        filters.append(f"format={raw_format(info.bits)}")
        base = [tool("ffmpeg"), "-v", "error", "-nostdin"]
        clip = []
        if start:
            clip += ["-ss", f"{start:.3f}"]
        if length:
            clip += ["-t", f"{length:.3f}"]
        clip += ["-i", str(info.path), "-map", "0:V:0"]
        raw = ["-f", "rawvideo", "pipe:1"]
        self._errors = tempfile.TemporaryFile()
        source = None
        if even or self.film:
            # One ffmpeg reads the clip, the correction happens here, and a second one does all the rest.
            rate = info.fps / 2 if info.deinterlace in ("send_field", "film") else info.fps
            depth = "10le" if info.bits > 8 else ""
            sampling = next((s for s in flicker.SUBSAMPLING if info.pix_fmt.replace("yuvj", "yuv").startswith(s)),
                            "yuv422p")  # fmt: skip
            layout = flicker.Layout(*info.coded, sampling + depth, info.interlaced)
            reading = [f"fps={rate}:start_time=0", "scale=out_range=tv", f"format={sampling + depth}"]
            self._first = subprocess.Popen([*base, *clip, "-vf", ",".join(reading), *raw], stdout=subprocess.PIPE,
                                           stderr=self._errors, env=ffmpeg_env(gpu))  # fmt: skip
            clip = ["-f", "rawvideo", "-pix_fmt", f"{sampling}10le", "-s", "{}x{}".format(*info.coded),
                    "-r", str(info.fps if self.film else rate), "-color_range", "tv", "-i", "pipe:0"]  # fmt: skip
            source = subprocess.PIPE
            base.remove("-nostdin")
        self._process = subprocess.Popen([*base, *clip, "-vf", ",".join(filters), *raw], stdin=source,
                                         stdout=subprocess.PIPE, stderr=self._errors, env=ffmpeg_env(gpu))  # fmt: skip
        if even or self.film:
            self._problem = None
            self._pump = threading.Thread(target=self._correct, args=(layout, float(rate), even), daemon=True)
            self._pump.start()

    def _correct(self, layout: flicker.Layout, rate: float, strength: float) -> None:
        def frames():
            nonlocal count
            while len(data := self._first.stdout.read(layout.bytes)) == layout.bytes:
                count += 1
                yield data

        count = 0
        try:
            corrected = flicker.even_out(frames(), layout, self.info.order, rate, strength)
            if self.film:
                for frame, start, middle in film.pictures(corrected, layout.corrected(), self.info.order):
                    self.times.put((start, middle))
                    self._process.stdin.write(frame)
                self.times.put(2 * count)
            else:
                for frame in corrected:
                    self._process.stdin.write(frame)
        except Exception as error:  # noqa: BLE001 - reported by __iter__
            self._problem = error
        finally:
            with contextlib.suppress(OSError, ValueError):
                self._process.stdin.close()

    def __iter__(self):
        w, h, bits = self.info.width, self.info.height, self.info.bits
        size = 3 * w * h * (2 if bits > 8 else 1)
        while len(data := self._process.stdout.read(size)) == size:
            yield from_planes(data, w, h, bits)
        failed = self._process.wait()
        if self._pump:
            self._pump.join()
            failed = failed or self._first.wait() or self._problem
        if failed:
            raise EnhancerError(f"Decoding stopped early: {_tail(self._errors) or failed}")

    def close(self) -> None:
        if self._first:
            _stop(self._first)
        _stop(self._process)
        if self._pump:
            self._pump.join(10)


SWS_MATRIX = {"bt709": "bt709", "smpte170m": "smpte170m", "bt470bg": "bt470bg", "fcc": "fcc", "smpte240m": "smpte240m",
              "bt2020nc": "bt2020", "bt2020c": "bt2020"}  # fmt: skip


def _quote(path: str) -> str:
    """Escape a file name for use inside an ffmpeg filter graph (option level, then graph level)."""
    for char in "\\':":
        path = path.replace(char, "\\" + char)
    for char in "\\'[],;":
        path = path.replace(char, "\\" + char)
    return path


def finishing_filters(settings: Settings, size: tuple[int, int], out_size: tuple[int, int], shader: Path | None,
                      pix_fmt: str, video: bool) -> list[str]:  # fmt: skip
    """Filters between the raw network output and the encoder."""
    filters = []
    if video and settings.deflicker:
        # Averages neighbouring frames only where they already are nearly equal: calms AI shimmer, not motion.
        a, b = 0.06 * settings.deflicker, 0.12 * settings.deflicker
        limits = ":".join(f"{plane}a={a:.4f}:{plane}b={b:.4f}" for plane in "012")
        filters.append(f"atadenoise={limits}:s=5")
    if settings.lut:
        filters.append(f"lut3d=file={_quote(str(Path(settings.lut).expanduser().resolve()))}:interp=tetrahedral")
    # Same transfer curve on both sides, so that libplacebo leaves the tones alone.
    curve = "color_primaries=bt709:color_trc=bt709"
    rgb = f"{curve}:colorspace=gbr:range=pc"
    filters.append(f"setparams={rgb}")
    if size != out_size:
        filters.append(f"libplacebo=w={out_size[0]}:h={out_size[1]}:upscaler=ewa_lanczos:downscaler=mitchell"
                       f":{rgb}:format=gbrp16le")  # fmt: skip
    options = [f"{curve}:colorspace=bt709:range=tv" if video else rgb, f"format={pix_fmt}", "dithering=blue"]
    if settings.deband:
        # On planar RGB libplacebo 7.360 cannot create the texture for debanding and returns black.
        filters.append("format=rgba64le")
        options.append("deband=1:deband_iterations=2:deband_threshold=3:deband_grain=0")
    if shader:
        options.append(f"custom_shader_path={_quote(str(shader))}")
    filters.append("libplacebo=" + ":".join(options))
    return filters


def write_shader(settings: Settings, folder: Path) -> Path | None:
    text = build(settings)
    if not text:
        return None
    path = folder / "look.glsl"
    path.write_text(text)
    return path


def _check_shaders(messages: str) -> None:
    """ffmpeg reports success even when libplacebo failed and wrote black pictures."""
    if "libplacebo @" in messages:
        raise EnhancerError(f"The GPU filters failed: {messages.strip()[:500]}")


def filter_frame(frame: np.ndarray, filters: list[str], out_size: tuple[int, int], gpu: Gpu) -> np.ndarray:
    _, h, w = frame.shape
    command = [tool("ffmpeg"), "-v", "error", "-f", "rawvideo", "-pix_fmt", "gbrp16le", "-s", f"{w}x{h}",
               "-i", "pipe:0", "-vf", ",".join(filters), "-pix_fmt", "gbrp16le", "-f", "rawvideo", "pipe:1"]  # fmt: skip
    result = subprocess.run(command, input=to_planes(frame, 16), capture_output=True, env=ffmpeg_env(gpu))
    if result.returncode:
        raise EnhancerError(f"A filter failed: {result.stderr.decode(errors='replace').strip()[-500:]}")
    _check_shaders(result.stderr.decode(errors="replace"))
    return from_planes(result.stdout, *out_size, 16)


def finish_image(frame: np.ndarray, settings: Settings, out_size: tuple[int, int], gpu: Gpu) -> np.ndarray:
    """Run one frame through the finishing filters."""
    _, h, w = frame.shape
    if max(w, h, *out_size) > MAX_TEXTURE:
        raise EnhancerError(f"Look controls and exact target sizes work up to {MAX_TEXTURE} pixels per side.")
    with tempfile.TemporaryDirectory(prefix="ave-") as tmp:
        shader = write_shader(settings, Path(tmp))
        filters = finishing_filters(settings, (w, h), out_size, shader, "gbrp16le", video=False)
        return filter_frame(frame, filters, out_size, gpu)


# name, constant-quality arguments, pixel formats for 8 and 10 bit
_ENCODERS = {
    ("hevc", "gpu"): ("hevc_vaapi", lambda q: ["-rc_mode", "CQP", "-qp", str(q)], "nv12", "p010le"),
    ("av1", "gpu"): ("av1_vaapi", lambda q: ["-rc_mode", "CQP", "-global_quality", str(q * 5)], "nv12", "p010le"),
    ("h264", "gpu"): ("h264_vaapi", lambda q: ["-rc_mode", "CQP", "-qp", str(q)], "nv12", None),
    ("hevc", "cpu"): ("libx265", lambda q: ["-crf", str(q), "-preset", "medium", "-x265-params", "log-level=error"],
                      "yuv420p", "yuv420p10le"),
    ("av1", "cpu"): ("libsvtav1", lambda q: ["-crf", str(min(63, round(q * 1.4))), "-preset", "6"],
                     "yuv420p", "yuv420p10le"),
    ("h264", "cpu"): ("libx264", lambda q: ["-crf", str(q), "-preset", "medium"], "yuv420p", None),
    ("ffv1", "cpu"): ("ffv1", lambda q: ["-level", "3", "-g", "1", "-slices", "16"], "yuv444p", "yuv444p10le"),
}  # fmt: skip


@dataclass(frozen=True)
class Encoder:
    name: str
    hardware: bool
    arguments: tuple[str, ...]
    pix_fmt: str
    node: str | None


def encoder_for(codec: str, kind: str, quality: int, ten_bit: bool, node: str | None) -> Encoder | None:
    entry = _ENCODERS.get((codec, kind))
    if entry is None or (kind == "gpu" and node is None):
        return None
    name, arguments, eight, ten = entry
    return Encoder(name, kind == "gpu", tuple(arguments(quality)), ten if ten_bit and ten else eight,
                   node if kind == "gpu" else None)  # fmt: skip


def _hardware_arguments(encoder: Encoder) -> list[str]:
    return ["-vaapi_device", encoder.node] if encoder.hardware else []


@functools.lru_cache
def encoder_works(encoder: Encoder) -> bool:
    """Encode a few frames for real: a driver may list a codec that it cannot run."""
    upload = ",hwupload" if encoder.hardware else ""
    command = [tool("ffmpeg"), "-v", "error", "-nostdin", *_hardware_arguments(encoder), "-f", "lavfi", "-i",
               "color=gray:s=640x384:r=10", "-frames:v", "5", "-vf", f"format={encoder.pix_fmt}{upload}",
               "-c:v", encoder.name, *encoder.arguments, "-f", "null", "-"]  # fmt: skip
    try:
        return subprocess.run(command, capture_output=True, timeout=30).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def choose_encoder(settings: Settings, gpu: Gpu) -> Encoder:
    kinds = {"auto": ("gpu", "cpu"), "gpu": ("gpu",), "cpu": ("cpu",)}[settings.encoder]
    for kind in kinds:
        encoder = encoder_for(settings.codec, kind, settings.quality, settings.ten_bit, render_node(gpu))
        if encoder and encoder_works(encoder):
            return encoder
    raise EnhancerError(f"No working {settings.encoder} encoder for {settings.codec} on this computer."
                        + (" Try --encoder auto." if settings.encoder == "gpu" else ""))  # fmt: skip


class Writer:
    """Finishes and encodes frames, and copies sound, subtitles and chapters from the source."""

    def __init__(self, info: VideoInfo, output: Path, size: tuple[int, int], fps: Fraction, settings: Settings,
                 gpu: Gpu, start: float = 0.0, length: float = 0.0):  # fmt: skip
        self.encoder = choose_encoder(settings, gpu)
        self.bits = 16 if settings.ten_bit else 8
        out_w, out_h = settings.output_size(info.width, info.height)
        # 4:2:0 video needs even sides
        self.size = (max(2, out_w - out_w % 2), max(2, out_h - out_h % 2))
        if max(*size, *self.size) > MAX_TEXTURE:
            raise EnhancerError(f"Video is limited to {MAX_TEXTURE} pixels per side.")
        self._tmp = tempfile.TemporaryDirectory(prefix="ave-")
        shader = write_shader(settings, Path(self._tmp.name))
        raw_size, filters = size, []
        if not settings.target and size != self.size:
            size = self.size
            filters.append(f"crop={size[0]}:{size[1]}:0:0")
        filters += finishing_filters(settings, size, self.size, shader, self.encoder.pix_fmt, video=True)
        if self.encoder.hardware:
            filters.append("hwupload")
        self.warnings: list[str] = []
        command = [
            tool("ffmpeg"), "-v", "error", "-y", *_hardware_arguments(self.encoder),
            "-f", "rawvideo", "-pix_fmt", raw_format(self.bits), "-s", f"{raw_size[0]}x{raw_size[1]}",
            "-r", str(fps), "-thread_queue_size", "4", "-i", "pipe:0",
            *(["-ss", f"{start:.3f}"] if start else []), *(["-t", f"{length:.3f}"] if length else []),
            "-i", str(info.path),
            "-map", "0:v", *self._copy_arguments(info, output.suffix.lower()),
            # Without this, copied sound begins at the keyframe before `start` instead of at `start`.
            *(["-copypriorss:a", "0"] if start else []),
            "-vf", ",".join(filters), "-c:v", self.encoder.name, *self.encoder.arguments,
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        ]  # fmt: skip
        if self.encoder.name in ("hevc_vaapi", "libx265") and output.suffix.lower() != ".mkv":
            command += ["-tag:v", "hvc1"]
        if output.suffix.lower() != ".mkv":
            command += ["-movflags", "+faststart"]
        command.append(str(output))
        self._errors = tempfile.TemporaryFile()
        self._process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._errors, env=ffmpeg_env(gpu)
        )

    def _copy_arguments(self, info: VideoInfo, suffix: str) -> list[str]:
        arguments = ["-map", "1:a?", "-map_metadata", "1", "-map_chapters", "1"]
        if suffix == ".mkv":
            arguments += ["-map", "1:s?", "-map", "1:t?", "-c:a", "copy", "-c:s", "copy", "-c:t", "copy"]
            for i, codec in enumerate(info.subtitles):
                if codec == "mov_text":
                    arguments += [f"-c:s:{i}", "srt"]
            for i, codec in enumerate(info.audio):
                if codec in DISC_AUDIO:
                    arguments += [f"-c:a:{i}", "flac"]
            return arguments
        for i, codec in enumerate(info.audio):
            arguments += [f"-c:a:{i}", "copy"] if codec in MP4_AUDIO else [f"-c:a:{i}", "aac", f"-b:a:{i}", "256k"]
        for i, codec in enumerate(info.subtitles):
            if codec in TEXT_SUBTITLES:
                arguments += ["-map", f"1:s:{i}"]
            else:
                self.warnings.append(f"Subtitle track {i + 1} ({codec}) only fits in .mkv and was left out.")
        return [*arguments, "-c:s", "mov_text"]

    def write(self, frame: np.ndarray) -> None:
        try:
            self._process.stdin.write(to_planes(frame, self.bits))
        except BrokenPipeError:
            self._process.wait()
            raise EnhancerError(f"Encoding failed: {_tail(self._errors)}") from None

    def finish(self) -> None:
        self._process.stdin.close()
        code = self._process.wait()
        self._tmp.cleanup()
        if code:
            raise EnhancerError(f"Encoding failed: {_tail(self._errors)}")
        self._errors.seek(0)
        _check_shaders(self._errors.read(4000).decode(errors="replace"))

    def close(self) -> None:
        _stop(self._process)
        self._tmp.cleanup()


def _tail(file) -> str:
    file.seek(0)
    return file.read().decode(errors="replace").strip()[-500:] or "ffmpeg gave no reason"


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.kill()
    for pipe in (process.stdin, process.stdout):
        if pipe:
            try:
                pipe.close()
            except OSError:
                pass
    process.wait()


def extract_frame(path: Path, seconds: float, settings: Settings, gpu: Gpu) -> np.ndarray:
    """One frame, converted exactly as it would be for processing."""
    info = probe(path).for_settings(settings)
    decoder = Decoder(
        info,
        gpu,
        start=max(0.0, min(seconds, info.duration - 2 / float(info.fps))),
        length=1.0,
        even=settings.projector_flicker,
    )
    try:
        for frame in decoder:
            return frame
    finally:
        decoder.close()
    raise EnhancerError(f"{path.name} has no frame at {seconds:.1f} s")
