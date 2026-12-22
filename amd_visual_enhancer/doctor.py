"""Checks what this computer can do, and measures its speed."""

from __future__ import annotations

import subprocess
import time

import numpy as np

from . import media, models, nr_weights
from .engine import Interpolator, Upscaler
from .errors import EnhancerError
from .gpu import CPU_TYPE, Gpu, choose_gpu, list_gpus, render_node
from .neural_render import NeuralRenderer
from .settings import Settings


def run(wanted: str = "auto") -> int:
    problems = 0

    def line(ok: bool | None, text: str) -> None:
        nonlocal problems
        problems += ok is False
        print({True: "  ok    ", False: "  FAIL  ", None: "  note  "}[ok] + text)

    print("GPU")
    for gpu in list_gpus():
        line(True, f"Vulkan device {gpu.index}: {gpu.name}")
    gpu = choose_gpu(wanted)
    if gpu.type == CPU_TYPE:
        line(False, "Only a software renderer was found; install vulkan-radeon")
    elif not gpu.is_amd:
        line(None, f"Using {gpu.name}, which is not an AMD GPU")
    node = render_node(gpu)
    line(node is not None, f"Video engine: {node or 'no /dev/dri render node found'}")

    print("ffmpeg")
    try:
        version = subprocess.run([media.tool("ffmpeg"), "-version"], capture_output=True, text=True).stdout.split()[2]
        line(True, f"ffmpeg {version}")
    except EnhancerError as error:
        line(False, str(error))
        return 1
    try:
        look = Settings(sharpen=0.5, clarity=0.5, grain=0.2, deband=True)
        grey = media.finish_image(np.full((3, 64, 64), 0.5, np.float32), look, (96, 96), gpu)
        line(abs(float(grey.mean()) - 0.5) < 0.05, "GPU shaders through libplacebo")
    except EnhancerError as error:
        line(False, f"GPU shaders through libplacebo: {error}")
    for codec in ("hevc", "av1", "h264"):
        encoder = media.encoder_for(codec, "gpu", 20, codec != "h264", node)
        works = encoder is not None and media.encoder_works(encoder)
        # Not a failure: the software encoder takes over.
        line(True if works else None, f"{codec} on the GPU" + ("" if works else ": not available, the CPU will encode"))

    print("Models")
    try:
        upscaler = Upscaler("general", 2, 1.0, 0.5, gpu)
        ramp = np.broadcast_to(np.linspace(0, 1, 128, dtype=np.float32), (3, 128, 128)).copy()
        result = upscaler(ramp)
        plain = np.broadcast_to(np.linspace(0, 1, 256, dtype=np.float32), (3, 256, 256))
        error = float(np.abs(result - plain).mean())
        line(error < 0.03, f"Upscaling gives a plausible picture (difference {error:.3f})")
        if upscaler.full_precision:
            line(None, "This driver needs 32-bit floats, so processing is slower")
        middle = Interpolator(gpu)(np.zeros((3, 64, 64), np.float32), np.zeros((3, 64, 64), np.float32), 0.5)
        line(float(np.abs(middle).mean()) < 0.03, "Frame interpolation")
    except EnhancerError as error:
        line(False, str(error))
    if dll := nr_weights.find_dll():
        try:
            renderer = NeuralRenderer(gpu)
            grey = np.full((3, 128, 128), 0.5, np.float32)
            error = float(np.abs(renderer(grey) - grey).mean())
            line(error < 0.05, f"DLSS 5 neural rendering with {dll} (difference {error:.3f})")
            shape = renderer.shape
            line(None, f"It uses {'matrix hardware' if shape else 'ordinary shaders, which is slower'}")
            renderer.close()
        except EnhancerError as error:
            line(False, f"DLSS 5 neural rendering: {error}")
    else:
        line(None, f"DLSS 5 neural rendering is off: no {nr_weights.DLL} found")
    print("\nEverything needed works." if not problems else f"\n{problems} problem(s) found.")
    return 1 if problems else 0


def benchmark(wanted: str = "auto", width: int = 1280, height: int = 720) -> int:
    gpu: Gpu = choose_gpu(wanted)
    print(f"{gpu.name}, {width}x{height} input\n")
    rng = np.random.default_rng(0)
    small = rng.random((3, height // 8 + 1, width // 8 + 1), np.float32)
    frame = np.repeat(np.repeat(small, 8, 1), 8, 2)[:, :height, :width]
    print(f"  {'step':<34}{'per frame':>10}{'frames/s':>10}")
    for key in models.UPSCALERS:
        # The heavy photo models are timed on a quarter of the frame and scaled up.
        part = 1 if key in ("general", "anime") else 4
        sample = frame if part == 1 else frame[:, : height // 2, : width // 2]
        _time(f"{key}, 2x", Upscaler(key, 2, 1.0, 0.5, gpu), (sample,), part)
    moved = np.roll(frame, 6, axis=2)
    _time("interpolation", Interpolator(gpu), (frame, moved, 0.5), 1)
    if nr_weights.find_dll():
        _time("DLSS 5 neural rendering", NeuralRenderer(gpu), (frame,), 1)
    return 0


def _time(name: str, work, arguments: tuple, part: int) -> None:
    work(*arguments)  # warm-up
    started, rounds = time.monotonic(), 0
    while rounds < 2 or time.monotonic() - started < 1.5:
        work(*arguments)
        rounds += 1
    seconds = (time.monotonic() - started) / rounds * part
    print(f"  {name:<34}{seconds * 1000:>7.0f} ms{1 / seconds:>10.1f}")
