"""Neural networks on Vulkan through ncnn. Frames are float32 arrays, (3, H, W), RGB, 0..1."""

from __future__ import annotations

import tempfile
from pathlib import Path

import ncnn
import numpy as np

from . import models
from .errors import EnhancerError
from .gpu import Gpu, quiet_stderr
from .graph import finish_upscaler, portable_rife

MIN_TILE = 64


def load_net(param: str, weights: bytes | Path, gpu: Gpu | None, half: bool = True) -> ncnn.Net:
    """gpu=None runs on the CPU (used by the tests as a reference). half=False keeps 32-bit floats."""
    net = ncnn.Net()
    if not half:
        for option in ("fp16_packed", "fp16_storage", "fp16_arithmetic", "bf16_packed", "bf16_storage"):
            setattr(net.opt, f"use_{option}", False)
    net.opt.use_vulkan_compute = gpu is not None
    if gpu is not None:
        net.set_vulkan_device(gpu.index)
    with tempfile.TemporaryDirectory(prefix="ave-") as tmp, quiet_stderr():
        param_path = Path(tmp) / "net.param"
        param_path.write_text(param)
        if isinstance(weights, bytes):
            bin_path = Path(tmp) / "net.bin"
            bin_path.write_bytes(weights)
        else:
            bin_path = weights
        if net.load_param(str(param_path)) != 0 or net.load_model(str(bin_path)) != 0:
            raise EnhancerError("ncnn could not load the model.")
    return net


def run(net: ncnn.Net, inputs: dict[str, np.ndarray], output: str) -> np.ndarray | None:
    """None when the GPU fails, which in practice means out of memory or a driver timeout."""
    extractor = net.create_extractor()
    for name, array in inputs.items():
        # A Mat made from an array only points at its memory: keep the array alive until clone() copied it.
        array = np.ascontiguousarray(array, dtype=np.float32)
        if extractor.input(name, ncnn.Mat(array).clone()) != 0:
            return None
    status, mat = extractor.extract(output)
    if status != 0 or mat.empty():
        return None
    return np.array(mat)


def tile_spans(length: int, tile: int) -> list[tuple[int, int]]:
    """Split a side into near-equal parts, so there is never a sliver at the end."""
    parts = max(1, -(-length // tile))
    edges = [length * i // parts for i in range(parts + 1)]
    return list(zip(edges, edges[1:]))


class Upscaler:
    def __init__(self, model: str, scale: int, strength: float, denoise: float, gpu: Gpu | None, tile: int = 0,
                 progress: models.Progress | None = None):  # fmt: skip
        spec = models.UPSCALERS[model]
        param, weights = models.load_upscaler(model, denoise, progress)
        self.scale = scale
        self.pad = spec.pad
        self.tile = tile or spec.tile
        self.full_precision = False
        self._load = lambda half: load_net(
            finish_upscaler(param, models.NATIVE_SCALE, scale, strength), weights, gpu, half
        )
        self._net = self._load(True)

    def __call__(self, frame: np.ndarray, on_tile=None) -> np.ndarray:
        while True:
            result = self._try(frame, on_tile)
            if result is not None:
                return result
            if self.tile // 2 < MIN_TILE:
                raise EnhancerError("The GPU failed even with the smallest tile. Is another program using its memory?")
            self.tile //= 2

    def _try(self, frame: np.ndarray, on_tile) -> np.ndarray | None:
        _, h, w = frame.shape
        s, pad = self.scale, self.pad
        out = np.empty((3, h * s, w * s), np.float32)
        rows, cols = tile_spans(h, self.tile), tile_spans(w, self.tile)
        padded = np.pad(frame, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
        for r, (y0, y1) in enumerate(rows):
            for c, (x0, x1) in enumerate(cols):
                piece = run(self._net, {"data": padded[:, y0 : y1 + 2 * pad, x0 : x1 + 2 * pad]}, "out")
                if piece is None:
                    return None
                if not self.full_precision and not np.isfinite(piece.sum()):
                    # 16-bit floats overflowed on this GPU/driver: use 32-bit from here on.
                    self.full_precision = True
                    self._net = self._load(False)
                    return self._try(frame, on_tile)
                out[:, y0 * s : y1 * s, x0 * s : x1 * s] = piece[
                    :, pad * s : (pad + y1 - y0) * s, pad * s : (pad + x1 - x0) * s
                ]
                if on_tile:
                    on_tile(r * len(cols) + c + 1, len(rows) * len(cols))
        return np.clip(out, 0, 1, out=out)


class Interpolator:
    """RIFE 4.6: the frame at any moment between two frames."""

    def __init__(self, gpu: Gpu | None, progress: models.Progress | None = None):
        param, weights = (models.fetch(name, progress) for name in models.RIFE_FILES)
        # Motion is measured in pixels: 16-bit floats are too coarse for it and visibly shift the image.
        self._net = load_net(portable_rife(param.read_text()), weights, gpu, half=False)
        self._shape: tuple[int, int] | None = None

    def _prepare(self, h: int, w: int) -> None:
        if self._shape == (h, w):
            return
        ys, xs = np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32)
        self._grid = np.stack([np.broadcast_to(xs, (h, w)), np.broadcast_to(ys[:, None], (h, w))])
        self._grid_scale = np.array([2 / (w - 1), 2 / (h - 1)], np.float32).reshape(2, 1, 1)
        self._shape = (h, w)

    def __call__(self, before: np.ndarray, after: np.ndarray, t: float) -> np.ndarray:
        _, h, w = before.shape
        ph, pw = -h % 32, -w % 32
        self._prepare(h + ph, w + pw)
        a, b = (np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="edge") for x in (before, after))
        out = run(self._net, {
            "in0": a, "in1": b, "in2": np.full((1, h + ph, w + pw), t, np.float32),
            "grid": self._grid, "grid_scale": self._grid_scale,
        }, "out0")  # fmt: skip
        if out is None:
            raise EnhancerError("Frame interpolation ran out of GPU memory at this size. Use a smaller output size.")
        return np.clip(out[:, :h, :w], 0, 1)
