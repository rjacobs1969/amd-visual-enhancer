"""The DLSS 5 neural rendering network on any Vulkan GPU, with weights from the user's own DLL.

71 blocks: an encoder going down to 1/64 of the size, a bottleneck that sees the whole picture,
and a decoder with skip connections. The output is a correction that is added to the picture.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import vulkan as vk
from PIL import Image

from . import nr_weights
from . import shaders_nr as glsl
from .errors import EnhancerError
from .gpu import Gpu
from .vulkan_compute import Buffer, Device, MatrixShape, Program

NOTHING, ROUND, ACTIVATE = 0, 1, 2
SHIFTS = (0, 3, 1, 2)  # window offset of successive blocks: bit 0 = 4 pixels in x, bit 1 = in y
GRID = 64
CHUNK = 1 << 19  # pixels per pass through the wide layers, to limit memory
SLACK = 16  # rows that the matrix hardware may touch past the end
CHANGE = 0.25  # size of the network's correction
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


@dataclass(frozen=True)
class Linear:
    inputs: int
    outputs: int
    groups: int = 1
    finish: int = NOTHING
    residual: bool = False
    round_input: bool = False

    @property
    def defines(self) -> dict:
        return {"IN": self.inputs, "OUT": self.outputs, "GROUPS": self.groups, "FINISH": self.finish,
                "RESIDUAL": int(self.residual), "ROUND_INPUT": int(self.round_input)}  # fmt: skip

    def columns(self, shape: MatrixShape) -> int:
        parts = self.outputs // self.groups // shape.n
        return next(n for n in (4, 3, 2, 1) if parts % n == 0)


# One of each kind of layer, for checking the matrix hardware.
CHECKS = (
    Linear(32, 96, round_input=True),
    Linear(128, 32, residual=True),
    Linear(512, 2048, 8, ACTIVATE),
    Linear(2048, 512, 8, ROUND),
    Linear(256, 256, finish=ROUND, residual=True),
    Linear(1024, 3072),
)


def noise(width: int, height: int, seed: int = 0) -> np.ndarray:
    """The three fields of normally distributed noise that the network was trained with."""
    u64, mask = np.uint64, np.uint64(0xFFFFFFFF)
    y, x = np.indices((height, width), dtype=u64)

    def mix(v):
        v &= mask
        return ((v ^ (v >> ((v >> u64(28)) + u64(4)))) * u64(0x108EF2D9)) & mask

    v = mix(((x * u64(0x8DA6B343)) & mask) ^ ((y * u64(0xD8163841)) & mask)
            ^ u64((seed * 0x9E3779B9) & 0xFFFFFFFF) ^ u64(0x243F6A88))  # fmt: skip
    state, uniform = v ^ (v >> u64(22)), []
    for factor, offset in ((0xCAA5B80D, 0x21DD796B), (0x2C9277B5, 0xAC564B05),
                           (0x83232C31, 0x3463E0AC), (0xFA6DC5F9, 0x4712A88E)):  # fmt: skip
        v = mix(state * u64(factor) + u64(offset))
        uniform.append((((v >> u64(30)) ^ (v >> u64(8))) + u64(1)).astype(np.float32) * np.float32(2**-24))
    r0, r1 = (np.sqrt(-2 * np.log(u)) for u in uniform[:2])
    a0, a1 = (np.float32(2 * np.pi) * u for u in uniform[2:])
    return np.stack([r0 * np.cos(a0), r1 * np.cos(a1), r1 * np.sin(a1)])


def _four(planes: np.ndarray) -> np.ndarray:
    """(3, H, W) to the GPU's four 16-bit values per pixel."""
    out = np.zeros((*planes.shape[1:], 4), np.float16)
    for i in range(3):
        out[..., i] = planes[i]
    return out


class NeuralRenderer:
    def __init__(self, gpu: Gpu, shape: MatrixShape | None | str = "auto"):
        """`shape`: which matrix hardware to use; None = ordinary shaders, "auto" = the fastest that is exact."""
        path = nr_weights.find_dll()
        if path is None:
            raise EnhancerError(f"Neural rendering needs {nr_weights.DLL} from a game you own. Put it in the project "
                                "folder, or point AVE_DLSSNR at it.")  # fmt: skip
        blocks = nr_weights.load(path)
        self._device = Device(gpu)
        try:
            self._pipelines: dict = {}
            self.shape = self._best_shape() if shape == "auto" else shape
            self._upload(blocks)
        except BaseException:
            self._device.close()
            raise
        self._network: _Network | None = None

    def close(self) -> None:
        if self._network:
            self._network.close()
            self._network = None
        self._device.close()

    def _upload(self, blocks: list[dict]) -> None:
        flat, places = [], []
        for number, block in enumerate(blocks):
            for name, value in block.items():
                if name == "c":
                    continue
                if name in ("skip1", "skip2"):
                    value = np.tile(value, (SLACK, 1))
                elif name == "merge":
                    value = np.stack([block.get("merge_low", np.ones_like(value)), value])
                flat.append(value)
                places.append((number, name))
        self._weights, parts = self._device.upload(flat)
        self.blocks: list[dict] = [{"c": block["c"]} for block in blocks]
        for (number, name), part in zip(places, parts):
            self.blocks[number][name] = part

    # -- shaders ----------------------------------------------------------------------------

    def _wanted(self, key, shape: MatrixShape | None) -> tuple:
        if not isinstance(key, Linear):
            name, c, bindings, parameters = key
            return getattr(glsl, name), {"C": c}, bindings, parameters, 0
        bindings = 5 if key.residual else 3
        if shape is None:
            return glsl.LINEAR, key.defines, bindings, 16, 0
        defines = key.defines | {"M": shape.m, "N": shape.n, "K": shape.k, "LOCAL": shape.subgroup,
                                 "BLOCKS": key.columns(shape)}  # fmt: skip
        return glsl.LINEAR_MATRIX, defines, bindings, 16, shape.subgroup

    def prepare(self, keys) -> None:
        missing = [k for k in dict.fromkeys(keys) if k not in self._pipelines]
        made = self._device.pipelines([self._wanted(k, self.shape) for k in missing])
        self._pipelines.update(zip(missing, made))

    def linear_groups(self, key: Linear, tokens: int, shape: MatrixShape | None) -> int:
        if shape is None:
            return -(-tokens * key.outputs // 4 // 64)
        return -(-tokens // shape.m) * (key.outputs // (key.columns(shape) * shape.n))

    def _best_shape(self) -> MatrixShape | None:
        """Matrix hardware differs per GPU and driver: check each option against plain shaders, then time it."""
        best, best_time, expected = None, np.inf, None
        for shape in (None, *self._device.shapes):
            try:
                results, seconds = zip(*(self._try(key, shape) for key in CHECKS))
            except (vk.VkError, EnhancerError):
                if shape is None:
                    raise
                continue  # the driver offers it but cannot build or run it
            if expected is None:
                expected = results
            elif not all(np.abs(r - e).mean() < 0.01 * np.abs(e).mean() for r, e in zip(results, expected)):
                continue
            if sum(seconds) < best_time:
                best, best_time = shape, sum(seconds)
        return best

    def _try(self, key: Linear, shape: MatrixShape | None, tokens: int = 1020) -> tuple[np.ndarray, float]:
        """Result and time of one layer on random numbers. `tokens` is not a multiple of 16 on purpose."""
        random, rows = np.random.default_rng(1), tokens + SLACK
        make = lambda *size: random.normal(0, 1, size).astype(np.float16)
        inputs, outputs = key.inputs // key.groups, key.outputs // key.groups
        store, parts = self._device.upload([
            make(rows, key.inputs), make(key.groups, inputs, outputs) / np.float16(inputs**0.5),
            make(rows, key.outputs), np.tile(make(1, key.outputs), (SLACK, 1)),
        ])  # fmt: skip
        size, owned, programs = rows * key.outputs * 2, [store], [Program(self._device), Program(self._device)]
        try:
            for host in (False, True):
                owned.append(self._device.buffer(size, host))
            pipeline = self._device.pipelines([self._wanted(key, shape)])[0]
            buffers = [*parts[:2], owned[1], *(parts[2:] if key.residual else [])]
            work, fetch = programs
            for _ in range(4):
                work.dispatch(pipeline, buffers, (tokens, 0, 0, 0), self.linear_groups(key, tokens, shape))
            work.finish()
            fetch.copy(owned[1], owned[2], size)
            fetch.finish()
            seconds = []
            for _ in range(4):
                started = time.perf_counter()
                work.run()
                seconds.append(time.perf_counter() - started)
            fetch.run()
            result = owned[2].view[: tokens * key.outputs * 2].view(np.float16).astype(np.float32)
            return result, min(seconds)
        finally:
            for program in programs:
                program.close()
            for buffer in owned:
                self._device.free(buffer)

    # -- pictures ---------------------------------------------------------------------------

    def change(self, frame: np.ndarray, style: int = 0) -> np.ndarray:
        """What the network wants to add to a (3, H, W) picture."""
        _, h, w = frame.shape
        ph, pw = -h % GRID, -w % GRID
        key = (w + pw, h + ph, style)
        if self._network is None or self._network.key != key:
            if self._network:
                self._network.close()
                self._network = None
            self._network = _Network(self, *key)
        out = self._network.run(_four(np.pad(frame, ((0, 0), (0, ph), (0, pw)), mode="symmetric")))
        return out[:h, :w, :3].transpose(2, 0, 1).astype(np.float32) * np.float32(CHANGE)

    def __call__(self, frame: np.ndarray, strength: float = 1.0, color: float = 1.0, style: int = 0,
                 limit: int = 1080) -> np.ndarray:  # fmt: skip
        """`limit` is the size, in lines of a 16:9 picture, above which the change is computed smaller."""
        _, h, w = frame.shape
        ratio = limit * (16 / 9 / (w * h)) ** 0.5
        if ratio < 1:
            small = _resize(frame, max(1, round(w * ratio)), max(1, round(h * ratio)), Image.Resampling.BOX)
            change = _resize(self.change(small, style), w, h, Image.Resampling.BILINEAR)
        else:
            change = self.change(frame, style)
        if color != 1:
            light = np.tensordot(LUMA, change, 1)
            change = light + (change - light) * np.float32(color)
        return np.clip(frame + change * np.float32(strength), 0, 1)


def _resize(frame: np.ndarray, width: int, height: int, how: Image.Resampling) -> np.ndarray:
    return np.stack([np.asarray(Image.fromarray(plane).resize((width, height), how)) for plane in frame])


class _Network:
    """The recorded program for one picture size."""

    def __init__(self, renderer: NeuralRenderer, width: int, height: int, style: int):
        self.key = (width, height, style)
        self._r, self._d = renderer, renderer._device
        self._all: list[Buffer] = []
        self._free: list[Buffer] = []
        self._steps: list = []
        self._style = style / 128
        self._program = Program(self._d)
        try:
            self._size = width * height * 8
            self._input = self._own(self._size, host=True)
            self._output = self._own(self._size, host=True)
            self._build(width, height)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._program.close()
        for buffer in self._all:
            self._d.free(buffer)
        self._all = []

    def run(self, picture: np.ndarray) -> np.ndarray:
        self._input.view[: self._size] = picture.reshape(-1).view(np.uint8)
        self._program.run()
        return self._output.view[: self._size].view(np.float16).reshape(picture.shape).copy()

    # -- memory: buffers are handed back and reused as soon as nothing needs them ------------

    def _own(self, size: int, host: bool = False) -> Buffer:
        if size > self._d.max_buffer:
            raise EnhancerError("This GPU cannot run neural rendering at this size. Lower --neural-size.")
        self._all.append(self._d.buffer(size, host))
        return self._all[-1]

    def _take(self, tokens: int, channels: int) -> Buffer:
        size = (tokens + SLACK) * channels * 2
        fitting = [b for b in self._free if size <= b.size <= 2 * size]
        if not fitting:
            return self._own(size)
        best = min(fitting, key=lambda b: b.size)
        self._free.remove(best)
        return best

    def _give(self, *buffers: Buffer) -> None:
        self._free += buffers

    # -- layers -----------------------------------------------------------------------------

    def _linear(self, key: Linear, tokens: int, x, w, out, residual=None, skip=None, first=(0, 0, 0)) -> None:
        self._steps.append(key)
        self._r.prepare([key])
        buffers = [x, w, out] + ([residual, skip] if key.residual else [])
        groups = self._r.linear_groups(key, tokens, self._r.shape)
        self._program.dispatch(self._r._pipelines[key], buffers, (tokens, *first), groups)

    def _shader(self, name: str, c: int, buffers, parameters: tuple, groups: int, kinds: str = "") -> None:
        key = (name, c, len(buffers), 4 * len(parameters))
        self._r.prepare([key])
        self._program.dispatch(self._r._pipelines[key], buffers, parameters, groups, kinds)

    def _chunks(self, tokens: int):
        for start in range(0, tokens, CHUNK):
            yield start, min(CHUNK, tokens - start)

    def _feed_forward(self, x: Buffer, tokens: int, b: dict) -> Buffer:
        c, out = b["c"], self._take(tokens, b["c"])
        part = min(tokens, CHUNK)
        if c in (32, 1024):
            hidden = self._take(part, 4 * c)
            for start, n in self._chunks(tokens):
                self._linear(Linear(c, 4 * c, finish=ACTIVATE, round_input=c == 32), n, x, b["w1"], hidden,
                             first=(start, 0, 0))  # fmt: skip
                self._linear(Linear(4 * c, c, finish=ROUND if c == 1024 else NOTHING, residual=True), n, hidden,
                             b["w2"], out, x, b["skip1"], (0, start, start))  # fmt: skip
            self._give(hidden)
            return out
        groups = 8 if c == 512 else 1
        hidden, narrow = self._take(part, 4 * c), self._take(part, c)
        for start, n in self._chunks(tokens):
            source, first = x, start
            if c == 512:
                self._linear(Linear(c, c, finish=ROUND), n, x, b["w0"], out, first=(start, start, 0))
                source, first = out, start
            self._linear(Linear(c, 4 * c, groups, ACTIVATE), n, source, b["w1"], hidden, first=(first, 0, 0))
            self._linear(Linear(4 * c, c, groups, ROUND), n, hidden, b["w2"], narrow)
            self._linear(Linear(c, c, finish=ROUND, residual=True), n, narrow, b["w3"], out, x, b["skip1"],
                         (0, start, start))  # fmt: skip
        self._give(hidden, narrow)
        return out

    def _block(self, x: Buffer, w: int, h: int, b: dict, shift: int, raw: bool = False) -> Buffer:
        c, tokens = b["c"], w * h
        f = self._feed_forward(x, tokens, b)
        self._give(x)
        qkv = self._take(tokens, 3 * c)
        self._linear(Linear(c, 3 * c, round_input=c == 32), tokens, f, b["qkv"], qkv)
        mixed = self._take(tokens, c)
        sx, sy = 4 * (shift & 1), 2 * (shift & 2)
        windows = ((w + sx + 7) // 8) * ((h + sy + 7) // 8)
        self._shader("WINDOW_ATTENTION", c, [qkv, b["bias"], b["scale"], mixed], (w, h, sx, sy), windows * c // 32)
        self._give(qkv)
        out = self._take(tokens, c)
        self._linear(Linear(c, c, finish=NOTHING if raw else ROUND, residual=True), tokens, mixed, b["project"], out,
                     f, b["skip2"])  # fmt: skip
        self._give(f, mixed)
        self._program.split()
        return out

    def _global(self, x: Buffer, tokens: int, b: dict) -> Buffer:
        f = self._feed_forward(x, tokens, b)
        self._give(x)
        qkv, mixed = self._take(tokens, 3072), self._take(tokens, 1024)
        self._linear(Linear(1024, 3072), tokens, f, b["qkv"], qkv)
        self._shader("GLOBAL_NORMALIZE", 1024, [qkv, b["scale"]], (tokens,), -(-tokens * 96 // 64))
        self._shader("GLOBAL_ATTENTION", 1024, [qkv, mixed], (tokens,), tokens)
        out = self._take(tokens, 1024)
        self._linear(Linear(1024, 1024, finish=ROUND, residual=True), tokens, mixed, b["project"], out, f, b["skip2"])
        self._give(f, qkv, mixed)
        self._program.split()
        return out

    def _down(self, x: Buffer, w: int, h: int, c: int, to: int, matrix: Buffer | None) -> Buffer:
        """Halve the size; `w` and `h` are those of the result."""
        small = self._take(w * h, c)
        self._shader("POOL", c, [x, small], (w, h), -(-w * h * c // 4 // 64))
        if matrix is None:
            return small
        out = self._take(w * h + SLACK, to)
        self._linear(Linear(c, to, finish=ROUND), w * h, small, matrix, out)
        self._give(small)
        return out

    def _up(self, x: Buffer, skip: Buffer, w: int, h: int, b: dict) -> Buffer:
        c, low = b["c"], x
        if "up" in b:
            low = self._take(w * h // 4, c)
            self._linear(Linear(2 * c, c), w * h // 4, x, b["up"], low)
            self._give(x)
        out = self._take(w * h, c)
        self._shader("MERGE", c, [low, skip, b["merge"], out], (w, h, int(c != 32)), -(-w * h * c // 4 // 64))
        self._give(low, skip)
        return out

    def _build(self, w: int, h: int) -> None:
        blocks, pixels = self._r.blocks, w * h
        picture, noisy = self._own(self._size), self._own(self._size)
        # The noise never changes, so it is uploaded once, through the input buffer.
        self._input.view[: self._size] = _four(noise(w, h)).reshape(-1).view(np.uint8)
        once = Program(self._d)
        once.copy(self._input, noisy, self._size)
        once.finish()
        once.run()
        once.close()
        self._program.copy(self._input, picture, self._size)

        x = self._take(pixels, 32)
        self._shader("FIRST", 32, [picture, noisy, blocks[0]["mix"], x], (pixels, self._style),
                     -(-pixels // 64), "<If")  # fmt: skip
        x = self._block(x, w, h, blocks[0], 0, raw=True)
        skips = [x]
        w, h = w // 2, h // 2
        x = self._down(x, w, h, 32, 32, None)
        for start, stop in ((1, 5), (5, 9), (9, 15), (15, 23), (23, 31)):
            for i in range(start, stop):
                x = self._block(x, w, h, blocks[i], SHIFTS[(i - start) % 4], raw=i == stop - 1)
            skips.append(x)
            c = blocks[start]["c"]
            w, h = w // 2, h // 2
            x = self._down(x, w, h, c, 2 * c, blocks[stop - 1]["down"])

        # The bottleneck works on a grid of whole 4x4 groups; the extra cells start out empty.
        cells, tokens = w * h, -(-w // 4) * 4 * -(-h // 4) * 4
        padded = self._take(tokens, 1024)
        self._program.clear(padded, 0, tokens * 2048)
        self._program.copy(x, padded, cells * 2048)
        self._give(x)
        x = padded
        for b in blocks[31:39]:
            x = self._global(x, tokens, b)

        shifts = iter(SHIFTS * 4 + (1, 2, 0, 3) * 4)
        for start, stop in ((39, 48), (48, 56), (56, 62), (62, 66), (66, 70)):
            w, h = 2 * w, 2 * h
            x = self._up(x, skips.pop(), w, h, blocks[start])
            for b in blocks[start:stop]:
                if "w1" in b:
                    x = self._block(x, w, h, b, next(shifts))
        w, h = 2 * w, 2 * h
        x = self._up(x, skips.pop(), w, h, blocks[70])
        x = self._block(x, w, h, blocks[70], 0, raw=True)
        result = self._own(self._size)
        self._shader("LAST", 32, [x, blocks[70]["head"], result], (pixels,), -(-pixels // 64))
        self._program.copy(result, self._output, self._size)
        self._program.finish()
