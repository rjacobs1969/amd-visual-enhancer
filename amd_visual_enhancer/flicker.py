"""Evens out brightness that pulses, as in cine film recorded from a projection screen.

The projector's shutter and the camera run at different rates, so every field (half picture) of the recording catches
a different amount of light. Each field is therefore corrected on its own, before deinterlacing: afterwards the
difference between two fields would be left in the picture as fine stripes.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from itertools import tee

import numpy as np

SECONDS = 0.3  # how far to look back and ahead
CUT = 0.16  # change of the picture's layout, brightness left out, that counts as another scene
LIMIT = 1.6  # strongest correction
ROWS, COLUMNS = 12, 16
DARK = 0.08  # cells below this say nothing about the light


def levels(luma: np.ndarray, bits: int) -> np.ndarray:
    """Average brightness (0 = black, 1 = white) in a coarse grid."""
    h, w = luma.shape[0] // ROWS, luma.shape[1] // COLUMNS
    cells = luma[: h * ROWS, : w * COLUMNS].reshape(ROWS, h, COLUMNS, w).mean((1, 3), dtype=np.float32)
    return np.maximum((cells / 2 ** (bits - 8) - 16) / 219, 0.004).ravel()


class SceneCounter:
    """Numbers the scenes. A cut stands out from the changes just before it; a fast pan is one after another."""

    def __init__(self):
        self.scene = 0
        self._before = None
        self._changes = deque(maxlen=8)

    def feed(self, field: np.ndarray) -> int:
        layout = field / field.mean()
        if self._before is not None:
            change = float(np.abs(layout - self._before).mean())
            self.scene += change > CUT and change > 2 * max(self._changes, default=0)
            self._changes.append(change)
        self._before = layout
        return self.scene


def gain(window: list[np.ndarray], scenes: list[int], middle: int, radius: int) -> float:
    """What to multiply the middle field with to match its neighbours in the same scene."""
    distance = np.arange(len(window)) - middle
    weights = np.cos(np.pi / 2 * distance / (radius + 1)) ** 2 * (np.array(scenes) == scenes[middle])
    logs = np.log(np.stack(window))
    steady = weights @ logs / weights.sum()
    lit = steady > np.log(DARK)
    if lit.mean() < 0.05:
        return 1.0
    # The median ignores the part of the picture where something moves.
    return float(np.clip(np.exp(np.median((steady - logs[middle])[lit])), 1 / LIMIT, LIMIT))


def gains(fields: Iterable[np.ndarray], rate: float) -> Iterator[float]:
    """One factor for each field's levels(), in order; runs `radius` fields behind its input."""
    radius = max(2, round(SECONDS * rate))
    window, scenes, counter = deque(), deque(), SceneCounter()
    middle = 0
    for field in fields:
        scenes.append(counter.feed(field))
        window.append(field)
        if len(window) > middle + radius:
            yield gain(list(window), list(scenes), middle, radius)
            middle += 1
            if middle > radius:
                window.popleft()
                scenes.popleft()
                middle -= 1
    while middle < len(window):
        yield gain(list(window), list(scenes), middle, radius)
        middle += 1


SUBSAMPLING = {"yuv420p": (2, 2), "yuv422p": (1, 2), "yuv444p": (1, 1)}  # rows, columns per colour sample


class Layout:
    """Where the planes and fields are in a raw limited-range YUV frame of 8 or 10 bits; corrected ones have 10."""

    def __init__(self, width: int, height: int, pix_fmt: str, interlaced: bool):
        self._made_of = width, height, pix_fmt, interlaced
        self.bits = 10 if pix_fmt.endswith("10le") else 8
        rows, columns = SUBSAMPLING[pix_fmt.removesuffix("10le")]
        small = (-(-height // rows), -(-width // columns))
        self.shapes = [(height, width), small, small]
        self.lines = [slice(0, None, 2), slice(1, None, 2)] if interlaced else [slice(None)]
        self.dtype = "<u2" if self.bits > 8 else "u1"
        self.bytes = sum(h * w for h, w in self.shapes) * (self.bits + 7 >> 3)

    def corrected(self) -> Layout:
        """The layout of what correct() returns."""
        width, height, pix_fmt, interlaced = self._made_of
        return Layout(width, height, pix_fmt.removesuffix("10le") + "10le", interlaced)

    def planes(self, frame) -> list[np.ndarray]:
        flat, planes, at = np.frombuffer(frame, self.dtype), [], 0
        for h, w in self.shapes:
            planes.append(flat[at : at + h * w].reshape(h, w))
            at += h * w
        return planes

    def correct(self, frame, factors: list[float]) -> bytes:
        codes = np.arange(2**self.bits, dtype=np.float32) * (1 if self.bits > 8 else 4)
        out = [np.empty(shape, "<u2") for shape in self.shapes]
        for lines, factor in zip(self.lines, factors):
            for plane, target, zero in zip(self.planes(frame), out, (64, 512, 512)):
                table = np.clip((codes - zero) * factor + zero + 0.5, 0, 1023).astype("<u2")
                target[lines] = table[plane[lines]]
        return b"".join(plane.tobytes() for plane in out)


def even_out(frames: Iterable[bytes], layout: Layout, order: str, rate: float, strength: float) -> Iterator[bytes]:
    """Raw frames in, corrected 10-bit frames out. `order` tells which field comes first: tff or bff."""
    count = len(layout.lines)
    turn = [1, 0] if count == 2 and order == "bff" else list(range(count))
    measured, waiting = tee(frames)
    fields = (levels(layout.planes(frame)[0][layout.lines[i]], layout.bits) for frame in measured for i in turn)
    factors = gains(fields, rate * count)
    for first in factors:
        pair = [first, *(next(factors) for _ in range(count - 1))]
        yield layout.correct(next(waiting), [pair[turn.index(i)] ** strength for i in range(count)])
