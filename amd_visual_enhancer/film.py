"""Finds the pictures of a cine film in an interlaced recording of its projection.

The camera caught every film picture in two to four fields (half pictures), and the projector's speed drifts. Two
fields of the same film picture make a complete frame with all its lines, so nothing has to be deinterlaced; and every
picture needs to be enhanced only once.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from .flicker import Layout

SHORTEST, LONGEST = 2, 5  # fields per film picture: 25 to 10 pictures per second
BLOCK, AHEAD = 100, 30  # fields judged together, and how many of those only serve as a look ahead
COMBED = 2.5 * 4  # alternation between lines, in 10-bit steps, that means two different pictures


@dataclass
class Field:
    planes: list[np.ndarray]
    odd: int  # 0: holds lines 0, 2, 4...; 1: lines 1, 3, 5...
    look: np.ndarray  # small and with even brightness, for comparing


def look(luma: np.ndarray, odd: int) -> np.ndarray:
    """A small version. Both kinds of field are moved a quarter line, so that they show the same place."""
    luma = luma.astype(np.float32)
    moved = 3 * luma
    if odd:
        moved[1:] += luma[:-1]
        moved[0] += luma[0]
    else:
        moved[:-1] += luma[1:]
        moved[-1] += luma[-1]
    h, w = luma.shape[0] // 20, luma.shape[1] // 40
    inner = moved[h : h + 18 * h // 2 * 2, w : w + 38 * w // 4 * 4]  # the edge of the screen says nothing
    small = inner.reshape(inner.shape[0] // 2, 2, inner.shape[1] // 4, 4).mean((1, 3))
    return small / max(float(small.mean()), 1.0)


def starts(changes: np.ndarray, first: int = 0) -> list[int]:
    """Where new film pictures start. changes[i] is the difference between fields i and i-1; 0 is always a start."""
    n = len(changes)
    logs = np.log(np.maximum(changes, 1e-6))
    logs[0] = logs[1:].mean() if n > 1 else 0
    reach = 12
    padded = np.pad(logs, reach, mode="reflect" if n > reach else "edge")
    # Compared with its surroundings, so that a slow scene works as well as a fast one.
    gain = logs - np.convolve(padded, np.ones(2 * reach + 1) / (2 * reach + 1), "valid")
    best, back = np.full(n + 1, -np.inf), np.zeros(n + 1, int)
    best[0] = 0
    for end in range(1, n + 1):
        # The last picture of the block may be cut off.
        for length in range(1 if end == n else SHORTEST, min(LONGEST, end) + 1):
            value = best[end - length] + (gain[end] if end < n else 0)
            if value > best[end]:
                best[end], back[end] = value, end - length
    found, at = [], n
    if not np.isfinite(best[n]):
        return [0]
    while at > 0:
        at = int(back[at])
        found.append(at)
    return found[::-1]


def smooth(values: np.ndarray, size: int) -> np.ndarray:
    """Mean over a size x size neighbourhood."""
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (size // 2 + 1, size - size // 2 - 1)
        total = np.cumsum(np.pad(values, pad, mode="edge"), axis=axis, dtype=np.float32)
        upper = np.take(total, range(size, total.shape[axis]), axis)
        values = (upper - np.take(total, range(total.shape[axis] - size), axis)) / size
    return values


def alternation(luma: np.ndarray) -> np.ndarray:
    """How much neighbouring lines differ by turns. Real detail cancels out; two different pictures add up."""
    lines = luma.astype(np.float32)
    lines[1:-1] = lines[1:-1] - (lines[:-2] + lines[2:]) / 2
    lines[0] = lines[-1] = 0
    lines[1::2] *= -1
    return np.abs(smooth(lines, 8))


def weave(base: Field, other: Field, shapes: list[tuple[int, int]]) -> list[np.ndarray]:
    planes = []
    for a, b, shape in zip(base.planes, other.planes, shapes):
        plane = np.empty(shape, a.dtype)
        plane[base.odd :: 2], plane[other.odd :: 2] = a, b
        planes.append(plane)
    return planes


def repair(planes: list[np.ndarray], odd: int) -> None:
    """Replaces the lines of the second field (`odd`) where they do not fit between those of the first."""
    combed = alternation(planes[0]) > COMBED
    if not combed.any():
        return
    for plane in planes:
        rows, columns = combed.shape[0] / plane.shape[0], combed.shape[1] / plane.shape[1]
        mask = combed[(np.arange(plane.shape[0]) * rows).astype(int)]
        mask = mask[:, (np.arange(plane.shape[1]) * columns).astype(int)]
        lines = np.arange(odd, plane.shape[0], 2)
        above, below = np.abs(lines - 1), np.where(lines + 1 < plane.shape[0], lines + 1, lines - 1)
        between = (plane[above].astype(np.uint32) + plane[below] + 1) // 2
        plane[lines] = np.where(mask[lines], between, plane[lines])


def picture(fields: list[Field], shapes: list[tuple[int, int]]) -> list[np.ndarray]:
    """The best full frame from the fields of one film picture."""
    if len(fields) == 1:
        only = fields[0]
        planes = weave(only, Field(only.planes, 1 - only.odd, only.look), shapes)
        for plane in planes:
            lines = np.arange(1 - only.odd, plane.shape[0], 2)
            above, below = np.abs(lines - 1), np.where(lines + 1 < plane.shape[0], lines + 1, lines - 1)
            plane[lines] = (plane[above].astype(np.uint32) + plane[below] + 1) // 2
        return planes
    best = None
    for i in range(len(fields) - 1):
        # The field that is further from the change of picture is the cleaner one.
        base, other = (i, i + 1) if i > len(fields) - 2 - i else (i + 1, i)
        planes = weave(fields[base], fields[other], shapes)
        fit = float(alternation(planes[0][:, ::2]).mean())
        if best is None or fit < best[0]:
            best = fit, planes, fields[other].odd
    repair(best[1], best[2])
    return best[1]


def even_times(middles: list[float], index: int, reach: int = 3) -> float:
    """The middle of a picture without the jitter that comes from counting in whole fields."""
    reach = min(reach, index, len(middles) - 1 - index)
    return float(np.mean(middles[index - reach : index + reach + 1]))


def pictures(frames: Iterable[bytes], layout: Layout, order: str) -> Iterator[tuple[bytes, int, float]]:
    """Raw interlaced frames in, film pictures out, each with the field where it starts and its evened-out middle."""
    turn = (1, 0) if order == "bff" else (0, 1)
    waiting: list[Field] = []
    changes: list[float] = []
    offset = 0
    last = None
    earlier: list[float] = []

    def ready(final: bool):
        nonlocal waiting, changes, offset, earlier
        cuts = [*starts(np.array(changes)), len(waiting)]
        done, count = 0, len(earlier)
        middles = earlier + [offset + (a + b - 1) / 2 for a, b in zip(cuts, cuts[1:])]
        for a, b in zip(cuts, cuts[1:]):
            if not final and b > len(waiting) - AHEAD:
                break
            data = b"".join(plane.tobytes() for plane in picture(waiting[a:b], layout.shapes))
            yield data, offset + a, even_times(middles, count)
            done, count = b, count + 1
        earlier = middles[max(0, count - 3) : count]
        waiting, changes, offset = waiting[done:], changes[done:], offset + done

    for frame in frames:
        planes = layout.planes(frame)
        for odd in turn:
            field = Field([p[odd::2] for p in planes], odd, look(planes[0][odd::2], odd))
            changes.append(float(np.abs(field.look - last).mean()) if last is not None else 1.0)
            last = field.look
            waiting.append(field)
        if len(waiting) >= BLOCK:
            yield from ready(False)
    if waiting:
        yield from ready(True)
