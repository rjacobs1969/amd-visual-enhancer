"""Reads the DLSS 5 neural rendering weights from the user's own nvngx_dlssnr.dll.

Nothing is copied to disk: the DLL is NVIDIA's property, and so are weights extracted from it.
The packing of the matrices was worked out by the MIT-licensed project
lmxxf/dlss5-on-amd-9070xt-porting; see THIRD-PARTY.md.
"""

from __future__ import annotations

import functools
import mmap
import os
import struct
from pathlib import Path

import numpy as np

from .errors import EnhancerError

DLL = "nvngx_dlssnr.dll"
RESOURCE = "WEIGHTS_HT"


def find_dll() -> Path | None:
    if custom := os.environ.get("AVE_DLSSNR"):
        path = Path(custom).expanduser()
        return path if path.is_file() else None
    project = Path(__file__).resolve().parent.parent
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "amd-visual-enhancer"
    for folder in (project, project / "nvidia", data):
        if (folder / DLL).is_file():
            return folder / DLL
    return None


# -- the file ---------------------------------------------------------------------------------


def _resource(data, wanted: str) -> tuple[int, int]:
    """(offset, size) of a named resource in a PE file."""
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[:2] != b"MZ" or data[pe : pe + 4] != b"PE\0\0":
        raise ValueError("not a Windows DLL")
    count, optional = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
    sections = [struct.unpack_from("<4I", data, pe + 24 + optional + 40 * i + 8) for i in range(count)]

    def offset(rva):
        for size, start, raw_size, raw in sections:
            if start <= rva < start + max(size, raw_size):
                return raw + rva - start
        raise ValueError("bad address")

    root = offset(struct.unpack_from("<I", data, pe + 24 + 112 + 2 * 8)[0])

    def walk(position, names):
        named, numbered = struct.unpack_from("<HH", data, root + position + 12)
        for i in range(named + numbered):
            key, child = struct.unpack_from("<II", data, root + position + 16 + 8 * i)
            name = str(key)
            if key >> 31:
                at = root + (key & 0x7FFFFFFF)
                length = struct.unpack_from("<H", data, at)[0]
                name = data[at + 2 : at + 2 + 2 * length].decode("utf-16-le")
            if child >> 31:
                if len(names) < 4:
                    yield from walk(child & 0x7FFFFFFF, [*names, name])
            else:
                yield [*names, name], *struct.unpack_from("<II", data, root + child)

    for names, rva, size in walk(0, []):
        if wanted in names:
            return offset(rva), size
    raise ValueError(f"no {wanted} inside")


def read_records(path: Path) -> dict[str, np.ndarray]:
    """Name -> raw bytes of every record of the weight archive."""
    try:
        with open(path, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
            start, size = _resource(data, RESOURCE)
            archive = data[start : start + size]
        end, at, records = min(struct.unpack_from("<Q", archive)[0], size), 8, {}
        while at < end:
            length = struct.unpack_from("<Q", archive, at)[0]
            name = archive[at + 8 : at + 8 + length].decode("ascii")
            at += 8 + length
            span, _, payload = struct.unpack_from("<3Q", archive, at)
            records[name] = np.frombuffer(archive, np.uint8, payload, at + 28)
            at += 8 + span
        return records
    except (OSError, ValueError, struct.error) as error:
        raise EnhancerError(f"Cannot read the DLSS 5 weights in {path.name}: {error}") from error


# -- packed numbers and matrices --------------------------------------------------------------


def _e4m3_table() -> np.ndarray:
    code = np.arange(256)
    exponent, mantissa = (code >> 3) & 15, code & 7
    value = np.where(exponent == 0, mantissa / 8 * 2.0**-6, (1 + mantissa / 8) * 2.0 ** (exponent - 7.0))
    value[[127, 255]] = 448
    return np.where(code & 128, -value, value).astype(np.float16)


E4M3 = _e4m3_table()


def _half(raw: np.ndarray) -> np.ndarray:
    return np.frombuffer(raw.tobytes(), "<f2")


def _single(raw: np.ndarray) -> np.ndarray:
    return np.frombuffer(raw.tobytes(), "<f4")


def _bits(count: int, positions) -> np.ndarray:
    index, out = np.arange(count), np.zeros(count, np.int64)
    for bit, position in enumerate(positions):
        out |= ((index >> position) & 1) << bit
    return out


def _span(start: int, stop: int) -> list[int]:
    return list(range(start, stop))


@functools.lru_cache(maxsize=None)
def _order(outputs: int, output_bits: tuple, input_bits: tuple, count: int) -> np.ndarray:
    """Where in the file each matrix entry is."""
    order = np.empty(count, np.int32)
    order[_bits(count, input_bits) * outputs + _bits(count, output_bits)] = np.arange(count, dtype=np.int32)
    return order


def _matrix(raw, outputs: int, inputs: int, output_bits, input_bits) -> np.ndarray:
    """As [input][output], the order the shaders read."""
    order = _order(outputs, tuple(output_bits), tuple(input_bits), outputs * inputs)
    values = E4M3[raw[order]] if raw.size == order.size else _half(raw)[order]
    return values.reshape(inputs, outputs)


def _square(raw, c: int) -> np.ndarray:
    d = c.bit_length() - 1
    return _matrix(raw, c, c, [3, 6, 7, 8, 9, *_span(10, d + 5)], [1, 0, 4, 5, 2, *_span(d + 5, 2 * d)])


def _qkv(raw, c: int) -> np.ndarray:
    index = np.arange(c * c)
    index = index // 1024 * 3072 + index % 1024
    return np.concatenate([_square(raw[index + part * 1024], c) for part in range(3)], axis=1)


def _bias(raw, heads: int) -> np.ndarray:
    count = heads * 4096
    out = np.empty((heads, 64, 64), np.float16)
    head = _bits(count, _span(12, 12 + heads.bit_length() - 1))
    out[head, _bits(count, [5, 6, 10, 7, 1, 11]), _bits(count, [0, 3, 8, 4, 2, 9])] = _half(raw)
    return out


def _slots(raw, c: int) -> np.ndarray:
    index = np.arange(c)
    out = np.empty(c, np.float16)
    out[index // 16 * 16 + index % 8 * 2 + index % 16 // 8] = _half(raw)
    return out


# The 32-channel blocks label their channels differently from the others.
_ORDER32 = np.array([0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15,
                     16, 17, 20, 21, 24, 25, 28, 29, 18, 19, 22, 23, 26, 27, 30, 31])  # fmt: skip
_LABEL32 = np.empty(32, np.int64)
_LABEL32[np.arange(32) // 16 * 16 + np.arange(32) % 8 * 2 + np.arange(32) % 16 // 8] = _ORDER32


def _slots32(raw) -> np.ndarray:
    out = np.empty(32, np.float16)
    out[_ORDER32] = _half(raw)
    return out


def _relabel(m: np.ndarray, axis: int) -> np.ndarray:
    out = np.empty_like(m)
    out[(slice(None),) * axis + (_LABEL32,)] = m
    return out


# -- blocks -----------------------------------------------------------------------------------


def _block32(r) -> dict:
    return {
        "c": 32,
        "w1": _relabel(_matrix(r[:4096], 128, 32, [3, 6, 7, 8, 9, 10, 11], [1, 0, 4, 5, 2]), 0),
        "w2": _relabel(_matrix(r[4096:8192], 32, 128, [3, 6, 7, 8, 9], [1, 0, 4, 5, 2, 10, 11]), 1),
        "skip1": _slots32(r[8208:8272]),
        "qkv": _relabel(_qkv(r[8288:11360], 32), 0),
        "bias": _bias(r[11360:19552], 1),
        "scale": _single(r[19552:19556]),
        "project": _relabel(_square(r[19568:20592], 32), 1),
        "skip2": _slots32(r[20592:20656]),
    }


# channels -> offsets of: skip1, Q/K/V, bias, scale, projection, skip2, downsampling
_OFFSETS = {
    64: (0x7010, 0x70A0, 0xA0A0, 0xE0A0, 0xE0B0, 0xF0B0, 0xF130),
    128: (0x18010, 0x18120, 0x24120, 0x2C120, 0x2C130, 0x30130, 0x30230),
    256: (0x58010, 0x58220, 0x88220, 0x98220, 0x98240, 0xA8240, 0xA8440),
}


def _block(r, c: int, down: bool = False) -> dict:
    d, heads, square = c.bit_length() - 1, c // 32, c * c
    skip1, qkv, bias, scale, project, skip2, down_at = _OFFSETS[c]
    group = _span(12, d + 7)
    b2, b3 = 4 * square, 4 * square + 128 * c
    # The second matrix is sparse: every output reads 128 of the hidden values.
    w2 = np.zeros((4 * c, c), np.float16)
    packed = r[b2:b3]
    w2[_bits(packed.size, [1, 0, 4, 5, 2, 10, 11, *group]), _bits(packed.size, [3, 6, 7, 8, 9, *group])] = E4M3[packed]
    out = {
        "c": c,
        "w1": _matrix(r[:b2], 4 * c, c, [3, 6, 7, 8, 9, 10, 11, *_span(d + 7, 2 * d + 2)], [1, 0, 4, 5, 2, *group]),
        "w2": w2,
        "w3": _square(r[b3 : b3 + square], c),
        "skip1": _slots(r[skip1 : skip1 + 2 * c], c),
        "qkv": _qkv(r[qkv : qkv + 3 * square], c),
        "bias": _bias(r[bias:scale], heads),
        "scale": _single(r[scale : scale + 4 * heads]),
        "project": _square(r[project : project + square], c),
        "skip2": _slots(r[skip2 : skip2 + 2 * c], c),
    }
    if down:
        out["down"] = _matrix(r[down_at : down_at + 2 * square], 2 * c, c,
                              [3, 6, 7, 8, 9, *_span(10, d + 6)], [1, 0, 4, 5, 2, *_span(d + 6, 2 * d + 1)])  # fmt: skip
    return out


def _block512(records, b: int) -> dict:
    ffn, mix, attention, project = (records[f"block{b}.layer{i}.layer"] for i in range(4))
    parts = lambda start: (ffn[start + g * 16384 :][:16384] for g in range(8))
    return {
        "c": 512,
        "w0": _square(ffn[:0x40000], 512),
        "w1": np.stack([_matrix(p, 256, 64, [3, *_span(6, 13)], [1, 0, 4, 5, 2, 13]) for p in parts(0x40000)]),
        "w2": np.stack([_matrix(p, 64, 256, [3, *_span(6, 11)], [1, 0, 4, 5, 2, 11, 12, 13]) for p in parts(0x60000)]),
        "w3": _square(mix[:0x40000], 512),
        "skip1": _slots(mix[0x40000:0x40400], 512),
        "qkv": _qkv(attention[:0xC0000], 512),
        "bias": _bias(attention[0xC0000:0xE0000], 16),
        "scale": _single(attention[0xE0000:0xE0040]),
        "project": _square(project[:0x40000], 512),
        "skip2": _slots(project[0x40000:0x40400], 512),
    }


def _global_matrix(raw, inputs: int, outputs: int) -> np.ndarray:
    split = outputs.bit_length() + 4
    return _matrix(raw, outputs, inputs, [6, 3, 9, 7, 8, *_span(10, split)],
                   [0, 1, 2, 4, 5, *_span(split, inputs.bit_length() + outputs.bit_length() - 2)])  # fmt: skip


def _global_block(records, b: int) -> dict:
    expand, contract, attention, project = (records[f"block{b}.layer{i}.layer"] for i in (0, 1, 2, 4))
    index = np.arange(1024)
    order = index // 32 * 32 + sum(((index >> bit) & 1) * to for bit, to in enumerate((1, 8, 16, 2, 4)))
    qkv = attention[128:].reshape(-1, 3, 1024)
    return {
        "c": 1024,
        "w1": _global_matrix(expand[: 1 << 22], 1024, 4096),
        "w2": _global_matrix(contract[: 1 << 22], 4096, 1024),
        "skip1": _half(contract[1 << 22 :])[order],
        "qkv": np.concatenate([_global_matrix(qkv[:, part].ravel(), 1024, 1024) for part in range(3)], axis=1),
        "scale": _single(attention[:128]),
        "project": _global_matrix(project[: 1 << 20], 1024, 1024),
        "skip2": _half(project[1 << 20 :])[order],
    }


def _up32(r) -> dict:
    block = np.zeros(20672, np.uint8)
    block[:0x2000], block[0x2000:0x2060], block[0x2060:] = r[:0x2000], r[0x2800:0x2860], r[0x28A0:]
    up = _relabel(_matrix(r[0x2000:0x2800], 32, 64, [3, 6, 7, 8, 9], [1, 0, 4, 5, 2, 10]), 1)
    return _block32(block) | {"up": up, "merge": _slots32(r[0x2860:0x28A0])}


def _up(r, c: int) -> dict:
    size, matrix_at, skip_at = {256: (689232, 0x58000, 0x78000), 128: (197184, 0x18000, 0x20000),
                                64: (61760, 0x7000, 0x9000)}[c]  # fmt: skip
    d, rest = c.bit_length() - 1, _OFFSETS[c][1]
    block = np.zeros(size, np.uint8)
    block[:matrix_at] = r[:matrix_at]
    block[matrix_at + 16 : matrix_at + 16 + 2 * c] = r[skip_at : skip_at + 2 * c]
    block[rest:] = r[skip_at + 4 * c :]
    up = _matrix(r[matrix_at:skip_at], c, 2 * c, [3, *_span(6, d + 5)], [1, 0, 4, 5, 2, *_span(d + 5, 2 * d + 1)])
    return _block(block, c) | {"up": up, "merge": _slots(r[skip_at + 2 * c : skip_at + 4 * c], c)}


def _first(r) -> dict:
    i = np.arange(512)
    mix = np.zeros((16, 32), np.float16)
    mix[i // 8 % 4 * 4 + i % 4, i // 64 * 4 + i // 32 % 2 + i // 4 % 2 * 2] = _half(r[8208:9232])
    return _block32(np.concatenate([r[:8208], r[9232:]])) | {"mix": mix}


def _last(r) -> dict:
    block = np.zeros(20672, np.uint8)
    block[:0x2050], block[0x2060:] = r[:0x2050], r[0x20D0:0x5130]
    head = np.empty((16, 32), np.float16)
    head[_bits(512, [2, 5, 6, 7]), _bits(512, [0, 1, 3, 4, 8])] = _half(r[0x5130:])
    return _block32(block) | {
        "merge_low": _slots32(r[0x2050:0x2090]),
        "merge": _slots32(r[0x2090:0x20D0]),
        "head": head[[0, 2, 4]],
    }


def load(path: Path) -> list[dict]:
    """The 71 blocks of the network, matrices as 16-bit floats in shader order."""
    records = read_records(path)
    try:
        layer = lambda b, i=0: records[f"block{b}.layer{i}.layer"]
        blocks: list[dict] = [_first(layer(0)), *(_block32(layer(b)) for b in range(1, 5))]
        down = _matrix(layer(4)[20656:22704], 64, 32, [3, 6, 7, 8, 9, 10], [1, 0, 4, 5, 2])
        blocks[4]["down"] = _relabel(down, 0)
        for c, start, stop in ((64, 5, 9), (128, 9, 15), (256, 15, 23)):
            blocks += [_block(layer(b), c, down=b == stop - 1) for b in range(start, stop)]
        blocks += [_block512(records, b) for b in range(23, 31)]
        blocks[30]["down"] = _matrix(layer(30, 4)[: 1 << 19], 1024, 512, [3, *_span(6, 15)],
                                     [1, 0, 4, 5, 2, 15, 16, 17, 18])  # fmt: skip
        blocks += [_global_block(records, b) for b in range(31, 39)]
        blocks.append({
            "c": 512,
            "up": _matrix(layer(39)[: 1 << 19], 512, 1024, [3, *_span(6, 14)], [1, 0, 4, 5, 2, *_span(14, 19)]),
            "merge": _slots(layer(39)[1 << 19 :], 512),
        })  # fmt: skip
        blocks += [_block512(records, b) for b in range(40, 48)]
        for c, start, stop in ((256, 48, 56), (128, 56, 62), (64, 62, 66)):
            blocks += [_up(layer(start), c), *(_block(layer(b), c) for b in range(start + 1, stop))]
        blocks += [_up32(layer(66)), *(_block32(layer(b)) for b in range(67, 70)), _last(layer(70))]
    except (KeyError, ValueError, IndexError) as error:
        raise EnhancerError(
            f"{path.name} holds a different network than the one this program knows ({error})."
        ) from error
    finally:
        _order.cache_clear()
    return blocks
