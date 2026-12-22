"""The neural rendering network in plain NumPy, written for clarity, to check the GPU version against."""

import numpy as np

from amd_visual_enhancer.neural_render import SHIFTS, noise

FLOOR = 6.198883056640625e-5


def half(x):
    return np.asarray(x, np.float16).astype(np.float32)


def e4m3(x):
    size = np.minimum(np.abs(x), 448)
    step = 2.0 ** (np.maximum(np.floor(np.log2(np.maximum(size, 1e-9))), -6) - 3)
    return (np.sign(x) * np.minimum(np.round(size / step) * step, 448)).astype(np.float32)


def activation(a):
    g = np.clip(a, -4, 4)
    return e4m3(a * (g * (np.abs(g) * -0.055908203125 + 0.447265625) + 0.89453125))


def power(t):
    """2**t with straight lines between whole numbers, up to a constant factor."""
    return (1 + t - np.floor(t)) * 2.0 ** (np.floor(t) - 15)


def linear(x, w):
    return half(x @ w.astype(np.float32))


def feed_forward(x, b):
    if b["c"] == 32:
        return half(linear(activation(linear(e4m3(x), b["w1"])), b["w2"]) + x * b["skip1"])
    if b["c"] == 1024:
        return e4m3(linear(activation(linear(x, b["w1"])), b["w2"]) + x * b["skip1"])
    if b["c"] == 512:
        parts = np.split(e4m3(linear(x, b["w0"])), 8, axis=-1)
        y = [e4m3(linear(activation(linear(p, w1)), w2)) for p, w1, w2 in zip(parts, b["w1"], b["w2"])]
        y = np.concatenate(y, -1)
    else:
        y = e4m3(linear(activation(linear(x, b["w1"])), b["w2"]))
    return e4m3(linear(y, b["w3"]) + x * b["skip1"])


def heads(x, b):
    q, k, v = (np.moveaxis(p.reshape(*p.shape[:-1], -1, 32), -2, -3) for p in np.split(linear(x, b["qkv"]), 3, -1))
    q, k = (p / np.sqrt(np.maximum((p * p).sum(-1, keepdims=True), FLOOR)) for p in (q, k))
    return q * b["scale"][:, None, None], e4m3(k), e4m3(v)


def merge_heads(x):
    x = np.moveaxis(x, -3, -2)
    return x.reshape(*x.shape[:-2], -1)


def block(x, b, shift, raw=False):
    h, w, c = x.shape
    left, top = 4 * (shift & 1), 2 * (shift & 2)
    rows, columns = (h + top + 7) // 8, (w + left + 7) // 8
    x = np.pad(x, ((top, rows * 8 - h - top), (left, columns * 8 - w - left), (0, 0)))
    f = feed_forward(x.reshape(rows, 8, columns, 8, c).swapaxes(1, 2).reshape(-1, 64, c), b)
    q, k, v = heads(e4m3(f), b)
    score = e4m3(q) @ k.swapaxes(-1, -2) + b["bias"]
    weight = power(np.clip(score * 1.4375 + 9.625, 1, 18.21875))
    mixed = merge_heads(e4m3(e4m3(weight / weight.sum(-1, keepdims=True)) @ v))
    out = half(mixed @ b["project"].astype(np.float32) + f * b["skip2"])
    out = out.reshape(rows, columns, 8, 8, c).swapaxes(1, 2).reshape(rows * 8, columns * 8, c)[top:, left:][:h, :w]
    return out if raw else e4m3(out)


def global_block(x, b):
    f = feed_forward(x, b)
    q, k, v = heads(f, b)
    score = e4m3(q * 5.65625) @ k.swapaxes(-1, -2) * 0.09051513671875 + 1.708984375
    weight = power((np.clip(score, 1.439453125, 1.9775390625) - 1) * 16)
    mixed = merge_heads(e4m3(e4m3(weight) @ v / weight.sum(-1, keepdims=True)))
    return e4m3(linear(mixed, b["project"]) + f * b["skip2"])


def pool(x):
    return e4m3((x[::2, ::2] + x[1::2, ::2] + x[::2, 1::2] + x[1::2, 1::2]) / 4)


def double(x):
    return x.repeat(2, 0).repeat(2, 1)


def run(frame, blocks, style=0):
    """(3, H, W) with sides that are multiples of 64 -> the change before scaling."""
    _, h, w = frame.shape
    (r, g, b), (n0, n1, n2) = (frame - 0.5) * 0.125, noise(w, h)
    one = np.ones((h, w))
    features = [n1, n2, g, b, n0, one, one * style / 128, one, r, g, one, one, b, r, one, 0 * one]
    x = block(linear(np.stack(features, -1).astype(np.float32), blocks[0]["mix"]), blocks[0], 0, raw=True)
    skips = [x]
    x = pool(x)
    for start, stop in ((1, 5), (5, 9), (9, 15), (15, 23), (23, 31)):
        for i in range(start, stop):
            x = block(x, blocks[i], SHIFTS[(i - start) % 4], raw=i == stop - 1)
        skips.append(x)
        x = e4m3(linear(pool(x), blocks[stop - 1]["down"]))
    rows, columns, _ = x.shape
    tokens = np.zeros((-(-rows // 4) * 4 * -(-columns // 4) * 4, 1024), np.float32)
    tokens[: rows * columns] = x.reshape(-1, 1024)
    for b in blocks[31:39]:
        tokens = global_block(tokens, b)
    x = tokens[: rows * columns].reshape(rows, columns, 1024)
    shifts = iter(SHIFTS * 4 + (1, 2, 0, 3) * 4)
    for start, stop in ((39, 48), (48, 56), (56, 62), (62, 66), (66, 70)):
        x = half(double(linear(x, blocks[start]["up"])) + e4m3(skips.pop()) * blocks[start]["merge"])
        x = x if start == 66 else e4m3(x)
        for b in blocks[start:stop]:
            if "w1" in b:
                x = block(x, b, next(shifts))
    last = blocks[70]
    x = block(half(double(x) * last["merge_low"] + e4m3(skips.pop()) * last["merge"]), last, 0, raw=True)
    return (x @ last["head"].astype(np.float32).T).transpose(2, 0, 1)
