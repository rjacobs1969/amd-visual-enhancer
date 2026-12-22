"""Parts that need no GPU."""

import struct
from fractions import Fraction

import numpy as np
import pytest

from amd_visual_enhancer import film, nr_weights
from amd_visual_enhancer.engine import tile_spans
from amd_visual_enhancer.errors import EnhancerError
from amd_visual_enhancer.gpu import Gpu, choose_gpu
from amd_visual_enhancer.graph import Graph
from amd_visual_enhancer.models import FILES, UPSCALERS
from amd_visual_enhancer.neural_render import CHECKS, noise
from amd_visual_enhancer.pipeline import CutDetector, _nice_rate, interpolate, place
from amd_visual_enhancer.settings import Settings
from amd_visual_enhancer.vulkan_compute import MatrixShape


def resample(count, step, cuts=()):
    blend = lambda a, b, t: a + (b - a) * t
    return list(interpolate(iter(float(i) for i in range(count)), Fraction(step), blend, set(cuts).__contains__))


def test_interpolation_doubles_and_keeps_duration():
    assert resample(3, "1/2") == [0, 0.5, 1, 1.5, 2, 2]


@pytest.mark.parametrize("count, step", [(48, "1/2"), (50, "2/5"), (30, "1001/2002"), (24, "5/4"), (1, "1/3")])
def test_interpolation_length_and_times(count, step):
    result, step = resample(count, step), Fraction(step)
    assert len(result) == -(-count // step)
    assert result == pytest.approx([min(float(i * step), count - 1) for i in range(len(result))])


def test_no_blending_across_a_cut():
    assert resample(3, "1/4", cuts=[1])[:5] == [0, 0, 1, 1, 1]


def test_cut_detector_ignores_motion():
    detector, dark, light = CutDetector(0.1), np.zeros((3, 64, 64), np.float32), np.ones((3, 64, 64), np.float32)
    for frame in (dark, dark + 0.02, dark + 0.04, light, light):
        detector.feed(frame)
    assert detector.cuts == {3}


def test_tiles_cover_everything():
    for length in (1, 63, 64, 512, 513, 1000):
        spans = tile_spans(length, 512)
        assert spans[0][0] == 0 and spans[-1][1] == length
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
        assert max(b - a for a, b in spans) <= 512


def test_rates():
    assert _nice_rate(59.94) == Fraction(60000, 1001)
    assert _nice_rate(23.976) == Fraction(24000, 1001)
    assert _nice_rate(60) == 60 and _nice_rate(25) == 25


def test_amd_gpu_is_preferred():
    intel, amd, cpu = Gpu(0, "Arc", 0x8086, 1, 1), Gpu(1, "Radeon 8060S", 0x1002, 2, 1), Gpu(2, "llvmpipe", 5, 3, 3)
    assert choose_gpu("auto", [cpu, intel, amd]) is amd
    assert choose_gpu("auto", [cpu, intel]) is intel
    assert choose_gpu("arc", [intel, amd]) is intel
    for wanted, found in (("nvidia", [amd]), ("auto", [])):
        with pytest.raises(EnhancerError):
            choose_gpu(wanted, found)


def test_graph_adds_unique_splits():
    text = "7767517\n3 3\nInput in 0 1 a\nReLU r 1 1 a b\nBinaryOp s 2 1 a b c 0=0\n"
    once = Graph.parse(text).dump()
    twice = Graph.parse(once).dump()
    for dumped in (once, twice):
        names = [
            name
            for line in dumped.splitlines()[2:]
            for name in line.split()[4 + int(line.split()[2]) :][: int(line.split()[3])]
        ]
        assert len(names) == len(set(names))


def test_every_model_file_has_a_checksum():
    for model in UPSCALERS.values():
        assert all(len(FILES[name][1]) == 64 for name in model.files)


def test_auto_denoise():
    assert Settings().network_denoise == 0.5 and Settings(model="photo").filter_denoise == 0


# -- neural rendering --------------------------------------------------------------------------


def test_packed_numbers():
    table = nr_weights.E4M3
    assert table[0x38] == 1 and table[0xB8] == -1 and table[0x7F] == 448 and table[1] == 2.0**-9
    assert len(np.unique(table)) == 253  # 0 and -0 are equal; the codes for "not a number" mean 448 as well


@pytest.mark.parametrize("c", [32, 64, 128, 256, 512])
def test_matrix_orders_use_every_byte_once(c):
    numbers = np.arange(c * c)
    d = c.bit_length() - 1
    rows = nr_weights._bits(c * c, [1, 0, 4, 5, 2, *range(d + 5, 2 * d)])
    columns = nr_weights._bits(c * c, [3, 6, 7, 8, 9, *range(10, d + 5)])
    assert np.array_equal(np.sort(rows * c + columns), numbers)


def test_noise_is_normal_and_repeatable():
    a = noise(256, 256)
    assert np.array_equal(a, noise(256, 256)) and not np.array_equal(a, noise(256, 256, seed=1))
    assert abs(a.mean()) < 0.02 and abs(a.std() - 1) < 0.02
    # A larger picture starts with the same values.
    assert np.array_equal(noise(320, 300)[:, :256, :256], a)


def test_columns_divide_every_layer():
    for n in (8, 16):
        for key in CHECKS:
            parts = key.outputs // key.groups // n
            assert parts % key.columns(MatrixShape(8, n, 16, 32)) == 0


@pytest.mark.parametrize("content", [b"", b"MZ", b"MZ" + bytes(300), struct.pack("<2s58xI", b"MZ", 64) + b"PE\0\0"])
def test_a_wrong_dll_gives_a_clear_error(tmp_path, content):
    path = tmp_path / nr_weights.DLL
    path.write_bytes(content)
    with pytest.raises(EnhancerError, match="Cannot read"):
        nr_weights.load(path)


def placed(pictures, step=1, blend=None, cuts=(), end=12):
    """pictures: (start, middle) of each; gives the picture number (or a mix of two) for every output frame."""
    times = iter([*pictures, end])
    numbers = (float(i) for i in range(len(pictures)))
    return list(place(numbers, lambda: next(times), Fraction(step), blend, set(cuts).__contains__))


def test_film_pictures_keep_their_times():
    pictures = [(0, 1.0), (3, 4.0), (6, 7.5), (10, 10.5)]
    assert placed(pictures) == [0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3]
    assert placed(pictures, step=2) == [0, 0, 1, 2, 2, 3]
    assert len(placed(pictures, step=Fraction(5, 6))) == 15  # 50 fields per second -> 60 frames per second
    assert placed([]) == []
    mixed = placed(pictures, blend=lambda a, b, t: a + (b - a) * t)
    assert mixed[:5] == pytest.approx([0, 0, 1 / 3, 2 / 3, 1]) and len(mixed) == 12
    assert np.all(np.diff(mixed) >= 0) and max(np.diff(mixed)) < 0.36
    # Nothing is mixed across a cut.
    assert placed(pictures, blend=lambda a, b, t: a + (b - a) * t, cuts=[2])[4:7] == [1, 1, 2]


def test_film_rhythm_is_found():
    rng = np.random.default_rng(0)
    starts, at = [], 0
    while at < 400:
        starts.append(at)
        at += int(rng.choice([2, 3, 3, 4]))
    changes = rng.uniform(0.01, 0.02, at)
    changes[starts] = rng.uniform(0.04, 0.2, len(starts))
    assert film.starts(changes) == starts
    assert film.starts(np.array([1.0])) == [0]
