import numpy as np
import pytest
from conftest import psnr

from amd_visual_enhancer import engine, models
from amd_visual_enhancer.engine import Interpolator, Upscaler


@pytest.mark.parametrize("model", models.UPSCALERS)
def test_gpu_agrees_with_cpu(gpu, picture, model):
    small = picture[:, 50:98, 70:134]
    assert psnr(Upscaler(model, 2, 1.0, 0.5, gpu)(small), Upscaler(model, 2, 1.0, 0.5, None)(small)) > 45


def test_tiles_are_invisible(gpu, picture):
    whole, tiled = (Upscaler("general", 2, 1.0, 0.5, gpu, tile)(picture) for tile in (512, 96))
    assert whole.shape == (3, 360, 480) and psnr(whole, tiled) > 42


def test_strength_zero_is_a_plain_resize(gpu, picture):
    result = Upscaler("general", 1, 0.0, 0.5, gpu)(picture)
    assert psnr(result, picture) > 40


def test_falls_back_to_32_bit_and_smaller_tiles(gpu, picture, monkeypatch):
    upscaler, calls, real = Upscaler("anime", 2, 1.0, 0.0, gpu, 256), [], engine.run

    def flaky(net, inputs, output):
        calls.append(inputs["data"].shape)
        if len(calls) == 1:
            return None  # out of memory
        result = real(net, inputs, output)
        return result * np.nan if len(calls) == 2 else result  # overflow

    monkeypatch.setattr(engine, "run", flaky)
    result = upscaler(picture)
    assert np.isfinite(result).all() and upscaler.full_precision and upscaler.tile == 128


def test_interpolated_frame_is_in_the_middle(gpu, picture):
    left, middle, right = (picture[:, :, i : i + 224] for i in (8, 4, 0))
    result = Interpolator(gpu)(left, right, 0.5)
    inner = np.s_[:, 16:-16, 16:-16]
    assert psnr(result[inner], middle[inner]) > 30 > psnr(left[inner], middle[inner])
