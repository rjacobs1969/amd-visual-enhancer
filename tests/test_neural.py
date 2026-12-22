import nr_reference
import numpy as np
import pytest
from conftest import psnr

from amd_visual_enhancer import nr_weights
from amd_visual_enhancer.neural_render import CHANGE, CHECKS, NeuralRenderer


@pytest.fixture(scope="module")
def renderer(gpu, dll):
    renderer = NeuralRenderer(gpu)
    yield renderer
    renderer.close()


def test_network_matches_the_reference(renderer, dll, picture):
    """The network rounds so coarsely that invisible noise changes its output; that sets the limit."""
    blocks, frame = nr_weights.load(dll), picture[:, 20:148, :192]
    noisy = frame + np.random.default_rng(3).normal(0, 2e-4, frame.shape).astype(np.float32)
    expected, disturbed = (nr_reference.run(x, blocks) * CHANGE for x in (frame, noisy))
    result = renderer.change(frame)
    assert expected.std() > 0.001
    assert np.corrcoef(result.ravel(), expected.ravel())[0, 1] > 0.9
    assert psnr(result, expected) > psnr(disturbed, expected) - 3


@pytest.mark.parametrize("key", CHECKS, ids=lambda k: f"{k.inputs}-{k.outputs}x{k.groups}")
def test_matrix_hardware_matches_plain_shaders(renderer, key):
    plain = renderer._try(key, None, 100)[0]
    for shape in renderer._device.shapes:
        assert np.abs(renderer._try(key, shape, 100)[0] - plain).mean() < 0.01 * np.abs(plain).mean()


@pytest.mark.parametrize("size", [(1, 1), (37, 91), (130, 64)])
def test_any_size(renderer, picture, size):
    result = renderer(picture[:, : size[0], : size[1]])
    assert result.shape == (3, *size) and np.isfinite(result).all()


def test_amount_and_colour(renderer, picture):
    assert np.array_equal(renderer(picture, strength=0), picture)
    grey = renderer(picture, color=0) - picture
    inside = (picture > 0.2).all(0) & (picture < 0.8).all(0)
    assert np.abs(grey[0] - grey[1])[inside].max() < 1e-3


def test_large_pictures_are_computed_smaller(renderer, picture):
    large = np.tile(picture, (1, 4, 4))
    full, limited = renderer(large), renderer(large, limit=360)
    assert renderer._network.key[1] <= 448 and limited.shape == large.shape
    assert psnr(full, limited) > 25
