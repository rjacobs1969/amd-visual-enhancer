import pytest

from amd_visual_enhancer.cli import build_parser, settings_from
from amd_visual_enhancer.errors import EnhancerError
from amd_visual_enhancer.settings import PRESETS, Settings, load_preset, preset_names, save_preset


@pytest.mark.parametrize("name", PRESETS)
def test_presets_are_valid(name):
    Settings.from_dict(load_preset(name))


@pytest.mark.parametrize("values", [
    {"strength": 1.5}, {"scale": 5}, {"model": "x"}, {"denoise": -0.5}, {"target": "12"}, {"lut": "a.png"},
    {"tile": 10}, {"neural": 2}, {"neural_size": 10}, {"scale": 2.5}, {"unknown": 1},
])  # fmt: skip
def test_bad_values_are_refused(values):
    with pytest.raises(EnhancerError):
        Settings.from_dict(values)


@pytest.mark.parametrize("target, size, expected, factor", [
    ("1080p", (640, 480), (1440, 1080), 3), ("1080p", (480, 640), (1080, 1440), 3),
    ("3840x2160", (1920, 800), (3840, 1600), 2), ("720p", (1920, 1080), (1280, 720), 1),
])  # fmt: skip
def test_target_size(target, size, expected, factor):
    settings = Settings(target=target)
    assert settings.output_size(*size) == expected
    assert settings.network_scale(*size) == factor


def test_saved_preset_round_trip():
    save_preset("mine", Settings(sharpen=0.4))
    assert "mine" in preset_names()
    assert Settings.from_dict(load_preset("mine")) == Settings(sharpen=0.4)
    for name in ("natural", "../x", ""):
        with pytest.raises(EnhancerError):
            save_preset(name, Settings())


def test_flags_win_over_preset():
    args = build_parser().parse_args(["enhance", "a.png", "-p", "cinematic", "--grain", "0", "--no-deband"])
    settings = settings_from(args)
    assert (settings.grain, settings.deband, settings.contrast) == (0, False, 0.25)
