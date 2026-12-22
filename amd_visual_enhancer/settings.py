"""What to do to a picture: one flat, validated set of values, plus named presets."""

from __future__ import annotations

import dataclasses
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .errors import EnhancerError
from .models import UPSCALERS

MODELS = (*UPSCALERS, "none")
CODECS = ("hevc", "av1", "h264", "ffv1")
DEINTERLACE = ("auto", "single", "film", "off")
ENCODERS = ("auto", "gpu", "cpu")
TARGETS = {"720p": 720, "1080p": 1080, "1440p": 1440, "2160p": 2160, "4k": 2160, "4320p": 4320, "8k": 4320}


@dataclass(frozen=True)
class Settings:
    # neural stage
    model: str = "general"
    scale: int = 2
    target: str = ""  # "", "2160p" or "3840x2160"; overrides scale
    strength: float = 1.0  # 0 = plain resize, 1 = full network output
    denoise: float = -1.0  # -1 = automatic: 0.5 for the general model, off for the others
    tile: int = 0  # 0 = chosen per model
    # DLSS 5 neural rendering, with the user's own nvngx_dlssnr.dll
    neural: float = 0.0  # 0 = off
    neural_color: float = 1.0  # 0 = change light and detail but keep the colours
    neural_style: int = 0
    neural_size: int = 1080  # larger pictures get a correction computed at this many lines
    # look (GPU shaders)
    sharpen: float = 0.0
    clarity: float = 0.0
    contrast: float = 0.0
    vibrance: float = 0.0
    warmth: float = 0.0
    grain: float = 0.0
    deband: bool = False
    lut: str = ""
    # video
    deinterlace: str = "auto"  # auto = 50/60 frames per second from interlaced clips, single = 25/30,
    # film = rebuild the pictures of recorded cine film
    projector_flicker: float = 0.0  # evens out pulsing brightness of film recorded from a screen
    fps: float = 0.0  # 0 = keep
    multiplier: int = 1
    scene_cut: float = 0.10
    deflicker: float = 0.0
    codec: str = "hevc"
    encoder: str = "auto"
    quality: int = 20  # CRF/QP-like: lower is better
    ten_bit: bool = True
    # image
    image_quality: int = 95

    def __post_init__(self):
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            kind = type(f.default)
            if kind is float and isinstance(value, int) and not isinstance(value, bool):
                object.__setattr__(self, f.name, float(value))
            elif type(value) is not kind:
                raise EnhancerError(f"{f.name}: expected {kind.__name__}, got {value!r}")
        self._one_of("model", MODELS)
        self._one_of("codec", CODECS)
        self._one_of("encoder", ENCODERS)
        self._one_of("deinterlace", DEINTERLACE)
        for name in (
            "strength",
            "neural",
            "neural_color",
            "sharpen",
            "grain",
            "deflicker",
            "projector_flicker",
            "scene_cut",
        ):
            self._between(name, 0, 1)
        for name in ("clarity", "contrast", "vibrance", "warmth"):
            self._between(name, -1, 1)
        if self.denoise != -1:
            self._between("denoise", 0, 1)
        self._between("scale", 1, 4)
        self._between("neural_style", 0, 2)
        self._between("neural_size", 256, 2160)
        self._between("multiplier", 1, 8)
        self._between("fps", 0, 480)
        self._between("quality", 0, 51)
        self._between("image_quality", 1, 100)
        if self.tile and not 64 <= self.tile <= 2048:
            raise EnhancerError("tile: must be 0 (automatic) or between 64 and 2048")
        if self.target and self.target not in TARGETS and not re.fullmatch(r"[1-9]\d{1,4}x[1-9]\d{1,4}", self.target):
            raise EnhancerError(f"target: use one of {', '.join(TARGETS)} or WIDTHxHEIGHT")
        if self.lut and not self.lut.lower().endswith(".cube"):
            raise EnhancerError("lut: only .cube files are supported")

    def _one_of(self, name, allowed):
        if getattr(self, name) not in allowed:
            raise EnhancerError(f"{name}: choose one of {', '.join(allowed)}")

    def _between(self, name, low, high):
        if not low <= getattr(self, name) <= high:
            raise EnhancerError(f"{name}: must be between {low} and {high}")

    @classmethod
    def from_dict(cls, values: dict) -> "Settings":
        unknown = set(values) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise EnhancerError(f"Unknown setting: {', '.join(sorted(unknown))}")
        return cls(**values)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def with_changes(self, values: dict) -> "Settings":
        return self.from_dict({**self.to_dict(), **values})

    @property
    def network_denoise(self) -> float:
        """Noise control built into the general model."""
        return 0.5 if self.denoise < 0 else self.denoise

    @property
    def filter_denoise(self) -> float:
        """Classic noise filter in front of the models that have no control of their own."""
        return 0.0 if self.model == "general" else max(0.0, self.denoise)

    def output_size(self, width: int, height: int) -> tuple[int, int]:
        """Final size; a target keeps the aspect ratio and fits inside the box."""
        if not self.target:
            return width * self.scale, height * self.scale
        if self.target in TARGETS:
            # "2160p" is about the short side, so portrait clips come out right too.
            ratio = TARGETS[self.target] / min(width, height)
        else:
            box_w, box_h = map(int, self.target.split("x"))
            ratio = min(box_w / width, box_h / height)
        return max(1, round(width * ratio)), max(1, round(height * ratio))

    def network_scale(self, width: int, height: int) -> int:
        """Smallest whole factor that reaches the final size (4 at most)."""
        if not self.target:
            return self.scale
        out_w, out_h = self.output_size(width, height)
        return min(4, max(1, -(-out_w // width), -(-out_h // height)))


PRESETS: dict[str, dict] = {
    "natural": dict(strength=0.7, denoise=0.4, sharpen=0.15, clarity=0.1),
    "detail": dict(strength=1.0, denoise=0.5, sharpen=0.35, clarity=0.3),
    "neural-look": dict(strength=1.0, denoise=0.7, sharpen=0.3, clarity=0.5, contrast=0.2, vibrance=0.25, deband=True),
    "cinematic": dict(strength=0.8, denoise=0.5, sharpen=0.1, clarity=0.2, contrast=0.25, vibrance=-0.1, warmth=0.15,
                      grain=0.25, deband=True),
    "old-video": dict(strength=0.9, denoise=0.9, sharpen=0.2, clarity=0.15, deband=True, deflicker=0.6),
    "cine-film": dict(strength=0.9, denoise=0.9, sharpen=0.2, clarity=0.15, deband=True, deflicker=0.6,
                      projector_flicker=1.0, deinterlace="film"),
    "anime": dict(model="anime", strength=1.0, sharpen=0.1, deband=True),
    "dlss5": dict(neural=1.0, strength=0.8, denoise=0.4),
    "dlss5-only": dict(neural=1.0, model="none", scale=1),
    "resize-only": dict(model="none"),
}  # fmt: skip


def presets_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "amd-visual-enhancer" / "presets"


def preset_names() -> list[str]:
    saved = sorted(p.stem for p in presets_dir().glob("*.json")) if presets_dir().is_dir() else []
    return [*PRESETS, *(name for name in saved if name not in PRESETS)]


def load_preset(name: str) -> dict:
    """A built-in name, a saved name, or a path to a .json file."""
    if name in PRESETS:
        return dict(PRESETS[name])
    path = Path(name) if name.endswith(".json") else presets_dir() / f"{name}.json"
    try:
        values = json.loads(path.read_text())
    except FileNotFoundError:
        raise EnhancerError(f"Preset '{name}' not found. Available: {', '.join(preset_names())}") from None
    except (OSError, ValueError) as error:
        raise EnhancerError(f"Could not read preset '{name}': {error}") from error
    if not isinstance(values, dict):
        raise EnhancerError(f"Preset '{name}' is not a JSON object")
    Settings.from_dict(values)
    return values


def save_preset(name: str, settings: Settings) -> Path:
    if not re.fullmatch(r"[\w][\w .-]{0,60}", name) or name in PRESETS:
        raise EnhancerError("Use another preset name: letters, digits, spaces, dots and dashes, not a built-in name.")
    path = presets_dir() / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings.to_dict(), indent=2) + "\n")
    return path
