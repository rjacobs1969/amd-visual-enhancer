"""Model catalogue, verified downloads and weight conversion."""

from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
import urllib.request
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .errors import EnhancerError
from .graph import build_srvgg

Progress = Callable[[str, int, int], None]

_RELEASE = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
_ZIP = "realesrgan-ncnn-vulkan-20220424-ubuntu.zip"
_RIFE = "https://raw.githubusercontent.com/nihui/rife-ncnn-vulkan/master/models/rife-v4.6/"

# file name -> (url, sha256)
FILES = {
    _ZIP: (_RELEASE + _ZIP, "e5aa6eb131234b87c0c51f82b89390f5e3e642b7b70f2b9bbe95b6a285a40c96"),
    "realesr-general-x4v3.pth": (
        _RELEASE + "realesr-general-x4v3.pth",
        "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
    ),
    "realesr-general-wdn-x4v3.pth": (
        _RELEASE + "realesr-general-wdn-x4v3.pth",
        "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca",
    ),
    "rife-v4.6.param": (_RIFE + "flownet.param", "724569596bcd1e7b9fa50455c604777ebed99746d2ef40aa86e31b5725f1053c"),
    "rife-v4.6.bin": (_RIFE + "flownet.bin", "f334ed2260149ce0188a6dcf049844e8b0cdd912e01cbcfb63553157d2508958"),
}


@dataclass(frozen=True)
class Model:
    key: str
    title: str
    files: tuple[str, ...]  # what to download
    stem: str | None  # ncnn file inside the zip; None = converted from .pth
    tile: int  # default tile edge, sized to keep one GPU submission short
    pad: int  # overlap around each tile


UPSCALERS = {
    m.key: m
    for m in (
        Model("general", "General (photos and live-action video, fast)",
              ("realesr-general-x4v3.pth", "realesr-general-wdn-x4v3.pth"), None, 512, 24),
        Model("photo", "Photo (strongest detail, slow)", (_ZIP,), "realesrgan-x4plus", 192, 16),
        Model("anime", "Anime video (fastest)", (_ZIP,), "realesr-animevideov3-x4", 640, 20),
        Model("anime-photo", "Anime and illustration stills", (_ZIP,), "realesrgan-x4plus-anime", 256, 16),
    )
}  # fmt: skip
NATIVE_SCALE = 4
RIFE_FILES = ("rife-v4.6.param", "rife-v4.6.bin")


def models_dir() -> Path:
    if custom := os.environ.get("AVE_MODELS"):
        return Path(custom)
    return Path(__file__).resolve().parent.parent / "models"


def needed_files(model: str, interpolate: bool) -> list[str]:
    files = list(UPSCALERS[model].files) if model in UPSCALERS else []
    return files + (list(RIFE_FILES) if interpolate else [])


def fetch(name: str, progress: Progress | None = None) -> Path:
    """Return a local copy of a catalogue file, downloading and checking it the first time."""
    url, sha256 = FILES[name]
    target = models_dir() / name
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, partial = tempfile.mkstemp(dir=target.parent, prefix=f".{name}.")
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=30) as response:
            total, done = int(response.headers.get("Content-Length") or 0), 0
            while chunk := response.read(1 << 18):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress:
                    progress(name, done, total)
        if digest.hexdigest() != sha256:
            raise EnhancerError(f"The download of {name} does not match its checksum, so it was discarded.")
        os.replace(partial, target)
    except OSError as error:
        raise EnhancerError(f"Could not download {name}: {error}") from error
    finally:
        Path(partial).unlink(missing_ok=True)
    return target


class _WeightsUnpickler(pickle.Unpickler):
    """Reads PyTorch checkpoints without PyTorch; anything but plain tensors is refused."""

    def __init__(self, archive: zipfile.ZipFile, root: str):
        super().__init__(archive.open(f"{root}/data.pkl"))
        self._archive, self._root = archive, root

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return self._tensor
        if (module, name) == ("torch", "FloatStorage"):
            return "<f4"
        raise pickle.UnpicklingError(f"unexpected {module}.{name} in the weights file")

    def persistent_load(self, pid):
        _, dtype, key, *_ = pid
        return np.frombuffer(self._archive.read(f"{self._root}/data/{key}"), dtype=dtype)

    @staticmethod
    def _tensor(storage, offset, size, stride, *_):
        count = int(np.prod(size))
        expected = tuple(int(np.prod(size[i + 1 :])) for i in range(len(size)))
        if tuple(stride) != expected:
            raise pickle.UnpicklingError("unsupported tensor layout")
        return storage[offset : offset + count].reshape(size)


def read_pth(path: Path) -> dict[str, np.ndarray]:
    with zipfile.ZipFile(path) as archive:
        root = archive.namelist()[0].split("/")[0]
        return dict(_WeightsUnpickler(archive, root).load()["params"])


def load_upscaler(key: str, denoise: float, progress: Progress | None = None) -> tuple[str, bytes]:
    """The model as (param text, weights). `denoise` only affects the general model."""
    model = UPSCALERS[key]
    paths = [fetch(name, progress) for name in model.files]
    if model.stem is None:
        # Two versions of the network, one of which leaves noise in; mixing them sets how much stays.
        strong, weak = (read_pth(p) for p in paths)
        return build_srvgg({k: denoise * strong[k] + (1 - denoise) * weak[k] for k in strong})
    with zipfile.ZipFile(paths[0]) as archive:
        return archive.read(f"models/{model.stem}.param").decode(), archive.read(f"models/{model.stem}.bin")
