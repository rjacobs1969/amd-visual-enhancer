import subprocess
from pathlib import Path

import numpy as np
import pytest

from amd_visual_enhancer import gpu as gpus
from amd_visual_enhancer import nr_weights
from amd_visual_enhancer.errors import EnhancerError


@pytest.fixture(autouse=True)
def private_config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


@pytest.fixture(scope="session")
def gpu():
    try:
        chosen = gpus.choose_gpu()
    except EnhancerError as error:
        pytest.skip(str(error))
    if chosen.type == gpus.CPU_TYPE:
        pytest.skip("only a software renderer")
    return chosen


@pytest.fixture(scope="session")
def dll():
    path = nr_weights.find_dll()
    if path is None:
        pytest.skip(f"no {nr_weights.DLL}")
    return path


@pytest.fixture(scope="session")
def picture():
    """Smooth colours, edges and some texture: (3, 180, 240)."""
    y, x = np.mgrid[0:180, 0:240].astype(np.float32)
    frame = np.stack([0.2 + 0.6 * x / 240, 0.25 + 0.5 * y / 180, 0.5 + 0.25 * np.sin(x / 15) * np.cos(y / 11)])
    frame[:, 60:120, 80:160] = np.array([0.8, 0.3, 0.2], np.float32)[:, None, None]
    frame += np.random.default_rng(0).normal(0, 0.01, frame.shape).astype(np.float32)
    return np.clip(frame, 0, 1)


def ffmpeg(*arguments) -> bytes:
    command = ["ffmpeg", "-v", "error", "-nostdin", "-y", *map(str, arguments)]
    return subprocess.run(command, check=True, capture_output=True).stdout


def frames(path: Path, width: int, height: int) -> np.ndarray:
    raw = ffmpeg("-i", path, "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "-")
    planes = np.frombuffer(raw, "<f4").reshape(-1, 3, height, width)
    return planes[:, [2, 0, 1]]


def psnr(a, b) -> float:
    return float(10 * np.log10(1 / max(float(np.mean((np.asarray(a, np.float64) - b) ** 2)), 1e-12)))
