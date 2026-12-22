"""Find the GPU to use, for ncnn (Vulkan), ffmpeg (Vulkan) and VAAPI."""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path

from .errors import EnhancerError

AMD = 0x1002
CPU_TYPE = 3  # ncnn reports software renderers (llvmpipe) as type 3


@dataclass(frozen=True)
class Gpu:
    index: int
    name: str
    vendor: int
    device: int
    type: int

    @property
    def is_amd(self) -> bool:
        return self.vendor == AMD


@contextlib.contextmanager
def quiet_stderr():
    """ncnn prints device details straight to file descriptor 2 at start-up."""
    if os.environ.get("AVE_DEBUG"):
        yield
        return
    saved, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(null)


def list_gpus() -> list[Gpu]:
    import ncnn

    with quiet_stderr():
        found = []
        for i in range(ncnn.get_gpu_count()):
            info = ncnn.get_gpu_info(i)
            found.append(Gpu(i, info.device_name(), info.vendor_id(), info.device_id(), info.type()))
    return found


def choose_gpu(wanted: str = "auto", gpus: list[Gpu] | None = None) -> Gpu:
    """`wanted` is "auto", an index, or part of a device name."""
    gpus = list_gpus() if gpus is None else gpus
    if not gpus:
        raise EnhancerError("No Vulkan GPU found. On CachyOS install the driver with: sudo pacman -S vulkan-radeon")
    if wanted in ("", "auto"):
        # AMD first, then any other real GPU; a software renderer only as a last resort.
        return min(gpus, key=lambda g: (g.type == CPU_TYPE, not g.is_amd, g.index))
    if wanted.isdigit():
        for gpu in gpus:
            if gpu.index == int(wanted):
                return gpu
    else:
        for gpu in gpus:
            if wanted.lower() in gpu.name.lower():
                return gpu
    names = ", ".join(f"{g.index}: {g.name}" for g in gpus)
    raise EnhancerError(f"GPU '{wanted}' not found. Available: {names}")


def render_node(gpu: Gpu, sys_drm: Path = Path("/sys/class/drm")) -> str | None:
    """The /dev/dri/renderD* node of a GPU, for VAAPI."""
    for node in sorted(sys_drm.glob("renderD*")):
        try:
            vendor = int((node / "device/vendor").read_text(), 16)
            device = int((node / "device/device").read_text(), 16)
        except (OSError, ValueError):
            continue
        if (vendor, device) == (gpu.vendor, gpu.device):
            return f"/dev/dri/{node.name}"
    return None


def ffmpeg_env(gpu: Gpu) -> dict[str, str]:
    """Make libplacebo inside ffmpeg use the same GPU.

    libplacebo in ffmpeg 9 refuses a device passed with -init_hw_device, so the choice goes
    through Mesa's device-select layer ("!" exposes only that device).
    """
    return {**os.environ, "MESA_VK_DEVICE_SELECT": f"{gpu.vendor:x}:{gpu.device:x}!"}
