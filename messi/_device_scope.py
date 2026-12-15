"""Process scope that keeps JAX from implicitly seeing every GPU on a shared server."""

from __future__ import annotations

import os
import re
from collections.abc import MutableMapping

_NUMBERED_GPU_LIST = re.compile(r"[0-9]+(?:,[0-9]+)*")


def configure_device_scope(
    environment: MutableMapping[str, str] | None = None,
) -> str:
    """Restrict a process without numbered devices to the CPU.

    GPU execution is allowed only when ``CUDA_VISIBLE_DEVICES`` explicitly lists comma-separated
    numeric IDs. An empty value and ``-1`` are treated as explicitly disabling the GPU.
    """

    environ = os.environ if environment is None else environment
    platforms = environ.get("JAX_PLATFORMS", "").strip()
    if platforms == "cpu":
        return "cpu"

    visible_devices = environ.get("CUDA_VISIBLE_DEVICES")
    if visible_devices is None or not visible_devices.strip():
        environ["JAX_PLATFORMS"] = "cpu"
        return "cpu"
    visible_devices = visible_devices.strip()
    if visible_devices == "-1":
        environ["JAX_PLATFORMS"] = "cpu"
        return "cpu"
    if _NUMBERED_GPU_LIST.fullmatch(visible_devices) is None:
        raise RuntimeError(
            "GPU execution requires numeric IDs in CUDA_VISIBLE_DEVICES, "
            "e.g. 0 or 0,1"
        )
    return "gpu"


__all__ = ["configure_device_scope"]

configure_device_scope()
