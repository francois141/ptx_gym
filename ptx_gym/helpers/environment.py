from __future__ import annotations

import ctypes
import logging
import re
import subprocess
from pathlib import Path

import torch
from triton.backends.nvidia.compiler import sm_arch_from_capability
from triton.runtime import driver

logger = logging.getLogger(__name__)

CUDA_BACKEND = "cuda"
HIP_BACKEND = "hip"
AMDGCN_TRIPLE = "amdgcn-amd-amdhsa"

# Code object (ABI) version Triton's AMD backend targets; see
# ``amd.set_abi_version(llvm_mod, 500)`` in the HIP backend.
AMDGCN_CODE_OBJECT_VERSION = "5.0"


_PTXAS_BIN_DIR = (
    Path(__file__).resolve().parents[2]
    / "triton_src"
    / "third_party"
    / "nvidia"
    / "backend"
    / "bin"
)
_PTXAS_PATH = _PTXAS_BIN_DIR / "ptxas"
_PTXAS_BLACKWELL_PATH = _PTXAS_BIN_DIR / "ptxas-blackwell"


def _cuda_release_to_ptx_version(cuda_version: str) -> str:
    """Map a CUDA toolkit release string like ``12.8`` to a PTX ISA version."""
    try:
        major, minor = map(int, cuda_version.split(".")[:2])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Invalid CUDA version format: {cuda_version!r}") from exc

    ptx_mapping: dict[tuple[int, int], str] = {
        (11, 0): "7.0",
        (11, 1): "7.1",
        (11, 2): "7.2",
        (11, 3): "7.4",
        (11, 4): "7.4",
        (11, 5): "7.5",
        (11, 6): "7.6",
        (11, 7): "7.7",
        (11, 8): "7.8",
        (12, 0): "8.0",
        (12, 1): "8.1",
        (12, 2): "8.2",
        (12, 3): "8.3",
        (12, 4): "8.4",
        (12, 5): "8.5",
        (12, 6): "8.5",
        (12, 7): "8.6",
        (12, 8): "8.7",
        (13, 0): "9.0",
        (13, 1): "9.1",
        (13, 2): "9.2",
        (13, 3): "9.3",
    }

    key = (major, minor)
    if key not in ptx_mapping:
        supported = ", ".join(f"{maj}.{min_}" for maj, min_ in sorted(ptx_mapping))
        raise ValueError(
            f"Unsupported CUDA version: {cuda_version}. Supported versions: {supported}"
        )

    return ptx_mapping[key]


def is_gpu_available() -> bool:
    """Return True if a CUDA- or ROCm-capable GPU is available, otherwise False."""
    return torch.cuda.is_available()


def get_gpu_backend() -> str | None:
    """Return Triton's active backend: ``"cuda"`` (NVIDIA) or ``"hip"`` (AMD).

    Returns ``None`` when Triton has no active GPU driver.
    """
    # TODO: Support explicit backend selection when both CUDA and HIP are available.
    try:
        return driver.active.get_current_target().backend
    except RuntimeError as exc:
        logger.error("Failed to detect Triton's active GPU backend: %r", exc)
        if torch.version.hip is not None and torch.cuda.is_available():
            raise
        return None


def is_amd_backend() -> bool:
    return get_gpu_backend() == HIP_BACKEND


def is_ptx_backend():
    return get_gpu_backend() == CUDA_BACKEND


def get_warp_size() -> int:
    """Return the threads per warp (NVIDIA: 32) or per wavefront (AMD: 32 or 64)."""
    return int(driver.active.get_current_target().warp_size)


def get_assembly_kind() -> str:
    """Return the stage name of the injectable assembly: ``ptx`` or ``amdgcn``."""
    return "amdgcn" if is_amd_backend() else "ptx"


def get_assembly_name() -> str:
    """Return the display name of the injectable assembly: ``PTX`` or ``AMDGCN``."""
    return "AMDGCN" if is_amd_backend() else "PTX"


def get_available_video_memory_bytes(device_index: int | None = None) -> int:
    # PyTorch on ROCm also uses the torch.cuda API for AMD GPUs.
    free_bytes, _ = torch.cuda.mem_get_info(device_index)
    return free_bytes


def resolve_git_commit_hash() -> str:
    """Return the current Git commit hash, or ``"unknown"`` outside a Git checkout."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def get_ptxas_path(target: str | int | None) -> Path:
    """
    Return the bundled ``ptxas`` path for the requested target.

    Blackwell targets use the dedicated assembler when it is available.
    """
    if target is None:
        return _PTXAS_PATH

    if not str(target).startswith("sm_"):
        target = f"sm_{target}"

    capability_match = re.match(r"sm_(\d+)", target)
    assert capability_match is not None, f"Unexpected target: {target}"
    capability = int(capability_match.group(1))

    if capability >= 100 and _PTXAS_BLACKWELL_PATH.exists():
        return _PTXAS_BLACKWELL_PATH

    return _PTXAS_PATH


def get_ptx_system_config() -> tuple[str, str, int]:
    """
    Returns:
        version: PTX ISA version, e.g. "9.0". On AMD, the AMDGCN code object
            version, e.g. "5.0".
        target: CUDA target architecture, e.g. "sm_89". On AMD, the AMDGCN
            processor, e.g. "gfx950".
        address_size: pointer size in bits, usually 64
    """
    if not is_gpu_available():
        raise RuntimeError("No CUDA or HIP GPU is available on this system.")

    gpu = driver.active.get_current_target()

    if gpu.backend == HIP_BACKEND:
        # AMDGCN uses the code object version because it has no ISA version directive.
        version = AMDGCN_CODE_OBJECT_VERSION
        target = str(gpu.arch)
    elif gpu.backend == CUDA_BACKEND and torch.version.hip is None:
        version = _guess_ptx_version_from_ptxas()
        target = sm_arch_from_capability(gpu.arch)
    else:
        raise RuntimeError(f"Unexpected GPU backend {gpu.backend!r}.")

    address_size = ctypes.sizeof(ctypes.c_void_p) * 8

    return version, target, address_size


def _guess_ptx_version_from_ptxas():
    try:
        output = subprocess.check_output(
            [str(_PTXAS_PATH), "--version"],
            stderr=subprocess.STDOUT,
        ).decode("utf-8")
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            f"Unable to determine PTX version from {_PTXAS_PATH}."
        ) from exc

    match = re.search(r"release\s+(\d+\.\d+)", output)
    if match is None:
        raise RuntimeError("Unable to parse CUDA release from ptxas --version output.")

    return _cuda_release_to_ptx_version(match.group(1))


def get_system_config() -> dict[str, object]:
    """Describe the target a candidate assembly must be written for.

    The mapping is JSON-serializable. ``version``, ``target``, and
    ``address_size`` match ``get_ptx_system_config``; the other keys tell
    NVIDIA (PTX) and AMD (AMDGCN) targets apart.
    """
    version, target, address_size = get_ptx_system_config()
    config: dict[str, object] = {
        "backend": get_gpu_backend(),
        "assembly": get_assembly_kind(),
        "version": version,
        "target": target,
        "address_size": address_size,
        "warp_size": get_warp_size(),
    }

    if is_amd_backend():
        config["triple"] = AMDGCN_TRIPLE

    return config
