from __future__ import annotations

from pathlib import Path

import pytest

from ptx_gym.evaluation import compilation
from ptx_gym.evaluation.compilation import AssemblyType
from ptx_gym.evaluation.ptx import compilation as ptx_compilation
from ptx_gym.evaluation.types import Payload
from ptx_gym.helpers import environment
from ptx_gym.helpers.environment import (
    get_ptxas_path,
    get_target_config,
    is_gpu_available,
)


def test_guess_ptx_version_from_ptxas_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Map the CUDA release reported by ptxas to the expected PTX version."""
    mock_output = """
ptxas: NVIDIA (R) Ptx optimizing assembler
Cuda compilation tools, release 12.8, V12.8.93
""".strip()

    monkeypatch.setattr(
        environment.subprocess,
        "check_output",
        lambda *args, **kwargs: mock_output.encode("utf-8"),
    )

    assert environment._guess_ptx_version_from_ptxas() == "8.7"


def test_get_ptxas_path_prefers_blackwell_binary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Prefer the dedicated Blackwell assembler for Blackwell targets."""
    blackwell_path = tmp_path / "ptxas-blackwell"
    blackwell_path.touch()
    monkeypatch.setattr(environment, "_PTXAS_BLACKWELL_PATH", blackwell_path)

    assert get_ptxas_path("sm_100") == blackwell_path


def test_compile_ptx(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass the detected target and strict flags to the PTX assembler."""
    calls: dict[str, list[str]] = {}

    class Completed:
        returncode = 0
        stdout = "compiled"
        stderr = ""

    def fake_run(
        command: list[str],
        capture_output: bool,
        text: bool,
        check=False,
    ) -> Completed:
        """Record an assembler command and return a successful result."""
        calls["command"] = command
        return Completed()

    monkeypatch.setattr(
        ptx_compilation, "get_target_config", lambda: ("8.7", "sm_90", 64)
    )
    monkeypatch.setattr(
        ptx_compilation, "get_ptxas_path", lambda target=None: Path("/fake/ptxas")
    )
    monkeypatch.setattr(ptx_compilation.subprocess, "run", fake_run)

    payload = Payload(assembly=".version 8.0\n", threads_x=128)
    result = compilation.compile(payload, AssemblyType.PTX)

    assert result.compiles is True
    assert result.target == "sm_90"
    assert result.flags == ["-arch=sm_90", "-v", "--warning-as-error", "-o"]
    assert calls["command"][1] == "-arch=sm_90"
    assert "-v" in calls["command"]
    assert "--warning-as-error" in calls["command"]


@pytest.mark.skipif(
    not is_gpu_available(),
    reason="No CUDA or HIP GPU is available on this system.",
)
def test_get_target_config_returns_non_empty_values() -> None:
    """Return a complete target configuration when a GPU is available."""
    version, target, address_size = get_target_config()

    assert version
    assert target
    assert address_size
