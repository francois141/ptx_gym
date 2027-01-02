from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from ptx_gym.evaluation.compilation_result import CompilationResult, format_output
from ptx_gym.evaluation.types import Payload
from ptx_gym.helpers.environment import get_ptx_system_config

_AMDGCN_SOURCE_NAME = "candidate.amdgcn"


def _run_amdgcn_assembler(command):
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        message = f"Failed to run the AMDGCN assembler: {type(exc).__name__}: {exc}"
        return None, "", message

    return completed.returncode, completed.stdout, completed.stderr


def compile_amdgcn(payload: Payload, *, hsaco_path=None) -> CompilationResult:
    """Assemble an AMDGCN candidate for the current AMD GPU.

    This is the AMD counterpart of ``compile_ptx``. The candidate is assembled
    and linked into an hsaco by Triton's own LLVM assembler in a subprocess.
    """
    if not isinstance(payload, Payload):
        raise TypeError("payload must be a Payload instance.")

    _, target, _ = get_ptx_system_config()

    with tempfile.TemporaryDirectory(prefix="triton-amdgcn-") as temp_dir:
        temp_path = Path(temp_dir)
        assembly_path = temp_path / "kernel.amdgcn"
        assembly_path.write_text(payload.assembly, encoding="utf-8")

        if hsaco_path is None:
            hsaco_path = temp_path / "kernel.hsaco"

        command = [
            sys.executable,
            "-m",
            "ptx_gym.evaluation.amd.assembler",
            str(assembly_path),
            str(hsaco_path),
            target,
        ]

        returncode, stdout, stderr = _run_amdgcn_assembler(command)
        success = returncode == 0
        if success and not hsaco_path.exists():
            success = False
            stderr += "\nerror: the AMDGCN assembler produced no hsaco."

    stderr = stderr.replace("<amdgcn>:", f"{_AMDGCN_SOURCE_NAME}:")
    error = ""
    if not success:
        error = stderr.strip() or f"AMDGCN assembler failed with code {returncode}"

    return CompilationResult(
        compiles=success,
        sm=target,
        command=command,
        flags=[f"-mcpu={target}"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        output=format_output(command, returncode, stdout, stderr),
        error=error,
    )
