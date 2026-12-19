from __future__ import annotations

import re
import shlex
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from ptx_gym.evaluation.types import Payload
from ptx_gym.helpers.environment import (
    get_ptx_system_config,
    get_ptxas_path,
    is_amd_backend,
)


@dataclass(frozen=True)
class CompilationResult:
    compiles: bool
    sm: str
    command: list[str]
    flags: list[str]
    returncode: int | None
    stdout: str
    stderr: str
    output: str
    error: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _format_output(
    command: list[str],
    returncode: int | None,
    stdout: str,
    stderr: str,
) -> str:
    command_text = " ".join(shlex.quote(str(part)) for part in command)
    return (
        f"Command: {command_text}\n\n"
        f"Return code: {returncode}\n\n"
        f"STDOUT:\n{stdout}\n\n"
        f"STDERR:\n{stderr}"
    )


# LLVM assembler diagnostics look like ``<amdgcn>:12:5: error: ...``.
_AMDGCN_ERROR_PATTERN = re.compile(r"(?:^|:\s*)error:", re.MULTILINE)
_AMDGCN_SOURCE_NAME = "candidate.amdgcn"


def compile_amdgcn(payload: Payload, *, hsaco_path=None) -> CompilationResult:
    """Assemble an AMDGCN candidate for the current AMD GPU.

    This is the AMD counterpart of ``compile_ptx``. The candidate is assembled
    and linked into an hsaco by Triton's own LLVM assembler in a subprocess.
    """
    if not isinstance(payload, Payload):
        raise TypeError("payload must be a Payload instance.")

    _, target, _ = get_ptx_system_config()
    flags = [f"-mcpu={target}"]

    def result(
        command: list[str],
        returncode: int | None,
        stdout: str,
        stderr: str,
    ) -> CompilationResult:
        # The in-process assembler names its input ``<amdgcn>``.
        stderr = stderr.replace("<amdgcn>:", f"{_AMDGCN_SOURCE_NAME}:")
        # Older Triton builds print assembler errors without failing, so a
        # diagnostic counts as a failure whatever the return code is.
        success = returncode == 0 and not _AMDGCN_ERROR_PATTERN.search(stderr)
        return CompilationResult(
            compiles=success,
            sm=target,
            command=command,
            flags=flags,
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            output=_format_output(command, returncode, stdout, stderr),
            error=""
            if success
            else stderr.strip() or f"AMDGCN assembler failed with code {returncode}",
        )

    with tempfile.TemporaryDirectory(prefix="triton-amdgcn-") as temp_dir:
        temp_path = Path(temp_dir)
        assembly_path = temp_path / "kernel.amdgcn"
        if hsaco_path is None:
            hsaco_path = temp_path / "kernel.hsaco"
        assembly_path.write_text(payload.ptx, encoding="utf-8")

        command = [
            sys.executable,
            "-m",
            "ptx_gym.evaluation.amd_assembler",
            str(assembly_path),
            str(hsaco_path),
            target,
        ]

        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return result(
                command,
                None,
                "",
                f"Failed to run the AMDGCN assembler: {type(exc).__name__}: {exc}",
            )

        stderr = completed.stderr
        if completed.returncode == 0 and not hsaco_path.exists():
            stderr = f"{stderr}\nerror: the AMDGCN assembler produced no hsaco."

    return result(command, completed.returncode, completed.stdout, stderr)


def compile_ptx(payload: Payload) -> CompilationResult:
    """Assemble a candidate: PTX with ``ptxas``, or AMDGCN on an AMD GPU."""
    if not isinstance(payload, Payload):
        raise TypeError("payload must be a Payload instance.")

    if is_amd_backend():
        return compile_amdgcn(payload)

    ptx = payload.ptx
    _, target, _ = get_ptx_system_config()
    ptxas_path = get_ptxas_path(target)
    flags = [f"-arch={target}", "-v", "--warning-as-error", "-o"]

    def error_result(
        command: list[str],
        returncode: int | None,
        stdout: str,
        stderr: str,
    ) -> CompilationResult:
        return CompilationResult(
            compiles=False,
            sm=target,
            command=command,
            flags=flags,
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            output=_format_output(command, returncode, stdout, stderr),
            error=stderr,
        )

    with tempfile.TemporaryDirectory(prefix="triton-ptxas-") as temp_dir:
        temp_path = Path(temp_dir)
        ptx_path = temp_path / "kernel.ptx"
        cubin_path = temp_path / "kernel.cubin"
        ptx_path.write_text(ptx, encoding="utf-8")

        command = [
            str(ptxas_path),
            *flags[:3],
            str(ptx_path),
            flags[3],
            str(cubin_path),
        ]

        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError as exc:
            return error_result(
                command,
                None,
                "",
                f"ptxas not found: {exc}",
            )
        except OSError as exc:
            return error_result(
                command,
                None,
                "",
                f"Failed to run ptxas: {type(exc).__name__}: {exc}",
            )
        except (ValueError, subprocess.SubprocessError) as exc:
            return error_result(
                command,
                None,
                "",
                f"Failed to compile PTX: {type(exc).__name__}: {exc}",
            )

    output = _format_output(
        command=command,
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )
    success = completed.returncode == 0

    return CompilationResult(
        compiles=success,
        sm=target,
        command=command,
        flags=flags,
        returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
        output=output,
        error=""
        if success
        else completed.stderr.strip()
        or f"ptxas failed with code {completed.returncode}",
    )


def run_ptx_compilation(kernel, payload: Payload) -> CompilationResult:
    return compile_ptx(payload)
