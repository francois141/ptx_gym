from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from ptx_gym.evaluation.compilation_result import CompilationResult, format_output
from ptx_gym.evaluation.types import Payload
from ptx_gym.helpers.environment import get_ptx_system_config, get_ptxas_path


def compile_ptx(payload: Payload) -> CompilationResult:
    """Assemble PTX with ``ptxas``."""
    if not isinstance(payload, Payload):
        raise TypeError("payload must be a Payload instance.")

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
            output=format_output(command, returncode, stdout, stderr),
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

    output = format_output(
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
