from __future__ import annotations

import shlex
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CompilationResult:
    compiles: bool
    target: str
    command: list[str]
    flags: list[str]
    returncode: int | None
    stdout: str
    stderr: str
    output: str
    error: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def format_output(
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
