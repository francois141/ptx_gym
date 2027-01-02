from __future__ import annotations

from enum import Enum

from ptx_gym.evaluation.amd.compilation import compile_amdgcn
from ptx_gym.evaluation.compilation_result import CompilationResult
from ptx_gym.evaluation.ptx.compilation import compile_ptx
from ptx_gym.evaluation.types import Payload
from ptx_gym.helpers.environment import get_assembly_kind


class AssemblyType(Enum):
    PTX = "ptx"
    AMD = "amdgcn"


def compile(
    payload: Payload, assembly_type: AssemblyType | None = None
) -> CompilationResult:
    if assembly_type is None:
        assembly_type = AssemblyType(get_assembly_kind())

    if assembly_type is AssemblyType.PTX:
        return compile_ptx(payload)
    if assembly_type is AssemblyType.AMD:
        return compile_amdgcn(payload)
    raise TypeError("assembly_type must be AssemblyType.PTX or AssemblyType.AMD")


def run_compilation(kernel, payload: Payload) -> CompilationResult:
    return compile(payload)
