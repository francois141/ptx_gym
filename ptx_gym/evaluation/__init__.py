"""Evaluation API for Triton PTX candidates."""

from importlib import import_module

_EXPORTS = {
    "AssemblyType": "ptx_gym.evaluation.compilation",
    "BaseCandidateEvaluator": "ptx_gym.evaluation.base",
    "BaseVerifier": "ptx_gym.evaluation.base",
    "CompilationResult": "ptx_gym.evaluation.compilation_result",
    "EvaluatedCandidate": "ptx_gym.evaluation.types",
    "OutputVerifier": "ptx_gym.evaluation.verification",
    "NCUResult": "ptx_gym.evaluation.ptx.ncu",
    "Payload": "ptx_gym.evaluation.types",
    "Timing": "ptx_gym.evaluation.types",
    "TritonPTXCandidateEvaluator": "ptx_gym.evaluation.evaluate",
    "benchmark_operator": "ptx_gym.evaluation.evaluate",
    "compile": "ptx_gym.evaluation.compilation",
    "compile_amdgcn": "ptx_gym.evaluation.amd.compilation",
    "compile_ptx": "ptx_gym.evaluation.ptx.compilation",
    "diagnose_ptx": "ptx_gym.evaluation.ptx.sanitizer",
    "profile_ptx_with_ncu": "ptx_gym.evaluation.ptx.ncu",
    "run_candidate": "ptx_gym.evaluation.run_candidate",
    "evaluate_performance": "ptx_gym.evaluation.performance",
    "run_compilation": "ptx_gym.evaluation.compilation",
    "verify_ptx_with_volta": "ptx_gym.evaluation.ptx.volta",
    "volta_binary": "ptx_gym.evaluation.ptx.volta",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None

    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value
