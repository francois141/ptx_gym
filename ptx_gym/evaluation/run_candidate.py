from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import orjson
import torch

from ptx_gym.evaluation.types import Payload
from ptx_gym.helpers.kernels import is_valid_tuning_config
from ptx_gym.kernels import resolve_kernel


def run_candidate(
    kernel_name: str,
    candidate: dict[str, object],
    input_kwargs: Mapping[str, int] | None = None,
) -> None:
    """Launch a candidate once and wait for GPU completion.

    This function intentionally performs no correctness checks or benchmarks. It
    provides a minimal launch target for external tools such as Compute Sanitizer.

    Args:
        kernel_name: Registered kernel class used to construct inputs and the grid.
        candidate: Assembly and launch dimensions accepted by ``Payload``.
        input_kwargs: Optional integer keyword arguments passed to
            ``get_random_input``.

    Raises:
        RuntimeError: If no GPU is available.
        ValueError: If the candidate payload is invalid.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA or HIP device is required to run the candidate.")

    payload = Payload.from_input(candidate)
    launch_payload = payload.to_launch_dict()
    tuning_config = candidate.get("tuning_config")
    if tuning_config is not None:
        if not isinstance(tuning_config, Mapping) or not is_valid_tuning_config(
            tuning_config
        ):
            raise ValueError(
                "Candidate tuning_config must map parameter names to booleans or "
                "positive integers."
            )
        launch_payload["tuning_config"] = dict(tuning_config)

    operator = resolve_kernel(kernel_name)(assembly=launch_payload)
    inputs = operator.get_random_input(**(dict(input_kwargs) if input_kwargs else {}))
    operator.forward_triton(inputs, use_candidate=True)
    torch.cuda.synchronize()


def run_profile_request(profiler, request_path):
    request = orjson.loads(request_path.read_bytes())
    if not isinstance(request, dict):
        raise TypeError(f"{profiler} request must be a JSON object.")

    kernel_name = request.get("kernel_name")
    candidate = request.get("candidate")
    if not isinstance(kernel_name, str):
        raise TypeError(f"{profiler} request kernel_name must be a string.")
    if not isinstance(candidate, dict):
        raise TypeError(f"{profiler} request candidate must be a JSON object.")

    run_candidate(kernel_name, candidate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch one kernel for profiling.")
    parser.add_argument("profiler", choices=("Nsight Compute", "rocprofv3"))
    parser.add_argument("request_path", type=Path)
    arguments = parser.parse_args()
    run_profile_request(arguments.profiler, arguments.request_path)
