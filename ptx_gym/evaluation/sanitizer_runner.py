from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import orjson

MAX_REPORTED_ERRORS = 10


def _run_request(request_path: Path) -> None:
    """Load and execute one sanitizer child-process request.

    Args:
        request_path: Path to the serialized launch request. Requests may include
            ``input_kwargs`` as a list of integer keyword mappings.

    Raises:
        TypeError: If the serialized request has an invalid shape.
    """
    from ptx_gym.evaluation.run_candidate import run_candidate

    request = orjson.loads(request_path.read_bytes())
    if not isinstance(request, dict):
        raise TypeError("Sanitizer request must be a JSON object.")

    kernel_name = request.get("kernel_name")
    candidate = request.get("candidate")
    if not isinstance(kernel_name, str):
        raise TypeError("Sanitizer request kernel_name must be a string.")
    if not isinstance(candidate, dict):
        raise TypeError("Sanitizer request candidate must be a JSON object.")

    input_kwargs = request.get("input_kwargs", [{}])
    if not isinstance(input_kwargs, list):
        raise TypeError("Sanitizer request input_kwargs must be a list.")

    for kwargs in input_kwargs:
        if not isinstance(kwargs, Mapping) or any(
            not isinstance(name, str)
            or not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for name, value in kwargs.items()
        ):
            raise TypeError(
                "Sanitizer request input_kwargs entries must map strings "
                "to positive integers."
            )
        run_candidate(kernel_name, candidate, kwargs)


def _main() -> None:
    """Parse and execute a sanitizer child-process request."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-request", type=Path, required=True)
    arguments = parser.parse_args()
    _run_request(arguments.run_request)


if __name__ == "__main__":
    _main()
