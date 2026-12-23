import random

import torch
from ptx_gym.evaluation.base import BaseVerifier
from ptx_gym.helpers.environment import get_available_video_memory_bytes
from ptx_gym.helpers.kernels import has_ptx_code
from ptx_gym.helpers.serialization import dump_nested, tensor_bytes


class OutputVerifier(BaseVerifier):
    MAX_VIDEO_MEMORY_FRACTION = 0.70

    def __init__(
        self,
        iterations=1000,
        seed=42,
        rtol=1e-3,
        atol=1e-3,
        max_print=32,
        max_video_memory_fraction=MAX_VIDEO_MEMORY_FRACTION,
    ):
        self.iterations = iterations
        self.seed = seed
        self.rtol = rtol
        self.atol = atol
        self.max_print = max_print
        self.max_video_memory_fraction = max_video_memory_fraction
        self.last_report = {}

        self._set_memory_budget()

    def _numel(self, x):
        if isinstance(x, torch.Tensor):
            return x.numel()
        if isinstance(x, (list, tuple)):
            return sum(self._numel(v) for v in x)
        if isinstance(x, dict):
            return sum(self._numel(v) for v in x.values())
        return 0

    def _set_memory_budget(self):
        if not torch.cuda.is_available():
            self._max_verification_bytes = None
            return

        available_bytes = get_available_video_memory_bytes(torch.cuda.current_device())
        self._max_verification_bytes = int(
            available_bytes * self.max_video_memory_fraction
        )

    def _assert_input_limits(self, inputs):
        input_bytes = tensor_bytes(inputs)
        if (
            self._max_verification_bytes is not None
            and input_bytes > self._max_verification_bytes
        ):
            raise ValueError(
                f"generated {input_bytes} bytes of tensor inputs, "
                f"above verification budget of {self._max_verification_bytes} bytes "
                f"({self.max_video_memory_fraction:.0%} of available video memory)"
            )

    def _clone_inputs(self, inputs):
        if isinstance(inputs, torch.Tensor):
            return inputs.clone()
        if isinstance(inputs, tuple):
            return tuple(self._clone_inputs(value) for value in inputs)
        if isinstance(inputs, list):
            return [self._clone_inputs(value) for value in inputs]
        if isinstance(inputs, dict):
            return {key: self._clone_inputs(value) for key, value in inputs.items()}
        return inputs

    def _same(self, actual, expected):
        if isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor):
            return actual.shape == expected.shape and torch.allclose(
                actual,
                expected.to(actual.dtype),
                rtol=self.rtol,
                atol=self.atol,
                equal_nan=True,
            )

        if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
            return len(actual) == len(expected) and all(
                self._same(actual_item, expected_item)
                for actual_item, expected_item in zip(actual, expected)
            )

        if isinstance(actual, dict) and isinstance(expected, dict):
            return actual.keys() == expected.keys() and all(
                self._same(actual[key], expected[key]) for key in actual
            )

        return actual == expected

    def _bad_mask(self, actual, expected):
        expected = expected.to(actual.dtype)

        ok = torch.isclose(
            actual,
            expected,
            rtol=self.rtol,
            atol=self.atol,
            equal_nan=True,
        )

        return ~ok

    @staticmethod
    def _error_stats(actual, expected, bad_mask, num_wrong):
        reference = expected.detach().to(actual.dtype).double()
        abs_error = (actual.detach().double() - reference).abs_()
        rel_error = abs_error / reference.abs().clamp_min_(
            torch.finfo(torch.float64).eps
        )

        def summarize(count):
            return {
                "max_abs_error": abs_error.max().item(),
                "mean_abs_error": abs_error.sum().item() / count,
                "max_relative_error": rel_error.max().item(),
                "mean_relative_error": rel_error.sum().item() / count,
            }

        all_values = summarize(actual.numel())
        if num_wrong == actual.numel():
            return {"all_values": all_values, "wrong_values": all_values}

        # Reuse the error buffers instead of gathering two more large tensors.
        correct = ~bad_mask
        abs_error.masked_fill_(correct, 0)
        rel_error.masked_fill_(correct, 0)
        return {"all_values": all_values, "wrong_values": summarize(num_wrong)}

    def _comparison_details(self, actual, expected, actual_name, expected_name):
        if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
            if len(actual) != len(expected):
                return {"error": {"type": "length_mismatch"}}
            return {
                "outputs": [
                    self._comparison_details(a, e, actual_name, expected_name)
                    for a, e in zip(actual, expected)
                ]
            }
        if isinstance(actual, dict) and isinstance(expected, dict):
            if actual.keys() != expected.keys():
                return {"error": {"type": "key_mismatch"}}
            return {
                "outputs": {
                    key: self._comparison_details(
                        actual[key], expected[key], actual_name, expected_name
                    )
                    for key in actual
                }
            }
        if not isinstance(actual, torch.Tensor) or not isinstance(
            expected, torch.Tensor
        ):
            return {"status": "passed" if self._same(actual, expected) else "failed"}
        if actual.shape != expected.shape:
            return {
                "error": {
                    "type": "shape_mismatch",
                    f"{actual_name}_shape": tuple(actual.shape),
                    f"{expected_name}_shape": tuple(expected.shape),
                }
            }

        bad_mask = self._bad_mask(actual, expected)
        num_wrong = bad_mask.sum().item()
        if not num_wrong:
            return {"status": "passed", "num_wrong": 0}

        # Bound the index buffer even when every element differs.
        limit = num_wrong if self.max_print is None else min(num_wrong, self.max_print)
        bad = torch.nonzero_static(bad_mask, size=limit)
        indices = tuple(bad.unbind(1))
        positions = bad.tolist()
        actual_values = actual[indices].reshape(-1).tolist()
        expected_values = expected[indices].reshape(-1).tolist()
        return {
            "status": "failed",
            "num_wrong": num_wrong,
            "wrong_indices": positions,
            "error_stats": self._error_stats(actual, expected, bad_mask, num_wrong),
            "wrong_values": [
                {"index": index, actual_name: value, expected_name: target}
                for index, value, target in zip(
                    positions, actual_values, expected_values
                )
            ],
        }

    def _failure_report(self, iteration, actual, expected, expected_name):
        actual_name = "candidate" if expected_name == "triton" else "triton"
        return {
            "status": "failed",
            "seed": self.seed,
            "iteration": iteration,
            f"{actual_name}_output": dump_nested(actual),
            f"{expected_name}_output": dump_nested(expected),
            **self._comparison_details(actual, expected, actual_name, expected_name),
        }

    def verify(self, op) -> bool:
        assert has_ptx_code(getattr(op, "ptx", None))

        random.seed(self.seed)
        torch.manual_seed(self.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        for iteration in range(self.iterations):
            inputs = op.get_random_input()

            self._assert_input_limits(inputs)

            triton_out, _ = op.forward_triton(self._clone_inputs(inputs))
            ptx_out, _ = op.forward_triton(self._clone_inputs(inputs), ptx=True)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            if not self._same(ptx_out, triton_out):
                self.last_report = self._failure_report(
                    iteration,
                    ptx_out,
                    triton_out,
                    expected_name="triton",
                )
                return False

            self.last_report = {
                "status": "passed",
                "seed": self.seed,
                "iteration": iteration,
            }

        return True

    def verify_triton_vs_torch(self, op) -> bool:
        random.seed(self.seed)
        torch.manual_seed(self.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        for iteration in range(self.iterations):
            inputs = op.get_random_input()

            self._assert_input_limits(inputs)

            triton_out, _ = op.forward_triton(inputs)
            torch_out = op.forward_torch(inputs)

            if not self._same(triton_out, torch_out):
                self.last_report = self._failure_report(
                    iteration,
                    triton_out,
                    torch_out,
                    expected_name="torch",
                )
                return False

            self.last_report = {
                "status": "passed",
                "seed": self.seed,
                "iteration": iteration,
            }

        return True
