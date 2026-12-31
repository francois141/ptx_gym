import random

import torch
from ptx_gym.evaluation.base import BaseVerifier
from ptx_gym.helpers.environment import get_available_video_memory_bytes
from ptx_gym.helpers.kernels import has_ptx_code
from ptx_gym.helpers.serialization import (
    dump_nested,
    tensor_bytes,
    tensor_summary,
)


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
                f"above verification memory budget {self._max_verification_bytes} bytes "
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
            return {
                key: self._clone_inputs(value) for key, value in inputs.items()
            }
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

    def _bad_indices(self, bad_mask):
        num_wrong = bad_mask.sum().item()
        limit = num_wrong if self.max_print is None else min(num_wrong, self.max_print)
        return torch.nonzero_static(bad_mask, size=limit), num_wrong

    def _error_stats(self, actual, expected, mask=None):
        expected = expected.to(actual.dtype)
        actual64 = actual.detach().to(torch.float64)
        expected64 = expected.detach().to(torch.float64)
        abs_error = torch.abs(actual64 - expected64)
        rel_denom = torch.clamp(
            torch.abs(expected64),
            min=torch.finfo(torch.float64).eps,
        )
        rel_error = abs_error / rel_denom

        if mask is not None:
            abs_error = abs_error[mask]
            rel_error = rel_error[mask]
        if abs_error.numel() == 0:
            return {
                "max_abs_error": 0.0,
                "mean_abs_error": 0.0,
                "max_relative_error": 0.0,
                "mean_relative_error": 0.0,
            }

        return {
            "max_abs_error": abs_error.max().detach().cpu().item(),
            "mean_abs_error": abs_error.mean().detach().cpu().item(),
            "max_relative_error": rel_error.max().detach().cpu().item(),
            "mean_relative_error": rel_error.mean().detach().cpu().item(),
        }

    def _failure_report(
        self, iteration, candidate_values, expected_values, *, baseline_name
    ):
        if baseline_name == "candidate":
            raise ValueError("baseline_name must differ from 'candidate'")

        report = {
            "status": "failed",
            "seed": self.seed,
            "iteration": iteration,
        }

        if not isinstance(candidate_values, torch.Tensor) or not isinstance(
            expected_values, torch.Tensor
        ):
            report["candidate_output"] = dump_nested(candidate_values)
            report[f"{baseline_name}_output"] = dump_nested(expected_values)
            return report

        report["candidate_output"] = tensor_summary(candidate_values)
        report[f"{baseline_name}_output"] = tensor_summary(expected_values)

        if candidate_values.shape != expected_values.shape:
            report["error"] = {
                "type": "shape_mismatch",
                "candidate_shape": tuple(candidate_values.shape),
                f"{baseline_name}_shape": tuple(expected_values.shape),
            }
            return report

        bad_mask = self._bad_mask(candidate_values, expected_values)
        bad, num_wrong = self._bad_indices(bad_mask)
        report["wrong_indices"] = bad.cpu()
        report["num_wrong"] = num_wrong
        report["error_stats"] = {
            "all_values": self._error_stats(candidate_values, expected_values),
            "wrong_values": self._error_stats(
                candidate_values, expected_values, bad_mask
            ),
        }
        report["wrong_values"] = [
            {
                "index": tuple(idx.tolist()),
                "candidate": candidate_values[tuple(idx)].detach().cpu().item(),
                baseline_name: expected_values[tuple(idx)].detach().cpu().item(),
            }
            for idx in bad
        ]

        return report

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
                    baseline_name="triton",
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
                    baseline_name="torch",
                )
                return False

            self.last_report = {
                "status": "passed",
                "seed": self.seed,
                "iteration": iteration,
            }

        return True
