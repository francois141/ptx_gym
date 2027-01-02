import random

import torch

from ptx_gym.evaluation.base import BaseVerifier
from ptx_gym.helpers.environment import get_available_video_memory_bytes
from ptx_gym.helpers.kernels import has_assembly_code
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

    def _bad_indices(self, bad_mask):
        num_wrong = bad_mask.sum().item()
        limit = num_wrong if self.max_print is None else min(num_wrong, self.max_print)
        return torch.nonzero_static(bad_mask, size=limit), num_wrong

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

    def _sequence_details(self, actual, expected, baseline_name):
        if len(actual) != len(expected):
            return {"error": {"type": "length_mismatch"}}

        outputs = [
            self._comparison_details(candidate, reference, baseline_name)
            for candidate, reference in zip(actual, expected)
        ]
        return {"outputs": outputs}

    def _dict_details(self, actual, expected, baseline_name):
        if actual.keys() != expected.keys():
            return {"error": {"type": "key_mismatch"}}

        outputs = {
            key: self._comparison_details(value, expected[key], baseline_name)
            for key, value in actual.items()
        }
        return {"outputs": outputs}

    def _tensor_details(self, actual, expected, baseline_name):
        if actual.shape != expected.shape:
            return {
                "error": {
                    "type": "shape_mismatch",
                    "candidate_shape": tuple(actual.shape),
                    f"{baseline_name}_shape": tuple(expected.shape),
                }
            }

        bad_mask = self._bad_mask(actual, expected)
        bad, num_wrong = self._bad_indices(bad_mask)
        if not num_wrong:
            return {"status": "passed", "num_wrong": 0}

        indices = tuple(bad.unbind(1))
        positions = bad.tolist()

        candidate_samples = actual[indices].reshape(-1).tolist()
        expected_samples = expected[indices].reshape(-1).tolist()

        mismatches = zip(positions, candidate_samples, expected_samples)
        return {
            "status": "failed",
            "num_wrong": num_wrong,
            "wrong_indices": positions,
            "error_stats": self._error_stats(actual, expected, bad_mask, num_wrong),
            "wrong_values": [
                {
                    "index": index,
                    "candidate": candidate_value,
                    baseline_name: expected_value,
                }
                for index, candidate_value, expected_value in mismatches
            ],
        }

    def _comparison_details(self, actual, expected, baseline_name):
        if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
            return self._sequence_details(actual, expected, baseline_name)

        if isinstance(actual, dict) and isinstance(expected, dict):
            return self._dict_details(actual, expected, baseline_name)

        if isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor):
            return self._tensor_details(actual, expected, baseline_name)

        return {"status": "passed" if self._same(actual, expected) else "failed"}

    def _failure_report(
        self, iteration, candidate_values, expected_values, *, baseline_name
    ):
        if baseline_name == "candidate":
            raise ValueError("baseline_name must differ from 'candidate'")

        comparison_details = self._comparison_details(
            candidate_values, expected_values, baseline_name
        )

        return {
            "status": "failed",
            "seed": self.seed,
            "iteration": iteration,
            "candidate_output": dump_nested(candidate_values),
            f"{baseline_name}_output": dump_nested(expected_values),
            **comparison_details,
        }

    def verify(self, op) -> bool:
        assert has_assembly_code(getattr(op, "assembly", None))

        random.seed(self.seed)
        torch.manual_seed(self.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        for iteration in range(self.iterations):
            inputs = op.get_random_input()

            self._assert_input_limits(inputs)

            triton_out, _ = op.forward_triton(self._clone_inputs(inputs))
            candidate_out, _ = op.forward_triton(
                self._clone_inputs(inputs), use_candidate=True
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            if not self._same(candidate_out, triton_out):
                self.last_report = self._failure_report(
                    iteration,
                    candidate_out,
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
