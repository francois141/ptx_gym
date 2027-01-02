from __future__ import annotations

from statistics import mean

import triton

from ptx_gym.evaluation.types import Timing
from ptx_gym.helpers.triton import clear_triton_cache


def benchmark(fn) -> Timing:
    timings = triton.testing.do_bench(
        fn,
        warmup=200,
        rep=500,
        quantiles=[0.2, 0.5, 0.8, 0.9, 0.95, 0.99],
    )
    return Timing(*timings)


def mean_timing(timing_rounds: list[Timing]) -> Timing:
    return Timing(
        *(
            mean(getattr(timing, field) for timing in timing_rounds)
            for field in Timing.__dataclass_fields__
        )
    )


def evaluate_performance(op, inputs) -> dict[str, Timing | float | None]:
    clear_triton_cache()

    def run_candidate():
        return op.forward_triton(inputs, use_candidate=True)

    def run_triton():
        return op.forward_triton(inputs)

    candidate_rounds = []
    triton_rounds = []
    for round_index in range(50):
        if round_index % 2 == 0:
            candidate_rounds.append(benchmark(run_candidate))
            triton_rounds.append(benchmark(run_triton))
        else:
            triton_rounds.append(benchmark(run_triton))
            candidate_rounds.append(benchmark(run_candidate))

    candidate_time = mean_timing(candidate_rounds)
    triton_time = mean_timing(triton_rounds)

    speedup = None if candidate_time.p50 <= 0 else triton_time.p50 / candidate_time.p50

    return {
        "triton": triton_time,
        "candidate": candidate_time,
        "speedup_vs_triton": speedup,
    }
