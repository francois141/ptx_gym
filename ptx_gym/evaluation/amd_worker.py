import math
import os
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

import orjson
from ptx_gym.evaluation.types import EvaluatedCandidate, Payload


def _run_worker(root):
    import torch
    from ptx_gym.evaluation.evaluate import TritonPTXCandidateEvaluator
    from ptx_gym.helpers.environment import HIP_BACKEND, get_gpu_backend
    from ptx_gym.kernels import resolve_kernel

    request = orjson.loads((root / "request.json").read_bytes())
    torch.cuda.set_device(request["device"])
    if get_gpu_backend() != HIP_BACKEND:
        raise RuntimeError("AMD evaluation requires the HIP backend.")
    kernel = resolve_kernel(request["kernel_name"])
    evaluator = TritonPTXCandidateEvaluator(
        kernel,
        operator=kernel(ptx={"tuning_config": request["tuning_config"]}),
        enable_sanitizer=request["enable_sanitizer"],
    )
    result = evaluator._evaluate_local(
        Payload.from_input(request["candidate"]),
        report_stage=(root / "stage").write_text,
    )
    (root / "result.json").write_text(result.to_json(indent=None), encoding="utf-8")


def _launch(root, timeout):
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        env.pop(key, None)
    env.update(TRITON_CACHE_DIR=str(root / "cache"), TMPDIR=str(root))
    with (root / "stderr").open("wb") as errors:
        process = subprocess.Popen(
            [sys.executable, "-m", "ptx_gym.evaluation.amd_worker", str(root)],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=errors,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        finally:
            # A timeout or a crash may leave assembler or simulator children alive.
            if process.returncode != 0:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
    if code < 0:
        raise RuntimeError(f"worker terminated by {signal.Signals(-code).name}")
    if code:
        raise RuntimeError(f"worker exited with code {code}")


def evaluate_isolated(evaluator, payload):
    timeout = float(os.environ.get("TAIC_AMD_TIMEOUT_SECONDS", "360"))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("TAIC_AMD_TIMEOUT_SECONDS must be finite and positive.")
    request = {
        "device": evaluator.device,
        "kernel_name": evaluator.kernel_name,
        "tuning_config": evaluator.operator.best_config,
        "enable_sanitizer": evaluator.enable_sanitizer,
        "candidate": payload.to_launch_dict(),
    }
    with tempfile.TemporaryDirectory(prefix="taic-amd-") as directory:
        root = Path(directory)
        (root / "request.json").write_bytes(orjson.dumps(request))
        stage_path = root / "stage"
        stage_path.write_text("initialization", encoding="utf-8")
        try:
            _launch(root, timeout)
            data = orjson.loads((root / "result.json").read_bytes())
            if not isinstance(data, dict):
                raise TypeError("Expected a JSON object from the AMD worker.")
            data.pop("passed")
            return EvaluatedCandidate(**data)
        except subprocess.TimeoutExpired:
            reason = f"worker timed out after {timeout:g} seconds"
        except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
            reason = str(exc)

        stage = stage_path.read_text(encoding="utf-8")
        report = {"status": "failed", "backend": "hip", "stage": stage, "error": reason}
        log = root / "stderr"
        if log.is_file() and (size := log.stat().st_size):
            with log.open("rb") as stream:
                stream.seek(-min(size, 2000), os.SEEK_END)
                report["stderr"] = stream.read().decode(errors="replace")
        return EvaluatedCandidate.failed(
            kernel_name=evaluator.kernel_name,
            git_commit_hash=evaluator.git_commit_hash,
            compiles=stage in ("verification", "benchmark"),
            correct=False,
            message=f"AMD/HIP evaluation failed during {stage}: {reason}",
            verifier_report=report,
        )


if __name__ == "__main__":
    _run_worker(Path(sys.argv[1]))
