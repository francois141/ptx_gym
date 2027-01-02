import csv
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

import orjson

from ptx_gym.helpers.amdgcn import parse_amdgcn_kernel_names

_BASIC_COUNTERS = (
    "SQ_WAVES",
    "SQ_INSTS_VALU",
    "SQ_INSTS_SALU",
    "SQ_INSTS_VMEM",
)
_COUNTERS = (
    *_BASIC_COUNTERS,
    "SQ_INSTS_LDS",
    "SQ_INSTS_MFMA",
    "SQ_WAIT_ANY",
    "SQ_WAVE_CYCLES",
    "TCC_HIT_sum",
    "TCC_MISS_sum",
    "TCP_TOTAL_READ_sum",
    "TCP_TOTAL_WRITE_sum",
    "GRBM_GUI_ACTIVE",
)


@cache
def _counter_options(executable):
    # Unsupported groups can abort the HIP process before the trace is flushed.
    checker = executable.with_name("rocprofv3-avail")
    if not shutil.which(checker):
        return ("--pmc", *_COUNTERS)
    for counters in (_COUNTERS, _BASIC_COUNTERS):
        check = subprocess.run(
            [checker, "pmc-check", *counters],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
        )
        if not check.returncode:
            return ("--pmc", *counters)
    return ()


def _read_report(directory, symbol):
    with (directory / "profile_kernel_trace.csv").open(newline="") as stream:
        launches = [
            row for row in csv.DictReader(stream) if row["Kernel_Name"] == symbol
        ]
    if len(launches) != 1:
        raise ValueError(f"Expected one dispatch of {symbol}, found {len(launches)}.")
    launch = launches[0]
    summary = {
        key: int(launch[key])
        for key in (
            "LDS_Block_Size",
            "Scratch_Size",
            "VGPR_Count",
            "Accum_VGPR_Count",
            "SGPR_Count",
        )
        if launch.get(key)
    }
    summary["duration_ns"] = int(launch["End_Timestamp"]) - int(
        launch["Start_Timestamp"]
    )
    for name in ("Grid_Size", "Workgroup_Size"):
        summary[name] = [int(launch[f"{name}_{axis}"]) for axis in "XYZ"]

    metrics = {}
    counters = directory / "profile_counter_collection.csv"
    if counters.is_file():
        with counters.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if (
                    row["Kernel_Name"] == symbol
                    and row["Dispatch_Id"] == launch["Dispatch_Id"]
                ):
                    value = float(row["Counter_Value"])
                    if math.isfinite(value):
                        metrics[row["Counter_Name"]] = value
    report = {
        "available": True,
        "kernel": symbol,
        "summary": summary,
        "metrics": metrics,
    }
    if not metrics:
        report["error"] = "No hardware counters for this dispatch."
    return report


def _run_rocprof(kernel_name, payload, tuning_config):
    executable = shutil.which(os.environ.get("ROCPROFV3_PATH") or "rocprofv3")
    if not executable:
        return {"available": False, "error": "rocprofv3 not found. Set ROCPROFV3_PATH."}

    try:
        executable = Path(executable).absolute()
        (symbol,) = parse_amdgcn_kernel_names(payload.assembly)
        with tempfile.TemporaryDirectory(prefix="ptx-gym-rocprof-") as directory:
            root = Path(directory)
            request = root / "request.json"
            candidate = payload.to_launch_dict()
            candidate["tuning_config"] = {
                key: value for key, value in tuning_config.items() if value is not None
            }
            request.write_bytes(
                orjson.dumps({"kernel_name": kernel_name, "candidate": candidate})
            )
            completed = subprocess.run(
                [
                    executable,
                    "--kernel-trace",
                    "--kernel-include-regex",
                    f"^{re.escape(symbol)}$",
                    *_counter_options(executable),
                    "-d",
                    directory,
                    "-o",
                    "profile",
                    "-f",
                    "csv",
                    "--",
                    sys.executable,
                    "-m",
                    "ptx_gym.evaluation.run_candidate",
                    "rocprofv3",
                    str(request),
                ],
                check=False,
                cwd=directory,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=60,
            )
            if completed.returncode:
                return {
                    "available": False,
                    "return_code": completed.returncode,
                    "error": (completed.stderr or completed.stdout)[-1200:],
                }
            return _read_report(root, symbol)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        csv.Error,
        subprocess.TimeoutExpired,
    ) as exc:
        return {"available": False, "error": f"rocprofv3 failed: {exc}"}


def profile_amdgcn(kernel_name, payload, tuning_config):
    report = _run_rocprof(kernel_name, payload, tuning_config)
    return {"tool": "rocprofv3", **report}
