import os
import re
import shutil
import subprocess
import sys
import tempfile
from itertools import islice
from pathlib import Path

import orjson
from ptx_gym.evaluation.compilation import compile_amdgcn
from ptx_gym.evaluation.sanitizer import MAX_REPORTED_ERRORS
from ptx_gym.helpers.amdgcn import parse_amdgcn_kernel_names

_PROFILES = {"gfx942": "mi300x", "gfx950": "mi350x"}
_SUMMARY = re.compile(r"\bkernels=(\d+)/(\d+)\b.*\bdiagnostics=(\d+)\b")
_DIAGNOSTIC_FIELDS = (
    "kernel_name",
    "message",
    "counter",
    "required_count",
    "producer_section_offset_hex",
    "producer_instruction",
    "section_offset_hex",
    "instruction",
)


def rocjitsu_tools():
    configured = os.environ.get("RJ_WAITCHECK")
    checker = shutil.which(configured or "rj_waitcheck")
    if not configured and not checker:
        checker = shutil.which("rj_waitcheck", path=str(Path(sys.executable).parent))
    if not checker:
        raise FileNotFoundError("Set RJ_WAITCHECK to the rj_waitcheck executable.")
    race = os.environ.get("ROCJITSU_RACECHECK")
    if race and not shutil.which(race):
        raise FileNotFoundError("Set ROCJITSU_RACECHECK to the rocjitsu executable.")
    return checker, race


def _check_waits(executable, hsaco, target):
    findings = hsaco.with_suffix(".jsonl")
    completed = subprocess.run(
        [
            executable,
            "--target",
            target,
            "--summary-only",
            "--diagnostics-jsonl",
            str(findings),
            str(hsaco),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    report = {
        "tool": "rj_waitcheck",
        "available": True,
        "target": target,
        "returncode": completed.returncode,
        "clean": False,
    }
    summary = _SUMMARY.search(completed.stdout)
    if not summary:
        report["error"] = "Missing or incomplete wait analysis summary"
        report["details"] = (completed.stderr or completed.stdout)[-2000:]
        return report
    analyzed, discovered, count = map(int, summary.groups())
    report.update(kernels_analyzed=analyzed, error_count=count)
    if completed.returncode not in (0, 4) or not analyzed or analyzed != discovered:
        report["error"] = "Incomplete wait analysis"
        report["details"] = (completed.stderr or completed.stdout)[-2000:]
    elif completed.returncode or count:
        report["error"] = "Possible use of an unfinished memory operation"
    else:
        report["clean"] = True
        return report
    if findings.is_file():
        with findings.open("rb") as stream:
            report["diagnostics"] = [
                {key: item[key] for key in _DIAGNOSTIC_FIELDS if key in item}
                for item in map(orjson.loads, islice(stream, MAX_REPORTED_ERRORS))
            ]
    return report


def _check_races(executable, target, request_path, symbol):
    profile = _PROFILES.get(target)
    if not profile:
        raise ValueError(f"No rocjitsu race profile configured for {target}.")
    completed = subprocess.run(
        [
            executable,
            # The daemon flushes the plugin summary after the HIP client exits.
            "--daemon",
            "--profile",
            profile,
            "--wait-checking=on",
            "--plugin",
            "race",
            "--",
            sys.executable,
            "-m",
            "ptx_gym.evaluation.sanitizer",
            "--run-request",
            str(request_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
    )
    log = completed.stderr + "\n" + completed.stdout
    races = re.finditer(r"^RACE kernel=.*?^END_RACE", log, re.MULTILINE | re.DOTALL)
    reports = [match[0] for match in islice(races, MAX_REPORTED_ERRORS)]
    dispatched = any(
        "[rocjitsu] Kernel dispatch:" in line and f'symbol="{symbol}"' in line
        for line in log.splitlines()
    )
    clean = (
        completed.returncode == 0
        and dispatched
        and "ROCJITSU RACE DETECTION SUMMARY" in log
        and "No races detected." in log
        and "RACE kernel=" not in log
    )
    report = {
        "tool": "rocjitsu race",
        "returncode": completed.returncode,
        "clean": clean,
        "dispatched": dispatched,
    }
    if not clean:
        report["error"] = "Race detected" if reports else "Incomplete race check"
        report["diagnostics"] = reports or log[-2000:]
    return report


def compile_and_check_amdgcn(payload, kernel_name, tuning_config):
    with tempfile.TemporaryDirectory(prefix="taic-rocjitsu-") as directory:
        hsaco = Path(directory) / "candidate.hsaco"
        result = compile_amdgcn(payload, hsaco_path=hsaco)
        if not result.compiles:
            return result, {}

        try:
            checker, race = rocjitsu_tools()
        except FileNotFoundError as exc:
            return result, {
                "tool": "rocjitsu",
                "available": False,
                "clean": False,
                "error": str(exc),
            }
        report = {"tool": "rocjitsu", "available": True, "clean": False}
        try:
            waits = _check_waits(checker, hsaco, result.sm)
            report["reports"] = [waits]
            if not waits["clean"]:
                report["error"] = waits["error"]
                return result, report
            if race:
                (symbol,) = parse_amdgcn_kernel_names(payload.ptx)
                request = {
                    "kernel_name": kernel_name,
                    "candidate": {
                        **payload.to_launch_dict(),
                        "tuning_config": {
                            key: value
                            for key, value in tuning_config.items()
                            if value is not None
                        },
                    },
                }
                request_path = hsaco.with_suffix(".json")
                request_path.write_bytes(orjson.dumps(request))
                race_report = _check_races(race, result.sm, request_path, symbol)
                report["reports"].append(race_report)
                if not race_report["clean"]:
                    report["error"] = race_report["error"]
                    return result, report
            report["clean"] = True
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            report["error"] = f"rocjitsu check failed: {exc}"
        return result, report
