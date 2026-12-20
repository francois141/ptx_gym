import os
import re
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from itertools import islice
from pathlib import Path

import orjson
from ptx_gym.evaluation.compilation import compile_amdgcn
from ptx_gym.evaluation.sanitizer import MAX_REPORTED_ERRORS
from ptx_gym.helpers.amdgcn import parse_amdgcn_kernel_names

_PROFILES = {"gfx942": "gfx942_cdna3.json", "gfx950": "gfx950_mi350x.json"}
_SUMMARY = re.compile(r"\bkernels=(\d+)/(\d+)\b.*\bdiagnostics=(\d+)\b")
_DIAGNOSTIC_FIELDS = (
    "kernel_name",
    "message",
    "counter",
    "emitted_count",
    "has_required_dependency",
    "required_count",
    "wait_section_offset_hex",
    "wait_instruction",
    "consumer_section_offset_hex",
    "consumer_instruction",
    "producer_section_offset_hex",
    "producer_instruction",
    "section_offset_hex",
    "instruction",
)


def _executable(variable, name):
    configured = os.environ.get(variable)
    path = shutil.which(configured or name)
    if not configured and not path:
        path = shutil.which(name, path=str(Path(sys.executable).parent))
    if not path:
        raise FileNotFoundError(f"Set {variable} to the {name} executable.")
    return path


def rocjitsu_tools():
    return (
        _executable("RJ_WAITCHECK", "rj_waitcheck"),
        _executable("ROCJITSU_RACECHECK", "rocjitsu"),
    )


def _read_findings(path):
    with path.open("rb") as stream:
        return [
            {key: item[key] for key in _DIAGNOSTIC_FIELDS if item.get(key) is not None}
            for item in map(orjson.loads, islice(stream, MAX_REPORTED_ERRORS))
        ]


def _check_waits(executable, hsaco, target):
    findings = hsaco.with_suffix(".jsonl")
    parity = hsaco.with_suffix(".parity.jsonl")
    completed = subprocess.run(
        [
            executable,
            "--target",
            target,
            "--exhaustive",
            "--summary-only",
            "--diagnostics-jsonl",
            str(findings),
            "--counter-parity-jsonl",
            str(parity),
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
    if parity.is_file():
        report["counter_parity"] = _read_findings(parity)
    if completed.returncode not in (0, 4) or not analyzed or analyzed != discovered:
        report["error"] = "Incomplete wait analysis"
        report["details"] = (completed.stderr or completed.stdout)[-2000:]
    elif completed.returncode or count:
        report["error"] = "Possible use of an unfinished memory operation"
    else:
        report["clean"] = True
        return report
    if findings.is_file():
        report["diagnostics"] = _read_findings(findings)
    return report


@cache
def _race_config(executable, target):
    profile = _PROFILES.get(target)
    if not profile:
        raise ValueError(f"No rocjitsu race profile configured for {target}.")
    paths = subprocess.run(
        [executable, "paths", "--json"], capture_output=True, check=True, timeout=10
    )
    for directory in orjson.loads(paths.stdout)["config_search_dirs"]:
        path = Path(directory) / profile
        if path.is_file():
            config = orjson.loads(path.read_bytes())
            config["require_all_plugins"] = True
            config["plugins"] = {"race": {"lds_waw": True}}
            return orjson.dumps(config)
    raise FileNotFoundError(f"Missing rocjitsu profile {profile}.")


def _check_races(executable, target, request_path, symbol):
    config_path = request_path.with_suffix(".rocjitsu.json")
    config_path.write_bytes(_race_config(executable, target))
    completed = subprocess.run(
        [
            executable,
            # The daemon flushes the plugin summary after the HIP client exits.
            "--daemon",
            "--config",
            str(config_path),
            "--wait-checking=on",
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
        "lds_waw": True,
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
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            report["error"] = f"rocjitsu check failed: {exc}"
        return result, report
