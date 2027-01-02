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

from ptx_gym.evaluation.amd.compilation import compile_amdgcn
from ptx_gym.evaluation.sanitizer_runner import MAX_REPORTED_ERRORS
from ptx_gym.helpers.amdgcn import parse_amdgcn_kernel_names

_RACE_PROFILES = {
    "gfx942": "gfx942_cdna3.json",
    "gfx950": "gfx950_mi350x.json",
}
_WAITCHECK_HAZARD = 4
_LOG_TAIL_CHARS = 2000
_WAIT_SUMMARY = re.compile(
    r"\bkernels=(?P<analyzed>\d+)/(?P<discovered>\d+)\b"
    r".*\bdiagnostics=(?P<errors>\d+)\b"
)
_RACE_BLOCK = re.compile(r"^RACE kernel=.*?^END_RACE", re.MULTILINE | re.DOTALL)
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


def _find_executable(env_var, name):
    override = os.environ.get(env_var)
    path = shutil.which(override or name)
    if not path and not override:
        path = shutil.which(name, path=str(Path(sys.executable).parent))
    if not path:
        raise FileNotFoundError(f"Set {env_var} to the {name} executable.")
    return path


def rocjitsu_tools():
    return (
        _find_executable("RJ_WAITCHECK", "rj_waitcheck"),
        _find_executable("ROCJITSU_RACECHECK", "rocjitsu"),
    )


def _read_findings(path):
    findings = []
    with path.open("rb") as stream:
        for line in islice(stream, MAX_REPORTED_ERRORS):
            item = orjson.loads(line)
            finding = {
                key: item[key]
                for key in _DIAGNOSTIC_FIELDS
                if item.get(key) is not None
            }
            findings.append(finding)
    return findings


def _check_waits(waitcheck, hsaco_path, target):
    diagnostics_path = hsaco_path.with_suffix(".jsonl")
    parity_path = hsaco_path.with_suffix(".parity.jsonl")
    completed = subprocess.run(
        [
            waitcheck,
            "--target",
            target,
            "--exhaustive",
            "--summary-only",
            "--diagnostics-jsonl",
            str(diagnostics_path),
            "--counter-parity-jsonl",
            str(parity_path),
            str(hsaco_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return _wait_report(completed, target, diagnostics_path, parity_path)


def _wait_report(completed, target, diagnostics_path, parity_path):
    report = {
        "tool": "rj_waitcheck",
        "available": True,
        "target": target,
        "returncode": completed.returncode,
        "clean": False,
    }
    summary = _WAIT_SUMMARY.search(completed.stdout)
    if summary is None:
        report["error"] = "Missing or incomplete wait analysis summary"
        report["details"] = (completed.stderr or completed.stdout)[-_LOG_TAIL_CHARS:]
        return report

    analyzed = int(summary["analyzed"])
    discovered = int(summary["discovered"])
    error_count = int(summary["errors"])
    report.update(kernels_analyzed=analyzed, error_count=error_count)
    if parity_path.is_file():
        report["counter_parity"] = _read_findings(parity_path)

    all_kernels_analyzed = analyzed > 0 and analyzed == discovered
    if not all_kernels_analyzed or completed.returncode not in (0, _WAITCHECK_HAZARD):
        report["error"] = "Incomplete wait analysis"
        report["details"] = (completed.stderr or completed.stdout)[-_LOG_TAIL_CHARS:]
    elif completed.returncode == _WAITCHECK_HAZARD or error_count > 0:
        report["error"] = "Possible use of an unfinished memory operation"
    else:
        report["clean"] = True
        return report

    if diagnostics_path.is_file():
        report["diagnostics"] = _read_findings(diagnostics_path)
    return report


@cache
def _race_config(rocjitsu, target):
    profile = _RACE_PROFILES.get(target)
    if not profile:
        raise ValueError(f"No rocjitsu race profile configured for {target}.")
    completed = subprocess.run(
        [rocjitsu, "paths", "--json"], capture_output=True, check=True, timeout=10
    )
    search_dirs = orjson.loads(completed.stdout)["config_search_dirs"]
    for directory in search_dirs:
        path = Path(directory) / profile
        if not path.is_file():
            continue

        config = orjson.loads(path.read_bytes())
        config["require_all_plugins"] = True
        config["plugins"] = {"race": {"lds_waw": True}}
        return orjson.dumps(config)
    raise FileNotFoundError(f"Missing rocjitsu profile {profile}.")


def _write_race_request(request_path, kernel_name, payload, tuning_config):
    candidate = payload.to_launch_dict()
    candidate["tuning_config"] = {
        key: value for key, value in tuning_config.items() if value is not None
    }
    request = {"kernel_name": kernel_name, "candidate": candidate}
    request_path.write_bytes(orjson.dumps(request))


def _check_races(rocjitsu, target, request_path, symbol):
    config_path = request_path.with_suffix(".rocjitsu.json")
    config_path.write_bytes(_race_config(rocjitsu, target))
    completed = subprocess.run(
        [
            rocjitsu,
            # The daemon flushes the plugin summary after the HIP client exits.
            "--daemon",
            "--config",
            str(config_path),
            "--wait-checking=on",
            "--",
            sys.executable,
            "-m",
            "ptx_gym.evaluation.sanitizer_runner",
            "--run-request",
            str(request_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
    )
    return _race_report(completed, symbol)


def _race_report(completed, symbol):
    log = completed.stderr + "\n" + completed.stdout
    dispatched = any(
        "[rocjitsu] Kernel dispatch:" in line and f'symbol="{symbol}"' in line
        for line in log.splitlines()
    )
    clean_summary = (
        "ROCJITSU RACE DETECTION SUMMARY" in log
        and "No races detected." in log
        and "RACE kernel=" not in log
    )
    report = {
        "tool": "rocjitsu race",
        "lds_waw": True,
        "returncode": completed.returncode,
        "clean": completed.returncode == 0 and dispatched and clean_summary,
        "dispatched": dispatched,
    }
    if report["clean"]:
        return report

    races = islice(_RACE_BLOCK.finditer(log), MAX_REPORTED_ERRORS)
    diagnostics = [match.group() for match in races]
    report["error"] = "Race detected" if diagnostics else "Incomplete race check"
    report["diagnostics"] = diagnostics or log[-_LOG_TAIL_CHARS:]
    return report


def compile_and_check_amdgcn(payload, kernel_name, tuning_config):
    with tempfile.TemporaryDirectory(prefix="taic-rocjitsu-") as directory:
        hsaco_path = Path(directory) / "candidate.hsaco"
        result = compile_amdgcn(payload, hsaco_path=hsaco_path)
        if not result.compiles:
            return result, {}

        try:
            waitcheck, rocjitsu = rocjitsu_tools()
        except FileNotFoundError as exc:
            return result, {
                "tool": "rocjitsu",
                "available": False,
                "clean": False,
                "error": str(exc),
            }

        report = {"tool": "rocjitsu", "available": True, "clean": False}
        try:
            wait_report = _check_waits(waitcheck, hsaco_path, result.target)
            report["reports"] = [wait_report]
            if not wait_report["clean"]:
                report["error"] = wait_report["error"]
                return result, report

            (symbol,) = parse_amdgcn_kernel_names(payload.assembly)
            request_path = hsaco_path.with_suffix(".json")
            _write_race_request(request_path, kernel_name, payload, tuning_config)
            race_report = _check_races(rocjitsu, result.target, request_path, symbol)
            report["reports"].append(race_report)
            report["clean"] = race_report["clean"]
            if not race_report["clean"]:
                report["error"] = race_report["error"]
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            report["error"] = f"rocjitsu check failed: {exc}"
        return result, report
