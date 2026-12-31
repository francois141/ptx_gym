"""Helpers for AMDGCN assembly.

The ``.amdgpu_metadata`` block lists each kernel argument with its offset and
size in the kernarg segment.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class AMDGCNSignatureParameter:
    """One kernel argument from the AMDGCN ``.args`` metadata.

    ``argument_type`` is ``ptr`` for pointers and ``b<bits>`` for arguments passed
    by value. The metadata gives their size without specifying a numeric type.
    """

    name: str
    argument_type: str
    offset: int
    size: int
    value_kind: str
    address_space: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {key: value for key, value in asdict(self).items() if value is not None}


# Start of a kernel descriptor, for example ``.amdhsa_kernel relu_kernel``.
_AMDGCN_KERNEL_RE = re.compile(r"^\s*\.amdhsa_kernel\s+(?P<name>[\w.$]+)", re.MULTILINE)

# YAML metadata between ``.amdgpu_metadata`` and ``.end_amdgpu_metadata``.
_AMDGCN_METADATA_RE = re.compile(
    r"^\s*\.amdgpu_metadata\s*$"
    r"(?P<metadata>.*?)"
    r"^\s*\.end_amdgpu_metadata\s*$",
    re.DOTALL | re.MULTILINE,
)

# One ``.key: value`` entry, optionally starting a new list item with ``- ``.
_AMDGCN_METADATA_ENTRY_RE = re.compile(
    r"^\s*(?P<item>-\s+)?"
    r"(?P<key>\.\w+):\s*"
    r"(?P<value>.*?)\s*$"
)

_POINTER_VALUE_KINDS = frozenset({"global_buffer", "dynamic_shared_pointer"})


def parse_amdgcn_kernel_names(amdgcn: str) -> tuple[str, ...]:
    """Return the names of the kernels an AMDGCN module defines."""
    return tuple(match.group("name") for match in _AMDGCN_KERNEL_RE.finditer(amdgcn))


def _parse_kernel_arguments(metadata: str) -> list[dict[str, str]]:
    """Return the ``.args`` entries of the first kernel in the metadata."""
    lines = iter(metadata.splitlines())
    for line in lines:
        match = _AMDGCN_METADATA_ENTRY_RE.match(line)
        if match and match["key"] == ".args":
            args_column = match.start("key")
            break
    else:
        return []

    arguments = []
    for line in lines:
        if not line.strip():
            continue

        match = _AMDGCN_METADATA_ENTRY_RE.match(line)
        if match is None or match.start("key") <= args_column:
            break

        if match["item"]:
            arguments.append({})
        elif not arguments:
            raise ValueError(f"Unexpected AMDGCN argument metadata line: {line!r}")

        current_argument = arguments[-1]
        key = match["key"]
        value = match["value"].strip("'\"")
        current_argument[key] = value

    return arguments


def _parse_parameter(index, argument):
    try:
        offset = int(argument[".offset"])
        size = int(argument[".size"])
        value_kind = argument[".value_kind"]

    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"Could not parse AMDGCN kernel argument {index}: {argument}"
        ) from exc

    argument_type = "ptr" if value_kind in _POINTER_VALUE_KINDS else f"b{size * 8}"

    return AMDGCNSignatureParameter(
        name=argument.get(".name", f"arg{index}"),
        argument_type=argument_type,
        offset=offset,
        size=size,
        value_kind=value_kind,
        address_space=argument.get(".address_space"),
    )


def parse_amdgcn_signature(amdgcn: str) -> tuple[AMDGCNSignatureParameter, ...]:
    """Parse the ordered kernel arguments from AMDGCN kernel metadata."""
    match = _AMDGCN_METADATA_RE.search(amdgcn)
    if match is None:
        raise ValueError("Could not find an .amdgpu_metadata block.")

    arguments = _parse_kernel_arguments(match["metadata"])
    return tuple(_parse_parameter(index, arg) for index, arg in enumerate(arguments))
