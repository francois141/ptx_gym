"""Helpers for AMDGCN assembly, the AMD counterpart of PTX.

Triton's AMD backend lowers a kernel to AMDGCN assembly (the ``amdgcn`` stage)
and assembles it into an hsaco. The kernel ABI is not written in a prototype
as in PTX. It is described by the ``.amdgpu_metadata`` block at the end of the
module, which lists every kernel argument with its offset and size in the
kernarg segment.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class AMDGCNSignatureParameter:
    """One kernel argument from the AMDGCN ``.args`` metadata.

    ``ptx_type`` keeps the key name used for PTX signatures. It is ``ptr`` for
    a buffer argument and ``b<bits>`` for a by-value argument, whose metadata
    records a size but no integer or floating-point type.
    """

    name: str
    ptx_type: str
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
    r"^\s*\.amdgpu_metadata\s*$(?P<metadata>.*?)^\s*\.end_amdgpu_metadata\s*$",
    re.DOTALL | re.MULTILINE,
)

# One ``.key: value`` entry, optionally starting a new list item with ``- ``.
_AMDGCN_METADATA_ENTRY_RE = re.compile(
    r"^(?P<indent>\s*)(?P<item>-\s+)?(?P<key>\.\w+):\s*(?P<value>.*?)\s*$"
)

_POINTER_VALUE_KINDS = frozenset({"global_buffer", "dynamic_shared_pointer"})


def parse_amdgcn_kernel_names(amdgcn: str) -> tuple[str, ...]:
    """Return the names of the kernels an AMDGCN module defines."""
    return tuple(match.group("name") for match in _AMDGCN_KERNEL_RE.finditer(amdgcn))


def _parse_kernel_arguments(metadata: str) -> list[dict[str, str]]:
    """Return the ``.args`` entries of the first kernel in the metadata."""
    arguments: list[dict[str, str]] = []
    args_indent: int | None = None

    for line in metadata.splitlines():
        match = _AMDGCN_METADATA_ENTRY_RE.match(line)
        if match is None:
            if args_indent is not None and line.strip():
                break
            continue

        # Column of the key itself, after an optional ``- `` list marker.
        key_indent = len(match.group("indent")) + len(match.group("item") or "")
        key = match.group("key")

        if args_indent is None:
            if key == ".args":
                args_indent = key_indent
            continue

        # Argument entries are nested deeper than the ``.args`` key.
        if key_indent <= args_indent:
            break
        if match.group("item"):
            arguments.append({})
        if not arguments:
            raise ValueError(f"Unexpected AMDGCN argument metadata line: {line!r}")
        arguments[-1][key] = match.group("value").strip("'\"")

    return arguments


def parse_amdgcn_signature(amdgcn: str) -> tuple[AMDGCNSignatureParameter, ...]:
    """Parse the ordered kernel arguments from AMDGCN kernel metadata."""
    match = _AMDGCN_METADATA_RE.search(amdgcn)
    if match is None:
        raise ValueError("Could not find an .amdgpu_metadata block.")

    parameters: list[AMDGCNSignatureParameter] = []
    for index, argument in enumerate(_parse_kernel_arguments(match.group("metadata"))):
        try:
            offset = int(argument[".offset"])
            size = int(argument[".size"])
            value_kind = argument[".value_kind"]
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"Could not parse AMDGCN kernel argument {index}: {argument}"
            ) from exc

        parameters.append(
            AMDGCNSignatureParameter(
                name=argument.get(".name", f"arg{index}"),
                ptx_type="ptr"
                if value_kind in _POINTER_VALUE_KINDS
                else f"b{size * 8}",
                offset=offset,
                size=size,
                value_kind=value_kind,
                address_space=argument.get(".address_space"),
            )
        )

    return tuple(parameters)
