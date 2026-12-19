"""Assemble AMDGCN assembly into an hsaco with Triton's own assembler.

This is the AMD counterpart of running ``ptxas`` on a PTX candidate. It uses
the LLVM assembler and LLD linker built into Triton, which are the ones
``make_hsaco`` runs when the assembly is injected, so a candidate accepted here
is assembled the same way at launch time.

The module is run as a script in a subprocess. LLVM writes diagnostics to
stderr, so a subprocess lets the caller capture them, and it keeps a crash in
the assembler from taking down the evaluator.
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

LOGGER = logging.getLogger(__name__)


def assemble_amdgcn(assembly: str, arch: str) -> bytes:
    """Return the linked hsaco for ``assembly`` targeting ``arch`` (e.g. gfx950)."""
    from triton._C.libtriton import amd, llvm

    # Triton registers the LLVM targets while lowering to LLVM IR, which this
    # standalone path skips.
    llvm.init_targets()
    relocatable = amd.assemble_amdgcn(assembly, arch, "")
    with tempfile.TemporaryDirectory(prefix="triton-amdgcn-") as temp_dir:
        object_path = Path(temp_dir) / "kernel.o"
        hsaco_path = Path(temp_dir) / "kernel.hsaco"
        object_path.write_bytes(relocatable)
        amd.link_hsaco(str(object_path), str(hsaco_path))
        return hsaco_path.read_bytes()


def _main() -> int:
    if len(sys.argv) != 4:
        LOGGER.error(
            "usage: python -m ptx_gym.evaluation.amd_assembler "
            "<kernel.amdgcn> <kernel.hsaco> <arch>"
        )
        return 2

    assembly_path, hsaco_path, arch = sys.argv[1:]
    assembly = Path(assembly_path).read_text(encoding="utf-8")
    try:
        hsaco = assemble_amdgcn(assembly, arch)
    except RuntimeError as exc:
        LOGGER.error("%s", exc)
        return 1

    Path(hsaco_path).write_bytes(hsaco)
    print(f"Assembled {len(hsaco)} bytes for {arch}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
