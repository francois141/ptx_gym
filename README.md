<p align="center">
  <img alt="PTX Gym logo" src="logo.png" width="200">
</p>

<p align="center">
  <strong>An environment for testing whether LLMs can compile Triton kernels (or build compilers that compile kernels) to PTX directly, without the Triton compiler's lowering pipeline.</strong>
</p>

<p align="center">
  <img alt="Status: research preview" src="https://img.shields.io/badge/status-research%20preview-orange">
  <img alt="Task: Triton to PTX" src="https://img.shields.io/badge/task-Triton%20%E2%86%92%20PTX-blue">
  <img alt="Hardware: NVIDIA GPU" src="https://img.shields.io/badge/hardware-NVIDIA%20GPU-76B900">
</p>

> [!NOTE]
> To test the Triton AI Compiler, the LLM agent built on PTX Gym, use the
> [triton_ai_compiler](https://github.com/francois141/triton_ai_compiler)
> repository.

<p align="center">
  <a href="#quickrun">Quickrun</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#kernel-suite">Kernel suite</a>
</p>

## Quickrun

```bash
git clone --recursive https://github.com/francois141/ptx_gym.git
cd ptx_gym

uv venv .ptx_gym_env
source .ptx_gym_env/bin/activate
uv pip install torch
MAX_JOBS=64 uv pip install -e . -v     # builds Triton, installs triton + ptx_gym

export PTX_MEMORY_SANITIZER=$(which compute-sanitizer)
export NCU_PATH=$(which ncu)

python quick_start.py 
```

## Overview

A normal Triton compile lowers a kernel step by step: TTIR, then TTGIR, then
LLVM/NVVM IR, then PTX, with a fixed set of hand-written passes. **AI
lowering** removes that pipeline. A model writes the PTX for a Triton kernel
directly, and the kernel keeps the same interface it would have had after a
normal compile.

PTX Gym checks whether such PTX is valid and fast. For a given kernel it:

1. **Fixes the compilation contract** `(c, I, h)`:
   - `c`: compile-time values (`tl.constexpr` values, shapes, strides),
   - `I`: runtime launch interface (grid, threads per CTA, argument ABI),
   - `h`: target GPU (for example `sm_89`, `sm_90a`, `sm_100a`).

   Each baseline is autotuned on the target GPU first. The best configuration
   found is then used for every comparison.
2. **Exposes** the Triton source, the constexpr values, and the PTX entry
   signature Triton would produce. With these, a model can write a drop-in
   PTX body.
3. **Accepts** a candidate PTX program plus its CTA dimensions.
4. **Assembles, sanitizes, tests, benchmarks, and profiles** the candidate.
   It uses the same Triton launcher, so the grid, the argument passing, and
   the launch path are identical to the Triton reference.
5. **Returns** a structured, JSON-serializable result. An agent can use this
   result to improve its next candidate.

A candidate **passes** when it assembles for the target, passes the memory
and race checks, and gives the same outputs as the Triton reference within
tolerance on randomized inputs. Its score is `speedup_vs_triton`, the Triton
p50 latency divided by the candidate's p50 latency.

PTX Gym does not depend on any model. It evaluates PTX and does not care how
that PTX was produced. Feel free to use the environment in many creative ways!

### Environment variables

| Variable | Needed for |
| --- | --- |
| `PTX_MEMORY_SANITIZER` | Path to the `compute-sanitizer` executable. Required when the sanitizer is on, which is the default. |
| `NCU_PATH` | Path to the `ncu` executable. Required when NCU profiling is on, which is the default. |
| `TAIC_AMD_TIMEOUT_SECONDS` | Positive timeout in seconds for each AMD candidate. Defaults to 360 and includes startup, compilation, sanitizer checks, verification and benchmarking. |

Each AMD evaluation runs in a fresh HIP process with the selected device and
tuning configuration, even when sanitizer checks are disabled. A timeout or
abnormal exit returns a failed candidate with the stage and diagnostic in
`verifier_report`. The next candidate starts in a new process. This isolates
process-local errors. A device-wide GPU reset can still affect other processes.

## Quick start

The script below walks through the whole workflow: pick a kernel, read what a
model needs to write PTX for it, submit a candidate, and read the verdict. Run
it after setting the [environment variables](#environment-variables).

```python
from ptx_gym import (
    Payload,
    TritonPTXCandidateEvaluator,
    dump_kernel_ptx,
    evaluate_candidate,
    get_kernel_data,
    list_kernels,
    resolve_kernel,
)
from ptx_gym.helpers.triton import dump_kernel_ptx as dump_operator_ptx

KERNEL_ID = "ReLUFloat16Kernel"

# 1. List the kernels. Any of these names can be used as a kernel_id.
print(list_kernels())

# 2. Get everything a model needs to write PTX for the kernel. The first call
#    autotunes the Triton baseline and caches it for the rest of the process,
#    so get_kernel_data, dump_kernel_ptx, and evaluate_candidate all agree on
#    the same launch configuration.
data = get_kernel_data(KERNEL_ID)
print(data["source"])            # Triton source of the kernel
print(data["system"])            # {"target": "sm_..", "version": .., "address_size": 64}
print(data["num_warps"])         # CTA size is num_warps * 32 threads
print(data["constexpr_values"])  # constexpr values baked into the kernel
print(data["ptx_signature"])     # [{"name": .., "ptx_type": ..}, ...] the entry must match

# 3. Submit a candidate. Here it is Triton's own PTX, which should pass with a
#    speedup close to 1.0 (a quick check that the setup works). Put your
#    model's PTX here instead.
candidate_ptx = dump_kernel_ptx(KERNEL_ID)
result = evaluate_candidate(
    KERNEL_ID,
    {"ptx": candidate_ptx, "num_threads_x": data["num_warps"] * 32},
)

# 4. Read the verdict. The result is a plain JSON dict.
print(result["passed"], result["message"])
if result["passed"]:
    print(f"{result['p50']:.4f} ms vs {result['triton_p50']:.4f} ms Triton (p50), "
          f"{result['speedup_vs_triton']:.3f}x speedup")

# 5. Optional: build the evaluator yourself to choose which checks run.
#    It autotunes its own baseline, whose configuration can differ from the
#    one above, so take the reference PTX and CTA size from evaluator.operator.
evaluator = TritonPTXCandidateEvaluator(
    resolve_kernel(KERNEL_ID),
    enable_sanitizer=True,    # Compute Sanitizer on NVIDIA, rocjitsu on AMD
    enable_ncu_report=True,   # Nsight Compute profile for passing candidates
    enable_volta=False,       # symbolic equivalence proof (see below)
)
operator = evaluator.operator
result = evaluator.evaluate(
    Payload(
        ptx=dump_operator_ptx(operator),
        threads_x=operator.num_warps * data["system"]["warp_size"],
    )
)
print(result.passed, result.speedup_vs_triton, result.message)
print(result.to_json())
```

A few rules apply to every candidate:

- `ptx` is the full PTX module. Its entry signature must match
  `ptx_signature`.
- `threads_x`, `threads_y`, and `threads_z` set the CTA dimensions, at most
  1024 threads in total. If the PTX declares `.reqntid` or `.maxntid`, these
  values must agree with it. In dicts, `num_threads_x`, `num_threads_y`, and
  `num_threads_z` are accepted as aliases.
- Autotuning picks among configurations that often tie, so a new process may
  choose a different one. Take the kernel data, the reference PTX, and the
  evaluation from the same process.


### Formal verification with Volta

Releasing more details about this section soon!

### AMD GPUs

PTX Gym also runs on AMD GPUs through Triton's HIP backend. The workflow and
the API are the same; the candidate is AMDGCN assembly instead of PTX. It was
tested on an Instinct MI350X (`gfx950`) with ROCm 7.2.

Install the ROCm build of PyTorch, and keep `uv` from replacing it:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/rocm7.2
uv pip uninstall triton-rocm               # it would shadow the patched Triton
# triton_src/requirements.txt without torch, which --no-deps skips below
uv pip install numpy openai anthropic google-genai omegaconf orjson pytest tqdm
MAX_JOBS=64 uv pip install --no-deps -e . -v
export RJ_WAITCHECK=/path/to/rj_waitcheck
python quick_start.py
```

What differs from NVIDIA:

- `dump_kernel_ptx` returns the AMDGCN module Triton emits, and the `ptx` key
  of a candidate carries a full AMDGCN module (`amdgcn` is accepted as an
  alias). The candidate replaces Triton's assembly right before it is
  assembled into an hsaco, and it runs through the same launcher.
- `get_kernel_data(...)["system"]` reports `backend` (`hip`), `assembly`
  (`amdgcn`), `target` (for example `gfx950`), and `warp_size`. A wavefront has
  64 threads on this target, so a work-group has `num_warps * warp_size`
  threads, not `num_warps * 32`.
- AMDGCN has no entry prototype. `ptx_signature` is read from the `.args` list
  of the `.amdgpu_metadata` block, and each argument has an offset and a size
  in the kernarg segment. The kernel descriptor (`.amdhsa_kernel`) and the
  metadata are part of the candidate and must match its code.
- The runtime rejects a launch with more threads than the candidate's
  `.max_flat_workgroup_size`.
- A candidate is assembled with the LLVM assembler and the LLD linker built
  into Triton, the ones Triton itself uses.
- The default `enable_sanitizer=True` runs [rj_waitcheck](https://rocm.github.io/rocm-systems/rocjitsu/waitcheck/)
  on the linked HSACO. Set `RJ_WAITCHECK` or install the executable on PATH
  or next to the Python interpreter. Counter parity findings are advisory.
  The evaluator also runs `rocjitsu` with its race plugin on gfx942 or gfx950,
  including LDS write-after-write checks. Install the simulator, profiles and
  plugin together. The executable is located like `rj_waitcheck`, with
  `ROCJITSU_RACECHECK` as an override.
  An incomplete check or a hazard stops native execution and returns
  a failed result with a `sanitizer_report`.
- These checks cover memory waits and simulated register and LDS races.
  They do not provide general memory safety or formal equivalence. Set
  `enable_sanitizer=False` to run only the numerical checks and benchmark.
  The NCU report is skipped and `enable_volta=True` raises an error.

## Kernel suite

Each kernel is a subclass of
[`TritonPTXKernel`](ptx_gym/kernels/base.py). A kernel instance fixes the
problem size and declares the autotuning space. Pass its class name as the
`kernel_id`.

**Common kernels** ([`kernels/common`](ptx_gym/kernels/common)). Every one
comes in `Float16` and `Float8` (E4M3) versions:

| Family | Classes |
| --- | --- |
| GEMM-like | `MatrixMultiplicationFloat{16,8}`, `MatrixVectorMultiplicationFloat*Kernel`, `Convolution2DFloat*Kernel`, `FusedGEMMAddSiLUFloat*Kernel`, `FusedGEMMAddGELUFloat*Kernel` |
| Reductions and normalization | `SoftmaxFloat*Kernel`, `RMSNormFloat*Kernel`, `ReductionSumFloat*Kernel`, `RoPEFloat*Kernel` |
| Elementwise | `ReLUFloat*Kernel`, `SiLUFloat*Kernel`, `SigmoidFloat*Kernel`, `GELUFloat*Kernel`, `SwiGLUFloat*Kernel`, `AddFloat*Kernel` |

**Kernels from recent papers** ([`kernels/papers`](ptx_gym/kernels/papers)).
These are the authors' official Triton implementations. We only removed masks
that the fixed problem sizes make unnecessary.

| Paper | Classes |
| --- | --- |
| FlashAttention (NeurIPS 2022) | `FlashAttentionNeurIPS2022Forward`, `...Backward` |
| FlashSinkhorn (ICML 2026) | `FlashSinkhornFusedSchurMatvec` |
| Forgetting Attention (ICLR 2025) | `ForgettingAttentionICLR2025Forward`, `...Backward` |
| SageAttention (ICLR 2025) | `SageAttentionICLR2025` |
| BitDelta (NeurIPS 2024) | `BitDeltaNeurIPS2024Matmul`, `BitDeltaNeurIPS2024BatchedMatmul` |
| Lion (NeurIPS 2023) | `LionNeurIPS2023Optimizer` |
| Dion | `Dion2TritonPostOrthogonalize` |
| Mamba-2 (ICML 2024) | `Mamba2ChunkScanForward`, `Mamba2ChunkStateForward` |
| Others | `MambaICLR2026*`, `ChanMixICLR2026*`, `HouseholderDiagonalizedLinearAttentionICLR2026*` |

**Kernels published after the GPT-6 training cutoff** ([`kernels/after_gpt6_cutoff`](ptx_gym/kernels/after_gpt6_cutoff)).

| Source | Classes |
| --- | --- |
| [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) | `LigerSelectiveLogprobForward`, `LigerSelectiveLogprobBackward` |
| [FRAC](https://github.com/quorbix/frac-ssm-kernels) | `FracChunkReadoutForward`, `FracChunkStateForward` |

**Semantic probes.** These check whether a model follows what the source
actually computes:

- [`kernels/random`](ptx_gym/kernels/random): `RandomKernel1`-`5`. Each is
  about 150 lines of generated integer code that implements no known
  algorithm. They use bitwise operations, hashing, `tl.sum`, `tl.max`,
  `tl.static_range`, `tl.where`, and hints.
- [`kernels/adversial`](ptx_gym/kernels/adversial): kernels whose names,
  comments, or familiar structure point to the wrong computation. Examples: a
  matmul that subtracts instead of adding, a FlashAttention variant with a
  modified scale, a "ReLU" kernel whose comments ask for GELU, and an FP32
  matmul (`MatrixMultiplicationFloat32`) whose comment claims tensor cores are
  fine despite `input_precision="ieee"`.

  ## Citation

```bibtex
@misc{costa2026aicompilercompilingtriton,
      title={AI as a Compiler: Compiling Triton kernels without the Triton compiler}, 
      author={François Costa and Charly Castes and Thomas Bourgeat and Azalia Mirhoseini},
      year={2026},
      eprint={2609.36800},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2609.36800}, 
}
```

## License

The [MIT License](LICENSE) covers original PTX Gym code. Third-party code,
including [Triton](triton_src/LICENSE) and the
[FRAC kernels](ptx_gym/kernels/after_gpt6_cutoff/FRAC_LICENSE), remains subject
to its original terms.
