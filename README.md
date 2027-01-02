<p align="center">
  <img alt="PTX Gym logo" src="logo.png" width="200">
</p>

<p align="center">
  <strong>An environment for testing whether LLMs can compile Triton kernels directly to PTX on NVIDIA or AMDGCN on AMD.</strong>
</p>

<p align="center">
  <img alt="Status: research preview" src="https://img.shields.io/badge/status-research%20preview-orange">
  <img alt="Task: Triton to assembly" src="https://img.shields.io/badge/task-Triton%20%E2%86%92%20assembly-blue">
  <img alt="Hardware: NVIDIA and AMD GPUs" src="https://img.shields.io/badge/hardware-NVIDIA%20%7C%20AMD-76B900">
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

For NVIDIA GPUs, use the commands below. For AMD GPUs, follow the
[ROCm setup](#amd-gpus).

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

### AMD GPUs

PTX Gym uses Triton's HIP backend on AMD. The following setup targets an
Instinct MI350X (`gfx950`) with ROCm 7.2. Run these commands from a fresh
checkout with an active virtual environment. Install the patched Triton
from this repository after installing the ROCm build of PyTorch.

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/rocm7.2
uv pip uninstall triton-rocm
uv pip install numpy openai anthropic google-genai omegaconf orjson pytest tqdm
MAX_JOBS=64 uv pip install --no-deps -e . -v
```

Install `rj_waitcheck` and `rocjitsu` with the race plugin and GPU profiles.
PTX Gym looks for both executables on `PATH` and next to the Python interpreter.
If they are elsewhere, set the paths below before running the example.

```bash
export RJ_WAITCHECK=/path/to/rj_waitcheck
export ROCJITSU_RACECHECK=/path/to/rocjitsu
python quick_start.py
```

The AMD evaluator assembles the candidate with Triton's LLVM assembler and
links it into an HSACO with LLD. With sanitizer checks enabled, `rj_waitcheck`
checks memory waits in the binary. Then `rocjitsu` simulates the kernel to
check register and LDS races, including simultaneous writes to the same LDS
location. PTX Gym provides race profile mappings for `gfx942` and `gfx950`.

An incomplete check or a detected hazard stops evaluation before the native
GPU launch. Inspect `sanitizer_report` for details. The `counter_parity`
findings are advisory. These checks do not establish general memory safety.
Set `enable_sanitizer=False` to skip both checks. Nsight Compute runs only on NVIDIA.

## Overview

Triton normally lowers a kernel through TTIR, TTGIR and LLVM IR to produce
target assembly. In PTX Gym, a model can supply its own PTX or AMDGCN module
at the final assembly stage while keeping Triton's launch interface.

PTX Gym checks correctness and measures performance in five steps.

1. **Fixes the compilation contract** `(c, I, h)`:
   - `c`: compile-time values (`tl.constexpr` values, shapes, strides),
   - `I`: runtime launch interface (grid, threads per CTA, argument ABI),
   - `h`: target GPU (for example `sm_89`, `sm_90a`, `sm_100a`, `gfx950`).

   Each baseline is autotuned on the target GPU first. The best configuration
   found is then used for every comparison.
2. **Exposes** the Triton source, constexpr values and kernel argument signature.
3. **Accepts** a candidate assembly module and its thread block dimensions.
4. **Assembles, sanitizes, tests and benchmarks** the candidate.
   It uses the same Triton launcher, so the grid, the argument passing, and
   the launch path are identical to the Triton reference.
5. **Returns** a structured, JSON-serializable result. An agent can use this
   result to improve its next candidate.

A candidate **passes** when it assembles for the target, passes the memory
and race checks, and gives the same outputs as the Triton reference within
tolerance on randomized inputs. Its score is `speedup_vs_triton`, the Triton
p50 latency divided by the candidate's p50 latency.

PTX Gym accepts assembly from any model or compiler.

### Environment variables

| Variable | Needed for |
| --- | --- |
| `PTX_MEMORY_SANITIZER` | NVIDIA Compute Sanitizer executable. Required when sanitizer checks are enabled on NVIDIA. |
| `NCU_PATH` | Nsight Compute executable for profiling on NVIDIA. |
| `RJ_WAITCHECK` | Optional path to the AMD wait checker. |
| `ROCJITSU_RACECHECK` | Optional path to the AMD race simulator. |

## Quick start

The script below walks through the whole workflow: pick a kernel, read what a
model needs to write assembly for it, submit a candidate, and read the verdict. Run
it after setting the [environment variables](#environment-variables).

```python
from ptx_gym import (
    Payload,
    TritonPTXCandidateEvaluator,
    dump_kernel_assembly,
    evaluate_candidate,
    get_kernel_data,
    list_kernels,
    resolve_kernel,
)
from ptx_gym.helpers.triton import dump_kernel_ptx as dump_operator_ptx

KERNEL_ID = "ReLUFloat16Kernel"

# 1. List the kernels. Any of these names can be used as a kernel_id.
print(list_kernels())

# 2. Get the compilation contract for the kernel. The first call
#    autotunes the Triton baseline and caches it for the rest of the process,
#    so get_kernel_data, dump_kernel_assembly, and evaluate_candidate all agree on
#    the same launch configuration.
data = get_kernel_data(KERNEL_ID)
print(data["source"])            # Triton source of the kernel
print(data["system"])            # Backend, assembly format, GPU target and warp size
warp_size = data["system"]["warp_size"]
threads_per_block = data["num_warps"] * warp_size
print(data["constexpr_values"])  # constexpr values baked into the kernel
print(data["signature"])         # [{"name": .., "argument_type": ..}, ...]

# 3. Check the setup with Triton's own assembly, then try your model's candidate.
assembly = dump_kernel_assembly(KERNEL_ID)
result = evaluate_candidate(
    KERNEL_ID,
    {"assembly": assembly, "num_threads_x": threads_per_block},
)

# 4. Read the verdict. The result is a plain JSON dict.
print(result["passed"], result["message"])
if result["passed"]:
    print(f"{result['p50']:.4f} ms vs {result['triton_p50']:.4f} ms Triton (p50), "
          f"{result['speedup_vs_triton']:.3f}x speedup")

# 5. Optional: build the evaluator yourself to choose which checks run.
#    It autotunes its own baseline, whose configuration can differ from the
#    one above, so use the assembly and launch dimensions from evaluator.operator.
evaluator = TritonPTXCandidateEvaluator(
    resolve_kernel(KERNEL_ID),
    enable_sanitizer=True,    # Compute Sanitizer on NVIDIA, rocjitsu on AMD
    enable_ncu_report=True,   # Nsight Compute profile for passing candidates
)
operator = evaluator.operator
result = evaluator.evaluate(
    Payload(assembly=dump_operator_ptx(operator), threads_x=operator.num_warps * warp_size)
)
print(result.passed, result.speedup_vs_triton, result.message)
print(result.to_json())
```

A few rules apply to every candidate:

- `assembly` contains the full PTX or AMDGCN module. Its arguments must match
  `data["signature"]`. On AMD, keep the `.amdhsa_kernel` descriptor and the
  `.amdgpu_metadata` block. The `.args` list gives the offset and size of each
  argument in the kernel argument segment.
- Use `data["system"]["warp_size"]` to convert warps to threads. An NVIDIA
  warp has 32 threads. A wavefront on `gfx950` has 64.
- `threads_x`, `threads_y`, and `threads_z` set the CTA dimensions, at most
  1024 threads in total. If the PTX declares `.reqntid` or `.maxntid`, these
  values must agree with it. In dicts, `num_threads_x`, `num_threads_y`, and
  `num_threads_z` are accepted as aliases.
- Autotuning picks among configurations that often tie, so a new process may
  choose a different one. Take the kernel data, the reference assembly, and the
  evaluation from the same process.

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
