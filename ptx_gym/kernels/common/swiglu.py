import torch
import triton
import triton.language as tl
from torch.nn import functional
from ptx_gym.kernels.base import TritonAssemblyKernel
from ptx_gym.kernels.common.float8 import Float8KernelMixin


class SwiGLUFloat16Kernel(TritonAssemblyKernel):
    tuning_options = {
        "block_size": (32, 64, 128, 256, 512, 1024, 2048),
        "num_warps": (4, 8, 16),
    }

    def __init__(self, *, assembly=None):
        self.size = 4096
        self.batch_size = 256
        self.block_size = 4096
        self.num_warps = 8
        self.init_compiled_kernels(assembly=assembly)

    @staticmethod
    def kernel(gate_ptr, value_ptr, output_ptr, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(axis=0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        gate = tl.load(gate_ptr + offsets)
        value = tl.load(value_ptr + offsets)
        gate = gate.to(tl.float32)
        value = value.to(tl.float32)
        tl.store(output_ptr + offsets, gate / (1.0 + tl.exp(-gate)) * value)

    def get_random_input(self, fixed: bool = False):
        return (
            torch.rand(
                (self.batch_size, self.size), device="cuda", dtype=torch.float16
            ),
            torch.rand(
                (self.batch_size, self.size), device="cuda", dtype=torch.float16
            ),
        )

    def get_shape_information(self) -> str:
        return (
            f"- gate_ptr: float16 tensor with shape ({self.batch_size}, {self.size})\n"
            f"- value_ptr: float16 tensor with shape ({self.batch_size}, {self.size})\n"
            f"- output_ptr: float16 tensor with shape ({self.batch_size}, {self.size})"
        )

    def forward_triton(self, inputs, use_candidate=False):
        gate, value = inputs
        output = torch.empty_like(gate)
        launch_kernel = (
            self.compiled_candidate if use_candidate else self.compiled_kernel
        )
        launch_kwargs = (
            self.candidate_launch_kwargs()
            if use_candidate
            else {"num_warps": self.num_warps}
        )
        kernel = launch_kernel[(triton.cdiv(gate.numel(), self.block_size),)](
            gate, value, output, BLOCK_SIZE=self.block_size, **launch_kwargs
        )
        return output, kernel

    def forward_torch(self, inputs):
        gate, value = inputs
        return functional.silu(gate) * value


class SwiGLUFloat8Kernel(Float8KernelMixin, SwiGLUFloat16Kernel):
    autotune_tolerance = 1e-2
    verification_tolerance = 1e-2

    def get_random_input(self, fixed: bool = False):
        return self.float8_inputs(super().get_random_input(fixed), 2)

    def get_shape_information(self) -> str:
        return super().get_shape_information().replace("float16", "float8_e4m3fn", 2)

    def forward_triton(self, inputs, use_candidate=False):
        gate, value = inputs
        output = torch.empty_like(gate, dtype=torch.float16)
        launch_kernel = (
            self.compiled_candidate if use_candidate else self.compiled_kernel
        )
        launch_kwargs = (
            self.candidate_launch_kwargs()
            if use_candidate
            else {"num_warps": self.num_warps}
        )
        kernel = launch_kernel[(triton.cdiv(gate.numel(), self.block_size),)](
            gate, value, output, BLOCK_SIZE=self.block_size, **launch_kwargs
        )
        return output, kernel

    def forward_torch(self, inputs):
        gate, value = self.float32_inputs(inputs)
        return (functional.silu(gate) * value).to(torch.float16)
