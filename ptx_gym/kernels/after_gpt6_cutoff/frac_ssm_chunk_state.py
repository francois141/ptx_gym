# FRAC forward kernel, Apache-2.0 (see FRAC_LICENSE).
# https://github.com/quorbix/frac-ssm-kernels/blob/899989e10ec5d3ef27ff2750609dcb575a85c857/frac_ssm/ops/triton/chunk_state.py

from typing import ClassVar

import torch
import triton
import triton.language as tl
from ptx_gym.kernels.base import TritonPTXKernel


class FracChunkStateForward(TritonPTXKernel):
    """Accumulate each chunk's writes after decay to the end of that chunk."""

    # The scan folds the head index into the batch dimension.
    batch_size, sequence_length = 16, 8192
    chunk_size, head_dim, num_modes = 128, 128, 16
    verification_tolerance = 1e-2
    tuning_options: ClassVar[dict[str, tuple[int, ...]]] = {
        "block_size_r": (32, 64, 128, 256),
        "block_size_k": (16, 32, 64, 256),
        "num_warps": (2, 4, 8),
        "num_stages": (2, 3, 4),
    }

    def __init__(self, *, ptx=None):
        self.block_size_r, self.block_size_k = 64, 32
        self.num_warps, self.num_stages = 4, 3
        self.init_compiled_kernels(ptx=ptx)

    @staticmethod
    def kernel(
        u_ptr,
        kappa_ptr,
        log_cum_rho_ptr,
        state_ptr,
        u_stride_batch: tl.constexpr,
        u_stride_chunk: tl.constexpr,
        u_stride_chunk_size: tl.constexpr,
        u_stride_r: tl.constexpr,
        kappa_stride_batch: tl.constexpr,
        kappa_stride_chunk: tl.constexpr,
        kappa_stride_chunk_size: tl.constexpr,
        kappa_stride_m: tl.constexpr,
        log_cum_rho_stride_batch: tl.constexpr,
        log_cum_rho_stride_chunk: tl.constexpr,
        log_cum_rho_stride_chunk_size: tl.constexpr,
        log_cum_rho_stride_m: tl.constexpr,
        state_stride_batch: tl.constexpr,
        state_stride_chunk: tl.constexpr,
        state_stride_r: tl.constexpr,
        state_stride_m: tl.constexpr,
        L: tl.constexpr,
        R: tl.constexpr,
        chunk_size: tl.constexpr,
        M: tl.constexpr,
        M_BLOCK: tl.constexpr,
        BLOCK_SIZE_R: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
    ):
        pid_b = tl.program_id(axis=1)
        pid_c = tl.program_id(axis=2)
        pid_r = tl.program_id(axis=0)
        pid_b_i64 = pid_b.to(tl.int64)
        pid_c_i64 = pid_c.to(tl.int64)

        u_ptr += pid_b_i64 * u_stride_batch + pid_c_i64 * u_stride_chunk 
        kappa_ptr += pid_b_i64 * kappa_stride_batch + pid_c_i64 * kappa_stride_chunk
        log_cum_rho_ptr += pid_b_i64 * log_cum_rho_stride_batch + pid_c_i64 * log_cum_rho_stride_chunk
        state_ptr += pid_b_i64 * state_stride_batch + pid_c_i64 * state_stride_chunk


        offset_m = tl.arange(0, M_BLOCK)
        offset_c = tl.arange(0, BLOCK_SIZE_K)
        r_ids = pid_r * BLOCK_SIZE_R + tl.arange(0, BLOCK_SIZE_R)

        lcr_end = tl.load(
            log_cum_rho_ptr
            + (chunk_size - 1) * log_cum_rho_stride_chunk_size
            + offset_m[None, :] * log_cum_rho_stride_m
        ).to(tl.float32)
        acc = tl.zeros((BLOCK_SIZE_R, M_BLOCK), dtype=tl.float32)
        for i in tl.range(0, chunk_size, BLOCK_SIZE_K):
            offset_c_i = i + offset_c
            decay = tl.load(
                log_cum_rho_ptr
                + offset_c_i[:, None] * log_cum_rho_stride_chunk_size
                + offset_m[None, :] * log_cum_rho_stride_m
            ).to(tl.float32)

            decay_to_end = tl.exp(lcr_end-decay) # (BLOCK_SIZE_K, M)

            kappa = tl.load(
                kappa_ptr
                + offset_c_i[:, None] * kappa_stride_chunk_size
                + offset_m[None, :] * kappa_stride_m
            )

            scale = kappa * decay_to_end # (BLOCK_SIZE_K, M) - both float32

            u = tl.load(
                u_ptr
                + r_ids[:, None] * u_stride_r
                + offset_c_i[None, :] * u_stride_chunk_size
            )

            acc = tl.dot(u, scale.to(u.dtype), acc)
        tl.store(
            state_ptr
            + r_ids[:, None] * state_stride_r
            + offset_m[None, :] * state_stride_m,
            acc.to(state_ptr.dtype.element_ty),
        )

    @property
    def num_chunks(self):
        return self.sequence_length // self.chunk_size

    def get_random_input(self, fixed: bool = False):
        del fixed
        device = "cuda" if torch.cuda.is_available() else "cpu"
        b, length = self.batch_size, self.sequence_length
        u = torch.randn(b, length, self.head_dim, device=device, dtype=torch.bfloat16)
        coeff = torch.randn(b, length, self.num_modes, device=device, dtype=u.dtype)
        # Different modes forget at different rates. Reset the prefix sum at
        # each chunk boundary, as in the preceding FRAC chunk_cumsum kernel.
        rates = torch.logspace(
            0, -4, self.num_modes, device=device, dtype=torch.float32
        )
        dt = torch.rand(
            b, self.num_chunks, self.chunk_size, 1, device=device, dtype=torch.float32
        )
        log_cum_rho = (-dt * rates).cumsum(dim=2).flatten(1, 2)
        return u * 0.25, coeff * 0.25, log_cum_rho

    def get_shape_information(self) -> str:
        b, length, n = self.batch_size, self.sequence_length, self.num_chunks
        r, m = self.head_dim, self.num_modes
        return (
            f"- u_ptr: bfloat16 tensor with shape ({b}, {length}, {r})\n"
            f"- kappa_ptr: bfloat16 tensor with shape ({b}, {length}, {m})\n"
            f"- log_cum_rho_ptr: float32 tensor with shape ({b}, {length}, {m})\n"
            f"- state_ptr: float32 tensor with shape ({b}, {n}, {r}, {m})"
        )

    def forward_triton(self, inputs, ptx=False):
        u, kappa, log_cum_rho = inputs
        chunk_size = self.chunk_size
        b, length = self.batch_size, self.sequence_length
        r, m = self.head_dim, self.num_modes
        assert length % chunk_size == 0, "Sequence must contain only full chunks"
        assert chunk_size % self.block_size_k == 0, "Incomplete K tile"
        assert r % self.block_size_r == 0, "Incomplete channel tile"
        assert m == max(16, triton.next_power_of_2(m)), "Mode padding is unsupported"
        assert u.shape == (b, length, r), f"Unexpected u shape: {u.shape}"
        assert kappa.shape == (b, length, m), f"Unexpected kappa shape: {kappa.shape}"
        assert log_cum_rho.shape == kappa.shape, "log_cum_rho must match kappa"

        states = torch.empty(
            self.batch_size,
            self.num_chunks,
            self.head_dim,
            self.num_modes,
            device=u.device,
            dtype=torch.float32,
        )
        grid = (
            triton.cdiv(self.head_dim, self.block_size_r),
            self.batch_size,
            self.num_chunks,
        )
        launch = self.compiled_kernel_ptx if ptx else self.compiled_kernel
        kwargs = (
            self.ptx_launch_kwargs(num_stages=self.num_stages)
            if ptx
            else {"num_warps": self.num_warps, "num_stages": self.num_stages}
        )
        kernel = launch[grid](
            u, kappa, log_cum_rho, states,
            u.stride(0), chunk_size * u.stride(1), u.stride(1), u.stride(2),
            kappa.stride(0),
            chunk_size * kappa.stride(1),
            kappa.stride(1),
            kappa.stride(2),
            log_cum_rho.stride(0),
            chunk_size * log_cum_rho.stride(1),
            log_cum_rho.stride(1),
            log_cum_rho.stride(2),
            *states.stride(),
            self.sequence_length, self.head_dim, chunk_size, self.num_modes,
            self.num_modes,
            BLOCK_SIZE_R=self.block_size_r,
            BLOCK_SIZE_K=self.block_size_k,
            **kwargs,
        )
        return states, kernel

    def forward_torch(self, inputs):
        u, kappa, log_cum_rho = inputs
        chunks = (self.num_chunks, self.chunk_size)
        lcr = log_cum_rho.unflatten(1, chunks)
        decay = (lcr[:, :, -1:, :] - lcr).exp()
        scale = (kappa.unflatten(1, chunks).float() * decay).to(u.dtype)
        return u.unflatten(1, chunks).float().transpose(-1, -2) @ scale.float()
