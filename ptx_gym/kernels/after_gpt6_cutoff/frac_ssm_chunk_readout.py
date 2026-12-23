# FRAC forward kernel, Apache-2.0 (see FRAC_LICENSE).
# https://github.com/quorbix/frac-ssm-kernels/blob/899989e10ec5d3ef27ff2750609dcb575a85c857/frac_ssm/ops/triton/chunk_readout.py

from typing import ClassVar

import torch
import triton
import triton.language as tl
from ptx_gym.kernels.base import TritonPTXKernel

if hasattr(tl, "make_tensor_descriptor"):
    _make_tensor_descriptor = tl.make_tensor_descriptor
elif hasattr(tl, "_experimental_make_tensor_descriptor"):
    _make_tensor_descriptor = tl._experimental_make_tensor_descriptor
else:
    _make_tensor_descriptor = None


def _supports_tma(device):
    return (
        _make_tensor_descriptor is not None
        and hasattr(triton, "set_allocator")
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 9
    )


class FracChunkReadoutForward(TritonPTXKernel):
    """Combine the incoming state and causal within-chunk contributions."""

    # The scan folds the head index into the batch dimension.
    batch_size, sequence_length = 16, 8192
    chunk_size, head_dim, num_modes = 128, 128, 16
    verification_tolerance = 1e-2
    tuning_options: ClassVar[dict[str, tuple[int, ...]]] = {
        "block_size_m": (32, 64, 128, 256),
        "block_size_n": (32, 64, 128, 256),
        "block_size_k": (16, 32, 64, 128, 256),
        "num_warps": (2, 4, 8),
        "num_stages": (2, 3, 4),
    }

    def __init__(self, *, ptx=None):
        self.block_size_m, self.block_size_n, self.block_size_k = 64, 64, 32
        self.num_warps, self.num_stages = 4, 3
        self.init_compiled_kernels(ptx=ptx)

    @staticmethod
    def kernel(
        u_ptr,
        c_ptr,
        states_acc_ptr,
        W_ptr,
        log_cum_rho_ptr,
        h_ptr,
        stride_u_b: tl.constexpr,
        stride_u_c: tl.constexpr,
        stride_u_t: tl.constexpr,
        stride_u_r: tl.constexpr,
        stride_c_b: tl.constexpr,
        stride_c_c: tl.constexpr,
        stride_c_t: tl.constexpr,
        stride_c_m: tl.constexpr,
        stride_sa_b: tl.constexpr,
        stride_sa_c: tl.constexpr,
        stride_sa_r: tl.constexpr,
        stride_sa_m: tl.constexpr,
        stride_W_b: tl.constexpr,
        stride_W_c: tl.constexpr,
        stride_W_t: tl.constexpr,
        stride_W_k: tl.constexpr,
        stride_lcr_b: tl.constexpr,
        stride_lcr_c: tl.constexpr,
        stride_lcr_t: tl.constexpr,
        stride_lcr_m: tl.constexpr,
        stride_h_b: tl.constexpr,
        stride_h_c: tl.constexpr,
        stride_h_t: tl.constexpr,
        stride_h_r: tl.constexpr,
        L: tl.constexpr,
        chunk_size: tl.constexpr,
        R: tl.constexpr,
        M: tl.constexpr,
        BLOCK_SIZE_M: tl.constexpr,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        BLOCK_SIZE_DSTATE: tl.constexpr,
        USE_TMA: tl.constexpr,
    ):
        # h = (c * exp(lcr)) @ states_acc.T + W @ u
        LOG2_E: tl.constexpr = 1.4426950408889634

        pid_c = tl.program_id(axis=1)
        pid_b = tl.program_id(axis=2)
        pid_b_i64 = pid_b.to(tl.int64)
        pid_c_i64 = pid_c.to(tl.int64)

        # Grouped tile ordering for L2 reuse
        pid = tl.program_id(axis=0)
        num_pid_m = tl.cdiv(chunk_size, BLOCK_SIZE_M)
        num_pid_n = tl.cdiv(R, BLOCK_SIZE_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        # Compiler hints
        tl.assume(pid_m >= 0)
        tl.assume(pid_n >= 0)
        tl.assume(stride_W_t > 0)
        tl.assume(stride_W_k > 0)
        tl.assume(stride_u_t > 0)
        tl.assume(stride_u_r > 0)
        tl.assume(stride_h_t > 0)
        tl.assume(stride_h_r > 0)

        W_ptr += pid_b_i64 * stride_W_b + pid_c_i64 * stride_W_c
        u_ptr += pid_b_i64 * stride_u_b + pid_c_i64 * stride_u_c
        h_ptr += pid_b_i64 * stride_h_b + pid_c_i64 * stride_h_c
        c_ptr += pid_b_i64 * stride_c_b + pid_c_i64 * stride_c_c
        log_cum_rho_ptr += pid_b_i64 * stride_lcr_b + pid_c_i64 * stride_lcr_c
        states_acc_ptr += pid_b_i64 * stride_sa_b + pid_c_i64 * stride_sa_c

        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_SIZE_M), BLOCK_SIZE_M)
        offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_SIZE_N), BLOCK_SIZE_N)
        offs_dstate = tl.arange(0, BLOCK_SIZE_DSTATE)

        # h_inter = (c * exp(lcr)) @ states_acc.T
        lcr_m = tl.load(
            log_cum_rho_ptr
            + offs_m[:, None] * stride_lcr_t
            + offs_dstate[None, :] * stride_lcr_m
        ).to(tl.float32)
        scale_m = tl.math.exp2(lcr_m * LOG2_E)

        c = tl.load(
            c_ptr + offs_m[:, None] * stride_c_t + offs_dstate[None, :] * stride_c_m
        ).to(tl.float32)

        states_acc_ptrs = states_acc_ptr + offs_dstate[:, None] * stride_sa_m + offs_n[None, :] * stride_sa_r
        prev_states = tl.load(states_acc_ptrs)

        c_scaled = c * scale_m
        acc = tl.dot(
            c_scaled.to(u_ptr.dtype.element_ty),
            prev_states.to(u_ptr.dtype.element_ty),
        )

        # h_intra = W @ u. For this row tile, causality bounds k by its largest t.
        K_MAX = (pid_m + 1) * BLOCK_SIZE_M

        if USE_TMA:
            W_desc = _make_tensor_descriptor(
                W_ptr, shape=[chunk_size, chunk_size], strides=[stride_W_t, 1], block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
            )
            u_desc = _make_tensor_descriptor(
                u_ptr, shape=[chunk_size, R], strides=[stride_u_t, 1],
                block_shape=[BLOCK_SIZE_K, BLOCK_SIZE_N],
            )
            for k in tl.range(0, K_MAX, BLOCK_SIZE_K):
                W_block = W_desc.load([pid_m * BLOCK_SIZE_M, k])
                u_block = u_desc.load([k, pid_n * BLOCK_SIZE_N])
                W_block = W_block.to(u_ptr.dtype.element_ty)
                acc = tl.dot(W_block, u_block, acc)
        else:
            W_block_ptr = tl.make_block_ptr(
                base=W_ptr, shape=(chunk_size, chunk_size), strides=(stride_W_t, stride_W_k),
                offsets=(pid_m * BLOCK_SIZE_M, 0), block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_K), order=(1, 0),
            )
            u_block_ptr = tl.make_block_ptr(
                base=u_ptr, shape=(chunk_size, R), strides=(stride_u_t, stride_u_r),
                offsets=(0, pid_n * BLOCK_SIZE_N), block_shape=(BLOCK_SIZE_K, BLOCK_SIZE_N), order=(1, 0),
            )
            for k in tl.range(0, K_MAX, BLOCK_SIZE_K):
                W_block = tl.load(W_block_ptr)
                u_block = tl.load(u_block_ptr)
                W_block = W_block.to(u_ptr.dtype.element_ty)
                acc = tl.dot(W_block, u_block, acc)
                W_block_ptr = tl.advance(W_block_ptr, (0, BLOCK_SIZE_K))
                u_block_ptr = tl.advance(u_block_ptr, (BLOCK_SIZE_K, 0))

        h_block_ptr = tl.make_block_ptr(
            base=h_ptr, shape=(chunk_size, R), strides=(stride_h_t, stride_h_r),
            offsets=(pid_m * BLOCK_SIZE_M, pid_n * BLOCK_SIZE_N), block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_N), order=(1, 0),
        )
        tl.store(h_block_ptr, acc.to(h_ptr.dtype.element_ty))

    @property
    def num_chunks(self):
        return self.sequence_length // self.chunk_size

    def _random_inputs(self):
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

    def get_random_input(self, fixed: bool = False):
        del fixed
        u, c, log_cum_rho = self._random_inputs()
        states_acc = (
            torch.randn(
                self.batch_size,
                self.num_chunks,
                self.head_dim,
                self.num_modes,
                device=u.device,
                dtype=torch.float32,
            )
            * 0.25
        )
        W = (
            torch.randn(
                self.batch_size,
                self.num_chunks,
                self.chunk_size,
                self.chunk_size,
                device=u.device,
                dtype=torch.float32,
            )
            .tril_()
            .mul_(0.25)
        )
        return u, c, states_acc, W, log_cum_rho

    def get_shape_information(self) -> str:
        b, length, n = self.batch_size, self.sequence_length, self.num_chunks
        r, m, size = self.head_dim, self.num_modes, self.chunk_size
        return (
            f"- u_ptr, h_ptr: bfloat16 tensors with shape ({b}, {length}, {r})\n"
            f"- c_ptr: bfloat16 tensor with shape ({b}, {length}, {m})\n"
            f"- states_acc_ptr: float32 tensor with shape ({b}, {n}, {r}, {m})\n"
            f"- W_ptr: lower triangular float32 matrices with shape "
            f"({b}, {n}, {size}, {size})\n"
            f"- log_cum_rho_ptr: float32 tensor with shape ({b}, {length}, {m})"
        )

    def forward_triton(self, inputs, ptx=False):
        u, c, states_acc, W, log_cum_rho = inputs
        chunk_size = self.chunk_size
        b, length = self.batch_size, self.sequence_length
        r, m = self.head_dim, self.num_modes
        assert length % chunk_size == 0, "Sequence must contain only full chunks"
        assert chunk_size % self.block_size_m == 0, "Incomplete row tile"
        assert self.block_size_m % self.block_size_k == 0, "Incomplete causal K tile"
        assert r % self.block_size_n == 0, "Incomplete channel tile"
        assert m == max(16, triton.next_power_of_2(m)), "Mode padding is unsupported"
        assert u.shape == (b, length, r), f"Unexpected u shape: {u.shape}"
        assert c.shape == (b, length, m), f"Unexpected c shape: {c.shape}"
        assert log_cum_rho.shape == c.shape, "log_cum_rho must match c"
        assert states_acc.shape == (b, self.num_chunks, r, m), (
            f"Unexpected states_acc shape: {states_acc.shape}"
        )
        assert W.shape == (b, self.num_chunks, chunk_size, chunk_size), (
            f"Unexpected W shape: {W.shape}"
        )

        h = torch.empty_like(u)
        grid = (
            triton.cdiv(chunk_size, self.block_size_m)
            * triton.cdiv(self.head_dim, self.block_size_n),
            self.num_chunks,
            self.batch_size,
        )
        use_tma = _supports_tma(u.device) and u.is_contiguous() and W.is_contiguous()
        launch = self.compiled_kernel_ptx if ptx else self.compiled_kernel
        kwargs = (
            self.ptx_launch_kwargs(num_stages=self.num_stages)
            if ptx
            else {"num_warps": self.num_warps, "num_stages": self.num_stages}
        )
        kernel = launch[grid](
            u, c, states_acc, W, log_cum_rho, h,
            u.stride(0), chunk_size * u.stride(1), u.stride(1), u.stride(2),
            c.stride(0), chunk_size * c.stride(1), c.stride(1), c.stride(2),
            *states_acc.stride(),
            *W.stride(),
            log_cum_rho.stride(0),
            chunk_size * log_cum_rho.stride(1),
            log_cum_rho.stride(1),
            log_cum_rho.stride(2),
            h.stride(0), chunk_size * h.stride(1), h.stride(1), h.stride(2),
            self.sequence_length, chunk_size, self.head_dim, self.num_modes,
            BLOCK_SIZE_M=self.block_size_m,
            BLOCK_SIZE_N=self.block_size_n,
            BLOCK_SIZE_K=self.block_size_k,
            GROUP_SIZE_M=8,
            BLOCK_SIZE_DSTATE=self.num_modes,
            USE_TMA=use_tma,
            **kwargs,
        )
        return h, kernel

    def forward_torch(self, inputs):
        u, c, states_acc, W, log_cum_rho = inputs
        # Round each dot operand to BF16, then accumulate both products in FP32.
        c_scaled = (c.float() * log_cum_rho.exp()).to(u.dtype)
        c_chunk = c_scaled.unflatten(1, (self.num_chunks, self.chunk_size))
        u_chunk = u.unflatten(1, (self.num_chunks, self.chunk_size))
        inter = c_chunk.float() @ states_acc.to(u.dtype).float().transpose(-1, -2)
        intra = W.to(u.dtype).float() @ u_chunk.float()
        return (inter + intra).flatten(1, 2).to(u.dtype)
