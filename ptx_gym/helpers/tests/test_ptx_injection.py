from __future__ import annotations

import pytest
import torch

from ptx_gym.evaluation import OutputVerifier
from ptx_gym.helpers.environment import is_amd_backend
from ptx_gym.helpers.triton import extract_ptx
from ptx_gym.kernels import kernel_list
from ptx_gym.kernels.base import TritonPTXKernel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is not available on this system.",
)


@pytest.mark.parametrize("kernel_cls", kernel_list, ids=lambda cls: cls.__name__)
def test_extracted_ptx_can_be_injected_and_matches_triton_output(
    kernel_cls: type[TritonPTXKernel],
) -> None:
    """Inject extracted PTX and verify it matches the Triton kernel output.

    On an AMD GPU the extracted and injected assembly is AMDGCN.
    """
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    verifier = OutputVerifier(iterations=1, seed=0)
    kernel = kernel_cls()
    inputs = kernel.get_random_input()

    _, compiled_kernel = kernel.forward_triton(inputs)
    assembly = extract_ptx(compiled_kernel)

    assert assembly is not None
    assert (".amdhsa_kernel" if is_amd_backend() else ".entry") in assembly

    # The grid must use the tile sizes that were compiled into the extracted PTX.
    candidate = kernel_cls(
        assembly={"assembly": assembly, "tuning_config": kernel.best_config}
    )
    assert verifier.verify(candidate)
