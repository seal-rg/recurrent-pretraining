import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")
if not torch.cuda.is_available():
    # importing recpre.ops already runs triton.autotune, which needs a GPU driver
    pytest.skip("the Triton kernels need a GPU", allow_module_level=True)

from recpre.ops import linear_cross_entropy, linear_xent_fwd_prep_bwd_kernel_matmul_t

H, V = 256, 4096


def _inputs(N):
    torch.manual_seed(0)
    x = torch.randn((N, H), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    At = torch.randn((H, V), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.randint(0, V, (N,), device="cuda")
    return x, y, At


def _relative_error(actual, expected):
    return ((actual.float() - expected).norm() / expected.norm()).item()


@pytest.mark.parametrize(
    "N, N_chunk_size",
    [
        (4096, 4096),  # one full chunk
        (8192, 4096),  # two full chunks
        (4608, 4096),  # has to be split as 2 x 2304
        (5632, 4096),  # has to be split as 2 x 2816
        (1536, 1024),  # has to be split as 2 x 768
        (512, 384),  # has to be split as 2 x 256
        (1536, 192),  # divides N, but is not a multiple of the kernels' block size
    ],
)
def test_matches_torch_for_any_chunking(N, N_chunk_size):
    x, y, At = _inputs(N)
    y[::7] = -100
    loss, *_ = linear_cross_entropy(x, y, At, N_chunk_size=N_chunk_size)
    loss.backward()

    x_ref, At_ref = x.detach().float().requires_grad_(), At.detach().float().requires_grad_()
    loss_ref = F.cross_entropy(x_ref @ At_ref, y)
    loss_ref.backward()

    torch.testing.assert_close(loss, loss_ref, rtol=1e-3, atol=0)
    assert _relative_error(x.grad, x_ref.grad) < 1e-2
    assert _relative_error(At.grad, At_ref.grad) < 1e-2


@pytest.mark.parametrize("V_BLOCK_SIZE", [128, 256])
def test_first_call_is_exact_for_any_tuned_block_size(monkeypatch, V_BLOCK_SIZE):
    kernel = linear_xent_fwd_prep_bwd_kernel_matmul_t
    configs = [config for config in kernel.configs if config.kwargs["V_BLOCK_SIZE"] == V_BLOCK_SIZE]
    assert len(configs) > 1  # a single config would skip the tuning, which resets the buffers
    monkeypatch.setattr(kernel, "configs", configs)
    monkeypatch.setattr(kernel, "cache", {})

    x, y, At = _inputs(512)
    y[::7] = -100
    loss, *_ = linear_cross_entropy(x, y, At)
    torch.testing.assert_close(loss, F.cross_entropy(x.float() @ At.float(), y), rtol=1e-3, atol=0)


def test_batch_without_valid_labels_has_zero_loss_and_gradients():
    x, y, At = _inputs(512)
    loss, *_ = linear_cross_entropy(x, torch.full_like(y, -100), At)
    loss.backward()

    assert loss.abs() < 1e-3
    assert x.grad.count_nonzero() == 0
    assert At.grad.count_nonzero() == 0
