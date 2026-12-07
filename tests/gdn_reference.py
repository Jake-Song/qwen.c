"""PyTorch reference for the qwen.c Gated DeltaNet scan.

Use gdn_inputs for post-convolution Q/K and the raw A/B projections, or pass
preprocessed tensors directly to either scan. Run this file for a CPU self-check.
"""

import torch
from torch import Tensor
from torch.nn.functional import softplus


def gdn_inputs(
    q: Tensor, k: Tensor, a: Tensor, b: Tensor, a_log: Tensor, dt_bias: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Match delta_inputs with Q/K [B,T,Hk,Dk] and A/B [B,T,Hv].

    a_log and dt_bias are [Hv]. Returns scaled Q, normalized K, multiplicative
    decay, and beta. The inputs have the values of the BF16 kernel inputs;
    beta is rounded to BF16 and returned as FP32, like the CUDA kernel.
    """
    q, k = q.float(), k.float()
    q_scale = (q.square().sum(dim=-1, keepdim=True) + 1e-6).rsqrt() * q.size(-1) ** -0.5
    q = q * q_scale
    k = k * (k.square().sum(dim=-1, keepdim=True) + 1e-6).rsqrt()
    decay = (-a_log.float().exp() * softplus(a.float() + dt_bias.float())).exp()
    beta = b.float().sigmoid().bfloat16().float()
    return q, k, decay, beta


def _scan_inputs(q, k, v, decay, beta, initial_state):
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4 or v.shape[:2] != q.shape[:2]:
        raise ValueError("Q and K must be [B,T,Hk,Dk] and V must be [B,T,Hv,Dv]")
    if decay.shape != v.shape[:3] or beta.shape != v.shape[:3]:
        raise ValueError("decay and beta must be [B,T,Hv]")
    batch, _, key_heads, key_dim = q.shape
    value_heads, value_dim = v.shape[-2:]
    if min(key_heads, value_heads, key_dim, value_dim) < 1 or value_heads % key_heads:
        raise ValueError("Head dimensions must be positive and Hv must be a multiple of Hk")

    inputs = (q, k, v, decay, beta, initial_state)
    use_double = any(x is not None and x.dtype == torch.float64 for x in inputs)
    dtype = torch.float64 if use_double else torch.float32
    q, k, v, decay, beta = (x.to(dtype=dtype) for x in (q, k, v, decay, beta))
    repeats = value_heads // key_heads
    q = q.repeat_interleave(repeats, dim=2)
    k = k.repeat_interleave(repeats, dim=2)

    state_shape = (batch, value_heads, value_dim, key_dim)
    if initial_state is None:
        state = v.new_zeros(state_shape)
    elif initial_state.shape == state_shape:
        state = initial_state.to(dtype=dtype)
    else:
        raise ValueError("initial_state must be [B,Hv,Dv,Dk]")
    return q, k, v, decay, beta, state


def gdn_recurrent(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay: Tensor,
    beta: Tensor,
    initial_state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Scan scaled Q and normalized K [B,T,Hk,Dk], V [B,T,Hv,Dv], and gates [B,T,Hv].

    The state uses CUDA's [B,Hv,Dv,Dk] layout. Pass the returned state into a
    subsequent call to continue a sequence. Outputs and state use FP32 by
    default, or FP64 if any input is FP64. Cast output to BF16 to compare
    with the CUDA context buffer.
    """
    q, k, v, decay, beta, state = _scan_inputs(q, k, v, decay, beta, initial_state)
    output = []
    for t in range(v.size(1)):
        query = q[:, t, :, None, :]
        key = k[:, t, :, None, :]
        state = state * decay[:, t, :, None, None]
        prediction = (state * key).sum(dim=-1)
        change = beta[:, t, :, None] * (v[:, t] - prediction)
        state = state + change.unsqueeze(-1) * key
        output.append((state * query).sum(dim=-1))
    return (torch.stack(output, dim=1) if output else v), state


def gdn_chunked(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay: Tensor,
    beta: Tensor,
    initial_state: Tensor | None = None,
    *,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Compute the same scan with a batched triangular solve per prefill chunk."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    q, k, v, decay, beta, state = _scan_inputs(q, k, v, decay, beta, initial_state)
    output = []
    for start in range(0, v.size(1), chunk_size):
        end = start + chunk_size
        qc, kc, vc = (x[:, start:end].transpose(1, 2) for x in (q, k, v))
        dc, bc = (x[:, start:end].transpose(1, 2).unsqueeze(-1) for x in (decay, beta))
        # between[..., i, j] multiplies decay gates j+1 through i inclusively.
        # Direct products keep this defined when a gate is zero.
        pos = torch.arange(qc.size(-2), device=q.device)
        between = torch.where(pos[:, None] > pos, dc, 1.0).cumprod(dim=-2)
        prefix = dc.cumprod(dim=-2)
        carry = state.transpose(-1, -2)
        keys_t = kc.transpose(-1, -2)

        # Solve for the rank-one changes using all preceding keys in the chunk.
        lower = (kc @ keys_t) * between * bc
        rhs = bc * (vc - prefix * (kc @ carry))
        change = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
        readout = ((qc @ keys_t) * between).tril()
        output.append((prefix * (qc @ carry) + readout @ change).transpose(1, 2))
        state = prefix[..., -1:, :] * state + change.transpose(-1, -2) @ (
            between[..., -1, :, None] * kc
        )
    return (torch.cat(output, dim=1) if output else v), state


def _self_check():
    # Hand-computed case with two Q/K groups, different gates, and a nonzero cache.
    q = torch.eye(2).view(1, 1, 2, 2).expand(1, 2, 2, 2)
    v = torch.tensor([[[3.0, 5.0, 7.0, 11.0], [13.0, 17.0, 19.0, 23.0]]]).unsqueeze(-1)
    decay = torch.tensor([[[0.5, 1.0, 0.0, 0.25], [0.0, 0.5, 1.0, 1.0]]])
    beta = torch.tensor([[[1.0, 0.0, 1.0, 0.5], [0.5, 1.0, 0.0, 1.0]]])
    state = torch.tensor([2.0, 4.0]).expand(1, 4, 1, 2)
    before = state.clone()
    expected_y = torch.tensor([[[3.0, 2.0, 7.0, 6.0], [6.5, 17.0, 7.0, 23.0]]]).unsqueeze(-1)
    expected_state = torch.tensor([[[6.5, 0.0], [17.0, 2.0], [0.0, 7.0], [0.5, 23.0]]])
    expected_state = expected_state.unsqueeze(-2)
    for scan in (gdn_recurrent, gdn_chunked):
        y, cache = scan(q, q, v, decay, beta, state)
        torch.testing.assert_close(y, expected_y, atol=0, rtol=0)
        torch.testing.assert_close(cache, expected_state, atol=0, rtol=0)
        torch.testing.assert_close(state, before, atol=0, rtol=0)

    rng = torch.Generator().manual_seed(626)
    q = torch.randn(2, 129, 2, 32, generator=rng).bfloat16()
    k = torch.randn(q.shape, generator=rng).bfloat16()
    v = torch.randn(2, 129, 4, 16, generator=rng).bfloat16()
    a = torch.randn(v.shape[:3], generator=rng).bfloat16()
    b = torch.randn(a.shape, generator=rng).bfloat16()
    q, k, decay, beta = gdn_inputs(q, k, a, b, torch.zeros(4), torch.full((4,), -3.0))
    decay[:, 63, 0] = 0
    decay[:, :64, 1] = 1e-4
    state = torch.randn(2, 4, 16, 32, generator=rng) * 0.15
    inputs = (q, k, v, decay, beta)
    assert_close = torch.testing.assert_close
    for length in (0, 1, 63, 64, 65, 129):
        segment = tuple(x[:, :length] for x in inputs)
        expected = gdn_recurrent(*segment, state)
        assert_close(gdn_chunked(*segment, state), expected, atol=3e-7, rtol=2e-5)

    # Feed a chunked prefill cache into one-token recurrent decode.
    prefill, cache = gdn_chunked(*(x[:, :128] for x in inputs), state)
    token, cache = gdn_recurrent(*(x[:, 128:] for x in inputs), cache)
    assert_close(
        (torch.cat((prefill, token), dim=1), cache),
        gdn_recurrent(*inputs, state),
        atol=3e-7,
        rtol=2e-5,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    _self_check()
    print("GDN reference checks passed")
