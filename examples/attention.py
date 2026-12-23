"""Lesson 25. Explicit multi-head causal attention, compared to PyTorch SDPA."""
import math
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa


def attention(q, k, v):
    n = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    future = torch.ones((n, n), device=q.device, dtype=torch.bool).triu(1)
    p = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    return p @ v, p


if __name__ == "__main__":
    torch.manual_seed(7)
    for n in (1, 5, 33):
        q, k, v = torch.randn(3, 2, 4, n, 16)
        out, p = attention(q, k, v)
        expected = sdpa(q, k, v, is_causal=True, dropout_p=0.0)
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(out[..., 0, :], v[..., 0, :])
        torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))
        assert torch.count_nonzero(p.triu(1)) == 0
        print(tuple(out.shape), (out-expected).abs().max().item())
