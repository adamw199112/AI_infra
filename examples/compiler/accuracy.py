"""第 83 课 · 对照 eager 和编译后的值与梯度，并检验负例。"""

import torch


def layer(x):
    return torch.relu(x * 2 + 1)


def check(fn, x):
    x = x.detach().requires_grad_()
    y = fn(x)
    # A nonuniform vector also checks the ordering of the output coordinates.
    weights = torch.arange(1, y.numel() + 1, dtype=y.dtype).reshape_as(y)
    (grad,) = torch.autograd.grad(y, x, weights)
    assert torch.isfinite(y).all() and torch.isfinite(grad).all()
    return y.detach(), grad


def main():
    torch.set_num_threads(1)
    compiled = torch.compile(layer, backend="inductor", fullgraph=True)
    values = torch.tensor([[-1., -.5, -.25], [0., .25, 1.]])
    for name, x in [("contiguous", values), ("transposed", values.T),
                    ("singleton", values[:1])]:
        ref, grad = check(layer, x)
        actual, actual_grad = check(compiled, x)
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual_grad, grad, rtol=1e-5, atol=1e-6)
        print(name, tuple(x.shape), x.stride(), "forward + gradient OK")

    # Same value at the kink, different derivative convention.
    point = torch.tensor([-.5])
    ref, grad = check(layer, point)
    other, other_grad = check(lambda x: torch.clamp_min(x * 2 + 1, 0.), point)
    torch.testing.assert_close(other, ref, rtol=0, atol=0)
    assert grad.item() == 0 and other_grad.item() == 2
    print("x=-0.5: same value", ref.item(), "gradients", grad.item(), other_grad.item())


if __name__ == "__main__":
    main()
