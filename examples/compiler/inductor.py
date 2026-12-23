"""Lessons 79–80. CPU correctness and generated-code inspection, no timing.

Run with TORCH_LOGS=output_code to see Inductor's generated wrappers and C++.
Use TORCH_LOGS=aot_graphs to inspect the graphs supplied to the backend.
"""
import torch

N = 262144


def pointwise(x, extra):
    u = x * 2
    y = torch.relu(u + 1)
    return (y, u) if extra else (y,)


def check_equal(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def main():
    torch.set_num_threads(1)
    # Exact binary fractions on both sides of the ReLU threshold, including -0.5.
    x = (torch.arange(N, device="cpu") % 17 - 8).float() / 4
    compiled = torch.compile(pointwise, backend="inductor", fullgraph=True, dynamic=False)

    # First two specializations: inference only, with one or two visible outputs.
    with torch.no_grad():
        for extra in (False, True):
            check_equal(compiled(x, extra), pointwise(x, extra))
            print(f"inference outputs={1 + extra} n={N} PASS", flush=True)

    # Run the VJP outside the compiled function, with nonuniform upstream gradients.
    dy = (torch.arange(N, device="cpu") % 5 - 2).float()
    du = torch.full_like(x, 0.25)
    for extra in (False, True):
        eager_x = x.clone().requires_grad_()
        compiled_x = x.clone().requires_grad_()
        expected = pointwise(eager_x, extra)
        actual = compiled(compiled_x, extra)
        check_equal(actual, expected)
        cotangents = (dy, du) if extra else (dy,)
        ref_grad, = torch.autograd.grad(expected, eager_x, cotangents)
        grad, = torch.autograd.grad(actual, compiled_x, cotangents)
        analytic = 2 * torch.where(x > -0.5, dy, 0.0)
        if extra:
            analytic += 2 * du
        check_equal(grad, ref_grad)
        check_equal(grad, analytic)
        print(f"training outputs={1 + extra} n={N} forward+VJP PASS", flush=True)


if __name__ == "__main__":
    main()
