"""Lessons 21–28. Set TRITON_INTERPRET=1 before starting Python to check on CPU."""
import argparse
import math
import os

import torch
import triton
import triton.language as tl

CPU = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cpu" if CPU else "cuda"


@triton.jit
def add_kernel(X, Y, Out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    keep = i < n
    x = tl.load(X + i, mask=keep, other=0.0)
    y = tl.load(Y + i, mask=keep, other=0.0)
    tl.store(Out + i, x + y, mask=keep)


@triton.jit
def softmax_kernel(X, Out, cols, BLOCK: tl.constexpr):
    j = tl.arange(0, BLOCK)
    pos = tl.program_id(0) * cols + j
    x = tl.load(X + pos, mask=j < cols, other=-float("inf")).to(tl.float32)
    z = tl.exp(x - tl.max(x, axis=0))
    tl.store(Out + pos, z / tl.sum(z, axis=0), mask=j < cols)


@triton.jit
def rms_kernel(X, R, W, Out, cols, eps, BLOCK: tl.constexpr):
    j = tl.arange(0, BLOCK)
    pos = tl.program_id(0) * cols + j
    keep = j < cols
    x = tl.load(X + pos, mask=keep, other=0.).to(tl.float32)
    r = tl.load(R + pos, mask=keep, other=0.).to(tl.float32)
    w = tl.load(W + j, mask=keep, other=0.).to(tl.float32)
    z = x + r
    inv = 1.0 / tl.sqrt(tl.sum(z * z, axis=0) / cols + eps)
    tl.store(Out + pos, z * inv * w, mask=keep)


@triton.jit
def gemm_kernel(A, B, Out, M, N, K, BM: tl.constexpr, BN: tl.constexpr,
                BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        t = k * BK + tl.arange(0, BK)
        a = tl.load(A + rows[:, None] * K + t[None, :],
                    mask=(rows[:, None] < M) & (t[None, :] < K), other=0.)
        b = tl.load(B + t[:, None] * N + cols[None, :],
                    mask=(t[:, None] < K) & (cols[None, :] < N), other=0.)
        acc = tl.dot(a, b, acc)
    tl.store(Out + rows[:, None] * N + cols[None, :], acc,
             mask=(rows[:, None] < M) & (cols[None, :] < N))


if not CPU:
    gemm_kernel = triton.autotune(
        configs=[triton.Config({"BM": m, "BN": n, "BK": 32}, num_warps=w)
                 for m, n, w in [(32, 32, 2), (64, 64, 4), (128, 64, 4)]],
        key=["M", "N", "K"],
    )(gemm_kernel)


@triton.jit
def flash_kernel(Q, K, V, Out, n, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    d = tl.arange(0, D)
    q = tl.load(Q + i[:, None]*D + d[None, :], mask=i[:, None] < n, other=0.)
    m = tl.full((BM,), -float("inf"), tl.float32)
    l = tl.zeros((BM,), tl.float32)
    u = tl.zeros((BM, D), tl.float32)
    for start in range(0, n, BN):
        j = start + tl.arange(0, BN)
        pos = j[:, None]*D + d[None, :]
        k = tl.load(K + pos, mask=j[:, None] < n, other=0.)
        v = tl.load(V + pos, mask=j[:, None] < n, other=0.)
        s = tl.dot(q, tl.trans(k)) * (1.0 / tl.sqrt(float(D)))
        s = tl.where((j[None, :] < n) & (j[None, :] <= i[:, None]), s, -float("inf"))
        new_m = tl.maximum(m, tl.max(s, axis=1))
        alpha = tl.exp(m - new_m)
        p = tl.exp(s - new_m[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        u = u * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m = new_m
    tl.store(Out + i[:, None]*D + d[None, :], u/l[:, None], mask=i[:, None] < n)


def attention(q, k, v):
    """Single head, no dropout. This reference materializes the score matrix."""
    scores = q.float() @ k.float().T / math.sqrt(q.shape[-1])
    future = torch.ones_like(scores, dtype=torch.bool).triu(1)
    return (scores.masked_fill(future, -torch.inf).softmax(-1) @ v.float()).half()


def build(name, large):
    def rand(*shape):
        return torch.randn(*shape, device=DEVICE, dtype=torch.float16)
    if name == "add":
        n = (2**22 + 3) if large else 1003
        x, y = rand(n), rand(n)
        out = torch.empty_like(x)
        run = lambda: add_kernel[(triton.cdiv(n, 256),)](x, y, out, n, 256)
        ref = lambda: x + y
    elif name in ("softmax", "rms"):
        rows, cols = (2048, 1537) if large else (7, 63)
        x = rand(rows, cols)
        out = torch.empty_like(x)
        block = triton.next_power_of_2(cols)
        if name == "softmax":
            run = lambda: softmax_kernel[(rows,)](x, out, cols, block)
            ref = lambda: x.softmax(-1)
        else:
            r, w = rand(rows, cols), rand(cols)
            run = lambda: rms_kernel[(rows,)](x, r, w, out, cols, 1.e-5, block)

            def ref():
                z = x.float() + r.float()
                return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1.e-5)
                        * w.float()).half()
    elif name == "gemm":
        m, n, k = (1025, 769, 513) if large else (33, 35, 37)
        a, b = rand(m, k), rand(k, n)
        out = torch.empty((m, n), device=DEVICE, dtype=a.dtype)

        def run():
            if CPU:
                gemm_kernel[(triton.cdiv(m, 32), triton.cdiv(n, 32))](
                    a, b, out, m, n, k, 32, 32, 32)
            else:
                grid = lambda meta: (triton.cdiv(m, meta["BM"]), triton.cdiv(n, meta["BN"]))
                gemm_kernel[grid](a, b, out, m, n, k)
        ref = lambda: a @ b
    else:
        n, d = (1025, 64) if large else (35, 32)
        q, k, v = rand(n, d), rand(n, d), rand(n, d)
        out = torch.empty_like(q)
        run = lambda: flash_kernel[(triton.cdiv(n, 32),)](q, k, v, out, n, d, 32, 32)
        ref = lambda: attention(q, k, v)
    return out, run, ref


def main():
    names = ["add", "softmax", "rms", "gemm", "flash"]
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=names+["all"], default="all", nargs="?")
    parser.add_argument("--bench", action="store_true", help="Run larger GPU examples and report ms")
    args = parser.parse_args()
    if CPU and args.bench:
        parser.error("GPU benchmarks require TRITON_INTERPRET to be unset")
    if not CPU and not torch.cuda.is_available():
        parser.error("No CUDA device. Try TRITON_INTERPRET=1 before the command.")
    torch.manual_seed(7)
    print(torch.__version__, triton.__version__, "interpreter" if CPU else torch.cuda.get_device_name())
    for name in names if args.op == "all" else [args.op]:
        out, run, ref = build(name, args.bench)
        out.fill_(float("nan"))
        run()
        expected = ref()
        tolerance = {"gemm": (0.025, 0.005), "flash": (0.003, 0.003),
                     "softmax": (0.0001, 0.002), "add": (0., 0.), "rms": (0.002, 0.002)}
        absolute, relative = tolerance[name]
        torch.testing.assert_close(out, expected, atol=absolute, rtol=relative)
        print(name, tuple(out.shape), "max_abs_error", (out.float()-expected.float()).abs().max().item())
        if args.bench:
            if name == "gemm":
                print("chosen tile", gemm_kernel.best_config)
            for label, fn in (("Triton", run), ("torch reference", ref)):
                print(label, "ms [p50,p20,p80]", triton.testing.do_bench(
                    fn, warmup=50, rep=250, quantiles=[.5, .2, .8]))


if __name__ == "__main__":
    main()
