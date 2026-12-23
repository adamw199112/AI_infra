"""Lessons 63–64. Check on CPU with TRITON_INTERPRET=1. Time only on CUDA."""
import argparse
import os

import torch
import triton
import triton.language as tl


# Hold BN, BK, num_warps and num_stages fixed to isolate two choices.
CONFIGS = [(bm, group) for bm in (64, 128) for group in (1, 2)]
SHAPES = [(1, 1, 1), (129, 67, 35), (287, 227, 77), (320, 256, 32)]
BENCH_SHAPE = (2049, 1537, 1025)  # M, N, K


@triton.jit
def gemm(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr,
         BK: tl.constexpr, GROUP: tl.constexpr):
    pid = tl.program_id(0)
    nr = tl.cdiv(M, BM)
    nc = tl.cdiv(N, BN)
    if GROUP == 1:
        r = pid // nc
        c = pid % nc
    else:
        span = GROUP * nc
        first = (pid // span) * GROUP
        height = tl.minimum(nr - first, GROUP)
        inner = pid % span
        r = first + inner % height
        c = inner // height

    rows = r * BM + tl.arange(0, BM)
    cols = c * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for block in range(0, tl.cdiv(K, BK)):
        k = block * BK + tl.arange(0, BK)
        a = tl.load(A + rows[:, None] * K + k[None, :],
                    mask=(rows[:, None] < M) & (k[None, :] < K), other=0.)
        b = tl.load(B + k[:, None] * N + cols[None, :],
                    mask=(k[:, None] < K) & (cols[None, :] < N), other=0.)
        acc = tl.dot(a, b, acc)
    tl.store(C + rows[:, None] * N + cols[None, :], acc,
             mask=(rows[:, None] < M) & (cols[None, :] < N))


def verify(shape, device):
    m, n, k = shape
    a = torch.randn((m, k), device=device, dtype=torch.float16) / 8
    b = torch.randn((k, n), device=device, dtype=torch.float16) / 8
    expected = a.float() @ b.float()
    out = torch.empty((m, n), device=device, dtype=torch.float32)

    def launch(bm, group):
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, 64),)
        gemm[grid](a, b, out, m, n, k, BM=bm, BN=64, BK=32, GROUP=group,
                   num_warps=4, num_stages=2)

    for bm, group in CONFIGS:
        out.fill_(float("nan"))  # Holes must fail even when the last config was correct.
        launch(bm, group)
        torch.testing.assert_close(out, expected, atol=5e-4, rtol=5e-4)
        error = (out - expected).abs().max().item()
        print("verified", shape, "BM", bm, "GROUP", group, "max_abs_error", error)
    return launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true",
                        help="Check the large shape and time the four variants on CUDA")
    args = parser.parse_args()
    cpu = os.environ.get("TRITON_INTERPRET") == "1"
    if cpu and args.bench:
        parser.error("--bench requires GPU execution with TRITON_INTERPRET unset")
    if not cpu and not torch.cuda.is_available():
        parser.error("No CUDA device. Use TRITON_INTERPRET=1 for correctness checks.")
    device = "cpu" if cpu else "cuda"
    if not cpu:
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(63)
    print("torch", torch.__version__, "triton", triton.__version__,
          "CUDA", torch.version.cuda, "device", "interpreter" if cpu else torch.cuda.get_device_name())
    for shape in SHAPES:
        verify(shape, device)
    if args.bench:
        launch = verify(BENCH_SHAPE, device)
        print("M,N,K", BENCH_SHAPE, "BN=64 BK=32 warps=4 stages=2 FP16 inputs FP32 output")
        for run, order in enumerate((CONFIGS, CONFIGS[::-1]), 1):
            for bm, group in order:
                times = triton.testing.do_bench(
                    lambda: launch(bm, group), warmup=50, rep=250, quantiles=[.2, .5, .8])
                print("round", run, "BM", bm, "GROUP", group, "ms [p20, p50, p80]", times)


if __name__ == "__main__":
    main()
