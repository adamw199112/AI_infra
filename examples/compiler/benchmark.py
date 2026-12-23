"""第 84 课 · 在新进程中计时，分别报告首次调用和稳定阶段的批均值。"""

import argparse
import csv
import platform
import statistics
import time

import torch


def layer(x):
    return torch.relu(x * 2 + 1)


def mean_ns(fn, x, repeats):
    start = time.perf_counter_ns()
    for _ in range(repeats):
        fn(x)
    return (time.perf_counter_ns() - start) / repeats


@torch.no_grad()
def measure(args):
    torch.set_num_threads(1)
    x = torch.linspace(-1, 1, args.elements, dtype=torch.float32)
    reference = layer(x)
    start = time.perf_counter_ns()
    compiled = torch.compile(layer, backend="inductor", fullgraph=True)
    wrapped = time.perf_counter_ns()
    y = compiled(x)
    end = time.perf_counter_ns()
    torch.testing.assert_close(y, reference, rtol=1e-5, atol=1e-6)

    for _ in range(10):
        layer(x)
        compiled(x)
    samples = []
    variants = [("eager", layer), ("compiled", compiled)]
    for i in range(args.rounds):
        order = variants[::-1] if i % 2 else variants
        times = {name: mean_ns(fn, x, args.repeats) for name, fn in order}
        samples.append((i + 1, order[0][0], times["eager"], times["compiled"]))

    print(f"torch={torch.__version__} python={platform.python_version()} "
          f"threads={torch.get_num_threads()} elements={args.elements} "
          f"rounds={args.rounds} repeats={args.repeats}")
    print(f"wrap_ms={(wrapped - start)/1e6:.3f} first_ms={(end - wrapped)/1e6:.3f}")
    # Share the lab's grid: E and W to 1 ns, C to 1 us.
    eager = round(statistics.median(s[2] for s in samples))
    warm = round(statistics.median(s[3] for s in samples))
    extra = max(0, round((end - start - warm) / 1000))
    print(f"eager_us={eager/1000:.3f} warm_us={warm/1000:.3f} extra_us={extra}")
    faster = extra * 1000 // (eager - warm) + 1 if eager > warm else "never"
    print("first_strictly_faster_call_count =", faster)
    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as f:
            rows = csv.writer(f)
            rows.writerow(["round", "first", "eager_mean_ns", "compiled_mean_ns"])
            rows.writerows(samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--elements", type=int, default=262144)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--csv", help="Save per-round means to a CSV file")
    args = parser.parse_args()
    if min(args.elements, args.rounds, args.repeats) <= 0:
        parser.error("elements, rounds and repeats must be positive")
    measure(args)
