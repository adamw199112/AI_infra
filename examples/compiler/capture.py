"""Inspect TorchDynamo on CPU. Tested with PyTorch 2.8.0+cpu.

python examples/compiler/capture.py                  # FX graphs and counts
python examples/compiler/capture.py --brief          # counts only
python examples/compiler/capture.py --brief --mixed  # float64 on calls 5 and 6
"""
import argparse
import platform

import torch
from torch._dynamo.exc import Unsupported  # Version-specific diagnostic in 2.8.


BATCHES = (2, 4, 2, 8, 4, 1, 1, 6)


def compute(x):
    return torch.relu((x + 1.0) * 2.0)


@torch.compiler.disable
def eager_scale(x):
    return x * 2.0


def segmented(x):
    return torch.relu(eager_scale(x + 1.0))


class Recorder:
    """Count backend requests and calls to the returned functions separately."""

    def __init__(self, brief):
        self.brief = brief
        self.captures = 0
        self.executions = []

    def __call__(self, gm, example_inputs):
        # Dynamic inputs can include SymInts. Do not convert sizes to Python ints.
        self.captures += 1
        graph_id = self.captures
        if not self.brief:
            print(f"FX {graph_id}:")
            print(gm.graph)

        def execute(*args):
            self.executions.append(graph_id)
            return gm.forward(*args)

        return execute


def run_case(label, fn, batches, dynamic, fullgraph, brief, mixed=False):
    torch.compiler.reset()
    recorder = Recorder(brief)
    wrapped = torch.compile(fn, backend=recorder, dynamic=dynamic, fullgraph=fullgraph)
    print(f"{label} before_first_call={recorder.captures}")
    totals = []
    traces = []
    for step, batch in enumerate(batches, 1):
        dtype = torch.float64 if mixed and step in (5, 6) else torch.float32
        x = torch.arange(batch * 16, dtype=dtype, device="cpu").reshape(batch, 16) - 8
        expected = compute(x)
        start = len(recorder.executions)
        actual = wrapped(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        totals.append(recorder.captures)
        traces.append("+".join(map(str, recorder.executions[start:])) or "-")
    print(f"{label} cumulative={','.join(map(str, totals))} run_ids={','.join(traces)}")


def check_fullgraph(brief):
    torch.compiler.reset()
    wrapped = torch.compile(segmented, backend=Recorder(brief), dynamic=False, fullgraph=True)
    try:
        wrapped(torch.ones((2, 16), device="cpu"))
    except Unsupported as exc:
        print("segmented fullgraph=True", type(exc).__name__, str(exc).splitlines()[0])
    else:
        raise AssertionError("Expected the explicitly disabled function to interrupt capture")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--brief", action="store_true", help="hide FX node listings")
    p.add_argument("--mixed", action="store_true", help="use float64 on calls 5 and 6 of the shape sweep")
    args = p.parse_args()
    torch.set_num_threads(1)
    print(f"python={platform.python_version()} torch={torch.__version__} device=cpu")
    run_case("whole", compute, (2, 2), False, True, args.brief)
    run_case("segmented", segmented, (2, 2), False, False, args.brief)
    check_fullgraph(args.brief)
    print("batch=" + ",".join(map(str, BATCHES)),
          "float64_calls=" + ("5,6" if args.mixed else "none"))
    for dynamic in (False, True):
        run_case(f"dynamic={dynamic}", compute, BATCHES, dynamic, True, args.brief, args.mixed)
    print("PASS: all successful calls agree with eager execution")


if __name__ == "__main__":
    main()
