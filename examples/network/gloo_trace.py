"""第 91 课 · 用本机两个 CPU 进程记录同步 AllReduce 入口和返回时刻。"""

import argparse
import json
import os
from pathlib import Path
import platform
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSON file for all timing samples")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    if os.getenv("WORLD_SIZE") != "2" or os.getenv("LOCAL_WORLD_SIZE") != "2":
        parser.error("run with torchrun --standalone --nproc-per-node=2")
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        result = {
            "torch": str(torch.__version__), "python": platform.python_version(),
            "system": platform.system(), "backend": "gloo", "interface": "lo",
            "ranks": 2, "dtype": "float32", "threads": 1,
            "delay_ms": 5, "warmup": 5, "rounds": 15, "groups": []
        }
        for size in (4096, 262144, 4194304):
            data = torch.empty(size // 4, dtype=torch.float32)
            groups = {late: [] for late in (-1, 0, 1)}
            for _ in range(result["warmup"]):
                data.fill_(rank + 1)
                dist.all_reduce(data)
                assert torch.all(data == 3).item()
            for i in range(result["rounds"]):
                # Rotate which condition runs first in a round.
                for j in range(3):
                    late = (i + j) % 3 - 1
                    data.fill_(rank + 1)
                    dist.barrier()
                    if late == rank:
                        time.sleep(result["delay_ms"] / 1000)
                    start = time.monotonic_ns()
                    dist.all_reduce(data, op=dist.ReduceOp.SUM)
                    end = time.monotonic_ns()
                    good = int(torch.all(data == 3).item())
                    stamp = torch.tensor([start, end, good], dtype=torch.int64)
                    pair = [torch.empty_like(stamp) for _ in range(2)]
                    dist.all_gather(pair, stamp)
                    if any(t[2].item() != 1 for t in pair):
                        raise RuntimeError(f"wrong reduction: {size=}, {i=}, {late=}")
                    zero = min(t[0].item() for t in pair)
                    groups[late].append([int(t[k]) - zero for t in pair for k in (0, 1)])
            for late, samples in groups.items():
                result["groups"].append({"bytes": size, "late": late, "ns": samples})
        if rank == 0:
            with args.output.open("x", encoding="utf-8") as out:
                json.dump(result, out, separators=(",", ":"))
                out.write("\n")
            print("PASS", len(result["groups"]) * result["rounds"], "timed AllReduces")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
