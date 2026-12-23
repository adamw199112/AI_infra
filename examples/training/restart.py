"""Two CPU DDP ranks. Compare a restarted job with a 12-step reference.

python examples/training/restart.py         # requires PyTorch with Gloo
python examples/training/restart.py --csv   # schedule only, standard library
"""
import argparse
import csv
from datetime import timedelta
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

WORLD, LOCAL_BATCH, STEPS = 2, 4, 12


def schedule(args):
    return list(range(args.interval, args.failure + 1, args.interval))


def export_plan(args):
    """Predict only. The training path below discovers commits on disk."""
    candidates = schedule(args)
    if candidates and args.state != "complete":
        candidates.pop()
    saved = candidates[-1] if candidates else 0
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["step", "first_sample", "last_sample", "action"])
    for n in range(1, STEPS + 1):
        action = "keep" if n <= saved else "replay" if n <= args.failure else "new"
        out.writerow([n, (n-1)*8, n*8-1, action])


def worker(rank, root, phase, args):
    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.nn.parallel import DistributedDataParallel as DDP

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD,
                            init_method=(root / (phase + "-store")).as_uri(),
                            timeout=timedelta(seconds=60))

    def build():
        torch.manual_seed(19)
        model = DDP(nn.Sequential(nn.Linear(1, 8), nn.Tanh(), nn.Dropout(.25), nn.Linear(8, 1)))
        opt = torch.optim.SGD(model.parameters(), lr=.04, momentum=.8)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=.8)
        torch.manual_seed(800 + rank)  # independent dropout streams
        return model, opt, scheduler

    def snapshot(job, step):
        model, opt, scheduler = job
        return dict(rank=rank, world=WORLD, step=step, next_sample=step*WORLD*LOCAL_BATCH,
                    model=model.module.state_dict(), optimizer=opt.state_dict(),
                    scheduler=scheduler.state_dict(), rng=torch.get_rng_state())

    def publish(job, step):
        folder = root / f"step-{step:02}"
        folder.mkdir(exist_ok=True)
        state = args.state if step == schedule(args)[-1] else "complete"
        # Synchronous, trusted local files. A missing rank or commit is deliberate.
        if state != "missing" or rank != 1:
            torch.save(snapshot(job, step), folder / f"rank-{rank}.pt")
        dist.barrier()
        if rank == 0 and state == "complete":
            temp = folder / "pending.json"
            temp.write_text(json.dumps(dict(step=step, world=WORLD)))
            temp.replace(folder / "committed.json")
        dist.barrier()

    def train(job, start, end, save=False):
        model, opt, scheduler = job
        for n in range(start, end):
            first = (n*WORLD + rank)*LOCAL_BATCH
            ids = torch.arange(first, first+LOCAL_BATCH, dtype=torch.float32)
            x = (ids[:, None]-48)/48
            opt.zero_grad(set_to_none=True)
            (model(x) - (2*x+.25)).square().mean().backward()
            opt.step()
            scheduler.step()
            if save and n+1 in schedule(args):
                publish(job, n+1)
        return snapshot(job, end)

    def load(file):
        return torch.load(file, map_location="cpu", weights_only=True)

    def restore(job):
        model, opt, scheduler = job
        for folder in sorted(root.glob("step-*"), reverse=True):
            marker = folder / "committed.json"
            if not marker.exists() or not all((folder/f"rank-{i}.pt").exists() for i in range(WORLD)):
                continue
            meta = json.loads(marker.read_text())
            ckpt = load(folder / f"rank-{rank}.pt")
            assert meta["world"] == ckpt["world"] == WORLD and ckpt["rank"] == rank
            assert meta["step"] == ckpt["step"] == int(folder.name.split("-")[1])
            assert ckpt["next_sample"] == ckpt["step"]*WORLD*LOCAL_BATCH
            model.module.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            torch.set_rng_state(ckpt["rng"])  # after model construction
            return ckpt["step"]
        return 0  # rebuild deterministic initial state when no commit is usable

    try:
        reference = root / f"reference-{rank}.pt"
        if phase == "before":
            torch.save(train(build(), 0, STEPS), reference)
            train(build(), 0, args.failure, save=True)
        else:
            job = build()
            start = restore(job)
            check = torch.tensor([start])
            starts = [torch.empty_like(check) for _ in range(WORLD)]
            dist.all_gather(starts, check)
            assert all(t.item() == start for t in starts)
            # A full replay from seed would also pass the final comparison.
            # Independently check that we actually loaded the latest usable step.
            latest = args.failure // args.interval * args.interval
            target = latest if args.state == "complete" else max(0, latest-args.interval)
            assert start == target, (start, target)
            result = train(job, start, STEPS)
            expected = load(reference)
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            dist.barrier()
            if rank == 0:
                print(f"resume={start} next_step={start+1} replay={args.failure-start} "
                      f"next_sample={start*8} final={STEPS}")
                print("PASS ranks=2 model optimizer scheduler rng cursor")
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=int, choices=[2, 3, 4, 6], default=4)
    parser.add_argument("--failure", type=int, choices=range(1, STEPS), default=10,
                        help="number of completed updates when training stops")
    parser.add_argument("--state", choices=["complete", "pending", "missing"], default="pending",
                        help="state of the latest scheduled checkpoint")
    parser.add_argument("--csv", action="store_true", help="print plan only, without PyTorch")
    args = parser.parse_args()
    if args.csv:
        return export_plan(args)
    import torch.multiprocessing as mp
    with TemporaryDirectory(prefix="infra-restart-") as tmp:
        for phase in ("before", "after"):
            mp.spawn(worker, args=(Path(tmp).resolve(), phase, args), nprocs=WORLD, join=True)


if __name__ == "__main__":
    main()
