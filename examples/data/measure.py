"""Lesson 99. Real CPU DataLoader timings with controlled synthetic delays."""
import argparse
import json
import platform
import struct
import tempfile
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

BATCH, WARM, STEPS = 4, 4, 36
SLOW = (9, 21, 33)
OPTIONS = [(0, None), (1, 2), (2, 1), (2, 4)]
RECORD = 4096


class Records(Dataset):
    def __init__(self, path):
        self.path = path
        self.stream = None

    def __len__(self):
        return BATCH * (WARM + STEPS)

    def __getitem__(self, index):
        # Lazy open so each process has its own file offset.
        if self.stream is None:
            self.stream = self.path.open("rb")
        self.stream.seek(index * RECORD)
        item, = struct.unpack_from("<I", self.stream.read(RECORD))
        time.sleep(0.002)
        if index % BATCH == 0 and index // BATCH + 1 - WARM in SLOW:
            time.sleep(0.020)
        return item


def run(path, workers, depth):
    data = Records(path)
    loader = DataLoader(data, batch_size=BATCH, num_workers=workers,
                        prefetch_factor=depth, shuffle=False, drop_last=False,
                        generator=torch.Generator().manual_seed(93))
    seen, rows = [], []
    clock = time.perf_counter_ns
    start = clock()
    it = iter(loader)
    for _ in range(WARM):
        seen.extend(next(it).tolist())
        time.sleep(0.006)
    before = clock()
    warmup = before - start
    for _ in range(STEPS):
        batch = next(it)
        got = clock()
        ids = batch.tolist()
        seen.extend(ids)
        time.sleep(0.006)
        end = clock()
        rows.append([ids[0], got - before, end - got])
        before = end
    if next(it, None) is not None or seen != list(range(len(data))):
        raise RuntimeError("sample order or coverage mismatch")
    if data.stream:
        data.stream.close()
    return dict(workers=workers, prefetch=depth, warmup_ns=warmup, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="a new JSON file")
    output = parser.parse_args().output
    if output.exists():
        parser.error("choose a new file to preserve previous measurements")
    torch.set_num_threads(1)
    trace = dict(torch=str(torch.__version__), python=platform.python_version(),
                 system=platform.system(), batch=BATCH, warmup=WARM, steps=STEPS,
                 slow=SLOW, trials=3, runs=[])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "records.bin"
        with path.open("wb") as out:
            for index in range(len(Records(path))):
                out.write(struct.pack("<I", index).ljust(RECORD, b"\0"))
        for trial in range(trace["trials"]):
            for options in OPTIONS[trial:] + OPTIONS[:trial]:
                result = run(path, *options)
                result["trial"] = trial + 1
                trace["runs"].append(result)
    with output.open("x", encoding="utf-8") as out:
        json.dump(trace, out, separators=(",", ":"))
        out.write("\n")
    print(f"Verified {len(trace['runs'])} runs of {STEPS} timed batches")


if __name__ == "__main__":
    main()
