"""在临时目录打包变长样本，核对顺序与随机访问。只统计应用层数据文件操作。"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory


def payload(i):
    """偶数样本 6 KiB，奇数样本 10 KiB。ID 前缀能暴露读取顺序错误。"""
    size = (6 + 4 * (i % 2)) * 1024
    return i.to_bytes(4, "little") + Random(i).randbytes(size - 4)


def build(root, count):
    files = [root / f"{i:04d}.bin" for i in range(count)]
    for i, path in enumerate(files):
        path.write_bytes(payload(i))
    data = root / "shard.bin"
    index = root / "index.json"
    entries = []
    with data.open("wb") as stream:
        for path in files:
            sample = path.read_bytes()
            entries.append([stream.tell(), len(sample)])
            stream.write(sample)
    index.write_text(json.dumps(entries), encoding="utf-8")
    return files, data, index


def load_index(index, data, count):
    entries = json.loads(index.read_text(encoding="utf-8"))
    offset = 0
    for start, length in entries:
        if start != offset or length <= 0:
            raise ValueError("索引存在空洞、重叠或无效长度")
        offset += length
    if len(entries) != count or offset != data.stat().st_size:
        raise ValueError("索引与数据文件不匹配")
    return entries


@dataclass
class Stats:
    opens: int = 0
    reads: int = 0
    seeks: int = 0
    nbytes: int = 0

    def read(self, stream, length=-1):
        self.reads += 1
        result = stream.read(length)
        self.nbytes += len(result)
        if length >= 0 and len(result) != length:
            raise ValueError("读取长度不足")
        return result


def separate(files, order, stats):
    for i in order:
        with files[i].open("rb") as stream:
            stats.opens += 1
            yield i, stats.read(stream)


def sequential(data, entries, group, stats):
    with data.open("rb") as stream:
        stats.opens += 1
        for first in range(0, len(entries), group):
            chunk = entries[first:first + group]
            block = stats.read(stream, sum(length for _, length in chunk))
            base = chunk[0][0]
            for i, (offset, length) in enumerate(chunk, first):
                start = offset - base
                yield i, block[start:start + length]


def indexed(data, entries, order, stats):
    with data.open("rb") as stream:
        stats.opens += 1
        for i in order:
            offset, length = entries[i]
            stream.seek(offset)
            stats.seeks += 1
            yield i, stats.read(stream, length)


def verify(name, records, order, stats):
    # 检查返回顺序和完整字节。strict=True 同时拒绝多读或少读样本。
    for expected, (i, sample) in zip(order, records, strict=True):
        if i != expected or sample != payload(expected):
            raise ValueError(f"{name} 样本 {expected} 校验失败")
    print(f"{name:<16} {stats.opens:>5} {stats.reads:>5} {stats.seeks:>5} {stats.nbytes:>9} OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=256, help="样本数，1 到 1024")
    parser.add_argument("--group", type=int, default=16, help="每次顺序读取的样本数，1 到 256")
    args = parser.parse_args()
    if not 1 <= args.samples <= 1024 or not 1 <= args.group <= 256:
        parser.error("需要 1 <= samples <= 1024 且 1 <= group <= 256")

    with TemporaryDirectory(prefix="ai-infra-pack-") as tmp:
        files, data, index = build(Path(tmp), args.samples)
        entries = load_index(index, data, args.samples)
        order = list(range(args.samples))
        shuffled = order.copy()
        Random(97).shuffle(shuffled)
        print("mode              open  read  seek     bytes")
        for name, ids in [("files-sequential", order), ("files-shuffled", shuffled)]:
            stats = Stats()
            verify(name, separate(files, ids, stats), ids, stats)
        stats = Stats()
        verify("pack-sequential", sequential(data, entries, args.group, stats), order, stats)
        stats = Stats()
        verify("pack-shuffled", indexed(data, entries, shuffled, stats), shuffled, stats)


if __name__ == "__main__":
    main()
