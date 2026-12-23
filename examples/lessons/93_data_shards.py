"""第 93 课 · 八个文件分给四个读取进程，怎样查出样本重读和漏读？"""

from collections import Counter

shards = ((0, 1), (2, 3, 4), (5, 6), (7, 8),
          (9,), (10, 11), (12, 13, 14), (15, 16))
expected = Counter(range(17))

def assign(files, ranks=2, workers=2):
    streams = {}
    for rank in range(ranks):
        for worker in range(workers):
            start = rank * workers + worker
            owned = files[start::ranks * workers]
            streams[rank, worker] = [x for shard in owned for x in shard]
    return streams

def audit(streams):
    seen = Counter(x for stream in streams.values() for x in stream)
    return seen.total(), dict(seen - expected), dict(expected - seen)

streams = assign(shards)
for owner, ids in streams.items():
    print(owner, ids)
print("original", audit(streams))

changed = list(shards)
changed[5] = (10, 9)
print("changed", audit(assign(changed)))
assert audit(streams) == (17, {}, {})
assert audit(assign(changed)) == (17, {9: 1}, {11: 1})
