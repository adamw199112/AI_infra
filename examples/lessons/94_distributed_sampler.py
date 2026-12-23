"""第 94 课 · 两个 drop_last 开关，为什么一个丢两条，另一个又丢三条？"""

def plan(n, replicas, batch, sampler_drop=False, loader_drop=False):
    m = n // replicas if sampler_drop else (n + replicas - 1) // replicas
    indices = [i % n for i in range(m * replicas)]
    rows = [indices[r::replicas] for r in range(replicas)]
    batches = []
    for row in rows:
        keep = m - m % batch if loader_drop else m
        batches.append([row[i:i + batch] for i in range(0, keep, batch)])
    used = [x for local in batches for group in local for x in group]
    total, unique = len(used), len(set(used))
    return rows, batches, (total, unique, total - unique, n - unique)

for sampler_drop in (False, True):
    for loader_drop in (False, True):
        _, batches, stats = plan(17, 3, 2, sampler_drop, loader_drop)
        print(sampler_drop, loader_drop, batches[2], stats)

assert plan(17, 3, 2)[2] == (18, 17, 1, 0)
assert plan(17, 3, 2, True, True)[2] == (12, 12, 0, 5)
assert plan(13, 3, 2, False, True)[2] == (12, 12, 0, 1)
assert plan(1, 4, 2)[2] == (4, 1, 3, 0)
