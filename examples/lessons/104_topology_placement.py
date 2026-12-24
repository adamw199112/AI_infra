"""第 104 课 · 五张 GPU 都能用，双卡任务为什么先选 4 和 5？"""

from itertools import combinations

def domain(gpu):
    return "A" if gpu < 4 else "B"

def score(ids, nic):
    remote = sum(domain(i) != nic for i in ids)
    pairs = sum(domain(i) != domain(j) for i, j in combinations(ids, 2))
    assert pairs == remote * (len(ids) - remote)
    return remote, pairs, ids

def place(free, count, nic):
    ids = sorted(free)
    if len(ids) != len(set(ids)) or not set(ids) <= set(range(8)):
        raise ValueError("GPU 编号必须唯一且在 0 到 7 之间")
    if count not in range(1, 5) or nic not in ("A", "B"):
        raise ValueError("需要 1 到 4 张卡，网卡位于 A 或 B")
    choices = [score(group, nic) for group in combinations(ids, count)]
    if not choices:
        return None, []
    return choices[0], sorted(choices)

default = [0, 2, 4, 5, 6]
for free, count, nic in [
    (default, 2, "B"), (default, 2, "A"),
    ([0, 2, 4], 2, "B"), ([4], 2, "B"),
]:
    first, choices = place(free, count, nic)
    if not choices:
        print("无解")
        continue
    print(len(choices), "种，按编号", first, "按亲和性", choices[0])

assert place(default, 2, "B")[1][0] == (0, 0, (4, 5))
assert place([0, 2, 4], 2, "B")[1][0] == (1, 1, (0, 4))
assert place([], 1, "A") == (None, [])
