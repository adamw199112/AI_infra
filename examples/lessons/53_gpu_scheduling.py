"""第 53 课 · 集群还空着两张 GPU，为什么 Pod 一直 Pending？"""

allocatable = {"A": 4, "B": 4}
ready = {"A": 1, "B": 1}
gpus = 2

def plan(other):
    free = {n: count - ready[n] * gpus - other[n]
            for n, count in allocatable.items()}
    assert min(free.values()) >= 0
    eligible = [n for n, count in free.items() if count >= gpus]
    slots = sum(count // gpus for count in free.values())
    pooled = sum(free.values()) // gpus
    print(free, "pooled", pooled, "slots", slots, "nodes", eligible)
    return slots, eligible

assert plan({"A": 0, "B": 0}) == (2, ["A", "B"])
assert plan({"A": 1, "B": 1}) == (0, [])
assert plan({"A": 0, "B": 2}) == (1, ["A"])
