"""第 103 课 · 两张 GPU 上报八个名额，每个任务能独享四分之一吗？"""

replicas = 4
budget = 36
peaks = {0: [14, 10, 8], 1: [14, 14]}

def inspect(cards):
    free = {}
    for gpu, jobs in cards.items():
        slots = replicas - len(jobs)
        memory = budget - sum(jobs)
        if slots < 0 or memory < 0:
            raise ValueError(f"GPU {gpu} 已超预算")
        free[gpu] = (slots, memory)
    return free

def candidates(free, need):
    return [gpu for gpu, (slots, memory) in free.items()
            if slots >= 1 and memory >= need]

free = inspect(peaks)
print("剩余名额", sum(s for s, _ in free.values()))
print("剩余预算合计", sum(m for _, m in free.values()), "GiB")
for need, expected in [(9, []), (8, [1]), (4, [0, 1])]:
    result = candidates(free, need)
    assert result == expected
    print(need, "GiB 的候选卡", result)

full = inspect({0: [2, 2, 2, 2]})
assert candidates(full, 1) == []
