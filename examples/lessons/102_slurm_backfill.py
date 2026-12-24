"""第 102 课 · 低优先级作业先启动，会让排在前面的作业更晚吗？"""

def schedule(cards, limit, backfill):
    used = [6] * 10 + [8] * 12 + [0] * limit
    earliest = 0 if backfill else 22
    for start in range(earliest, 23):
        end = start + limit
        if all(used[t] + cards <= 8 for t in range(start, end)):
            for t in range(start, end):
                used[t] += cards
            idle = sum(8 - n for n in used[:10])
            assert sum(used) == 6 * 10 + 8 * 12 + cards * limit
            assert max(used) <= 8
            return start, end, max(22, end), idle
    raise ValueError("no feasible interval")

for cards, limit in [(2, 8), (2, 10), (1, 11), (3, 4)]:
    fifo = schedule(cards, limit, False)
    fill = schedule(cards, limit, True)
    print(cards, limit, "FIFO", fifo, "backfill", fill)

assert schedule(2, 8, True) == (0, 8, 22, 4)
assert schedule(2, 10, True) == (0, 10, 22, 0)
assert schedule(1, 11, True)[0] == 22
assert schedule(3, 4, True)[0] == 22
