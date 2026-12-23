"""第 58 课 · 冷启动要 60 秒，扩容还来得及吗？"""

arrivals = [90, 90, 210, 210, 210, 90, 90, 90, 90, 90]

def replay(initial):
    assert 1 <= initial <= 4
    ready, queue = initial, 0
    due, rows = [], []
    for i, incoming in enumerate(arrivals, 1):
        ready += due.count(i)
        due = [bucket for bucket in due if bucket > i]
        queue += incoming
        done = min(queue, ready * 60)
        queue -= done
        if queue > 0 and ready + len(due) < 4:
            due.append(i + 1 + 60 // 30)
        assert ready + len(due) <= 4
        rows.append((i, ready, done, queue, len(due)))
    assert sum(row[2] for row in rows) + queue == sum(arrivals)
    return rows

for row in replay(2):
    print(*row)
for initial in (2, 3, 4):
    backlog = [row[3] for row in replay(initial)]
    print(initial, max(backlog), sum(backlog))
assert [row[3] for row in replay(2)] == [0, 0, 90, 180, 270, 180, 30, 0, 0, 0]
assert [max(row[3] for row in replay(n)) for n in (2, 3, 4)] == [270, 90, 0]
