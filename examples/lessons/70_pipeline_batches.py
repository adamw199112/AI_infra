"""第 70 课 · 微批越多，流水线气泡就越小吗？"""

from collections import deque

def simulate(stages, m, alternate):
    queues = []
    for p in range(stages):
        warm = min(stages - 1 - p, m) if alternate else m
        order = [("F", i) for i in range(warm)]
        for i in range(m - warm):
            order += [("F", i + warm), ("B", i)]
        tail = range(m - warm, m) if alternate else reversed(range(m))
        queues.append(deque(order + [("B", i) for i in tail]))

    done, rows = set(), [[] for _ in queues]
    live, peak = [0] * stages, [0] * stages
    while any(queues):
        finished = []
        for p, q in enumerate(queues):
            rows[p].append("--")
            if not q:
                continue
            op, i = q[0]
            prev = p - 1 if op == "F" else p + 1
            if 0 <= prev < stages and (prev, op, i) not in done:
                continue
            if op == "B":
                assert (p, "F", i) in done
            q.popleft()
            rows[p][-1] = op + str(i)
            live[p] += 1 if op == "F" else -1
            peak[p] = max(peak[p], live[p])
            finished.append((p, op, i))
        assert finished
        done.update(finished)
    assert not any(live) and len(done) == 2 * stages * m
    return rows, peak

for p in (1, 2, 4):
    for m in range(1, 17):
        for alternate in (False, True):
            rows, peak = simulate(p, m, alternate)
            assert len(rows[0]) == 2 * (m + p - 1)
            assert peak[0] == (min(m, p) if alternate else m)
            if (p, m) == (2, 4):
                print("1F1B" if alternate else "GPipe", peak)
                for row in rows:
                    print(" ".join(row))
