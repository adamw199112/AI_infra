"""第 31 课 · Continuous Batching 与 Chunked Prefill"""

def schedule(budget, cap):
    remaining = 18
    rows = []
    for tick in range(1,100):
        decode = 2 if tick <= 4 else 0
        chunk = min(remaining,cap,budget-decode)
        remaining -= chunk
        rows.append((tick, decode, chunk, remaining))
        if not remaining:
            return rows
a = schedule(8,8)
b = schedule(8,4)
print(a, b)
assert [x[2] for x in a] == [6,6,6]
assert [x[2] for x in b] == [4,4,4,4,2]
