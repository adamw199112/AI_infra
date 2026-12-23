"""第 96 课 · 第六批突然变慢，提前准备几批才够？"""

def replay(q, slow=20, compute=8):
    starts = []
    produced = end = waiting = 0
    for i in range(1, 13):
        free = starts[i - q - 1] if i > q else 0
        produced = max(produced, free) + (slow if i == 6 else 4)
        start = max(produced, end)
        starts.append(start)
        waiting += start - end
        end = start + compute
    assert end == 12 * compute + waiting
    return waiting, end

print("Q wait_ms total_ms")
for q in range(1, 7):
    print(q, *replay(q))
assert replay(2) == (8, 104)
assert replay(3, slow=36) == (16, 112)
assert all(replay(q, compute=4) == (20, 68) for q in range(1, 7))
