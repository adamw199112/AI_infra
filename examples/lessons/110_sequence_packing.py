"""第 110 课 · 两条对话打包后，为什么标签全对，模型却看到了别人的答案？"""

lengths = [7, 6]
segment = [s for s, n in enumerate(lengths) for _ in range(n)]
local = [p for n in lengths for p in range(n)]
targets = [i for i, p in enumerate(local) if p >= 4]
values = [1 if s == 0 else 0 for s in segment]

def inspect(isolate, reset_pos):
    positions = local if reset_pos else list(range(len(segment)))
    visible = []
    for i, s in enumerate(segment):
        keys = [j for j in range(i + 1) if not isolate or segment[j] == s]
        visible.append(keys)
    pairs = sum(len(keys) for keys in visible)
    leaks = sum(segment[i] != segment[j]
                for i, keys in enumerate(visible) for j in keys)
    keys = visible[10]
    output = sum(values[j] for j in keys) / len(keys)
    return positions[7], pairs, leaks, output

print("targets", targets)
for isolate in (False, True):
    for reset in (False, True):
        pos, pairs, leaks, output = inspect(isolate, reset)
        print(isolate, reset, pos, pairs, leaks, f"{output:.6f}")

assert targets == [4, 5, 6, 11, 12]
assert all(segment[i - 1] == segment[i] for i in targets)
assert sum(p > 0 for p in local) == 11
assert inspect(False, True) == (0, 91, 42, 7 / 11)
assert inspect(True, True) == (0, 49, 0, 0)
