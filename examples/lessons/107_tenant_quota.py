"""第 107 课 · 每队配额四张卡，为什么另一队能先用八张？"""

quota = {"A": 4, "B": 4}
used = {"A": 6, "B": 0}
heads = [(1, "A5", 2), (2, "B1", 2)]
free = 8 - sum(used.values())
fits = [r for r in heads if r[2] <= free]
local = [r for r in fits if used[r[1][0]] + r[2] <= quota[r[1][0]]]
if not fits:
    print("wait for the next release")
else:
    _, name, size = min(local or fits)
    print("shared", min(fits)[1], "borrow", name)
    used[name[0]] += size
    free -= size
borrowed = sum(max(0, used[t] - quota[t]) for t in quota)
unused = sum(max(0, quota[t] - used[t]) for t in quota)
print("unused", unused, "free", free, "borrowed", borrowed)
assert free >= 0 and unused == free + borrowed
