"""第 47 课 · 专家并行怎样把结果送回原来的 Token？"""

routes = [[0, 1], [0, 2], [0, 1], [0, 3],
          [0, 2], [0, 3], [2, 3], [1, 3]]
weights = [0.75, 0.25]
cards = range(2)
send = [[[] for dst in cards] for src in cards]
back = [[[] for src in cards] for dst in cards]

for t, pair in enumerate(routes):
    src, pos = divmod(t, 4)
    for k, e in enumerate(pair):
        send[src][e // 2].append((e, pos, k, t + 1))

matrix = [[len(part) for part in row] for row in send]
assert matrix == [[6, 2], [3, 5]]
for dst in cards:
    inbox = [(e, src, pos, k, x) for src in cards
             for e, pos, k, x in send[src][dst]]
    for e, src, pos, k, x in sorted(inbox):
        assert e // 2 == dst
        back[dst][src].append((pos, k, (e + 1) * x))

out = [0.0] * len(routes)
seen = set()
for src in cards:
    for dst in cards:
        for pos, k, value in reversed(back[dst][src]):
            t = 4 * src + pos
            assert (t, k) not in seen
            seen.add((t, k))
            out[t] += weights[k] * value

reference = [sum(w * (e + 1) * (t + 1) for w, e in zip(weights, pair))
             for t, pair in enumerate(routes)]
assert len(seen) == 16 and out == reference
remote = matrix[0][1] + matrix[1][0]
print(out)
print("round trip KiB", 2 * remote * 4096 * 2 // 1024)
