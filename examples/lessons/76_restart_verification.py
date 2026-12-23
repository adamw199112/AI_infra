"""第 76 课 · 双进程断点续训，怎样证明恢复结果一致？"""

def restart(records, finished=10):
    usable = [n for n, committed, ranks in records
              if n <= finished and committed and ranks == {0, 1}]
    saved = max(usable, default=0)
    batches = [list(range(step*8, step*8+8)) for step in range(saved, 12)]
    assert list(range(8*saved)) + sum(batches, []) == list(range(96))
    return saved, finished - saved, batches[0]

prior = [(4, True, {0, 1})]
for latest in [(8, False, {0, 1}), (8, True, {0, 1}), (8, False, {0})]:
    print(*restart(prior + [latest]))
assert restart(prior + [(8, True, {0})])[:2] == (4, 6)
assert restart([], finished=2)[:2] == (0, 2)
