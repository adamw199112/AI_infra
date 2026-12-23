"""第 54 课 · 没有空闲 GPU，推理服务怎样滚动发布？"""

slots = 2 * (4 // 2)
startup = 60

def rollout(desired, surge, unavailable, min_ready=0):
    assert (surge, unavailable) in [(1, 0), (0, 1)]
    assert 1 <= desired <= slots
    old, new, now = desired, 0, 0
    times = []
    while old:
        if not surge:
            old -= 1
        if old + new >= slots:
            return "Pending"
        assert old + new >= desired - unavailable
        now += startup + min_ready
        new += 1
        times.append(now)
        if surge:
            old -= 1
        assert old + new == desired
    return times

for case in [(3, 1, 0), (4, 1, 0), (4, 0, 1)]:
    print(case, rollout(*case))
assert rollout(3, 1, 0) == [60, 120, 180]
assert rollout(4, 1, 0) == "Pending"
assert rollout(4, 0, 1) == [60, 120, 180, 240]
assert rollout(3, 1, 0, min_ready=15)[-1] == 225
