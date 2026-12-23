"""第 65 课 · 内核快了四倍，整步为什么只快了 40 微秒？"""

def step(duration, submit, parallel):
    start = max(80, submit)
    finish = start + duration
    join = max(finish, parallel)
    return start, finish, join, join + 20

for submit, parallel in [(120, 240), (120, 100), (60, 240)]:
    times = [step(d, submit, parallel)[-1] for d in (160, 80, 40)]
    print(submit, parallel, times, times[0] - times[2])

assert step(40, 120, 240) == (120, 160, 240, 260)
assert step(40, 60, 240)[0] == 80
assert step(160, 120, 100)[-1] - step(40, 120, 100)[-1] == 120
