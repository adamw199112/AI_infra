"""第 51 课 · 八张 GPU 怎么分给推理服务？"""

from math import ceil

cards, requests = 8, 32
kv_gib = 2 * 32 * 8 * 128 * 2 * 8192 / 2**30
plans = []
for tp in (1, 2, 4):
    for pp in (1, 2):
        dp = cards // (tp * pp)
        assert dp * tp * pp == cards
        assert 8 % tp == 0 and 32 % pp == 0
        busiest = ceil(requests / dp)
        weight = 36 / (tp * pp)
        cache = busiest * kv_gib / (tp * pp)
        total = weight + cache + 4
        print(dp, tp, pp, weight, cache, total, total <= 24)
        if total <= 24:
            plans.append((dp, tp, pp))
assert kv_gib == 1
assert plans == [(2, 2, 2), (2, 4, 1), (1, 4, 2)]
