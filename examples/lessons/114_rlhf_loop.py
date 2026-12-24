"""第 114 课 · RLHF 采样的回答，怎样进入下一轮训练？"""

from math import isclose
from statistics import mean, pstdev

def relative(rewards):
    center, scale = mean(rewards), pstdev(rewards)
    return [(r - center) / scale if scale else 0.0 for r in rewards]

def clipped(ratio, advantage, eps=0.2):
    limited = min(1 + eps, max(1 - eps, ratio))
    return min(ratio * advantage, limited * advantage)

rewards = [1, 0, 1, 0]
ppo = [r - 0.4 for r in rewards]
print("PPO", ppo)
print("GRPO", relative(rewards))
ratio = 0.45 / 0.30
print("terms", *(round(clipped(ratio, a), 2) for a in ppo[:2]))

used = 0
for gap in (0, 1, 2):
    accepted = len(rewards) if 0 <= gap <= 1 else 0
    used += accepted
    print("gap", gap, "used", accepted, "dropped", len(rewards) - accepted)

assert used == 8
assert relative([1, 1, 1, 1]) == [0.0] * 4
assert isclose(clipped(1.5, 0.6), 0.72)
assert isclose(clipped(1.5, -0.4), -0.6)
