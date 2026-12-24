"""第 115 课 · GRPO 每组多采几条回答，哪张卡会先等起来？"""

from statistics import mean, pstdev

groups = [
    ([2, 4, 3, 11], [1, 0, 1, 0]),
    ([4, 3, 6, 3], [1, 1, 1, 1]),
    ([3, 5, 4, 2], [0, 0, 1, 0]),
]
free = [0] * 4
useful = 0
for name, (times, rewards) in zip("ABC", groups):
    for duration in times:
        card = min(range(len(free)), key=free.__getitem__)
        free[card] += duration
    mu, sigma = mean(rewards), pstdev(rewards)
    scores = [(r - mu) / sigma if sigma else 0 for r in rewards]
    if sigma:
        useful += sum(times)
    print(name, [round(x, 3) for x in scores])
idle = max(free) * len(free) - sum(free)
print("loads", free, "idle", idle, "useful", useful)
assert sum(free) == sum(sum(times) for times, _ in groups)
assert idle >= 0 and 0 <= useful <= sum(free)
