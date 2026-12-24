"""第 116 课 · 后训练回放实战 · 八张卡怎样分给生成和训练？"""

from math import ceil

batches = [(14, 34, 8), (19, 60, 12), (25, 41, 8),
           (16, 57, 12), (18, 38, 8), (17, 62, 12)]
sampler = trainer = accepted = 0
for i, (duration, work, count) in enumerate(batches, 1):
    sampler += duration + 2
    start = max(sampler, trainer)
    trainer = start + 2 + ceil(work / 4)
    accepted += count
    print(i, sampler, start, trainer)
    if i % 2 == 0:
        sampler = trainer = trainer + 4
print("seconds", trainer, "accepted", accepted)
print("GPU-min", round(8 * trainer / 60, 2))
assert accepted == 60 and trainer == 185
