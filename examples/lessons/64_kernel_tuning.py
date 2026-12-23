"""第 64 课 · Triton 调参时，怎样证明一个配置值得保留？"""

from statistics import median

# (BM, GROUP): correct, forward round, reverse round
samples = {
    (64, 1): (True,  [99, 100, 103], [101, 99, 100]),
    (64, 2): (True,  [94, 96, 95],   [96, 95, 97]),
    (128, 1): (False, [80, 84, 82],  [85, 82, 83]),
    (128, 2): (True,  [90, 91, 93],  [99, 100, 104]),
}
base = (64, 1)
times = {cfg: (median(x), median(y))
         for cfg, (ok, x, y) in samples.items() if ok}
eligible = [base]
for cfg, rounds in times.items():
    ratios = [t / ref for t, ref in zip(rounds, times[base])]
    print(cfg, rounds, ratios)
    if max(ratios) <= 0.97:
        eligible.append(cfg)
winner = min(eligible, key=lambda cfg: max(times[cfg]))
assert winner == (64, 2)
assert (128, 1) not in times
