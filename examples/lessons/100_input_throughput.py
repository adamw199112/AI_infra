"""第 100 课 · 训练吞吐提高了 21.51%，怎样验证这次优化？"""

from statistics import mean

# (sum of wait_ns, sum of total_ns) in each trial for two workers
runs = {
    1: [(98533931, 318192513), (100793067, 322422833), (106314488, 327150848)],
    4: [(38324784, 260892147), (57680061, 280997254), (34794538, 254549522)],
}
rates = {}
for depth, pairs in runs.items():
    samples = 36 * 4
    seconds = sum(t for _, t in pairs) / 1e9
    rate = len(pairs) * samples / seconds
    rates[depth] = rate
    average = mean(samples * 1e9 / t for _, t in pairs)
    wait_pct = 100 * sum(w for w, _ in pairs) / sum(t for _, t in pairs)
    print(depth, f"{rate:.2f}", f"{average:.2f}", f"{wait_pct:.2f}%")
    assert all(0 < w < t for w, t in pairs)
print(f"throughput change {(rates[4] / rates[1] - 1) * 100:.2f}%")
print(f"elapsed change {(rates[1] / rates[4] - 1) * 100:.2f}%")
