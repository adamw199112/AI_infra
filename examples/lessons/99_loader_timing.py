"""第 99 课 · 数据多读了 20 毫秒，训练为什么只等了 2 毫秒？"""

# Measured steps 19 to 23, trial 1, workers 2, prefetch_factor 1.
rows = [
    (88, 775796, 6092785),
    (92, 991414, 6092841),
    (96, 17140110, 6098771),
    (100, 250687, 6089874),
    (104, 13021029, 6164654),
]
assert [r[0] for r in rows] == list(range(88, 108, 4))
wait = sum(w for _, w, _ in rows)
elapsed = wait + sum(c for _, _, c in rows)
peak = max(range(len(rows)), key=lambda i: rows[i][1])
print("peak step", 19 + peak, "first id", rows[peak][0])
print(f"wait {wait / 1e6:.3f} ms, elapsed {elapsed / 1e6:.3f} ms")
print(f"wait share {100 * wait / elapsed:.2f}%")
assert rows[peak][0] == 96 and 0 < wait < elapsed
