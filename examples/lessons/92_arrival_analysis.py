"""第 92 课 · 多机训练变慢，先查网络还是先查进程？"""

from statistics import median

# First five 4 KiB baseline rounds, in nanoseconds.
stamps = [
    (0, 590314, 88560, 595256),
    (0, 455781, 26998, 465710),
    (0, 376821, 13970, 372577),
    (11476, 1062164, 0, 1094654),
    (0, 845755, 493160, 886799),
]
gaps = [abs(a - c) for a, b, c, d in stamps]
tails = [max(b, d) - max(a, c) for a, b, c, d in stamps]
windows = [max(b, d) - min(a, c) for a, b, c, d in stamps]
assert all(g + t == w for g, t, w in zip(gaps, tails, windows))

# Find a real round with the median window.
i = windows.index(median(windows))
print(i + 1, gaps[i], tails[i], windows[i])
print(median(gaps) + median(tails), median(windows))
assert median(gaps) + median(tails) != median(windows)
