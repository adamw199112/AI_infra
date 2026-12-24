"""第 123 课 · 总分提高了，为什么关键业务反而退步了？"""

from math import sqrt

# 每组依次是题数、基线错题、候选错题。
groups = {
    "F": (40, {1, 2, 5, 6, 12, 13, 17, 18, 22, 24, 27, 30, 32, 39},
          {1, 8, 12, 22, 30, 35}),
    "K": (20, {6, 12, 16, 18}, {3, 6, 7, 14, 16, 18, 19}),
}

def wilson(x, n, z=1.96):
    if not 0 <= x <= n or n == 0:
        raise ValueError("need 0 <= hits <= n and n > 0")
    center = (x + z*z/2) / (n + z*z)
    half = z * sqrt(x * (n-x) / n + z*z/4) / (n + z*z)
    return max(0, center-half), min(1, center+half)

rates = {}
for name, (n, old, new) in groups.items():
    rates[name] = (1 - len(old)/n, 1 - len(new)/n)
    lost = [f"{name}{i:02d}" for i in sorted(new - old)]
    low, high = wilson(n - len(new), n)
    print(name, "gains", len(old - new), "lost", lost, f"{low:.2%}..{high:.2%}")

for w in (20/60, 0.4, 0.8):
    base, candidate = [(1-w)*f + w*k for f, k in zip(rates["F"], rates["K"])]
    print(f"{w:.2%}", f"{base:.2%}", f"{candidate:.2%}",
          f"{100*(candidate-base):+.2f} pp")

assert wilson(20, 20)[0] > 0.83
assert wilson(0, 20)[1] < 0.17
