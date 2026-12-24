"""第 113 课 · 一条提示词，两份回答，DPO 为什么要算 68 个 token？"""

from math import exp, log1p, isclose

# Each list holds log probabilities of the actual response tokens.
policy = {"A": [-0.5, -1, -1, -0.5], "B": [-1] * 6}
reference = {"A": [-1] * 4, "B": [-0.5, -1, -1, -1, -1, -0.5]}
cached = {k: sum(v) for k, v in reference.items()}

def dpo(beta, swap=False, cache=False):
    win, lose = ("B", "A") if swap else ("A", "B")
    tokens = sum(12 + len(v) for v in policy.values())
    scores = {}
    for k in (win, lose):
        ref = cached[k] if cache else sum(reference[k])
        scores[k] = sum(policy[k]) - ref
    z = beta * (scores[win] - scores[lose])
    loss = max(0, -z) + log1p(exp(-abs(z)))
    return z, loss, tokens if cache else 2 * tokens

for swap, cache in [(False, False), (False, True), (True, True)]:
    z, loss, tokens = dpo(0.1, swap, cache)
    print(f"z={z:.1f} loss={loss:.6f} tokens={tokens}")
for beta in (0.1, 0.2, 0.5, 1.0):
    z, loss, _ = dpo(beta)
    assert dpo(beta, cache=True) == (z, loss, 34)
    assert isclose(dpo(beta, swap=True)[1] - loss, z)
