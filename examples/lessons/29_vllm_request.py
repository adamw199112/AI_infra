"""第 29 课 · 一次请求在 vLLM 中经历了什么？"""

def trace(extra):
    stamps = [0, 8, 38+extra, 62+extra, 87+extra, 95+extra]
    names = ["frontend","queue","chunk_1","chunk_2_and_sample","return"]
    spans = dict(zip(names, [b-a for a,b in zip(stamps,stamps[1:])]))
    assert sum(spans.values()) == stamps[-1]
    return stamps[-1], spans
baseline, a = trace(0)
slow, b = trace(100)
print(baseline, a, slow, b)
assert slow-baseline == b["queue"]-a["queue"] == 100
