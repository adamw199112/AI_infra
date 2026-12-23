"""第 52 课 · Prefill 和 Decode 分开，能省下多少时间？"""

def handoff_ms(tokens, reused=0, bandwidth=25, fixed=2):
    assert 0 <= reused <= tokens and bandwidth > 0
    size = (tokens - reused) * 2 * 32 * 8 * 128 * 2
    return fixed + 1000 * (size / 2**30) / bandwidth

assert handoff_ms(8192, 4096) == 22
assert handoff_ms(16384) == 82
free = 0
savings = []
for ready in (0, 8, 16):
    start = max(ready, free)
    free = start + handoff_ms(8192)
    wait = start - ready
    saved = 60 - (free - ready)
    print(ready, start, free, wait, saved)
    savings.append(saved)
assert savings == [18, -16, -50]
