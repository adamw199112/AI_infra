"""第 55 课 · 首字变慢，怎样从客户端查到 vLLM 队列？"""

# replica, send, first, last, tokens, queue_ms, prefill_ms
rows = [("A", 100, 310, 510, 5, 20, 150),
        ("A", 200, 1130, 1130, 1, 30, 850),
        ("B", 300, 1620, 1820, 5, 1100, 160),
        ("B", 400, 2750, 3350, 5, 120, 180)]
result = []
for replica, s, f, e, n, queue, prefill in rows:
    ttft = f - s
    tpot = (e - f) / (n - 1) if n > 1 else None
    gap = ttft - queue - prefill
    result.append((ttft, tpot, gap))
    print(replica, ttft, tpot, gap)
assert result == [(210, 50, 40), (930, None, 50),
                  (1320, 50, 60), (2350, 150, 2050)]
