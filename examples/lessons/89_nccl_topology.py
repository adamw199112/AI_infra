"""第 89 课 · 同样八块 GPU，为什么一条环的跨机流量能差四倍？"""

orders = {
    "连续": [0, 1, 2, 3, 4, 5, 6, 7],
    "成对": [0, 1, 4, 5, 2, 3, 6, 7],
    "交错": [0, 4, 1, 5, 2, 6, 3, 7],
}

def ring(order, gbps):
    assert sorted(order) == list(range(8))
    n = len(order)
    edge_mib = 2 * (n - 1) * 64 // n
    sent = [0, 0]
    cross = []
    for src, dst in zip(order, order[1:] + order[:1]):
        if src // 4 != dst // 4:
            sent[src // 4] += edge_mib
            cross.append((src, dst))
    ms = max(sent) * 2**20 * 8 / (gbps * 10**9) * 1000
    return cross, sent, ms

for name, order in orders.items():
    cross, sent, ms = ring(order, 200)
    assert sent[0] == sent[1] == 112 * len(cross) // 2
    print(name, cross, sent, f"{ms:.3f} ms")
    assert ring(order, 100)[2] == 2 * ms
    assert ring(order, 400)[2] == ms / 2
