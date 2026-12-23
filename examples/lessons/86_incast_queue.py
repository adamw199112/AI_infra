"""第 86 课 · 四台机器同时发送，交换机队列多久会满？"""

def incast(senders=4, port=200, duration=8, capacity=256):
    incoming = senders * 100 / 8  # kB/微秒
    service = port / 8
    queue = [0]
    sent = lost = 0
    t = 0
    while t < duration or queue[-1] > 0:
        arrived = incoming if t < duration else 0
        available = queue[-1] + arrived
        outgoing = min(available, service)
        remaining = available - outgoing
        sent += outgoing
        lost += max(0, remaining - capacity)
        queue.append(min(remaining, capacity))
        t += 1
        assert min(t, duration) * incoming == sent + lost + queue[-1]
    return queue, sent, lost, max(queue) / service

for capacity in (256, 128, 64):
    queue, sent, lost, drain = incast(capacity=capacity)
    first = next((t for t, q in enumerate(queue) if q >= 128), None)
    print(capacity, max(queue), first, sent, lost, drain)

assert incast()[0][5:9] == [125, 150, 175, 200]
assert incast()[1:] == (400, 0, 8)
assert incast(capacity=128)[1:] == (328, 72, 5.12)
assert incast(port=400)[1:] == (400, 0, 0)
