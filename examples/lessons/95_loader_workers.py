"""第 95 课 · DataLoader 已经做好两批，为什么训练还在等？"""

cost = [15, 2, 3, 4]
free = [0, 0]
ready = {}
for batch, ms in enumerate(cost, 1):
    worker = (batch - 1) % 2
    free[worker] += ms
    ready[batch] = free[worker]

def train(order):
    end = 0
    starts = []
    for batch in order:
        start = max(end, ready[batch])
        starts.append(start)
        end = start + 4
    return starts, end

ordered = sorted(ready)
finished = sorted(ready, key=ready.get)
print("ready", ready)
for order in [ordered, finished]:
    starts, end = train(order)
    print(order, starts, end)
assert train(ordered) == ([15, 19, 23, 27], 31)
assert train(finished) == ([2, 6, 15, 19], 23)
