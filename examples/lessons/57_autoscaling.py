"""第 57 课 · Kubernetes HPA 怎样把队列长度换成副本数？"""

from math import ceil

def proposals(queue, replicas=2, target=20):
    assert queue >= 0 and replicas > 0 and target > 0
    avg = ceil(queue / target)
    value = ceil(replicas * queue / target)
    bounded = [max(2, min(4, count)) for count in (avg, value)]
    return avg, value, *bounded

for queue in (0, 40, 42, 55, 110):
    print(queue, proposals(queue))
assert proposals(55) == (3, 6, 3, 4)
assert proposals(110)[0] == 6
assert proposals(0)[2] == 2
