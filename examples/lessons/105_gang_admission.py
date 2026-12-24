"""第 105 课 · 四张 GPU 都分出去了，为什么两个作业都练不起来？"""

def allocate(gpus, a, b, gang):
    need = {"A": a, "B": b}
    held = {"A": 0, "B": 0}
    free = gpus
    if gang:
        for job, count in need.items():
            if count <= free:
                held[job] = count
                free -= count
    else:
        for i in range(1, max(a, b) + 1):
            for job, count in need.items():
                if i <= count and free > 0:
                    held[job] += 1
                    free -= 1

    complete = [job for job in need if held[job] == need[job]]
    partial = sum(held[job] for job in need if job not in complete)
    assert free + partial + sum(need[job] for job in complete) == gpus
    return "+".join(complete) or "-", free, partial

for case in [(4, 3, 3), (5, 3, 3), (3, 4, 2), (6, 3, 3)]:
    print(case, allocate(*case, False), allocate(*case, True))
assert allocate(4, 3, 3, False) == ("-", 0, 4)
assert allocate(3, 4, 2, True) == ("B", 1, 0)
assert allocate(8, 2, 2, True) == ("A+B", 4, 0)
