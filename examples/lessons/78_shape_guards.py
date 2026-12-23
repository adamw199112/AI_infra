"""第 78 课 · 输入只改了批大小，为什么 torch.compile 又编译了一次？"""

batches = [2, 4, 2, 8, 4, 1, 1, 6]

def replay(dynamic, mixed):
    versions, totals, runs = {}, [], []
    for step, b in enumerate(batches, 1):
        dtype = "float64" if mixed and step in (5, 6) else "float32"
        shape = "B>=2" if dynamic and b >= 2 else b
        key = (dtype, shape)
        if key not in versions:
            versions[key] = len(versions) + 1
        totals.append(len(versions))
        runs.append(versions[key])
    return totals, runs

for mixed in (False, True):
    for dynamic in (False, True):
        print(mixed, dynamic, *replay(dynamic, mixed))

assert replay(False, False)[1] == [1, 2, 1, 3, 2, 4, 4, 5]
assert replay(True, False)[1] == [1, 1, 1, 1, 1, 2, 2, 1]
assert replay(False, True)[0][-1] == 7
assert replay(True, True)[1] == [1, 1, 1, 1, 2, 3, 4, 1]
