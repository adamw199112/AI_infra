"""第 97 课 · 把小文件装进一个大文件，训练就能读得更快吗？"""

samples = [b"AA", b"cat", b"Z", b"blue", b"xy", b"7"]
data = b"".join(samples)
index = []
pos = 0
for sample in samples:
    index.append((pos, len(sample)))
    pos += len(sample)

def fetch(ids, gap):
    spans = []
    for i in sorted(set(ids), key=lambda j: index[j][0]):
        start, size = index[i]
        if spans and start - spans[-1][1] <= gap:
            spans[-1][1] = start + size
            spans[-1][2].append(i)
        else:
            spans.append([start, start + size, [i]])
    found = {}
    total = 0
    for start, end, members in spans:
        block = data[start:end]
        total += len(block)
        for i in members:
            offset, size = index[i]
            left = offset - start
            found[i] = block[left:left + size]
    assert [found[i] for i in ids] == [samples[i] for i in ids]
    return len(spans), total

for ids, gap, expected in [
    ([4, 1, 3, 2, 1], 0, (1, 10)),
    ([0, 5], 0, (2, 3)),
    ([0, 5], 10, (1, 13)),
]:
    actual = fetch(ids, gap)
    assert actual == expected
    print(ids, gap, actual)
