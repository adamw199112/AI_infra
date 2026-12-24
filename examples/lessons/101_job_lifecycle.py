"""第 101 课 · 训练作业提交后，第一批数据为什么迟迟没跑起来？"""

from itertools import pairwise

events = {
    "Job":   [0,   5,  35, 300, 330, 930, 936],
    "Slurm": [0, 120, 300, 305, 330, 930, 936],
}

for name, times in events.items():
    assert len(times) == 7 and times == sorted(times)
    spans = [end - start for start, end in pairwise(times)]
    before, wait, launch, init, work, finish = spans
    first_batch = before + wait + launch + init
    print(name, spans, "first_batch", first_batch, "total", sum(spans))
    assert first_batch == times[4] - times[0]
    assert sum(spans) == times[-1] - times[0]
    assert work == 600 and finish == 6
