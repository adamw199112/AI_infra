"""第 44 课 · CPU 实测，五种草稿策略能省下多少次前向？"""

from statistics import median
base = [83.358,75.727,109.630,84.255,82.399,80.001,
        83.322,81.112,79.579,78.941,87.970,92.217]
delta8 = [12.180,16.887,14.162,12.885,14.600,11.859,
          16.308,13.108,11.860,12.659,12.126,12.640]
print(median(base),median(delta8),median(base)/median(delta8))
for calls, accepted, proposed in [(207,49,763),(60,196,212),(39,217,249)]:
    assert calls+accepted==256
    print("output/call",256/calls,"accepted/proposed",accepted/proposed)
assert round(median(base)/median(delta8),2)==6.49
