"""第 85 课 · InfiniBand 和 RoCEv2 怎样把数据送到另一台机器？"""

from math import isclose

flow_mb = 64
host_gbps = 100
uplink_gbps = 200

def lower_bound_ms(flows_per_link):
    # 十进制 MB 乘 8 得到 Mbit，1 Gbit/s 等于 1 Mbit/ms。
    one_host = flow_mb * 8 / host_gbps
    links = [n * flow_mb * 8 / uplink_gbps for n in flows_per_link]
    return max(one_host, *links)

for split in [(1, 0), (4, 4), (6, 2), (8, 0)]:
    print(split, f"{lower_bound_ms(split):.2f} ms")

assert isclose(lower_bound_ms((1, 0)), 5.12)
assert isclose(lower_bound_ms((4, 4)), 10.24)
assert isclose(lower_bound_ms((6, 2)), 15.36)
assert isclose(lower_bound_ms((8, 0)), 20.48)
