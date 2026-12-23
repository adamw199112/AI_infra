"""第 37 课 · 把权重压到 INT4，真实存储能省多少？"""

import struct

w = [-1.75, 1.75, .51, -.49, 0., .74, -.74, .26]
scale = max(map(abs, w))/7 or 1.
header = struct.pack("<e", scale)
s, = struct.unpack("<e", header)
codes = [min(7, max(-7, round(x/s))) + 7 for x in w]
data = bytes(a | (b << 4) for a,b in zip(codes[::2], codes[1::2]))
unpacked = [c for b in data for c in (b & 15, b >> 4)]
restored = [(c-7)*s for c in unpacked]
print(data.hex(), len(data)+len(header), restored)
assert data[0] == 0xe0 and unpacked == codes
assert max(abs(x-y) for x,y in zip(w,restored)) <= s/2
