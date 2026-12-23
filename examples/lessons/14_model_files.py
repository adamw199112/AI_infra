"""第 14 课 · 从 Hugging Face 模型文件读懂模型结构"""

import json, math, struct
config = json.loads('{"hidden_size":64,"num_attention_heads":4,'
                    '"num_key_value_heads":2,"intermediate_size":160}')
h, q = config["hidden_size"], config["num_attention_heads"]
kv, mid = config["num_key_value_heads"], config["intermediate_size"]
d = h // q
layer = 2*h*d*(q+kv) + 3*h*mid
header = {"q_proj.weight": {"dtype":"BF16", "shape":[q*d,h],
                            "data_offsets":[0,8192]}}
raw = json.dumps(header).encode()
prefix = struct.pack("<Q",len(raw)) + raw
size, = struct.unpack("<Q",prefix[:8])
tensor = json.loads(prefix[8:8+size])["q_proj.weight"]
start, end = tensor["data_offsets"]
print(layer, tensor, 8+size+start)
assert end-start == 2*math.prod(tensor["shape"])
assert layer == 43008
