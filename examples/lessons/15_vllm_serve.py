"""第 15 课 · 从零搭建 vLLM 推理服务"""

reply = {"choices":[{"message":{"content":"GPU 适合并行计算。"},
                     "finish_reason":"stop"}],
         "usage":{"prompt_tokens":26,"completion_tokens":8,"total_tokens":34}}
choice, = reply["choices"]
usage = reply["usage"]
assert choice["message"]["content"].strip()
assert usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"]
assert usage["completion_tokens"] <= 64
print(choice["finish_reason"], 2048-usage["total_tokens"])
