"""第 109 课 · SFT 的一条对话里，哪些 Token 应该计算损失？"""

from math import log

tokens = ["开始", "用户", "问题", "助手", "甲", "乙", "结束", "填充"]
roles = ["start", "user_tag", "user", "assistant_tag",
         "answer", "answer", "end", "pad"]
prob = {3: 0.8, 4: 0.5, 5: 0.25}

def inspect(length=8, include_end=True):
    keep = {"answer", "end"} if include_end else {"answer"}
    labels = [x if role in keep else None
              for x, role in zip(tokens[:length], roles[:length])]
    pairs = [(i, tokens[i], target)
             for i, target in enumerate(labels[1:]) if target is not None]
    if not pairs:
        return pairs, None
    loss = -sum(log(prob[i]) for i, _, _ in pairs) / len(pairs)
    return pairs, loss

pairs, loss = inspect()
print(pairs)
print("with end", len(pairs), f"{loss:.6f}")
body, body_loss = inspect(include_end=False)
print("body only", len(body), f"{body_loss:.6f}")
print("truncated", inspect(length=4))
assert pairs == [(3, "助手", "甲"), (4, "甲", "乙"), (5, "乙", "结束")]
assert body == pairs[:2]
assert inspect(length=4) == ([], None)
