"""第 40 课 · 推测解码怎样一次验证多个 Token？"""

def verify(draft, picks, room):
    assert len(picks)==len(draft)+1 and room>=0
    used = 0
    for d,t in zip(draft,picks):
        if d!=t:
            break
        used += 1
    return picks[:min(room,used+1)]
assert verify([7,4,9,2],[7,4,6,2,8],12)==[7,4,6]
assert verify([7,4],[7,4,6],12)==[7,4,6]
assert verify([7,4],[9,4,6],12)==[9]
assert verify([7,4],[7,4,6],1)==[7]
assert verify([], [3], 0)==[]
print("five cases passed")
