"""第 106 课 · Kueue 已经预留配额，为什么训练还没启动？"""

def inspect(t, reserved, check, admitted_at, ready, eviction):
    if eviction:
        return f"evicted: {eviction}"
    if not reserved:
        return "check quota and queue"
    if check != "Ready":
        return f"check: {check}"
    if admitted_at is None:
        return "check admission condition"
    if ready == 3:
        return "check training progress"
    left = admitted_at + 90 - t
    if left <= 0:
        return "deadline reached, verify eviction"
    return f"ready={ready}/3, left={left}s"

snapshots = [
    (0, False, None, None, 0, None),
    (20, True, "Pending", None, 0, None),
    (35, True, "Ready", 35, 0, None),
    (75, True, "Ready", 35, 2, None),
    (125, True, "Ready", 35, 2, None),
    (128, False, None, None, 0, "PodsReadyTimeout"),
]
for row in snapshots:
    print(row[0], inspect(*row))
assert inspect(*snapshots[3]) == "ready=2/3, left=50s"
assert inspect(120, True, "Ready", 35, 3, None) == "check training progress"
