"""第 87 课 · RDMA 发送完成后，哪块缓冲区可以复用？"""

def replay(events):
    local = remote = None
    accepted = []
    for event, batch in events:
        if event == "write":
            allowed = local is None and remote is None
            accepted.append(allowed)
            if allowed:
                local = remote = batch
        elif event == "local_done":
            assert local == batch
            local = None
        elif event == "release":
            if remote == batch:
                remote = None
        else:
            raise ValueError(event)
        print(event, batch, local, remote)
    return accepted

events = [
    ("write", 1), ("local_done", 1), ("write", 2),
    ("release", 1), ("write", 2), ("local_done", 2),
    ("release", 1), ("write", 3), ("release", 2), ("write", 3)
]
assert replay(events) == [True, False, True, False, True]
assert replay([("write", 1), ("release", 1), ("write", 2)]) == [True, False]
