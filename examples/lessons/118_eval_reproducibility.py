"""第 118 课 · 温度调到零，两次评测就能直接比较吗？"""

questions = {"Q1", "Q2", "Q3", "Q4", "Q5"}
cached = dict(model="candidate-v1", template="chat-v1", tokenizer="tok-v1",
              decode="greedy-64", backend="engine-v1", scorer="strict-v1")

def plan(usable, requested):
    assert requested.keys() == cached.keys()
    same = all(requested[k] == cached[k] for k in cached if k != "scorer")
    raw = questions & usable if same else set()
    reuse = raw if requested["scorer"] == cached["scorer"] else set()
    rescore = raw - reuse
    generate = questions - raw
    assert len(reuse) + len(rescore) + len(generate) == len(questions)
    return sorted(reuse), sorted(rescore), sorted(generate)

partial = {"Q1", "Q3"}
for key in ("unchanged", *cached):
    requested = cached.copy()
    if key != "unchanged":
        requested[key] += "-new"
    full = plan(questions, requested)
    missing = plan(partial, requested)
    print(key, tuple(map(len, full)), tuple(map(len, missing)))

new_rule = dict(cached, scorer="trim-v2")
assert plan(partial, new_rule) == ([], ["Q1", "Q3"], ["Q2", "Q4", "Q5"])
assert plan(questions, dict(new_rule, model="candidate-v2"))[2] == sorted(questions)
