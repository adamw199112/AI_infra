"""第 119 课 · 模型回答没变，正确率怎么从 16.67% 变成了 58.33%？"""

from collections import Counter
import json

records = [
    ("A", ["A", " a ", '{"answer":"A"}', "B"]),
    ("B", ["A", "B", '{"answer":"B"}', None]),
    ("C", ["c", " C ", "D", '{"answer":3}']),
]

def letter(value):
    return isinstance(value, str) and len(value) == 1 and value in "ABCDabcd"

def parse_choice(raw):
    text = raw.strip()
    if letter(text):
        return text.upper()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or set(obj) != {"answer"}:
        return None
    value = obj["answer"]
    return value.upper() if letter(value) else None

def grade(raw, key, mode):
    if raw is None:
        return "超时"
    if mode == "严格":
        answer = raw
    elif mode == "规范化":
        answer = raw.strip().upper()
    elif mode == "结构化":
        answer = parse_choice(raw)
        if answer is None:
            return "解析失败"
    else:
        raise ValueError(mode)
    return "正确" if answer == key else "错误"

labels = ["正确", "错误", "解析失败", "超时"]
for mode, expected in [("严格", [2, 9, 0, 1]), ("规范化", [5, 6, 0, 1]),
                       ("结构化", [7, 3, 1, 1])]:
    counts = Counter()
    hits = []
    for key, trials in records:
        results = [grade(raw, key, mode) for raw in trials]
        counts.update(results)
        hits.append(results.count("正确"))
    report = [counts[label] for label in labels]
    assert report == expected and sum(report) == 12
    print(mode, hits, report, f"{counts['正确'] / sum(report):.2%}")

assert parse_choice('{"answer":"b"}') == "B"
for invalid in ["", "AB", "选 C", "null", '{"answer":"A","why":"ok"}']:
    assert grade(invalid, "A", "结构化") == "解析失败"
