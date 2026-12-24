---
view: article
order: 119
title: 模型回答没变，正确率怎么从 16.67% 变成了 58.33%？
description: 保留同一批选择题原始回答，对照严格匹配、规范化和 JSON 解析，追踪五个新增命中，区分选错、解析失败与超时。
section: scoring
level: 基础
minutes: 14
---

> 先读 [第 118 课 · 评测可复现性](./eval-reproducibility.md) 和 [第 43 课 · 正确率与预测一致率](./quantization-benchmark.md)

一道单选题的标准答案是 A。三个请求分别返回 `A`、` a ` 和 `{"answer":"A"}`。阅卷的人可能都看得懂，但一个只接受大写字母的接口只能直接使用第一条。评测应该给几分？

先看这项评测要支持什么决策。若下游只接收一个大写字母，额外的空格就可能让请求失败。若线上已有解析器能读取 JSON，评测也要检验这条路径。换一个解析器就能改变分数，所以比较模型之前，应把允许的输出格式和失败处理规则一起固定。

## 先保留十二条原始记录

打开[多次采样计分](../labs/pass-k.md)。本课只看每次尝试各自的判定，下一课再比较每题允许多次尝试的结果。以下三道题各独立采样四次，记录全部为合成数据。表中外层单引号用来标出字符串边界，空格属于原始回答。

|题号|标准答案|尝试 1|尝试 2|尝试 3|尝试 4|
|---|---|---|---|---|---|
|Q1|A|`'A'`|`' a '`|`'{"answer":"A"}'`|`'B'`|
|Q2|B|`'A'`|`'B'`|`'{"answer":"B"}'`|`null`|
|Q3|C|`'c'`|`' C '`|`'D'`|`'{"answer":3}'`|

Q2 的第 4 次请求超时。这里的 `null` 来自请求记录，在 Python 中用 `None` 表示。如果服务成功返回了四个字符组成的字符串 `'null'`，请求已经完成，接下来应检查它是否满足答案格式。这两件事需要分开记录。

```mermaid
graph LR
    A[保留原文和请求状态] --> B{请求超时吗}
    B -->|是| C[计入超时]
    B -->|否| D[按约定处理答案]
    D --> E[解析失败]
    D --> F[与标准答案比较]
    F --> G[正确或错误]
```

## 三种规则各自接受什么

**严格匹配**要求整条原文与标准答案逐字符相同。Q1 的 `'A'` 和 Q2 的 `'B'` 命中。Q3 的 `' C '` 多了两个空格，记为错误。这套规则不尝试提取答案，因此除了超时，所有未命中都归为错误。

**规范化匹配**先去掉整条回答首尾的空白，再转成大写，最后比较整个字符串。这样 Q1 的第 2 次、Q3 的第 1 和第 2 次都转成了标准答案。Q1 第 3 次即使转成大写，仍是一整段 JSON，不能与单个字母相等。规范化适用于本课的选项标签。若任务是抄写区分大小写的产品编号，这条规则就会掩盖真实错误。

**结构化解析**先去除原文首尾空白。若剩下的是单个英文字母 A 到 D，忽略大小写后使用。否则尝试把全文解析为 JSON 对象，要求只有 `answer` 一个键，值必须是单个 A 到 D 的字母字符串，允许小写。字段名区分大小写，不从解释文字里搜索选项。

因此 Q2 的 `'A'` 能解析，但与 B 不符，属于选错。Q3 的 `'{"answer":3}'` 是合法的 JSON，值却是数字，属于解析失败。若直接把数字 3 猜成 C，就擅自增加了新的答案编码规则。

## 实验 · 把判定过程写成可复查的函数

先检查请求状态，再做输出处理，最后单独比较标准答案。`parse_choice` 不接收正确答案，防止解析器借助答案决定要提取哪一个字母。这里对 JSON 只使用标准库的默认解码行为，样本中没有重复字段。

```python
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
```

第一组数依次是 Q1、Q2、Q3 的命中次数，第二组数依次是正确、错误、解析失败、超时次数。每行最后都是正确次数除以全部 12 次请求。

```text
严格 [1, 1, 0] [2, 9, 0, 1] 16.67%
规范化 [2, 1, 2] [5, 6, 0, 1] 41.67%
结构化 [3, 2, 2] [7, 3, 1, 1] 58.33%
```

### 不看总分，能找到五个新增命中吗

先从严格匹配切到规范化。大小写和首尾空白解释了 3 个新增命中。再切到结构化解析，Q1、Q2 的第 3 次各增加 1 个命中。Q3 的第 4 次从错误转为解析失败，正确数没有改变。至此，`2 + 3 + 2 = 7`，每个变化都能回到原始记录上。

若新版本只多输出了一层 JSON 包装，严格分下降可能暴露真实的接口兼容问题。若下游原本就能处理包装，两套分数的差异则提示我们检查评测器是否与产品一致。不能仅因为结构化规则得分最高，就在看完结果后把它定为正式标准。

## 为什么有人还能算出 70%

结构化解析下，12 次请求里有 1 次超时、1 次解析失败。剩下的 10 次包含 7 个正确答案和 3 个错误答案。这时三个比例都有用。

|指标|分子和分母|本例结果|
|---|---|---:|
|获得可用选项的比例|10 个有效选项 ÷ 12 次请求|83.33%|
|获得选项后的正确率|7 个正确选项 ÷ 10 个有效选项|70.00%|
|端到端正确率|7 个正确选项 ÷ 12 次请求|58.33%|

前两个比例相乘得到第三个。若目标是回答“用户发出一次请求，得到可用且正确结果的比例有多高”，分母就应包括超时和解析失败。只看 70% 会漏掉服务可用性与格式问题。报告中还应保留失败原因，才能判断优先修复超时、输出格式还是选项判断。

## 把规则和原始结果一起留档

建议将题号、尝试编号、原始响应、请求状态、计费信息保存在原始记录中，另存计分器版本、提取出的选项和判定结果。改动解析规则时，先用同一份原始记录重算，按题号与尝试编号对齐，单列判定发生变化的记录。随后再用同一规则比较不同模型。

为解析器单独准备边界样本。除了大小写、空白、空字符串，还要覆盖多余字段、类型错误、多个选项和解释文字。JSON 里重复的同名键也值得单独约定。Python 默认解码器只保留最后一个同名值，若业务要求拒绝重复键，应在解码时借助 `object_pairs_hook` 检查原始键值对，等拿到字典再查就晚了。

本课每题的尝试次数相同，所以把 12 次判定放在一起算正确率，恰好等于先算每题四次中答对的比例（pass@1），再对三题取平均。这与只看第一条回答的首次命中率可能不同。[下一课用每道题的四次记录，估计允许两次尝试时至少命中一次的概率](./pass-at-k.md)。

## 自测

**基础题** Q2 的超时若改成成功返回 `'{"answer":"A"}'`，结构化模式的端到端正确率和有效选项中的正确率分别怎样变化？

::: details 查看推导
标准答案是 B，这次返回了可解析的错误选项。正确数仍为 7，端到端正确率仍是 7/12。有效选项从 10 个变成 11 个，条件正确率变为 7/11，约 63.64%。
:::

**进阶题** 若标准答案为 C，模型返回 `'我排除了 A 和 B，最终选 C'`，为什么不能靠搜索是否出现了正确字母来打分？

::: details 查看解法
这条回答包含三个不同选项。带着标准答案搜索，会把被排除的选项也当成模型的选择。本课的结构化模式应判解析失败。若产品允许解释，应先确定一个能独立提取最终选项的格式，再对所有候选统一使用。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/119_answer_scoring.py) · 只需 Python 3.10 或更高版本
- [EleutherAI 评测框架在同一批输出上应用多套过滤规则](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md#multiple-filter-pipelines)
- [Python JSON 解码器与重复字段](https://docs.python.org/3/library/json.html) 和 [RFC 8259 对 JSON 对象的定义](https://www.rfc-editor.org/rfc/rfc8259)
