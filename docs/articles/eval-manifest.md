---
view: article
order: 117
title: 两份评测结果各有五行，为什么只能比较两道题？
description: 从固定的题目清单出发，核对基线和候选结果的题号、输入与原始输出，找出缺失、重复、越界和损坏的记录。
section: eval-data
level: 基础
minutes: 14
---

> 先读 [第 116 课 · 后训练流水线回放](./post-training-replay.md) 和 [第 93 课 · 怎样查出样本重读和漏读](./data-shards.md)

训练结束，团队拿到了一个新的模型检查点。上线前，先让现有模型和新模型各答五道题。现有模型叫基线，新模型叫候选。两个结果文件都有五行，能直接把第二列的得分相减吗？

先遮住分数，只看结果到达的顺序。这是一组教学数据，每道题原计划只交一份最终结果。

|文件行号|基线题号|候选题号|
|---:|---|---|
|1|Q1|Q1|
|2|Q2|Q3|
|3|Q3|Q4|
|4|Q4|Q4|
|5|Q5|Q6|

第二行把不同的问题放到了一起。第四行虽然都写着 Q4，但候选文件里还有另一条 Q4。哪怕两条回答恰好相同，也得先查明为什么多出一次。否则下一次换成一对一对错的回答，就很容易在看过分数后无意中挑出对候选更有利的那条。

## 在提交请求之前写好题目清单

如果只拿两个结果文件做交集，两边都漏掉的题就会悄悄消失。需要一份独立于模型输出的评测清单（manifest），明确这轮本该评哪些题。小实验可以用一张表，正式评测则要能从记录中重新构造同一批输入。

|需要固定的内容|这次实验的做法|省略后可能遇到的问题|
|---|---|---|
|数据版本与子集|取算术题集 v1 的测试集，固定 Q1 到 Q5|同名数据集更新后，题干或参考答案发生变化|
|题目编号与输入|Q3 对应 `3+3`，保留实际题干|题号沿用，题干却被改成 `3+4`|
|参考答案与分组|Q3 的参考答案是 `6`，属于加法组|无法按原规则复算，或分组统计时漏题|
|分片归属|分片 0 处理 Q1、Q2、Q3，分片 1 处理 Q4、Q5|两个执行进程重复领取同一题，或遗漏整个分片|

生产数据可以记录数据仓库的固定提交版本、子集名称、筛选条件和最终选中的题号。题号只在子集内唯一时，用数据集、子集和题号共同标识一道题。分片号用于查任务分发，重新分片时同一道题的身份仍应保持不变。

对话题的输入还包括系统指令、历史消息、选项顺序和随题提供的材料。参考答案单独交给评分器。在这个闭卷任务里，把参考答案一起渲染进模型请求会直接改变测量目标。

## 先分组，再判断哪两行可以配对

批量推理的结果可能按完成顺序写回。提交时给每次请求分配唯一的请求 ID，并保存请求 ID 到题号、运行批次和尝试编号的映射。哪怕同一道题重试两次，也能从日志里分清每次调用。

```mermaid
graph TD
    A[固定预期题目清单] --> B[按题号归组基线结果]
    A --> C[按题号归组候选结果]
    B --> D[各自核对次数和输入输出]
    C --> D
    D --> E[两边都合格才配对]
```

每一侧都做同样的检查。清单里的题没有记录，记为缺失。有两条以上，整组标记为重复并暂缓配对。恰好一条的题，继续核对输入是否与清单一致，原始结果能否完整读取。清单之外的题单独列出。

回到开头的五行。候选文件有四个不同题号，其中 Q6 超出范围，只有 Q1、Q3、Q4 在清单内。再排除有两条记录的 Q4，只剩 Q1 和 Q3。假设它们的输入与输出检查都通过，基线也完整，则

$$
\text{配对覆盖率}=\frac{\text{两侧都合格的题数}}{\text{清单题数}}
=\frac{2}{5}=40\%
$$

覆盖率说明证据有多完整。即使候选在这两道题上全答对，其余三题的表现仍然未知。若缺失集中在长题或难题上，直接汇报这两题的正确率尤其容易高估表现。

## 实验 · 用标准库找出需要核查的题

把题号、实际输入、原始输出放进一个三元组。练习只接受字符串形式的原始回答，`None` 表示结果损坏，取不到原文。这里先检查记录能否用于评分，暂时不判断算术答案对不对。

```python
from collections import defaultdict

manifest = {f"Q{i}": f"{i}+{i}" for i in range(1, 6)}
baseline = [(f"Q{i}", f"{i}+{i}", str(2 * i)) for i in range(1, 6)]
candidate = [("Q1", "1+1", "2"), ("Q3", "3+3", "6"),
             ("Q4", "4+4", "8"), ("Q4", "4+4", "7"), ("Q6", "6+6", "12")]

def audit(rows):
    groups = defaultdict(list)
    for q, text, output in rows:
        groups[q].append((text, output))
    issues = {"extra": sorted(groups.keys() - manifest.keys())}
    usable = {}
    for q, expected in manifest.items():
        items = groups[q]
        if not items:
            reason = "missing"
        elif len(items) != 1:
            reason = "duplicate"
        elif items[0][0] != expected:
            reason = "changed"
        elif not isinstance(items[0][1], str):
            reason = "invalid"
        else:
            usable[q] = items[0][1]
            continue
        issues.setdefault(reason, []).append(q)
    return usable, issues

old, _ = audit(baseline)
new, issues = audit(candidate)
matched = sorted(old.keys() & new.keys())
print("matched", matched)
for reason in ("missing", "extra", "duplicate"):
    print(reason, issues[reason])
print("coverage", f"{len(matched) / len(manifest):.0%}")
assert matched == ["Q1", "Q3"]
assert audit(candidate[::-1]) == (new, issues)

changed = baseline.copy()
changed[2] = ("Q3", "3+4", "7")
broken = baseline.copy()
broken[4] = ("Q5", "5+5", None)
assert audit(changed)[1]["changed"] == ["Q3"]
assert audit(broken)[1]["invalid"] == ["Q5"]
```

```text
matched ['Q1', 'Q3']
missing ['Q2', 'Q5']
extra ['Q6']
duplicate ['Q4']
coverage 40%
```

这里用 `defaultdict(list)` 保留同一题号下的全部记录。若改成每读到一行就覆盖字典里的旧值，候选 Q4 最终会留下「7」。把文件倒过来读又会留下「8」。程序特意将行序反转一次，检查结论是否稳定。

[打开评测清单对照，保持配置不变，依次检查四份候选记录 →](../labs/manifest.md)

|候选记录|可直接配对|待核查的清单内题号|
|---|---:|---|
|完整|5 / 5|无|
|缺失与重复|2 / 5|Q2、Q4、Q5|
|Q3 内容变化|4 / 5|Q3|
|Q5 输出损坏|4 / 5|Q5|

最后两行的题号和行数都完全正常。Q3 即使答对了 `3+4`，也没有回答清单中的 `3+3`。Q5 若只剩一条无法恢复的损坏记录，就缺少复核答案的依据。反过来，若原文完整写着「我不知道」，这是一条可供评分的回答，不能因为内容不符合期待就作为损坏记录剔除。

## 怎样补齐这次评测

先查失败日志和分片交付记录。Q2、Q5 如果已经完成但合并时漏写，可以恢复结果。若只保留了失败记录，要按预先约定的失败与重试规则处理，原始失败记录仍应保留。Q4 若能证明是同一请求被重复导出，可按请求 ID 去重。若实际执行了两次且没有约定哪次生效，应先冻结处理规则，再安排独立复跑。Q6 留作排查依据，不计入本轮分母。

补齐前还要问一句，打算重跑的这份候选模型，与之前生成回答的那份配置是否仍相同？[第 118 课](./eval-reproducibility.md)会把需要重新生成的题和只需重新评分的题分开。

## 自测

**基础题** 如果基线和候选都恰好漏掉 Q5，其余四题均唯一且完整，配对覆盖率是多少？

::: details 查看推导
清单里仍有五题，两侧都合格的有四题，配对覆盖率为 80%。若把两份结果中出现过的题号并集作为分母，就会误报为 100%。
:::

**进阶题** 如果预先计划每题采样三次，Q4 出现三行就一定有问题吗？

::: details 查看解法
需要核对计划中的采样编号。可以把题号与采样编号合成一条预期记录的键。Q4 有第 1、2、3 次各一行符合计划。若编号是 1、1、3，仍然存在一次重复和一次缺失。网络重试还要与独立采样区分开。
:::

## 代码与延伸阅读

- [第 117 课标准库练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/117_eval_manifest.py)
- [Hugging Face Datasets · 固定数据集版本](https://huggingface.co/docs/datasets/v3.6.0/en/loading#load-from-the-hub) 和 [按分片读取](https://huggingface.co/docs/datasets/v3.6.0/en/package_reference/main_classes#datasets.Dataset.shard)
- [OpenAI Batch API · 用请求 ID 关联乱序返回的结果](https://developers.openai.com/api/docs/guides/batch/#5-retrieve-the-results)
- [Python 标准库 · defaultdict 分组示例](https://docs.python.org/3/library/collections.html#defaultdict-examples)
