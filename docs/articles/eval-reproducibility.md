---
view: article
order: 118
title: 温度调到零，两次评测就能直接比较吗？
description: 核对模型、模板、分词器、解码和推理后端的快照，逐题决定能否沿用分数、重评原始回答或重新生成。
section: eval-data
level: 进阶
minutes: 15
---

> 先读 [第 117 课 · 按题目清单对齐结果](./eval-manifest.md) 和 [第 2 课 · 下一个 Token 怎样选出来](./generation.md)

昨晚候选模型答完了五道题。今天你发现评分器没有处理答案两端的空格，准备修好之后重新评一次。同事也刚更新了对话模板。两个人都说「温度一直是零，沿用昨晚的答案就行」。这两项修改应该分开判断。

先问今天要验证什么。要检查新评分器如何评价**昨晚的原始回答**，可以保留原文重新打分。要知道**新模板下模型会生成什么**，昨晚的回答就不能代替今天的请求。

## 温度能控制到哪一步

用贪心解码时，模型每一步都选取得分最高的 Token。不同接口的设置方式并不相同。例如 vLLM 的 `SamplingParams` 将温度 0 解释为贪心采样。在 Transformers 4.57.1 的常规生成设置下，指定 `do_sample=False` 和 `num_beams=1` 可使用贪心解码，通常无需再传温度。

即使选择过程不抽随机数，送到这个过程的分数仍可能变化。假设某一步只有两个候选词，以下是人为构造的分数，用来放大一个很小的差别。

|运行|「是」的分数|「否」的分数|贪心选择|
|---|---:|---:|---|
|第一次|2.0001|2.0000|是|
|第二次|1.9999|2.0000|否|

「是」的分数只变了 0.0002，就从第一名掉到了第二名。下一步模型看到的前缀也随之改变。浮点运算的顺序、精度和不同批量下使用的算子都可能影响数值。这个例子说明临界选择为什么敏感，无法据此推断某个后端出现差异的概率。

更常见的排查起点是输入。模板多插入了一条系统消息，或分词器给开头多加了一个特殊标记，模型从第一步起看到的序列就变了。温度和种子都无法补偿输入差异。

## 先区分两种对照

**比较基线与候选。** 若目标是判断新权重是否改善正确率，两侧的模型版本当然不同。应固定评测清单、输入处理、解码、后端和评分规则，记录两侧各自的权重版本。如果连模板和后端也一并升级，可以比较整套系统，但要把结论限定在这两个系统之间。

**决定候选的旧记录能否复用。** 这次比较的是候选上次运行留下的快照与候选本次要跑的配置。基线答过同一道题，不代表候选也答过。即使两者之前恰好得分相同，也不能把基线的回答当作候选缓存。

一份快照要能重建当时实际生效的参数。比如配置写了 `latest`，两次解析到的可能是不同文件。可以保存下表中的信息，将模型生成和事后评分分别记录。

|项目|应记录的内容|变更时先检查什么|
|---|---|---|
|模型版本|权重的固定版本、适配器与合并状态|是否仍是要评测的那份模型|
|对话模板|模板原文或版本、系统指令、示例顺序|渲染后的实际请求是否改变|
|分词器|词表版本、特殊标记、截断方向与长度|最终输入的 Token ID 和长度|
|解码|生成方式、长度上限、停止条件、采样参数及种子|是否允许在相同位置停止|
|推理后端|引擎版本、精度、设备类型、并行和组批设置|算子与执行条件是否可比|
|评分规则|解析器、参考答案、规则版本和失败处理|能否仅凭已保存的原文重新评分|

另给每条结果保留题号、请求状态、未经清洗的输出和停止原因。只保留「对」或「错」，日后就无法知道得零分是由于模型选错，还是评分器没认出空格里的答案。

## 给每道题选一条处理路径

沿用上一课的清单。先把不合格记录隔离。对合格记录，本课采用保守的复用约定，前五项中任意一项发生变化，本轮就重新生成。只有事后评分规则改变时，保留同一份原始回答，按新规则重评。

```mermaid
graph TD
    A[逐题检查候选旧记录] --> B[记录缺失或不可用]
    A --> C[记录唯一且输入相同]
    B --> D[补齐或重新生成]
    C --> E[生成配置已改变]
    E --> D
    C --> F[生成配置相同]
    F --> G[仅规则变化就重评]
    F --> H[全部相同沿用分数]
```

这里假设旧记录中同时保存了原文和分数，新规则也只需要这些原文及评测清单。如果新版评分器需要旧请求没有保存的逐 Token 概率，或者所谓「改评分」还要求模型改用 JSON 回答，就得重新检查所需的生成数据。

[打开评测清单对照，先选完整记录，依次改变评分规则、模板和后端 →](../labs/manifest.md)

## 实验 · 清单有缺口时怎样计算复跑量

候选缓存只剩 Q1、Q3 两条可靠记录。Q2、Q5 缺失，Q4 的重复记录暂时无法确认哪一条有效。为便于计算，假设已查过原始日志，无法补回这三题，只能重新请求。Q6 在清单之外，不参与计算。

标准库程序把各版配置写成短字符串。`usable` 只放经过上一课检查的候选题号。三类处理互斥，重新生成的回答随后也要评分，这部分计入「重新生成」一栏。

```python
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
```

每行第一组数对应完整缓存，第二组对应只剩两道合格题的缓存。括号内按顺序列出沿用分数、仅重评、重新生成的题数。

```text
unchanged (5, 0, 0) (2, 0, 3)
model (0, 0, 5) (0, 0, 5)
template (0, 0, 5) (0, 0, 5)
tokenizer (0, 0, 5) (0, 0, 5)
decode (0, 0, 5) (0, 0, 5)
backend (0, 0, 5) (0, 0, 5)
scorer (0, 5, 0) (0, 2, 3)
```

最后一行尤其值得手算。Q1 和 Q3 有可用原文，只需各重评一次。其余三题补跑并按新规则评分。总计生成三次、评分五次。如果还要公布基线与候选的差值，基线的五道题也必须按同一新规则评分。

## 怎么检验复现性本身

命中缓存只能说明找到了历史记录。若目标是检查后端能否复现上次输出，应专门选一小批固定题目，绕过回答缓存重复请求。先比较渲染文本和输入 ID，再找到输出中第一个不同的 Token，最后比较评分是否变化。若能取到候选分数，再看差异发生处的前两名有多接近。

把「原文一致」「得分一致」和「请求成功」分别统计。对于采样任务，还应保存每次尝试的编号和随机设置，按计划重新采样，避免用同一条缓存回答充当多次独立尝试。

下一课把模型和原始回答都固定下来。[第 119 课](./answer-scoring.md)将逐条检查评分器如何处理额外空格、结构化输出和请求超时。

## 自测

**基础题** 仅 Q3 的输入发生变化，其余题目完整，生成配置不变，评分规则更新。需要生成几次、仅重评几次？

::: details 查看推导
若 Q3 的旧输入与当前清单不符，需要重新生成这一题。其余四条原文可以重评。最终五条回答都要按新规则得到分数。
:::

**进阶题** 基线和候选权重不同，但各自都有完整缓存，且各自上次运行的配置与这次完全一致。是否要因为两边权重不同而重新生成？

::: details 查看解法
若只是复算已有评测结果，两侧可以各自沿用分数。权重差异是这项比较要研究的变量。若目标换成验证两套服务今天的延迟或输出稳定性，就必须实际请求，历史文本不能代替本次测量。
:::

## 代码与延伸阅读

- [第 118 课标准库练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/118_eval_reproducibility.py)
- [Transformers 4.57.1 · 生成策略与参数](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/text_generation#transformers.GenerationConfig) 和 [对话模板](https://huggingface.co/docs/transformers/v4.57.1/en/chat_templating)
- [vLLM · 温度参数含义](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/#vllm.sampling_params.SamplingParams.temperature) 和 [推理复现条件](https://docs.vllm.ai/en/stable/usage/reproducibility/)
- [PyTorch 2.8 · 批量计算中的浮点差异](https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html#batched-computations-or-slice-computations)
