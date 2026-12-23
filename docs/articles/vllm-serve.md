---
view: article
order: 15
title: 从零搭建 vLLM 推理服务
description: 从独立环境、模型加载到 OpenAI 兼容接口，用一次真实请求验证本地服务。
section: deploy
level: 基础
minutes: 11
---

> 先读 [第 14 课 · 从 Hugging Face 模型文件读懂模型结构](./model-files.md) 和 [第 10 课 · Prefill 与 Decode](./prefill-decode.md)

进程开始监听端口，能证明模型已能回答问题吗？一次完整验收需要依次确认驱动可见、模型就绪、接口契约正确、真实生成成功。本课只在本机回环地址上做实验。

## 为第一次启动划定边界

```mermaid
graph LR
    A[检查驱动] --> B[加载模型] --> C[分配缓存] --> D[验证 API]
```

以下命令针对 Linux、Python 3.11、与所选 wheel 兼容的 NVIDIA 驱动和 GPU。固定 vLLM 0.11.2，选择小型指令模型 Qwen2.5-0.5B-Instruct 以缩短排查链条。先确认有安装空间、模型下载权限和空闲显存。使用独立环境避免已有 PyTorch 与二进制扩展不匹配。

```bash
nvidia-smi
python3.11 -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install 'vllm==0.11.2'
python -c 'import torch,vllm; print(vllm.__version__, torch.version.cuda, torch.cuda.is_available())'
vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 2048 --gpu-memory-utilization 0.75 \
  --dtype half
```

首次启动需要下载模型。后续依次涉及加载权重、测量可用空间、创建 KV 缓存、编译和预热。记录日志中的模型修订、缓存容量与后端。正式对比时用 `--revision` 锁定模型提交，并一并固定分词器。显存利用率是该实例规划内存的比例，两份 0.75 的服务同时启动可能冲突。

## 分三步验收

在另一个终端执行以下命令。健康检查适合发现进程异常。模型列表告诉客户端该用哪个模型名。最后检查回复正文、结束原因和实际 Token 数。

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"用一句话介绍 GPU。"}],"temperature":0,"max_tokens":64}'
```

## 实验 · 离线检查响应

没有显卡也可以用以下构造数据编写验收程序。把 `reply` 换成自己的非流式 JSON 就能复用，流式响应则要先汇总各个增量。

```python
reply = {"choices":[{"message":{"content":"GPU 适合并行计算。"},
                     "finish_reason":"stop"}],
         "usage":{"prompt_tokens":26,"completion_tokens":8,"total_tokens":34}}
choice, = reply["choices"]
usage = reply["usage"]
assert choice["message"]["content"].strip()
assert usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"]
assert usage["completion_tokens"] <= 64
print(choice["finish_reason"], 2048-usage["total_tokens"])
```

样例打印 stop 和 2014。若结束原因为 length，模型可能在半句话时触碰生成上限。提高上限前检查带聊天模板的输入长度。输出内容与分词数在这里是独立的测试夹具，真实分词以服务返回为准。

## 启动失败时先读第一条异常

|现象|优先检查|一次只改一项|
|---|---|---|
|设备不可见|同一容器内的驱动与 PyTorch|核实设备挂载和 wheel 版本|
|加载时 OOM|常驻权重和其他进程|先换小模型验证|
|缓存容不下序列|引擎日志里的 KV 可用量|下调最大上下文再测|
|HTTP 400|请求中的模型名、模板和长度|用最短的合法对话重试|

用 Ctrl+C 停止本地服务，再通过设备进程列表确认资源已经释放。生产场景还需额外设计身份验证、流量限制、日志脱敏和访问隔离。

[打开KV Cache 计算器，逐项对照结果 →](../labs/kv-cache.md)

## 自测

**基础题** 模板化输入已占 2,000 个 Token，还能保证输出 64 个吗？

::: details 查看推导
不能。按 2,048 的总上限，最多还有 48 个位置。服务可能在接收阶段就拒绝过长请求。
:::

**进阶题** 健康检查通过，但对话接口报模板错误，重装驱动有帮助吗？

::: details 查看解法
先核实当前分词器是否提供正确的聊天模板，以及请求是否用了 chat 接口。可用原始文本 completions 请求隔离模板路径，再决定如何处理模型配置。
:::

## 代码与延伸阅读

- [本课的 Python 练习](https://github.com/adamw199112/AI_infra/blob/main/examples/lessons/15_vllm_serve.py) · 只需 Python 3.10 或更高版本
- [vLLM 快速开始](https://docs.vllm.ai/en/v0.11.2/getting_started/quickstart/)
- [Qwen 模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
