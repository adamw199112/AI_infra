# AI Infra Lab

中文 AI 基础设施学习站。沿着一次大模型请求，从分词、GPU 计算和显存读写，学到推理缓存与多卡并行。入门练习只需要 Python 3，交互实验在浏览器本地运行。

- 从[第一课](docs/articles/overview.md)开始，或在网站的「学习路线」中阅读第一期的六个基础主题。目前共有 44 课、13 个交互实验。
- 在「文章库」按主题筛选，使用 Ctrl K 或 ⌘ K 搜索文章和实验。阅读进度保存在当前浏览器。
- 在「实验室」估算单卡推理显存和 KV Cache，探索 Roofline 性能上限和 GPU 架构。容量与性能结果基于简化模型，部署前需实际压测。

## 第二期 · 从模型部署到性能优化

从[第 13 课](https://adamw199112.github.io/AI_infra/articles/benchmark-report.html)开始，也可以按下表选读。每课提供前置知识、图解、可独立执行的 Python 练习、分级自测和原始参考资料。

|课号|专题|动手任务|
|---|---|---|
|13–16|[部署与压测](docs/articles/benchmark-report.md)|核算模型存储，启动 vLLM，对照延迟目标选并发|
|17–20|[CUDA 与性能分析](docs/articles/cuda-vector-add.md)|编译向量加法，模拟 Warp 调度和访存，读 Nsight 报告|
|21–24|[Triton 算子](docs/articles/triton-intro.md)|用掩码处理尾块，写归约、融合和分块矩阵乘|
|25–28|[Attention 优化](docs/articles/attention.md)|从显式注意力推导在线归一化，核对 Triton 输出|
|29–32|[vLLM 引擎](docs/articles/vllm-request.md)|沿 v0.11.2 的 V1 路径跟踪调度与缓存页|
|33–36|[多卡训练与通信](docs/articles/ring-allreduce.md)|手算环形归约，训练两个 DDP 副本，估算 ZeRO 显存|

[代码目录](examples/README.md)区分标准库练习、CPU 验证与 GPU 测量。[实验室](https://adamw199112.github.io/AI_infra/labs/)新增六个可暂停、调参、单步和重置的模拟器。模拟器展示原理，不提供硬件性能预测。

## 第三期 · 推理优化

第 37–44 课用同一个小模型回答两个问题。权重量化如何影响质量？提议更多候选何时能节省解码时间？

|课号|专题|配套实验|
|---|---|---|
|37–39|[权重打包、离群值和校准](docs/articles/weight-packing.md)|[量化误差实验室](https://adamw199112.github.io/AI_infra/labs/quantization.html)|
|40–42|[贪心验证、拒绝采样与收益预测](docs/articles/speculative-decoding.md)|[推测采样校验器](https://adamw199112.github.io/AI_infra/labs/sampling.html)与[草稿长度与延迟](https://adamw199112.github.io/AI_infra/labs/draft-cost.html)|
|43–44|[在 CPU 上复查质量和延迟](docs/articles/quantization-benchmark.md)|[训练与测量脚本](examples/inference/run.py)及[原始记录](examples/inference/results.json)|

在[代码目录](examples/README.md)查看运行命令。质量实验读取打包后还原的浮点权重。速度实验使用合成序列、规则草稿和无 KV Cache 的 CPU 解码，结果仅适用于该实验设置。

## 本地运行

推荐使用 Node.js 24、npm 和 Python 3。

```sh
npm ci
npm run dev
```

开发服务器默认路径为 `/AI_infra/`。运行 `npm test` 检查计算公式和文章示例。运行 `npm run build` 生成静态站点 `docs/.vitepress/dist/`。预览构建产物和运行浏览器测试时，在两个终端中分别执行下列命令。

```sh
npm run preview -- --port 3000
```

```sh
npm run test:browser
```

浏览器测试使用系统 Chromium，可用环境变量 `CHROMIUM_PATH` 指定可执行文件路径，默认值为 `/usr/bin/chromium`。如需测试其他地址，设置 `TEST_URL` 为含结尾斜杠的站点根地址。

## 发布到 GitHub Pages

在仓库的 **Settings → Pages → Build and deployment** 中将 **Source** 设为 **GitHub Actions**。将源码推送到 `main` 后，工作流会运行测试、构建静态文件并部署。若先推送后开启 Pages，在 **Actions → Publish AI Infra Lab → Run workflow** 重新运行工作流。

站点按 `adamw199112/AI_infra` 配置。更换仓库时，更新 `docs/.vitepress/config.mjs` 中的默认路径和站点地图域名，以及 `docs/.vitepress/theme/catalog.js` 中的仓库地址。其他部署路径也可以通过 `SITE_BASE` 设置。

## 增加课程

在 `docs/articles/` 新建一个 Markdown 文件，使用唯一的正整数课号。文章列表、搜索、章节导航和学习进度会读取文件头信息。

```yaml
---
view: article
order: 45
title: 怎样验证训练吞吐？
description: 从迭代记录估计每秒有效样本数。
section: collective
level: 进阶
minutes: 12
---
```

主题标识与实验的注册表见 [catalog.js](docs/.vitepress/theme/catalog.js)。文章正文从二级标题开始，可使用 KaTeX 公式、Mermaid 流程图、独立运行的 Python 代码块和可展开的自测答案。示例格式见 [GPU 体系结构](docs/articles/gpu-architecture.md)。

- `docs/.vitepress/theme/components` 存放页面组件。
- `docs/.vitepress/theme/simulations.mjs` 存放六个逐步模拟器的状态更新逻辑。
- `docs/.vitepress/theme/metrics.mjs` 存放显存与 Roofline 计算公式。
- `scripts/processor.mjs` 和 `scripts/topics.mjs` 生成首页 SVG 插图，在项目根目录用 Node.js 运行即可更新。

## 依赖与许可

页面使用 VitePress、Vue、Lucide、KaTeX 和 Inter。文章中的外部链接指向论文、技术报告或项目文档。依赖许可见 [第三方许可](THIRD_PARTY_NOTICES.txt)。
