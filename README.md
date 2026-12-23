# AI Infra Lab

中文 AI 基础设施学习站。沿着一次大模型请求，从分词、GPU 计算和显存读写，学到推理缓存与多卡并行。入门练习只需要 Python 3，交互实验在浏览器本地运行。

- 从[第一课](docs/articles/overview.md)开始，或在网站的「学习路线」中按六个主题阅读。
- 在「文章库」按主题筛选，使用 Ctrl K 或 ⌘ K 搜索文章和实验。阅读进度保存在当前浏览器。
- 在「实验室」估算单卡推理显存和 KV Cache，探索 Roofline 性能上限和 GPU 架构。容量与性能结果基于简化模型，部署前需实际压测。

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
order: 13
title: 如何读懂一次推理压测？
description: 从延迟分布判断服务容量。
section: practice
minutes: 6
---
```

主题标识可选 `foundations`、`gpu`、`optimization`、`training`、`inference` 和 `practice`。文章正文从二级标题开始，可使用 KaTeX 公式、Mermaid 流程图、独立运行的 Python 代码块和可展开的自测答案。示例格式见 [GPU 体系结构](docs/articles/gpu-architecture.md)。

- `docs/.vitepress/theme/components` 存放页面组件。
- `docs/.vitepress/theme/metrics.mjs` 存放显存与 Roofline 计算公式。
- `scripts/processor.mjs` 和 `scripts/topics.mjs` 生成首页 SVG 插图，在项目根目录用 Node.js 运行即可更新。

## 依赖与许可

页面使用 VitePress、Vue、Lucide、KaTeX 和 Inter。文章中的外部链接指向论文、技术报告或项目文档。依赖许可见 [第三方许可](THIRD_PARTY_NOTICES.txt)。
