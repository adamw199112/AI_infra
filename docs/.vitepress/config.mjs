import { defineConfig } from 'vitepress'
import { katex } from '@mdit/plugin-katex'
import { renderMermaidSVG } from 'beautiful-mermaid'

const base = process.env.SITE_BASE || '/AI_infra/'

export default defineConfig({
  title: 'AI Infra Lab',
  description: '中文 AI 基础设施学习指南，从 GPU 硬件原理到大模型训练与推理。用图解、代码和交互实验理解 AI Infra。',
  lang: 'zh-CN',
  base,
  appearance: { initialValue: 'light' },
  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: base + 'logo.svg' }],
    ['meta', { name: 'theme-color', content: '#008865' }]
  ],
  sitemap: { hostname: 'https://adamw199112.github.io' + base },
  markdown: {
    theme: { light: 'github-light', dark: 'github-dark' },
    config(md) {
      md.use(katex, { throwOnError: true })
      const fence = md.renderer.rules.fence
      md.renderer.rules.fence = (tokens, i, ...args) => {
        const token = tokens[i]
        if (token.info.trim() !== 'mermaid') return fence(tokens, i, ...args)
        const svg = renderMermaidSVG(token.content, {
          bg:'#f4faf7', fg:'#123c35', accent:'#008363', border:'#73c4ac',
          surface:'#fff', line:'#289477', padding:20, font:'Inter', transparent:true
        }).replace(/@import[^)]*\);/g, '')
        const labels = [...token.content.matchAll(/\[([^\]]+)\]/g)].map(m=>m[1])
        const alt = md.utils.escapeHtml('流程图，' + labels.join('、'))
        return '<div class="diagram"><img alt="' + alt + '"  src="data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg) + '"></div>'
      }
    }
  }
})
