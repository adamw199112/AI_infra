import { createContentLoader } from 'vitepress'
import { sections } from './catalog.js'

export default createContentLoader('articles/*.md', {
  includeSrc: true,
  transform(pages) {
    const lessons = pages.filter(p => p.frontmatter.view !== 'articles').map(({ url, frontmatter: fm, src }) => {
      if (!sections.some(s => s.id === fm.section) || !fm.title || !Number.isInteger(fm.order) || !fm.description)
        throw new Error('请补齐文章信息 ' + url)
      const text = src.replace(/^---[^]*?---/,'').replace(/```[^]*?```/g,' ')
        .replace(/<[^>]+>|\[[^\]]+\]\([^)]+\)|[`*#>$:]/g, '').replace(/\s+/g,' ').trim()
      return { ...fm, link: url, id:url.split('/').pop().replace(/\.html$/,''), text }
    }).sort((a,b) => a.order - b.order)
    if (new Set(lessons.map(l => l.order)).size !== lessons.length) throw new Error('文章序号重复')
    return lessons
  }
})
