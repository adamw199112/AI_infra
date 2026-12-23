import { createContentLoader } from 'vitepress'

// Keep full-text search out of the initial page load.
export default createContentLoader('articles/*.md', {
  includeSrc: true,
  transform(pages) {
    return Object.fromEntries(pages.filter(p=>p.frontmatter.view==='article').map(({url,src})=>{
      const text = src.replace(/^---[^]*?---/,'').replace(/```[^]*?```/g,' ')
        .replace(/<[^>]+>|\[[^\]]+\]\([^)]+\)|[`*#>$:]/g, '').replace(/\s+/g,' ').trim()
      return [url, text]
    }))
  }
})
