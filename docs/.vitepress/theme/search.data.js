import { createContentLoader } from 'vitepress'
import { normalize } from './search-text.js'

// Keep full-text search out of the initial page load.
export default createContentLoader('articles/*.md', {
  includeSrc: true,
  transform(pages) {
    return Object.fromEntries(pages.filter(p=>p.frontmatter.view==='article').map(({frontmatter,src})=>{
      const text = src.replace(/^---[^]*?---/,'').replace(/```[^]*?```/g,' ')
        .replace(/<[^>]+>|\[[^\]]+\]\([^)]+\)|[`*#>$:]/g, '')
      return [frontmatter.order, normalize(text)]
    }))
  }
})
