import { createContentLoader } from 'vitepress'
import { normalize } from './search-text.js'

// Keep the first six series cacheable across releases of new lessons.
export const searchIndex = archive => createContentLoader('articles/*.md', {
  includeSrc: true,
  transform(pages) {
    return Object.fromEntries(pages.filter(({frontmatter:f})=>f.view==='article' && (f.order<=76)===archive).map(({frontmatter,src})=>{
      const text = src.replace(/^---[^]*?---/,'').replace(/```[^]*?```/g,' ')
        .replace(/<[^>]+>|\[[^\]]+\]\([^)]+\)|[`*#>$:]/g, '')
      return [frontmatter.order, normalize(text)]
    }))
  }
})
