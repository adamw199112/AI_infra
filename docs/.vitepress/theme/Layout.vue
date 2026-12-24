<script setup>
import { useData, withBase, useRoute } from 'vitepress'
import { defineAsyncComponent, h, ref, onMounted, watch, provide, computed, onUnmounted } from 'vue'
import { Menu, X, Search, Sun, Moon, ArrowLeft } from '@lucide/vue'
import { repo } from './catalog'
import Home from './components/Home.vue'
import Library from './components/Library.vue'
import Reader from './components/Reader.vue'
import Labs from './components/Labs.vue'

// Only fetch the dialog and its two full-text indexes when search is opened.
const SearchDialog = defineAsyncComponent(async () => {
  const [{default: Dialog}, {data: archive}, {data: recent}] = await Promise.all([
    import('./components/SearchDialog.vue'),
    import('./search-archive.data.js'),
    import('./search.data.js')
  ])
  const fullText = {...archive, ...recent}
  return props => h(Dialog, {...props, fullText})
})

const { isDark, frontmatter: fm, page } = useData()
const route = useRoute()
const menu = ref(false)
const searching = ref(false)
const completed = ref([])
const mac = ref(false)
const mounted = ref(false)
const dark = computed(() => mounted.value && isDark.value)
const progressKey = 'infra-lab-progress-1'
const nav = [
  ['home', '首页', '/'], ['roadmap', '学习路线', '/roadmap.html'],
  ['articles', '文章库', '/articles/'], ['labs', '实验室', '/labs/']
]
const active = computed(() => ({article:'articles',lab:'labs'})[fm.value.view] || fm.value.view)
provide('completed', completed)
function onKey(e) {
  if (e.key === 'Escape') menu.value = false
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault()
    searching.value = !searching.value
  }
}
watch(() => route.path, () => { menu.value = false; searching.value = false })
onMounted(() => {
  mounted.value = true
  mac.value = /Mac|iPhone|iPad/.test(navigator.platform)
  try {
    const saved = JSON.parse(localStorage.getItem(progressKey))
    if (Array.isArray(saved)) completed.value = saved
  } catch { /* Storage is optional. */ }
  window.addEventListener('keydown', onKey)
})
watch(completed, value => {
  try { localStorage.setItem(progressKey, JSON.stringify(value)) } catch { /* Private mode. */ }
})
onUnmounted(() => window.removeEventListener('keydown', onKey))
</script>

<template>
  <a class="skip" href="#main">跳到正文</a>
  <header class="bar" :data-ready="mounted">
    <div class="wrap bar-inner">
      <a :href="withBase('/')" class="brand"><img :src="withBase('/logo.svg')" alt="" width="33" height="33">AI Infra Lab</a>
      <nav aria-label="主导航" :class="{ expanded: menu }" id="nav">
        <a v-for="[id,title,url] in nav" :key="id" :aria-current="active === id ? 'page' : undefined"
           @click="menu=false" :href="withBase(url)">{{ title }}</a>
      </nav>
      <div class="bar-actions">
        <button class="search-trigger" aria-label="搜索文章和实验" @click="searching=true;menu=false">
          <Search :size="17"/><span>搜索内容</span><kbd>{{ mac ? '⌘ K' : 'Ctrl K' }}</kbd>
        </button>
        <button class="icon-btn" @click="isDark = !isDark" :aria-label="dark ? '切换浅色模式' : '切换深色模式'" :title="dark ? '浅色模式' : '深色模式'">
          <Moon v-if="!dark" :size="21"/><Sun v-else :size="21"/>
        </button>
        <a class="icon-btn github" :href="repo" aria-label="GitHub 仓库" title="GitHub" target="_blank" rel="noreferrer">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 .7C5.6.7.4 5.9.4 12.3c0 5.1 3.3 9.5 7.9 11 .6.1.8-.3.8-.6v-2.2c-3.2.7-3.9-1.4-3.9-1.4-.5-1.4-1.3-1.7-1.3-1.7-1.1-.7.1-.7.1-.7 1.2.1 1.8 1.2 1.8 1.2 1.1 1.8 2.8 1.3 3.4 1 .1-.8.4-1.3.7-1.6-2.6-.3-5.3-1.3-5.3-5.7 0-1.3.5-2.3 1.2-3.1-.1-.3-.5-1.5.2-3.1 0 0 1-.3 3.2 1.2a11 11 0 0 1 5.9 0c2.2-1.5 3.2-1.2 3.2-1.2.7 1.6.3 2.8.2 3.1.8.8 1.2 1.8 1.2 3.1 0 4.5-2.7 5.4-5.3 5.7.4.4.8 1.1.8 2.2v3.2c0 .3.2.7.8.6 4.6-1.5 7.9-5.9 7.9-11C23.6 5.9 18.4.7 12 .7Z"/></svg>
        </a>
        <button class="icon-btn mobile" aria-label="导航菜单" aria-controls="nav" :aria-expanded="menu" @click="menu=!menu"><X v-if="menu"/><Menu v-else/></button>
      </div>
    </div>
  </header>
  <main id="main" :key="route.path">
    <div v-if="page.isNotFound" class="wrap page-start">
      <h1>找不到这一页</h1><a class="text-link" :href="withBase('/')"><ArrowLeft :size="16"/>回到首页</a>
    </div>
    <Home v-else-if="fm.view==='home'"/>
    <Reader v-else-if="fm.view==='article'"/>
    <Library v-else-if="fm.view==='articles' || fm.view==='roadmap'"/>
    <Labs v-else-if="active==='labs'"/>
    <Content v-else class="wrap prose"/>
  </main>
  <footer class="footer"><div class="wrap">
    <a class="brand" :href="withBase('/')"><img :src="withBase('/logo.svg')" alt="" width="24" height="24">AI Infra Lab</a>
    <span>用实验理解 AI 基础设施</span>
    <a :href="repo" target="_blank" rel="noreferrer">GitHub ↗</a>
  </div></footer>
  <SearchDialog v-if="searching" @close="searching=false"/>
</template>
