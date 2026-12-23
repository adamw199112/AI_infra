<script setup>
import { computed, ref, inject, onMounted, onUnmounted } from 'vue'
import { withBase, useData } from 'vitepress'
import { ArrowLeft, ArrowRight, Check, Circle, Clock3, List } from '@lucide/vue'
import { data as lessons } from '../lessons.data.js'
import { level } from '../course'
import { two, sections } from '../catalog'
const {frontmatter: fm} = useData()
const completed = inject('completed')
const index = computed(() => lessons.findIndex(l=>l.order===fm.value.order))
const current = computed(() => lessons[index.value])
const done = computed(() => completed.value.includes(current.value.id))
const headings = ref([])
const active = ref('')
const article = ref(null)
function toggle(){
  const id = current.value.id
  completed.value = done.value ? completed.value.filter(a=>a!==id) : [...completed.value,id]
}
function scroll(){
  const above = headings.value.filter(h=>document.getElementById(h.id)?.getBoundingClientRect().top < 135)
  active.value = (above.at(-1) || headings.value[0])?.id
}
onMounted(()=>{
  for (const btn of article.value.querySelectorAll('button.copy')) {
    btn.setAttribute('aria-label', '复制代码')
    btn.title = '复制代码'
  }
  headings.value = Array.from(article.value.querySelectorAll('h2[id]'),h=>({id:h.id,title:h.textContent.replace(/^#\s*/,'').trim()}))
  const book = document.querySelector('.book')
  const chosen = book?.querySelector('[aria-current]')
  if (chosen) book.scrollTop = chosen.offsetTop - book.clientHeight / 3
  scroll()
  window.addEventListener('scroll', scroll, {passive:true})
})
onUnmounted(()=>window.removeEventListener('scroll',scroll))
</script>

<template>
  <div class="wrap reading">
    <aside class="book">
      <a :href="withBase('/articles/')" class="text-link"><ArrowLeft :size="15"/>全部文章</a>
      <a v-for="l in lessons" :key="l.id" :href="withBase(l.link)" :aria-current="current.id===l.id?'page':undefined">
        <Check v-if="completed.includes(l.id)" :size="16" class="done"/><span v-else class="serial">{{two(l.order)}}</span>
        <span>{{l.title}}</span>
      </a>
    </aside>
    <article ref="article">
      <div class="article-meta">
        <a :href="withBase('/roadmap.html#'+fm.section)">{{sections.find(s=>s.id===fm.section).title}}</a>
        <span>第 {{two(fm.order)}} 课</span><small class="difficulty">{{ level(fm) }}</small><span class="time"><Clock3 :size="14"/>{{fm.minutes}} 分钟</span>
      </div>
      <h1>{{fm.title}}</h1>
      <details class="toc-mobile"><summary>本篇目录</summary>
        <a v-for="h in headings" :key="h.id" :href="'#'+h.id">{{h.title}}</a>
      </details>
      <Content class="prose"/>
      <div class="mark"><button :class="['btn', {primary:!done}]" @click="toggle" :aria-pressed="done">
        <Check v-if="done" :size="18"/><Circle v-else :size="17"/>{{done?'已学完，取消标记':'标记为已学'}}
      </button><span>已学 {{lessons.filter(l=>completed.includes(l.id)).length}} / {{lessons.length}} 篇</span></div>
      <div class="pagination">
        <a v-if="index>0" :href="withBase(lessons[index-1].link)"><span><ArrowLeft :size="15"/>上一篇</span>{{lessons[index-1].title}}</a>
        <a :href="withBase(lessons[index+1]?.link || '/roadmap.html')"><span>{{lessons[index+1]?'下一篇':'回顾课程'}}<ArrowRight :size="15"/></span>{{lessons[index+1]?.title || '查看完整学习路线'}}</a>
      </div>
    </article>
    <aside class="toc"><strong><List :size="16"/>本篇目录</strong>
      <a v-for="h in headings" :key="h.id" :href="'#'+h.id" :class="{selected:active===h.id}">{{h.title}}</a>
    </aside>
  </div>
</template>
