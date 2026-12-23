<script setup>
import { ref, onMounted, onUnmounted, computed, nextTick, watch } from 'vue'
import { useRouter, withBase } from 'vitepress'
import { BookOpen, Search, ArrowRight, FlaskConical, X } from '@lucide/vue'
import { data as lessons } from '../lessons.data.js'
import { data as fullText } from '../search.data.js'
import { labs } from '../course'
const emit = defineEmits(['close'])
const modal = ref(null)
const active = ref(0)
const term = ref('')
const router = useRouter()
const normalize = str => str.toLowerCase().replace(/[\s_-]+/g,'')
const items = [...lessons,...labs].map(item=>({
  item, title:normalize(item.title), summary:normalize(item.description||item.brief),
  body:normalize(fullText[item.link]||'')
}))
const matches = computed(()=>{
  const q = normalize(term.value)
  if (!q) return [...lessons.slice(0,3),...labs]
  const groups = [[],[],[]]
  for (const {item,title,summary,body} of items) {
    if (title.includes(q)) groups[0].push(item)
    else if (summary.includes(q)) groups[1].push(item)
    else if (body.includes(q)) groups[2].push(item)
  }
  return groups.flat()
})
watch(term,()=>{active.value=0; nextTick(()=>modal.value.querySelector('.results')?.scrollTo(0,0))})
function move(dir){
  if(!matches.value.length) return
  active.value = (active.value + dir + matches.value.length) % matches.value.length
  nextTick(()=>modal.value.querySelector('.selected')?.scrollIntoView({block:'nearest'}))
}
function open(){
  const item = matches.value[active.value]
  if(item){ emit('close'); router.go(withBase(item.link)) }
}
onMounted(()=>{modal.value.showModal(); document.body.style.overflow='hidden'})
onUnmounted(()=>{document.body.style.overflow=''})
</script>

<template>
  <dialog ref="modal" aria-label="站内搜索" @cancel.prevent="emit('close')" @click.self="emit('close')">
    <div class="searchbox">
      <div class="search-input"><Search :size="21"/>
        <input autofocus aria-label="搜索关键词" placeholder="搜索文章和实验，例如 KV Cache" v-model="term" @keydown.down.prevent="move(1)" @keydown.up.prevent="move(-1)" @keydown.enter.prevent="open">
        <button class="icon-btn" @click="emit('close')" aria-label="关闭搜索"><X :size="21"/></button>
      </div>
      <div class="results">
        <p aria-live="polite">{{term.trim()? (matches.length ? '找到 '+matches.length+' 个结果' : '没有匹配内容，试试「显存」或「GPU」。') : '推荐内容'}}</p>
        <a v-for="(item,i) in matches" :key="item.link" :href="withBase(item.link)" :class="{selected:active===i}" @click="emit('close')" @mousemove="active=i">
          <BookOpen v-if="item.order" :size="18"/><FlaskConical v-else :size="18"/>
          {{item.title}}<ArrowRight :size="17"/>
        </a>
      </div>
    </div>
  </dialog>
</template>
