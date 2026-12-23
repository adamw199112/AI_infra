<script setup>
import { ref, computed, inject } from 'vue'
import { useData, withBase } from 'vitepress'
import { Check, ArrowRight, ChevronRight, Clock3, FlaskConical } from '@lucide/vue'
import { data as lessons } from '../lessons.data.js'
import { sections, level, seriesFor } from '../course'
import { labById, two } from '../catalog'
const { frontmatter: fm } = useData()
const completed = inject('completed')
const current = ref('')
const filtered = computed(() => lessons.filter(l => !current.value || l.section === current.value))
const read = computed(() => lessons.filter(l => completed.value.includes(l.id)).length)
</script>

<template>
  <div class="wrap page-start library">
    <div class="overline">{{fm.view==='articles' ? 'ARTICLES' : 'LEARNING PATH'}}</div>
    <h1>{{fm.title}}</h1>
    <p>{{fm.view==='articles' ? '按课号顺序阅读，或选择感兴趣的主题。' : '按主题安排学习，读完一篇后可在文末记录进度。'}}</p>
    <template v-if="fm.view==='articles'">
      <div class="filters">
        <button v-for="s in [{id:'',title:'全部'},...sections.filter(s=>lessons.some(l=>l.section===s.id))]" :key="s.id" @click="current=s.id" :aria-pressed="s.id===current">
          {{s.title}}
        </button>
      </div>
      <a v-for="item in filtered" :key="item.id" :href="withBase(item.link)" class="row article-link">
        <span class="serial">{{two(item.order)}}</span>
        <div><h3>{{item.title}}<small class="difficulty">{{level(item)}}</small><Check class="done" v-if="completed.includes(item.id)" aria-label="已学" :size="18"/></h3><p>{{item.description}}</p></div>
        <span class="time"><Clock3 :size="14"/>{{item.minutes}} 分钟</span><ChevronRight :size="18"/>
      </a>
    </template>
    <div v-else class="road-layout">
      <aside class="progress">
        <strong>学习进度</strong> <span>{{read}} / {{lessons.length}} 篇</span>
        <progress :value="read" :max="lessons.length" aria-label="已学文章"></progress>
        <p>进度保存在当前浏览器</p>
        <a v-for="(s,i) in sections" :key="s.id" :href="'#'+s.id"><span class="serial">{{two(i+1)}}</span> {{s.title}}</a>
      </aside>
      <div>
        <section v-for="(s,i) in sections" :key="s.id" :class="['stage',s.color]" :id="s.id">
          <div class="stage-head">
            <div><div class="topic-label">{{seriesFor(s.id)?.title}} · STEP {{two(i+1)}}</div><h2>{{s.title}}</h2></div>
            <img :src="withBase('/'+(s.art||s.id)+'.svg')" alt="" width="96" height="84">
          </div>
          <p>{{s.task}}</p>
          <a v-for="a in lessons.filter(a=>a.section===s.id)" :key="a.id" class="row" :href="withBase(a.link)">
            <Check v-if="completed.includes(a.id)" class="done" :size="17" aria-label="已学"/><span v-else class="serial">{{two(a.order)}}</span><strong>{{a.title}}</strong><small class="difficulty">{{level(a)}}</small><ChevronRight :size="15"/>
          </a>
          <template v-if="s.id==='practice'">
            <h3>实战题 · 24 GiB 能同时服务多少条请求？</h3>
            <p>在显存计算器中保留 7B、FP16、32 层、32 个 KV 头和 128 维头。将每条序列设为 4,096 个 Token，预留 2 GiB 运行空间。逐步增加并发数，找到不会超过预算的最大整数。再把 KV 头数换成 8，比较结果。</p>
            <details><summary>查看推导和部署建议</summary>
              <p>权重约 13.04 GiB。每条序列缓存 2 GiB，剩余 8.96 GiB 可容纳 4 条。8 个 KV 头时每条只需 0.5 GiB，可容纳 17 条。后者假设使用具有该结构的模型，且仍按 7B 计权重。</p>
              <p>这只是容量上限。部署时先从低并发开始，固定提示和输出长度，预热后记录峰值显存、首字延迟的第 95 百分位数与每秒生成量。若延迟先超标，就用实测结果降低并发上限。</p>
              <a :href="withBase('/articles/prefill-decode.html')" class="text-link">学习如何测量延迟 <ArrowRight :size="15"/></a>
            </details>
          </template>
          <div class="lab-links" v-if="s.labs.length">
            <a v-for="id in s.labs" :key="id" :href="withBase(labById(id).link)" class="text-link"><FlaskConical :size="16"/>{{labById(id).title}}</a>
          </div>
        </section>
      </div>
    </div>
  </div>
</template>
