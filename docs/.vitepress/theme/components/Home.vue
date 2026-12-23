<script setup>
import { withBase } from 'vitepress'
import { inject, computed, ref } from 'vue'
import { ArrowRight, FlaskConical, Check, ChevronRight, Clock3 } from '@lucide/vue'
import { sections, series } from '../course'
import { two } from '../catalog'
import { data as lessons } from '../lessons.data.js'
import LabIcon from './LabIcon.vue'
const selected = ref(0)
const track = computed(() => series[selected.value])
const start = computed(() => track.value.reads[0])
const completed = inject('completed')
const next = computed(() => lessons.find(a => !completed.value.includes(a.id)))
</script>

<template>
  <section class="hero">
    <div class="wrap hero-inner">
      <div class="intro">
        <div class="overline">AI INFRASTRUCTURE</div>
        <h1>从零开始学 <em>AI Infra</em></h1>
        <p>从 GPU 硬件原理到大模型训练与推理，<br class="wide">用图解、代码和交互实验掌握 AI 基础设施。</p>
        <div class="cta">
          <a class="btn primary" :href="withBase(next?.link || '/roadmap.html')">{{ !next ? '回顾课程' : completed.length ? '继续学习' : '开始学习' }}<ArrowRight :size="19"/></a>
          <a class="btn" :href="withBase('/labs/')"><FlaskConical :size="18"/>进入实验室</a>
        </div>
      </div>
      <img class="processor" :src="withBase('/processor.svg')" alt="计算芯片、互连层和电路板的分层示意图" fetchpriority="high" />
    </div>
  </section>
  <div class="wrap home-content">
    <section>
      <div class="section-head"><h2>学习路线</h2><a class="text-link" :href="withBase('/roadmap.html')">查看完整路线 <ArrowRight :size="16"/></a></div>
      <div class="series" v-if="start">
        <div>
          <button v-for="(t,i) in series" :key="t.title" :aria-pressed="i===selected" @click="selected=i" :aria-label="t.title+' · '+t.subtitle"><span>{{t.title}}</span> {{t.subtitle}}</button>
        </div>
        <a :href="withBase(start.link)" class="text-link">从第 {{start.order}} 课开始 <ArrowRight :size="15"/></a>
      </div>
      <div class="topic-grid" :class="{paired:track.stages.length===4}">
        <a v-for="s in track.stages" :key="s.id" :class="['topic',s.color]" :href="withBase('/roadmap.html#'+s.id)">
          <div class="topic-label">STEP {{ two(sections.indexOf(s)+1) }}</div>
          <h3>{{ s.title }}</h3><p>{{ s.brief }}</p>
          <img :src="withBase('/'+(s.art||s.id)+'.svg')" alt="" width="124" height="124"/>
        </a>
      </div>
    </section>
    <div class="home-lower">
      <section>
        <div class="section-head"><h2>推荐阅读</h2><a class="text-link" :href="withBase('/articles/')">全部文章 <ArrowRight :size="16"/></a></div>
        <a v-for="item in track.reads" :key="item.id" :href="withBase(item.link)" class="row home-lesson">
          <Check v-if="completed.includes(item.id)" :size="19" class="done"/><span v-else class="serial">{{two(item.order)}}</span>
          <strong>{{item.title}}</strong><span class="time"><Clock3 :size="14"/>{{item.minutes}} 分钟</span><ChevronRight :size="16"/>
        </a>
      </section>
      <section>
        <div class="section-head"><h2>交互实验室</h2><a class="text-link" :href="withBase('/labs/')">全部实验 <ArrowRight :size="16"/></a></div>
        <a v-for="lab in track.activities" :key="lab.id" :href="withBase(lab.link)" class="row">
          <LabIcon :lab="lab"/><strong>{{lab.title}}</strong><ChevronRight :size="16"/>
        </a>
      </section>
    </div>
  </div>
</template>
