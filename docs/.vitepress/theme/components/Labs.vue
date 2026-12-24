<script setup>
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'
import { ArrowRight, ArrowLeft } from '@lucide/vue'
import { labs } from '../course'
import { labById } from '../catalog'
import EvaluationLab from './EvaluationLab.vue'
import PostTrainingLab from './PostTrainingLab.vue'
import SchedulingLab from './SchedulingLab.vue'
import DataLab from './DataLab.vue'
import NetworkLab from './NetworkLab.vue'
import CompilerLab from './CompilerLab.vue'
import TrainingLab from './TrainingLab.vue'
import PerformanceLab from './PerformanceLab.vue'
import OperationsLab from './OperationsLab.vue'
import ScalingLab from './ScalingLab.vue'
import InferenceLab from './InferenceLab.vue'
import Walkthrough from './Walkthrough.vue'
import { data as lessons } from '../lessons.data.js'
import LabIcon from './LabIcon.vue'
import Calculator from './Calculator.vue'
import GpuMap from './GpuMap.vue'
import Roofline from './Roofline.vue'
const { frontmatter: fm } = useData()
const lab = computed(()=>labById(fm.value.lab))
const related = computed(()=>lessons.find(l=>l.id === lab.value.article))
</script>
<template>
  <div class="wrap page-start library">
    <template v-if="!lab">
      <div class="overline">INTERACTIVE LABS</div>
      <h1>交互实验室</h1>
      <p>调整参数，观察结果。所有计算均在你的浏览器内完成，无需 GPU。</p>
      <div class="lab-grid">
        <a v-for="item in labs" :key="item.id" :href="withBase(item.link)" :class="['lab-card',item.color]">
          <LabIcon :lab="item"/><h2>{{item.title}}</h2><p>{{item.brief}}</p>
          <span class="text-link">开始实验 <ArrowRight :size="16"/></span>
        </a>
      </div>
    </template>
    <template v-else>
      <a class="text-link back" :href="withBase('/labs/')"><ArrowLeft :size="16"/>全部实验</a>
      <h1>{{lab.title}}</h1><p>{{lab.brief}}</p>
      <GpuMap v-if="lab.id==='architecture'"/>
      <Roofline v-else-if="lab.id==='roofline'"/>
      <EvaluationLab v-else-if="lab.evaluation" :key="lab.id" :id="lab.id"/>
      <PostTrainingLab v-else-if="lab.postTraining" :key="lab.id" :id="lab.id"/>
      <SchedulingLab v-else-if="lab.scheduling" :key="lab.id" :id="lab.id"/>
      <DataLab v-else-if="lab.dataLab" :key="lab.id" :id="lab.id"/>
      <NetworkLab v-else-if="lab.network" :key="lab.id" :id="lab.id"/>
      <CompilerLab v-else-if="lab.compiler" :key="lab.id" :id="lab.id"/>
      <TrainingLab v-else-if="lab.distributed" :key="lab.id" :id="lab.id"/>
      <PerformanceLab v-else-if="lab.perf" :key="lab.id" :id="lab.id"/>
      <OperationsLab v-else-if="lab.ops" :key="lab.id" :id="lab.id"/>
      <ScalingLab v-else-if="lab.scaling" :key="lab.id" :id="lab.id"/>
      <InferenceLab v-else-if="lab.project" :key="lab.id" :id="lab.id"/>
      <Walkthrough v-else-if="lab.motion" :key="lab.id" :id="lab.id"/>
      <Calculator v-else :only-kv="lab.id==='kv-cache'"/>
      <a class="text-link further" :href="withBase(related.link)">延伸阅读 · {{related.title}} <ArrowRight :size="17"/></a>
    </template>
  </div>
</template>

<style scoped>
.page-start h1 { text-wrap:balance }
@media (max-width:380px) {
  .page-start h1 { font-size:clamp(24px,8vw,30px) }
}
</style>
