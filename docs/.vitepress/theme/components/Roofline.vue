<script setup>
import { reactive, computed } from 'vue'
import { RotateCcw } from '@lucide/vue'
import { valid, roofline } from '../metrics.mjs'
const initial = {peak:120, bandwidth:2, intensity:20}
const params = reactive({...initial})
const fields = { peak:['峰值算力（TFLOP/s）',1,2000], bandwidth:['显存带宽（TB/s）',.1,10], intensity:['计算强度（FLOP/Byte）',.1,20000] }
const result = computed(()=>valid(params,fields) && roofline(params))
const x = i => 60+(Math.log10(i)+1)*65
const y = f => 240 - (Math.log10(f)+2)*36
const fmt = n => Number(n.toPrecision(5))
</script>
<template>
  <div class="lab-grid experiment roof">
    <section class="inputs">
      <div class="section-head"><h2>硬件与算子</h2><button class="text-link" @click="Object.assign(params,initial)"><RotateCcw :size="16"/>重置</button></div>
      <label v-for="([name,min,max],key) in fields" :key="key">
        {{name}}<input type="number" v-model.number="params[key]" :min="min" :max="max" required step="any">
        <small v-if="!valid(params,{[key]:fields[key]})">请填写 {{min}} 到 {{max}} 之间的数值</small>
      </label>
      <label>拖动调整计算强度
        <input type="range" min="-1" max="4.30103" step="0.001" :value="Math.log10(params.intensity||1)" @input="params.intensity=fmt(10**Number($event.target.value))">
      </label>
    </section>
    <section class="results-card" aria-live="polite">
      <template v-if="result">
        <h2>理论上限 · {{result.reason}}</h2>
        <div class="big-value"><output>{{fmt(result.bound)}}</output> TFLOP/s</div>
        <svg viewBox="0 0 440 290" class="plot" role="img" :aria-label="'双对数 Roofline 曲线，拐点强度为 '+fmt(result.ridge)">
          <text x="11" y="16">TFLOP/s</text>
          <g v-for="n in [0.01,0.1,1,10,100,1000]" :key="n">
            <path :d="'M60 '+y(n)+'h352'" stroke="var(--border)"/>
            <text x="51" :y="y(n)+4" text-anchor="end">{{n}}</text>
          </g>
          <g v-for="n in [0.1,1,10,100,1000,10000]" :key="n">
            <path :d="'M'+x(n)+' 240v-202'" stroke="var(--border)"/>
            <text :x="x(n)" y="260" text-anchor="middle">{{n}}</text>
          </g>
          <text x="413" y="285" text-anchor="end">计算强度（FLOP/Byte）</text>
          <polyline :points="[[60,y(.1*params.bandwidth)],[x(result.ridge),y(params.peak)],[412,y(params.peak)]].join(' ')" fill="none" stroke="var(--accent)" stroke-width="3"/>
          <path :d="'M'+x(params.intensity)+' 240 V'+y(result.bound)+'H60'" stroke="#d57923" stroke-dasharray="4 3" fill="none"/>
          <circle :cx="x(params.intensity)" :cy="y(result.bound)" r="6" fill="#e08527" stroke="white" stroke-width="2"/>
        </svg>
        <p>拐点为 {{fmt(result.ridge)}} FLOP/Byte。{{params.intensity < result.ridge ? '尝试复用数据来减少显存流量。' : '进一步提高计算强度不会抬高这个理论上限。'}}</p>
      </template>
      <p v-else class="warn">请先检查输入的参数。</p>
    </section>
  </div>
  <div class="notes"><h3>如何读图</h3><p>两轴均为对数刻度。绿线给出简化上限 min（峰值算力，显存带宽 × 计算强度），橙点代表当前算子在该强度下的上限。用同一计算精度下的峰值，带宽以十进制 TB/s 表示。调度、同步和访存方式会使实测值更低。</p></div>
</template>
