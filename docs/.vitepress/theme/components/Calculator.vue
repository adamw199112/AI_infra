<script setup>
import { reactive, computed } from 'vue'
import { estimate, valid } from '../metrics.mjs'
import { RotateCcw } from '@lucide/vue'
const props = defineProps({onlyKv:Boolean})
const initial = {
  params:7, bits:16, layers:32, heads:32, dim:128, tokens:4096, batch:1, bytes:2, extra:2, budget:24
}
const params = reactive({...initial})
const fields = {
  ...(!props.onlyKv && { params:['参数量（十亿）',.001,10000], bits:['权重精度',4,32,false,{32:'FP32',16:'FP16 / BF16',8:'INT8',4:'INT4'}] }),
  layers:['模型层数',1,1000,true], heads:['每层 KV 头数',1,1024,true],
  dim:['每个头的维度',1,4096,true], bytes:['缓存精度',1,4,false,{4:'FP32',2:'FP16 / BF16',1:'FP8'}],
  tokens:['每条序列的 Token 数',1,10000000,true], batch:['并发序列数',1,65536,true],
  ...(!props.onlyKv && { extra:['运行预留（GiB）',0,100000], budget:['显存预算（GiB）',.1,100000] })
}
const totals = computed(()=>valid(params,fields) && estimate(params))
const format = value => value !== 0 && Math.abs(value)<.01 ? value.toPrecision(3) : value.toLocaleString('zh-CN',{minimumFractionDigits:2, maximumFractionDigits:2})
const parts = computed(()=>props.onlyKv ? [
  ['每个 Token',format(totals.value.perToken/1024)+' KiB'], ['每条序列',format(totals.value.cache / params.batch)+' GiB'], ['全部 Token', (params.tokens*params.batch).toLocaleString('zh-CN')]
] : [
  ['模型权重',totals.value.weights],['KV Cache',totals.value.cache],['运行预留',params.extra]
])
</script>
<template>
  <div class="lab-grid experiment">
    <section class="inputs">
      <div class="section-head"><h2>模型与请求</h2>
        <button class="text-link" @click="Object.assign(params,initial)"><RotateCcw :size="15"/>重置</button></div>
      <div class="values">
        <label v-for="([label,min,max,int,choices],key) in fields" :key="key">
          {{label}}
          <select v-if="choices" v-model.number="params[key]"><option v-for="(name,n) in choices" :key="n" :value="Number(n)">{{name}}</option></select>
          <input v-else type="number" v-model.number="params[key]" required :min="min" :max="max" :step="int?1:'any'">
          <small v-if="!valid(params,{[key]:fields[key]})">请输入 {{min}} 至 {{max}} 的{{int?'整数':'数值'}}</small>
        </label>
      </div>
    </section>
    <section class="results-card" aria-live="polite">
      <h2>{{onlyKv?'KV Cache 总量':'单卡推理显存估算'}}</h2>
      <template v-if="totals">
        <div class="big-value"><output>{{format(onlyKv?totals.cache:totals.total)}}</output> GiB</div>
        <div class="stack" v-if="!onlyKv"><i v-for="[key,n] in parts" :key="key" :style="{width:100*n/totals.total+'%'}"></i></div>
        <div class="breakdown" v-for="[key,n] in parts" :key="key"><span>{{key}}</span><strong>{{onlyKv?n:format(n)+' GiB'}}</strong></div>
        <p class="feedback" v-if="!onlyKv" :class="{warn:totals.free<0}">
          {{totals.free>=0?'预计剩余':'超出预算'}} {{format(Math.abs(totals.free))}} GiB。按此配置，容量上限约为 {{totals.max}} 条等长序列。
        </p>
        <p class="feedback" v-else>每条序列延长至 {{params.tokens*2}} 个 Token，缓存需求会增加到 {{format(totals.cache*2)}} GiB。</p>
      </template>
      <p v-else class="warn">请修正参数后再查看结果。</p>
    </section>
  </div>
  <div class="notes">
    <h3>如何核算</h3>
    <p v-if="!onlyKv">总显存 ≈ 权重 + KV Cache + 运行预留。权重字节数 = 参数量 × 每个参数的位数 ÷ 8。1 GiB 等于 2³⁰ 字节。</p>
    <p>缓存字节数 = 2（K 与 V）× 层数 × KV 头数 × 头维度 × 每元素字节数 × 每条序列的 Token 数 × 并发数。</p>
    <p>假设各层采用相同的全注意力配置，每条请求独立缓存提示与已生成内容。使用 GQA 时填入 KV 头数。实际部署还需测量激活、临时工作区、量化元数据与分配器开销，滑动窗口、前缀共享也会影响结果。</p>
  </div>
</template>
