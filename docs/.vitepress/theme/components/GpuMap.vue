<script setup>
import {ref} from 'vue'
const info = {
  sm:['SM','流式多处理器','线程块由调度器分配到 SM。每个 SM 包含 Warp 调度器、寄存器和多种运算单元，可以交错执行多个 Warp 来掩盖等待时间。','一个线程块在其生命周期中驻留在同一个 SM 上。'],
  core:['CUDA Core','通用运算单元','执行标量算术指令，例如多个线程分别计算向量中不同元素的和。具体的指令吞吐量取决于架构及数据类型。','一条 Warp 指令由多条线程共同执行，线程和硬件核心没有永久的一一绑定关系。'],
  tensor:['Tensor Core','矩阵运算单元','以小块矩阵为单位执行乘加，可加速矩阵乘法和卷积。需要配合硬件支持的精度、形状与指令。','矩阵乘法库通常能自动选择合适的内核。向量加法通常不会使用 Tensor Core。'],
  register:['寄存器','线程的局部工作区','编译器将活跃的局部变量优先放在寄存器中。寄存器文件在 SM 内，由驻留线程分配使用。','如果每线程使用过多寄存器，并发驻留的线程数可能下降，还有可能发生寄存器溢出。'],
  shared:['共享内存 / L1','SM 内的就近存储','共享内存由程序显式管理，同一线程块中的线程可在同步后共享数据。L1 缓存主要由硬件管理，二者在许多架构上共享片上容量。','矩阵分块可以先从显存装入共享内存，再由多个线程重复读取。'],
  l2:['L2 Cache','全芯片共享缓存','多个 SM 可以通过 L2 缓存复用数据。缓存命中时，本次读取可减少对片外显存的访问。','调优时要留意流量统计来自哪一层缓存。'],
  hbm:['显存 HBM / GDDR','设备的主要存储空间','存放模型权重、激活和 KV Cache。它的容量远大于片上存储，访问延迟也更高。不同产品使用 HBM 或 GDDR。','合并相邻线程的全局访存请求，有助于减少无效传输。']
}
const selected=ref('sm')
</script>
<template>
  <div class="lab-grid experiment">
    <section class="gpu-map">
      <p>选择模块查看说明</p>
      <div class="sm">
        <button v-for="k in ['sm','core','tensor','register','shared']" :key="k" @click="selected=k" :aria-pressed="selected===k">{{info[k][0]}}</button>
      </div>
      <div class="bus"></div>
      <button @click="selected='l2'" :aria-pressed="selected==='l2'">{{info.l2[0]}}</button>
      <div class="bus"></div>
      <button @click="selected='hbm'" :aria-pressed="selected==='hbm'">{{info.hbm[0]}}</button>
    </section>
    <section class="results-card" aria-live="polite">
      <div class="overline">GPU ARCHITECTURE</div>
      <h2>{{info[selected][0]}}</h2><h3>{{info[selected][1]}}</h3>
      <p>{{info[selected][2]}}</p><p class="feedback">{{info[selected][3]}}</p>
    </section>
  </div>
  <div class="notes"><h3>观察一次矩阵乘法</h3><p>依次点击显存、L2、共享内存、寄存器和 Tensor Core，追踪一小块权重的数据流。这里放大展示一个 SM，实际 GPU 包含许多 SM。连线表示逻辑关系，具体数据路径因架构和指令而异。</p></div>
</template>
