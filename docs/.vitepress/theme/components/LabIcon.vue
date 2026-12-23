<script setup>
import { Cpu, MemoryStick, ChartNoAxesCombined, Database, Layers, Network, Grid3X3, Zap, Blocks, Orbit } from '@lucide/vue'
defineProps({lab:Object})
const icons = {memory: MemoryStick, 'kv-cache':Database, roofline:ChartNoAxesCombined, architecture:Cpu, warps:Layers, access:Network, tiles:Grid3X3, flash:Zap, pages:Blocks, ring:Orbit}
</script>
<template><span :class="['lab-icon',lab.color]"><component :is="icons[lab.id]" :size="19"/></span></template>
