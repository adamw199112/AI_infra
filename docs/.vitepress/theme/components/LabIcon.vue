<script setup>
import { Cpu, MemoryStick, ChartNoAxesCombined, Database } from '@lucide/vue'
defineProps({lab:Object})
const icons = {memory: MemoryStick, 'kv-cache':Database, roofline:ChartNoAxesCombined, architecture:Cpu}
</script>
<template><span :class="['lab-icon',lab.color]"><component :is="icons[lab.id]" :size="19"/></span></template>
