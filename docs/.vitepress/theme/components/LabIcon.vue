<script setup>
import { Cpu, MemoryStick, ChartNoAxesCombined, Database, Layers, Network, Grid3X3, Zap, Blocks, Orbit, SlidersHorizontal, Dices, Timer, Workflow, PanelsTopLeft, ArrowRightLeft, Server, Activity, ChartColumn, Wallet, Grid2X2, LayoutGrid, ChartGantt, GitMerge, Boxes, PanelsLeftRight, Scaling, History, GitBranch, Combine, ListTree, ChartLine } from '@lucide/vue'
defineProps({lab:Object})
const icons = {memory: MemoryStick, 'kv-cache':Database, roofline:ChartNoAxesCombined, architecture:Cpu, warps:Layers, access:Network, tiles:Grid3X3, flash:Zap, pages:Blocks, ring:Orbit, quantization:SlidersHorizontal, sampling:Dices, 'draft-cost':Timer, routing:Workflow, window:PanelsTopLeft, handoff:ArrowRightLeft, placement:Server, slo:Activity, elasticity:ChartColumn, 'unit-cost':Wallet, transpose:Grid2X2, grouped:LayoutGrid, 'critical-path':ChartGantt, overlap:GitMerge, mesh:Boxes, shards:PanelsLeftRight, scaler:Scaling, recovery:History, guards:GitBranch, fusion:Combine, passes:ListTree, 'compile-cost':ChartLine}
</script>
<template><span :class="['lab-icon',lab.color]"><component :is="icons[lab.id]" :size="19"/></span></template>
