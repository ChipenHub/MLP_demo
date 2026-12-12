<script setup>
import { computed } from 'vue'
import { format } from './format.js'

const props = defineProps({ bins: Array })
const left = 58, width = 474, baseline = 140, height = 120
const peak = computed(() => Math.max(...props.bins.map(bin => bin[2]), 1))
const barWidth = computed(() => width / props.bins.length)
</script>

<template>
  <figure>
    <svg viewBox="0 0 570 190" role="img" aria-label="Test residual histogram, prediction minus actual">
      <path class="axis" :d="`M${left},20 V${baseline} H${left + width}`" />
      <text :x="left - 7" y="24" text-anchor="end">{{ peak }}</text>
      <text :x="left - 7" :y="baseline + 4" text-anchor="end">0</text>
      <text x="12" y="80" text-anchor="middle" transform="rotate(-90 12 80)">Count</text>
      <rect v-for="([low, high, count], i) in bins" :key="i" class="dot"
        :x="left + i * barWidth + 1" :y="baseline - count * height / peak"
        :width="barWidth - 2" :height="count * height / peak">
        <title>{{ format(low) }} to {{ format(high) }}: {{ count }}</title>
      </rect>
      <text :x="left" y="156">{{ format(bins[0][0]) }}</text>
      <text :x="left + width" y="156" text-anchor="end">{{ format(bins.at(-1)[1]) }}</text>
      <text :x="left + width / 2" y="179" text-anchor="middle">Predicted − actual</text>
    </svg>
  </figure>
</template>
