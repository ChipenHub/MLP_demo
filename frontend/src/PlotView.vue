<script setup>
import { computed } from 'vue'
import { format } from './format.js'

const props = defineProps({ points: Array, epochs: Number, best: Number, classification: Boolean, rate: Boolean })
const left = 82, right = 540, top = 12, bottom = 206
const byEpoch = computed(() => props.epochs != null)
const axisLabel = computed(() => props.rate ? 'Learning rate' : byEpoch.value ? (props.classification ? 'Cross-entropy' : 'MSE') : 'Predicted')
const scales = computed(() => {
  let xmin, xmax, ymin, ymax
  if (byEpoch.value) {
    xmin = props.epochs === 1 ? 0 : 1
    xmax = props.epochs
    ymin = 0
    ymax = Math.max(1e-8, ...props.points.flatMap(([, a, b, rate]) => props.rate ? [rate] : [a, b]))
  } else {
    const values = props.points.flat()
    const low = Math.min(...values), high = Math.max(...values)
    const pad = (high - low) * 0.05 || Math.abs(low) * 0.05 || 1
    xmin = ymin = low - pad
    xmax = ymax = high + pad
  }
  return {
    x: n => left + (right - left) * (n - xmin) / (xmax - xmin),
    y: n => bottom - (bottom - top) * (n - ymin) / (ymax - ymin),
    xTicks: Array.from({ length: 5 }, (_, i) => xmin + (xmax - xmin) * i / 4),
    yTicks: Array.from({ length: 5 }, (_, i) => ymin + (ymax - ymin) * i / 4),
  }
})
const line = column => props.points.map(row => `${scales.value.x(row[0])},${scales.value.y(row[column])}`).join(' ')
const bestRow = computed(() => props.points.find(row => row[0] === props.best))
</script>

<template>
  <figure>
    <svg viewBox="0 0 570 255" role="img" :aria-label="rate ? 'Learning rate by epoch' : byEpoch ? 'Training and validation loss by epoch' : 'Actual and predicted values'">
      <g v-for="n in scales.yTicks" :key="n">
        <line class="gridline" :x1="left" :x2="right" :y1="scales.y(n)" :y2="scales.y(n)" />
        <text :x="left - 7" :y="scales.y(n) + 4" text-anchor="end">{{ format(n) }}</text>
      </g>
      <path class="axis" :d="`M${left},${top} V${bottom} H${right}`" />
      <text v-for="n in scales.xTicks" :key="n" :x="scales.x(n)" :y="bottom + 17" text-anchor="middle">{{ format(n) }}</text>
      <text :x="(left + right) / 2" y="248" text-anchor="middle">{{ byEpoch ? 'Epoch' : 'Actual' }}</text>
      <text x="17" y="109" transform="rotate(-90 17 109)" text-anchor="middle">{{ axisLabel }}</text>
      <g v-if="rate">
        <polyline class="series" :points="line(3)" />
        <circle v-if="points.length === 1" class="dot" :cx="scales.x(points[0][0])" :cy="scales.y(points[0][3])" r="3" />
      </g>
      <g v-else-if="byEpoch">
        <polyline class="series" :points="line(1)" />
        <polyline class="series secondary" :points="line(2)" />
        <circle v-if="points.length === 1" class="dot" :cx="scales.x(points[0][0])" :cy="scales.y(points[0][1])" r="3" />
        <circle v-if="bestRow || points.length === 1" class="best" :cx="scales.x((bestRow || points[0])[0])" :cy="scales.y((bestRow || points[0])[2])" r="4" />
      </g>
      <g v-else>
        <path class="guide" :d="`M${left},${bottom} L${right},${top}`" />
        <circle v-for="([x, y], i) in points" :key="i" class="dot" :cx="scales.x(x)" :cy="scales.y(y)" r="2.6">
          <title>{{ format(x) }} / {{ format(y) }}</title>
        </circle>
      </g>
    </svg>
    <figcaption v-if="byEpoch && !rate"><span class="legend">Training</span><span class="legend secondary">Validation</span><span v-if="best" class="legend best">Best epoch</span></figcaption>
  </figure>
</template>
