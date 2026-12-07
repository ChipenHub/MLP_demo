<script setup>
import { computed, ref, watch } from 'vue'
import TableView from './TableView.vue'

const props = defineProps({ headers: Array, rows: Array })
const expanded = ref(false)
const page = ref(1)
const pages = computed(() => Math.max(1, Math.ceil(props.rows.length / 25)))
const visible = computed(() => expanded.value ? props.rows.slice((page.value - 1) * 25, page.value * 25) : props.rows.slice(0, 10))
watch(pages, count => { page.value = Math.min(page.value, count) })
</script>

<template>
  <TableView :headers="headers" :rows="visible" numeric />
  <div v-if="rows.length > 10" class="actions">
    <button type="button" :aria-expanded="expanded" @click="expanded = !expanded; page = 1">{{ expanded ? 'Collapse' : 'Expand' }}</button>
    <template v-if="expanded">
      <button type="button" :disabled="page === 1" @click="page--">Previous</button>
      <span>{{ page }} / {{ pages }}</span>
      <button type="button" :disabled="page === pages" @click="page++">Next</button>
    </template>
  </div>
</template>
