<script setup>
import { computed } from 'vue'
import TableView from './TableView.vue'

const props = defineProps({ model: Object })
const rows = computed(() => props.model.trials.map(trial => [
  trial.number === props.model.best_trial ? `${trial.number} (best)` : trial.number,
  trial.seed, trial.rate, trial.dropout, trial.status, `${trial.epoch} / ${props.model.epochs}`,
  trial.score, trial.error || '',
]))
</script>

<template>
  <TableView :headers="['Trial', 'Training seed', 'Learning rate', 'Dropout', 'Status', 'Epoch / limit', 'Best validation loss', 'Error']"
    :rows="rows" numeric />
</template>
