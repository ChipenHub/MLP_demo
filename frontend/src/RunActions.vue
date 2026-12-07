<script setup>
import { modelLink } from './api.js'

defineProps({ model: Object, busy: Boolean, details: Boolean })
defineEmits(['action'])
</script>

<template>
  <div class="actions model-actions">
    <a v-if="!details" :href="modelLink(model.id)">View</a>
    <a v-if="model.status === 'Completed'" :href="modelLink(model.id, true)">Evaluate</a>
    <button v-if="['Queued', 'Running'].includes(model.status)" type="button" :disabled="busy" @click="$emit('action', model, 'pause')">Pause</button>
    <button v-if="model.status === 'Paused'" type="button" :disabled="busy" @click="$emit('action', model, 'resume')">Resume</button>
    <button type="button" :disabled="busy" @click="$emit('action', model, 'delete')">Delete</button>
  </div>
</template>
