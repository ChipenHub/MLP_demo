<script setup>
import { onMounted, ref } from 'vue'
import { api, message } from './api.js'
import TableView from './TableView.vue'

const data = ref(null), scores = ref(null), output = ref(null)
const busy = ref(false), error = ref(''), values = ref([])
async function run(task) {
  busy.value = true
  error.value = ''
  try { await task() } catch (failure) { error.value = message(failure) }
  finally { busy.value = false }
}
onMounted(() => run(async () => {
  data.value = await api('iris')
  values.value = data.value.samples[0].slice(0, 4)
}))
function train() {
  run(async () => { output.value = null; scores.value = await api('iris/train', {}) })
}
function predict() {
  run(async () => { output.value = await api('iris/predict', { values: values.value }) })
}
</script>

<template>
  <section class="stack">
    <h2>Iris species classification</h2>
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <template v-if="data">
      <p>{{ data.count }} flowers · 4 measurements · 3 species</p>
      <TableView :headers="[...data.features, 'Species']" :rows="data.samples" />
      <p>MLP 4 → 16 → 3 · ReLU · stratified 80/20 split · seed 42</p>
      <button class="primary" :disabled="busy" @click="train">Train Iris classifier</button>
    </template>
    <template v-if="scores">
      <h2>Test results</h2>
      <p>{{ scores.trainRows }} training / {{ scores.testRows }} test · Accuracy {{ (scores.accuracy * 100).toFixed(1) }}% · Macro F1 {{ scores.macroF1.toFixed(3) }}</p>
      <h3>Confusion matrix</h3>
      <TableView :headers="['Actual / predicted', ...data.species]" :rows="scores.matrix.map((row, i) => [data.species[i], ...row])" />
      <h2>Predict a flower</h2>
      <form class="stack" @submit.prevent="predict">
        <div class="fields">
          <label v-for="(feature, i) in data.features" :key="feature">{{ feature }}
            <input v-model.number="values[i]" type="number" required min="0.000001" step="any" @input="output = null">
          </label>
        </div>
        <button :disabled="busy">Predict species</button>
      </form>
      <p v-if="output" aria-live="polite">Predicted species: <strong>{{ output.species }}</strong></p>
      <TableView v-if="output" :headers="['Species', 'Probability']" :rows="data.species.map((name,i) => [name, (output.probabilities[i]*100).toFixed(1)+'%'])" />
    </template>
  </section>
</template>
