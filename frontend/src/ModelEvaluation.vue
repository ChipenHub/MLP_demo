<script setup>
import { onMounted, ref } from 'vue'
import { api, message, modelLink } from './api.js'
import PlotView from './PlotView.vue'
import ResultTable from './ResultTable.vue'
import TableView from './TableView.vue'

const props = defineProps({ id: String })
const data = ref(null)
const expanded = ref(false)
const sample = ref([])
const predictions = ref(null)
const busy = ref(false)
const error = ref('')
const path = `models/${props.id}`

async function act(task) {
  if (busy.value) return
  busy.value = true
  error.value = ''
  try { await task() }
  catch (failure) { error.value = message(failure) }
  finally { busy.value = false }
}

function load(model, page = 1, showMore = expanded.value) {
  act(async () => {
    const query = new URLSearchParams({ expanded: showMore ? '1' : '0', page })
    if (model) query.set('model', model)
    data.value = await api(`${path}/evaluation?${query}`)
    expanded.value = showMore
    if (!sample.value.length) sample.value = data.value.defaults.slice()
  })
}

onMounted(() => load())

function predict() {
  act(async () => { predictions.value = (await api(`${path}/predict`, { values: sample.value })).predictions })
}
</script>

<template>
  <h1>Evaluation</h1>
  <a :href="modelLink(id)">Model details</a>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
  <template v-if="data">
    <h2>Model comparison</h2>
    <ResultTable :headers="['Model', 'R虏', 'RMSE', 'MAE', 'Training (s)']" :rows="data.scores" />
    <h2>Test predictions</h2>
    <div class="actions"><label for="model">Model</label>
      <select id="model" :value="data.model" :disabled="busy" @change="load($event.target.value)"><option v-for="[key, label] in data.models" :key="key" :value="key">{{ label }}</option></select>
    </div>
    <template v-if="data.task === 'classification'">
      <h3>Confusion matrix</h3>
      <TableView v-if="data.classes.length <= 20" :headers="['Actual / predicted', ...data.classes]"
        :rows="data.classes.map((name,i) => [name,...data.classes.map((_,j) => data.matrix.find(([a,b])=>a===i && b===j)?.[2] ?? 0)])" />
      <ResultTable v-else :headers="['Actual','Predicted','Count']" :rows="data.matrix.map(([i,j,n]) => [data.classes[i],data.classes[j],n])" />
      <ResultTable :headers="['Class','Test samples']" :rows="data.classes.map((name,i)=>[name,data.counts[i]])" />
    </template>
    <template v-else>
    <PlotView :points="data.plot" />
    <TableView :headers="['Source row', 'Actual', 'Predicted']" :rows="data.rows" numeric />
    <div v-if="data.count > 10" class="actions">
      <button type="button" :aria-expanded="expanded" :disabled="busy" @click="load(data.model, 1, !expanded)">{{ expanded ? 'Collapse' : 'Expand' }}</button>
      <template v-if="expanded">
        <button type="button" :disabled="busy || data.page === 1" @click="load(data.model, data.page - 1)">Previous</button>
        <span>{{ data.page }} / {{ data.pages }}</span>
        <button type="button" :disabled="busy || data.page === data.pages" @click="load(data.model, data.page + 1)">Next</button>
      </template>
    </div>
    </template>
    <h2>Single prediction</h2>
    <form class="stack" novalidate @submit.prevent="predict">
      <div class="fields"><label v-for="(col, i) in data.features" :key="col">{{ col }} <input v-model.number="sample[i]" type="number" step="any"></label></div>
      <button class="primary" type="submit" :disabled="busy">Predict</button>
    </form>
    <ResultTable v-if="predictions" :headers="['Model', data.target, ...(data.classes || []).map(c => 'P(' + c + ')')]" :rows="predictions" />
  </template>
</template>
