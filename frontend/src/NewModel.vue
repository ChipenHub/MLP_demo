<script setup>
import { computed, onMounted, ref } from 'vue'
import { api, message } from './api.js'
import TableView from './TableView.vue'

const emit = defineEmits(['created'])
const options = ref({ datasets: [], activations: ['ReLU'] })
const builtIn = ref('')
const source = ref(null)
const fields = ref({ target: '', features: [], drop: false })
const stats = ref(null)
const configure = ref(false)
const config = ref({ train: 70, validation: 15, seed: 42, hidden: [32, 16], activation: 'ReLU', epochs: 150, rate: 0.001 })
const busy = ref(false)
const error = ref('')
const features = computed(() => source.value?.columns.filter(col => col !== fields.value.target) || [])
const splitRows = computed(() => {
  if (!stats.value) return []
  const { train, validation } = config.value
  const total = stats.value.rows
  const tr = Math.floor(total * train / 100), v = Math.floor(total * (Number(train) + Number(validation)) / 100)
  return [['Training', train, tr], ['Validation', validation, v - tr], ['Test', 100 - train - validation, total - v]]
})

async function act(task) {
  if (busy.value) return
  busy.value = true
  error.value = ''
  try { await task() }
  catch (failure) { error.value = message(failure) }
  finally { busy.value = false }
}

onMounted(() => act(async () => { options.value = await api('options') }))

function load(form) {
  act(async () => {
    const data = await api('dataset', form)
    source.value = data
    fields.value = { target: data.target, features: data.columns.filter(col => col !== data.target), drop: false }
    stats.value = null
  })
}

function selectBuiltIn() {
  if (!builtIn.value) return
  const form = new FormData()
  form.append('dataset', builtIn.value)
  load(form)
}

function selectFile(event) {
  const file = event.target.files[0]
  event.target.value = ''
  if (!file) return
  builtIn.value = ''
  const form = new FormData()
  form.append('file', file)
  load(form)
}

function fieldsChanged() {
  fields.value.features = fields.value.features.filter(col => col !== fields.value.target)
  fields.value.drop = false
  stats.value = null
}

function next() {
  act(async () => {
    try { stats.value = await api('dataset/selection', { source: source.value.source, ...fields.value }) }
    catch (failure) {
      if ('rows' in (failure.payload || {})) stats.value = failure.payload
      throw failure
    }
    configure.value = true
  })
}

function resize(depth) {
  config.value.hidden = Array.from({ length: depth }, (_, i) => config.value.hidden[i] ?? 16)
}

function submit() {
  act(async () => {
    const run = await api('models', { source: source.value.source, ...fields.value, ...config.value })
    emit('created', run.id)
  })
}
</script>

<template>
  <h1>{{ configure ? 'Model configuration' : 'New model' }}</h1>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
  <section v-if="!configure">
    <div class="actions">
      <label class="file-button">
        <input type="file" accept=".csv,text/csv" aria-label="Upload CSV" :disabled="busy" @change="selectFile">
        <span>Upload CSV</span>
      </label>
      <label for="builtin">Built-in dataset</label>
      <select id="builtin" v-model="builtIn" :disabled="busy" @change="selectBuiltIn">
        <option disabled value="">Select a dataset</option>
        <option v-for="[key, label] in options.datasets" :key="key" :value="key">{{ label }}</option>
      </select>
    </div>
    <template v-if="source">
      <h2>Data preview</h2>
      <dl class="facts"><dt>File</dt><dd>{{ source.name }}</dd><dt>Rows</dt><dd>{{ source.rows }}</dd></dl>
      <TableView :headers="source.columns" :rows="source.preview" />
      <form class="stack" novalidate @submit.prevent="next">
        <div><label for="target">Target</label> <select id="target" v-model="fields.target" @change="fieldsChanged"><option v-for="col in source.columns" :key="col">{{ col }}</option></select></div>
        <fieldset><legend>Input features</legend><div class="feature-list">
          <label v-for="col in features" :key="col"><input v-model="fields.features" type="checkbox" :value="col" @change="fieldsChanged"> {{ col }}</label>
        </div></fieldset>
        <dl v-if="stats" class="facts"><dt>Valid rows</dt><dd>{{ stats.rows }}</dd><dt>Invalid rows</dt><dd>{{ stats.dropped }}</dd></dl>
        <label v-if="stats?.dropped"><input v-model="fields.drop" type="checkbox"> Drop {{ stats.dropped }} invalid {{ stats.dropped === 1 ? 'row' : 'rows' }}</label>
        <button class="primary" type="submit" :disabled="busy">Continue</button>
      </form>
    </template>
  </section>
  <form v-else class="stack" novalidate @submit.prevent="submit">
    <fieldset class="config-group">
      <legend>Data split</legend>
      <div class="fields">
        <label>Training (%) <input v-model.number="config.train" type="number" min="1" max="98"></label>
        <label>Validation (%) <input v-model.number="config.validation" type="number" min="1" max="98"></label>
        <label>Random seed <input v-model.number="config.seed" type="number" min="0" max="2147483647"></label>
      </div>
      <TableView :headers="['Partition', 'Share (%)', 'Rows']" :rows="splitRows" />
    </fieldset>
    <fieldset class="config-group">
      <legend>Network</legend>
      <div class="actions">
        <label for="depth">Hidden layers</label>
        <select id="depth" :value="config.hidden.length" @change="resize(Number($event.target.value))"><option v-for="depth in 8" :key="depth" :value="depth">{{ depth }}</option></select>
        <label for="activation">Activation</label>
        <select id="activation" v-model="config.activation"><option v-for="name in options.activations" :key="name">{{ name }}</option></select>
      </div>
      <div class="fields">
        <label v-for="(_, i) in config.hidden" :key="i">Layer {{ i + 1 }} <input v-model.number="config.hidden[i]" type="number" min="1" max="256"></label>
      </div>
    </fieldset>
    <fieldset class="config-group">
      <legend>Training</legend>
      <div class="fields">
        <label>Epochs <input v-model.number="config.epochs" type="number" min="1" max="1000"></label>
        <label>Learning rate <input v-model.number="config.rate" type="number" step="any" min="0.00001" max="0.1"></label>
      </div>
    </fieldset>
    <div class="actions">
      <button type="button" :disabled="busy" @click="configure = false; error = ''">Back</button>
      <button class="primary" type="submit" :disabled="busy">Start training</button>
    </div>
  </form>
</template>
