<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import { api, message } from './api.js'
import TableView from './TableView.vue'

const emit = defineEmits(['created'])
const options = ref({ datasets: [], activations: [], algorithms: [] })
const builtIn = ref('')
const source = ref(null)
const fields = ref({ target: '', features: [], drop: false })
const stats = ref(null)
const configure = ref(false)
const config = ref({ train: 70, validation: 15, seed: 42, hidden: [32, 16], activation: 'ReLU', epochs: 150, rate: 0.001, algorithm: 'mlp', params: {}, task: 'regression', device: 'auto' })
const searchText = ref({ search_seeds: '', search_rates: '', search_dropouts: '' })
const fixedMlpFields = new Set()
const imported = ref(null)
const artifacts = ref(null)
const artifactError = ref('')
const copied = ref(false)
const algorithm = computed(() => options.value.algorithms.find(option => option.id === config.value.algorithm))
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

function applyDatasetDefaults() {
  if (!configure.value || config.value.algorithm !== 'mlp') return
  const rows = splitRows.value[0]?.[2]
  const inputs = fields.value.features.length
  if (!Number.isInteger(rows) || rows < 1 || !inputs ||
      config.value.train + config.value.validation >= 100) return

  let hidden = rows < 500 ? [16] : rows < 5000 ? [32, 16] : [64, 32]
  // A single 16-unit layer already needs 16 * (inputs + 1) + 17 parameters.
  if (rows < 5000 && 16 * (inputs + 1) + 17 > rows) hidden = [8]
  if (!fixedMlpFields.has('hidden')) config.value.hidden = hidden
  if (!fixedMlpFields.has('epochs')) config.value.epochs = rows < 5000 ? 100 : rows < 50000 ? 80 : 50
}

watch([configure, () => config.value.train, () => config.value.validation, () => config.value.algorithm],
  applyDatasetDefaults)

async function act(task) {
  if (busy.value) return
  busy.value = true
  error.value = ''
  try { await task() }
  catch (failure) { error.value = message(failure) }
  finally { busy.value = false }
}

onMounted(() => act(async () => { options.value = await api('options') }))

async function load(form) {
  const data = await api('dataset', form)
  const prior = imported.value
  if (prior && ![prior.target, ...prior.features].every(col => data.columns.includes(col))) {
    throw new Error('This CSV does not contain the columns in the imported configuration.')
  }
  if (!prior) {
    fixedMlpFields.clear()
    config.value.task = data.task
    if (data.task === 'classification') updateAlgorithm('mlp')
    Object.assign(config.value, { activation: 'ReLU', rate: 0.001 })
  }
  source.value = data
  fields.value = prior ? { target: prior.target, features: [...prior.features], drop: prior.drop }
    : { target: data.target, features: data.columns.filter(col => col !== data.target), drop: false }
  stats.value = null
  imported.value = null
}

function builtInForm(key) {
  const form = new FormData()
  form.append('dataset', key)
  return form
}

function selectBuiltIn() {
  if (builtIn.value) act(() => load(builtInForm(builtIn.value)))
}

function importFile(event) {
  const file = event.target.files[0]
  event.target.value = ''
  if (!file) return
  act(async () => {
    let json
    if (file.size > 64 * 1024) throw new Error('Configuration files must be no larger than 64 KiB.')
    try { json = JSON.parse(await file.text()) }
    catch { throw new Error('Select a valid JSON configuration file.') }
    imported.value = await api('config/import', json)
    fixedMlpFields.clear()
    if (imported.value.training.algorithm === 'mlp') {
      fixedMlpFields.add('hidden')
      fixedMlpFields.add('epochs')
    }
    config.value = imported.value.training
    for (const key of Object.keys(searchText.value)) searchText.value[key] = config.value[key].join(', ')
    source.value = null
    stats.value = null
    configure.value = false
    builtIn.value = imported.value.builtin || ''
    if (builtIn.value) await load(builtInForm(builtIn.value))
  })
}

function selectFile(event) {
  const file = event.target.files[0]
  event.target.value = ''
  if (!file) return
  builtIn.value = ''
  const form = new FormData()
  form.append('file', file)
  act(() => load(form))
}

function fieldsChanged() {
  fields.value.features = fields.value.features.filter(col => col !== fields.value.target)
  fields.value.drop = false
  stats.value = null
}

function next() {
  act(async () => {
    try { stats.value = await api('dataset/selection', { source: source.value.source, task: config.value.task, ...fields.value }) }
    catch (failure) {
      if ('rows' in (failure.payload || {})) stats.value = failure.payload
      throw failure
    }
    configure.value = true
  })
}

function resize(depth) {
  fixedMlpFields.add('hidden')
  config.value.hidden = Array.from({ length: depth }, (_, i) => config.value.hidden[i] ?? 16)
}

function updateAlgorithm(id) {
  config.value.algorithm = id
  config.value.params = Object.fromEntries(algorithm.value.params.map(([key, , value]) => [key, value]))
  if (id === 'mlp' && !config.value.hidden.length) {
    Object.assign(config.value, { hidden: [32, 16], activation: 'ReLU', epochs: 150, rate: 0.001 })
  }
}

function requestConfig() {
  const search = Object.fromEntries(Object.entries(searchText.value).map(([key, text]) =>
    [key, text.trim().split(/[,\s]+/).filter(Boolean).map(Number)]))
  return { source: source.value.source, ...fields.value, ...config.value, ...search }
}

function submit() {
  act(async () => {
    const run = await api('models', requestConfig())
    emit('created', run.id)
  })
}

watch([configure, config, searchText], (_, __, cleanup) => {
  artifacts.value = null
  artifactError.value = ''
  copied.value = false
  if (!configure.value) return
  let active = true
  const timer = setTimeout(async () => {
    try {
      const result = await api('config/preview', requestConfig())
      if (active) artifacts.value = result
    } catch (failure) {
      if (active) artifactError.value = message(failure)
    }
  }, 300)
  cleanup(() => { active = false; clearTimeout(timer) })
}, { deep: true })

function downloadConfig() {
  const blob = new Blob([JSON.stringify(artifacts.value.config, null, 2) + '\n'], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = 'model-config.json'
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

async function copyCode() {
  try {
    await navigator.clipboard.writeText(artifacts.value.python)
    copied.value = true
  } catch { artifactError.value = 'Clipboard access failed.' }
}
</script>

<template>
  <h1>{{ configure ? 'Model configuration' : 'New model' }}</h1>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
  <section v-if="!configure">
    <div class="actions">
      <label class="file-button">
        <input type="file" accept=".json,application/json" aria-label="Import configuration" :disabled="busy" @change="importFile">
        <span>Import configuration</span>
      </label>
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
    <dl v-if="imported && !source" class="facts"><dt>CSV file</dt><dd>{{ imported.dataset }}</dd></dl>
    <template v-if="source">
      <h2>Data preview</h2>
      <dl class="facts"><dt>File</dt><dd>{{ source.name }}</dd><dt>Rows</dt><dd>{{ source.rows }}</dd></dl>
      <TableView :headers="source.columns" :rows="source.preview" />
      <form class="stack" novalidate @submit.prevent="next">
        <label>Training task
          <select v-model="config.task" @change="fieldsChanged(); config.task === 'classification' && updateAlgorithm('mlp')">
            <option value="regression">Regression</option><option value="classification">Classification</option>
          </select>
        </label>
        <p v-if="config.task === 'classification'">Select numeric inputs and one class label (text or numbers). Each class needs at least three valid samples.</p>
        <div><label for="target">Target</label> <select id="target" v-model="fields.target" @change="fieldsChanged"><option v-for="col in source.columns" :key="col">{{ col }}</option></select></div>
        <fieldset><legend>Input features</legend><div class="feature-list">
          <label v-for="col in features" :key="col"><input v-model="fields.features" type="checkbox" :value="col" @change="fieldsChanged"> {{ col }}</label>
        </div></fieldset>
        <dl v-if="stats" class="facts"><dt>Valid rows</dt><dd>{{ stats.rows }}</dd><dt>Invalid rows</dt><dd>{{ stats.dropped }}</dd></dl>
        <p v-if="stats?.invalid_rows?.length">Invalid feature or missing label at data rows: {{ stats.invalid_rows.join(', ') }} (first 20)</p>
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
      <TableView v-if="stats.classes" :headers="['Label','Valid rows']" :rows="stats.classes" />
      <TableView v-if="artifacts?.distribution?.length" :headers="['Label','Training','Validation','Test']" :rows="artifacts.distribution" />
      <TableView :headers="['Partition', 'Share (%)', 'Rows']" :rows="splitRows" />
      <div class="fields">
        <label>Cross-validation folds <input v-model.number="config.cv_folds" type="number" min="2" max="10" placeholder="Off"></label>
      </div>
      <p>Optional: 2–10 folds on the training and validation rows. The original test set stays separate.</p>
    </fieldset>
    <div class="actions">
      <label for="algorithm">Algorithm</label>
      <select id="algorithm" :value="config.algorithm" @change="updateAlgorithm($event.target.value)">
        <option v-for="item in options.algorithms.filter(a => config.task !== 'classification' || a.id === 'mlp')" :key="item.id" :value="item.id">{{ item.label }}</option>
      </select>
    </div>
    <fieldset v-if="config.algorithm === 'mlp'" class="config-group">
      <legend>Network</legend>
      <div class="actions">
        <label for="depth">Hidden layers</label>
        <select id="depth" :value="config.hidden.length" @change="resize(Number($event.target.value))"><option v-for="depth in 8" :key="depth" :value="depth">{{ depth }}</option></select>
        <label for="activation">Activation</label>
        <select id="activation" v-model="config.activation"><option v-for="name in options.activations" :key="name">{{ name }}</option></select>
      </div>
      <div class="fields">
        <label v-for="(_, i) in config.hidden" :key="i">Layer {{ i + 1 }} <input v-model.number="config.hidden[i]" @input="fixedMlpFields.add('hidden')" type="number" min="1" max="256"></label>
      </div>
    </fieldset>
    <fieldset v-if="config.algorithm === 'mlp'" class="config-group">
      <legend>Training</legend>
      <div class="fields">
        <label>Training device
          <select v-model="config.device">
            <option value="auto">Auto ({{ options.devices?.cuda ? 'CUDA' : options.devices?.mps ? 'MPS' : 'CPU' }})</option>
            <option v-for="id in ['cuda', 'mps', 'cpu']" :key="id" :value="id" :disabled="!options.devices?.[id]">
              {{ id.toUpperCase() }}{{ options.devices?.[id] ? '' : ' (unavailable)' }}
            </option>
          </select>
        </label>
        <label>Epochs <input v-model.number="config.epochs" @input="fixedMlpFields.add('epochs')" type="number" min="1" max="1000"></label>
        <label>Learning rate <input v-model.number="config.rate" type="number" step="any" min="0.00001" max="0.1"></label>
      </div>
      <div class="fields">
        <label>Dropout probability <input v-model.number="config.dropout" type="number" min="0" max="0.95" step="any" placeholder="Off"></label>
        <label>Early stopping patience <input v-model.number="config.patience" type="number" min="0" max="1000" placeholder="Off"></label>
        <label>Minimum loss improvement <input v-model.number="config.min_delta" type="number" min="0" max="1" step="any" placeholder="0"></label>
        <label>LR plateau patience <input v-model.number="config.lr_patience" type="number" min="0" max="1000" placeholder="Off"></label>
        <label>LR reduction factor <input v-model.number="config.lr_factor" type="number" min="0.01" max="0.99" step="any" placeholder="0.5"></label>
      </div>
    </fieldset>
    <fieldset v-else class="config-group">
      <legend>Parameters</legend>
      <div class="fields">
        <label v-for="[key, label, , min, max] in algorithm?.params" :key="key">{{ label }}
          <input v-model.number="config.params[key]" type="number" :min="min" :max="max">
        </label>
      </div>
    </fieldset>
    <fieldset v-if="config.algorithm === 'mlp'" class="config-group">
      <legend>Hyperparameter search</legend>
      <p>Enter comma-separated candidates (up to 24 combinations). Blank uses the single value above. Training seeds change initialization and batch order, not the data split. Trials are ranked by validation loss.</p>
      <div class="fields">
        <label>Training seeds <input v-model="searchText.search_seeds" type="text" placeholder="42, 99"></label>
        <label>Learning rates <input v-model="searchText.search_rates" type="text" placeholder="0.001, 0.003"></label>
        <label>Dropout probabilities <input v-model="searchText.search_dropouts" type="text" placeholder="0, 0.2"></label>
      </div>
      <p v-if="artifacts?.trials">{{ artifacts.trials }} trial(s)</p>
    </fieldset>
    <div class="actions">
      <button type="button" :disabled="busy" @click="configure = false; error = ''">Back</button>
      <button type="button" :disabled="!artifacts" @click="downloadConfig">Export configuration</button>
      <button class="primary" type="submit" :disabled="busy || !artifacts">Start training</button>
    </div>
  </form>
  <section v-if="configure" class="python-code">
    <h2>Python code</h2>
    <p v-if="artifactError" class="error" role="alert">{{ artifactError }}</p>
    <template v-if="artifacts">
      <div class="actions">
        <button v-if="artifacts.python" type="button" @click="copyCode">{{ copied ? 'Copied' : 'Copy Python' }}</button>
        <a v-if="source.builtin" :href="`/api/datasets/${source.builtin}`">Download CSV</a>
      </div>
      <pre v-if="artifacts.python" tabindex="0"><code>{{ artifacts.python }}</code></pre>
      <p v-else>Search and cross-validation use the workbench queue. Export configuration to run this experiment again in the workbench.</p>
    </template>
  </section>
</template>
