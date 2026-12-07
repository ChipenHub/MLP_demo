<script setup>
import { computed, onMounted, reactive, ref } from 'vue'
import PlotView from './PlotView.vue'
import TableView from './TableView.vue'
import { format } from './format.js'

const steps = ['Data', 'Split', 'Network', 'Training', 'Evaluation']
const modes = { demo: 'Housing demo', csv: 'CSV upload' }
const partitions = ['Training', 'Validation', 'Test']
const defaultSplit = () => ({ train: 70, validation: 15, seed: 42 })
const defaultTraining = () => ({ epochs: 150, rate: 0.001 })
const empty = () => ({
  state: null, step: 0, fields: {}, stats: null, drop: false, split: defaultSplit(), counts: null,
  hidden: [32, 16], training: defaultTraining(), run: null, evaluation: null, sample: [],
  predictions: null, name: '', polling: false, error: '',
})
const modesState = reactive({ demo: empty(), csv: empty() })
const mode = ref('demo')
const busy = ref(false)
const w = computed(() => modesState[mode.value])
const locked = computed(() => w.value.run?.running || busy.value)
const source = computed(() => w.value.state?.source)
const features = computed(() => source.value?.columns.filter(col => col !== w.value.fields.target) || [])
const widths = computed(() => [w.value.state.selection.features.length, ...(w.value.step === 2 ? w.value.hidden : w.value.state.hidden), 1])
const parameters = computed(() => widths.value.slice(1).reduce((sum, n, i) => sum + (widths.value[i] + 1) * n, 0))
const splitRows = computed(() => {
  const { train, validation } = w.value.split
  return partitions.map((name, i) => [name, [train, validation, 100 - train - validation][i], w.value.counts?.[i]])
})
const evalModel = computed(() => w.value.evaluation?.model)
const config = computed(() => w.value.evaluation?.configs[evalModel.value])
const lastLoss = computed(() => w.value.run?.history.at(-1))

async function api(key, action = '', body) {
  const headers = { Accept: 'application/json' }
  const options = { headers }
  if (body !== undefined) {
    options.method = 'POST'
    headers['X-Workbench'] = '1'
    if (body instanceof FormData) options.body = body
    else {
      headers['Content-Type'] = 'application/json'
      options.body = JSON.stringify(body)
    }
  }
  const response = await fetch(`/api/${key}${action ? `/${action}` : ''}`, options)
  const data = await response.json().catch(() => ({}))
  if (!response.ok) {
    const error = new Error(data.error || 'Request failed.')
    error.data = data
    throw error
  }
  return data
}

async function act(task) {
  const key = mode.value, ws = modesState[key]
  if (busy.value) return
  busy.value = true
  ws.error = ''
  try { await task(ws, key) }
  catch (error) { ws.error = error instanceof TypeError ? 'Connection failed.' : error.message }
  finally { busy.value = false }
}

function apply(ws, state) {
  ws.state = state
  const { source, selection, split, hidden, run } = state
  ws.fields = source ? {
    target: selection?.target || source.target,
    features: selection?.features.slice() || source.columns.filter(col => col !== source.target),
  } : {}
  ws.stats = selection
  ws.drop = Boolean(selection?.dropped)
  ws.split = split ? { train: split.train, validation: split.validation, seed: split.seed } : defaultSplit()
  ws.counts = split?.counts || null
  ws.hidden = hidden?.slice() || [32, 16]
  ws.training = run ? { epochs: run.epochs, rate: run.rate } : defaultTraining()
  ws.run = run
  ws.evaluation = null
  ws.predictions = null
  ws.sample = []
}

async function load(ws, key) {
  apply(ws, await api(key))
  ws.step = ws.state.unlocked
  if (ws.run?.running) poll(key)
  if (ws.step === 4) await evaluation(ws, key)
}

onMounted(() => act(load))

function changeMode(key) {
  if (busy.value) return
  mode.value = key
  if (!w.value.state) act(load)
}

function navigate(step) {
  act(async (ws, key) => {
    ws.step = step
    if (step === 4) await evaluation(ws, key, ws.evaluation?.model, ws.evaluation?.page)
  })
}

function loadFile(event) {
  const file = event.target.files[0]
  event.target.value = ''
  if (!file) return
  const body = new FormData()
  body.append('file', file)
  act(async (ws, key) => apply(ws, await api(key, 'upload', body)))
}

function fieldsChanged() {
  w.value.fields.features = w.value.fields.features.filter(col => col !== w.value.fields.target)
  w.value.stats = null
  w.value.drop = false
}

function dataAction(action) {
  act(async (ws, key) => {
    const confirm = action === 'confirm', preset = action === 'preset'
    try {
      const data = await api(key, 'data', { ...ws.fields, drop: ws.drop, confirm, preset })
      if (confirm || preset) {
        apply(ws, data)
        ws.step = preset ? 3 : 1
      } else ws.stats = data.selection
    } catch (error) {
      if (error.data?.selection) ws.stats = error.data.selection
      throw error
    }
  })
}

function splitAction(confirm) {
  act(async (ws, key) => {
    const data = await api(key, 'split', { ...ws.split, confirm })
    if (confirm) { apply(ws, data); ws.step = 2 }
    else ws.counts = data.split.counts
  })
}

function resize(depth) {
  if (!Number.isInteger(depth) || depth < 1 || depth > 8) return
  w.value.hidden = Array.from({ length: depth }, (_, i) => w.value.hidden[i] ?? 16)
}

function confirmNetwork() {
  act(async (ws, key) => {
    apply(ws, await api(key, 'network', { hidden: ws.hidden }))
    ws.step = 3
  })
}

function startTraining() {
  act(async (ws, key) => {
    ws.run = await api(key, 'train', ws.training)
    ws.state.unlocked = ws.run.best ? 4 : 3
    ws.evaluation = ws.predictions = null
    ws.sample = []
    if (ws.run.running) poll(key)
  })
}

async function poll(key) {
  const ws = modesState[key]
  if (ws.polling) return
  ws.polling = true
  try {
    while (ws.run?.running) {
      await new Promise(resolve => setTimeout(resolve, 350))
      ws.run = await api(key, 'train')
    }
    if (ws.run?.best) ws.state.unlocked = 4
  } catch (error) {
    ws.error = error instanceof TypeError ? 'Connection failed.' : error.message
  } finally { ws.polling = false }
}

async function evaluation(ws, key, model, page = 1) {
  const query = new URLSearchParams({ page })
  if (model) query.set('model', model)
  ws.evaluation = await api(key, `evaluation?${query}`)
  if (!ws.sample.length) ws.sample = ws.evaluation.defaults.slice()
}

function save() {
  act(async (ws, key) => {
    const { model } = await api(key, 'save', { name: ws.name })
    ws.name = ''
    ws.predictions = null
    await evaluation(ws, key, model)
  })
}

function predict() {
  act(async (ws, key) => {
    ws.predictions = (await api(key, 'predict', { values: ws.sample })).predictions
  })
}
</script>

<template>
  <header class="site-header"><div>Regression Workbench</div></header>
  <div class="layout">
    <aside>
      <nav aria-label="Workspace" class="modes">
        <button v-for="(label, key) in modes" :key="key" type="button" :aria-pressed="mode === key" :disabled="busy" @click="changeMode(key)">{{ label }}</button>
      </nav>
      <nav aria-label="Workflow">
        <ol>
          <li v-for="(label, i) in steps" :key="label">
            <button type="button" :disabled="busy || i > (w.state?.unlocked ?? 0)" :aria-current="w.step === i ? 'step' : null" @click="navigate(i)">{{ i + 1 }}. {{ label }}</button>
          </li>
        </ol>
      </nav>
    </aside>
    <main>
      <h1>{{ steps[w.step] }}</h1>
      <p v-if="w.error" class="error" role="alert">{{ w.error }}</p>
      <button v-if="!w.state && w.error" type="button" @click="act(load)">Retry</button>
      <template v-if="w.state">
        <section v-if="w.step === 0">
          <label v-if="mode === 'csv'" class="file-button">
            <input type="file" accept=".csv,text/csv" aria-label="Choose CSV" :disabled="locked" @change="loadFile">
            <span>Choose CSV</span>
          </label>
          <template v-if="source">
            <h2>Data preview</h2>
            <dl class="facts"><dt>File</dt><dd>{{ source.name }}</dd><dt>Rows</dt><dd>{{ source.rows }}</dd><dt>Columns</dt><dd>{{ source.columns.length }}</dd></dl>
            <TableView :headers="source.columns" :rows="source.preview" />
            <form class="stack" novalidate @submit.prevent="dataAction('confirm')">
              <div><label for="target">Target</label> <select id="target" v-model="w.fields.target" @change="fieldsChanged"><option v-for="col in source.columns" :key="col">{{ col }}</option></select></div>
              <fieldset>
                <legend>Input features</legend>
                <div class="feature-list">
                  <label v-for="col in features" :key="col"><input v-model="w.fields.features" type="checkbox" :value="col" @change="fieldsChanged"> {{ col }}</label>
                </div>
              </fieldset>
              <dl v-if="w.stats" class="facts"><dt>Valid rows</dt><dd>{{ w.stats.rows }}</dd><dt>Invalid rows</dt><dd>{{ w.stats.dropped }}</dd></dl>
              <label v-if="w.stats?.dropped"><input v-model="w.drop" type="checkbox"> Drop {{ w.stats.dropped }} invalid {{ w.stats.dropped === 1 ? 'row' : 'rows' }}</label>
              <div class="actions">
                <button type="button" :disabled="locked" @click="dataAction('preview')">Check rows</button>
                <button type="submit" class="primary" :disabled="locked">Confirm data</button>
                <button v-if="mode === 'demo'" type="button" :disabled="locked" @click="dataAction('preset')">Use defaults</button>
              </div>
            </form>
          </template>
        </section>

        <section v-else-if="w.step === 1">
          <form class="stack" novalidate @submit.prevent="splitAction(true)">
            <div class="fields">
              <label>Training (%) <input v-model.number="w.split.train" type="number" min="1" max="98" @input="w.counts = null"></label>
              <label>Validation (%) <input v-model.number="w.split.validation" type="number" min="1" max="98" @input="w.counts = null"></label>
              <label>Random seed <input v-model.number="w.split.seed" type="number" min="0" max="2147483647" @input="w.counts = null"></label>
            </div>
            <TableView :headers="['Partition', 'Share (%)', 'Rows']" :rows="splitRows" />
            <div class="actions">
              <button type="button" :disabled="locked" @click="splitAction(false)">Preview split</button>
              <button type="submit" class="primary" :disabled="locked">Confirm split</button>
            </div>
          </form>
        </section>

        <section v-else-if="w.step === 2 || w.step === 3">
          <dl class="facts"><dt>Layer widths</dt><dd>{{ widths.join(' → ') }}</dd><dt>Parameters</dt><dd>{{ parameters.toLocaleString('en-US') }}</dd><dt>Activation</dt><dd>ReLU</dd></dl>
          <form v-if="w.step === 2" key="network" class="stack" novalidate @submit.prevent="confirmNetwork">
            <div><label for="depth">Hidden layers</label> <select id="depth" :value="w.hidden.length" @change="resize(Number($event.target.value))"><option v-for="depth in 8" :key="depth" :value="depth">{{ depth }}</option></select></div>
            <div class="fields">
              <label v-for="(_, i) in w.hidden" :key="i">Layer {{ i + 1 }} <input v-model.number="w.hidden[i]" type="number" min="1" max="256"></label>
            </div>
            <div class="actions"><button type="submit" class="primary" :disabled="locked">Confirm network</button></div>
          </form>
          <template v-else>
            <dl class="facts"><dt>Optimizer</dt><dd>Adam</dd><dt>Batch size</dt><dd>32</dd><dt>Loss</dt><dd>MSE</dd></dl>
            <form key="training" class="stack" novalidate @submit.prevent="startTraining">
              <div class="fields">
                <label>Epochs <input v-model.number="w.training.epochs" type="number" min="1" max="1000" :disabled="locked"></label>
                <label>Learning rate <input v-model.number="w.training.rate" type="number" step="any" min="0.00001" max="0.1" :disabled="locked"></label>
              </div>
              <div class="actions"><button type="submit" class="primary" :disabled="locked">Start training</button></div>
            </form>
            <div v-if="w.run?.running" class="progress"><progress :value="w.run.history.length" :max="w.run.epochs" aria-label="Training progress"></progress><span>{{ w.run.history.length }} / {{ w.run.epochs }}</span></div>
            <button v-if="w.run?.running && !w.polling" type="button" @click="poll(mode)">Reconnect</button>
            <p v-if="w.run?.error" class="error" role="alert">{{ w.run.error }}</p>
            <template v-if="lastLoss">
              <h2>Loss by epoch</h2>
              <PlotView :points="w.run.history" :epochs="w.run.epochs" :best="w.run.best" />
              <dl class="facts">
                <dt>Training loss</dt><dd>{{ format(lastLoss[1]) }}</dd><dt>Validation loss</dt><dd>{{ format(lastLoss[2]) }}</dd>
                <template v-if="w.run.best"><dt>Best epoch</dt><dd>{{ w.run.best }}</dd><dt>Test MAE</dt><dd>{{ format(w.run.mae) }}</dd></template>
              </dl>
            </template>
            <div v-if="w.run?.best" class="actions"><button type="button" class="primary" :disabled="busy" @click="navigate(4)">Evaluate models</button></div>
          </template>
        </section>

        <section v-else-if="w.evaluation">
          <h2>Model comparison</h2>
          <TableView :headers="['Model', 'R²', 'RMSE', 'MAE', 'Training (s)']" :rows="w.evaluation.scores" numeric />
          <form class="actions" novalidate @submit.prevent="save">
            <label>Model name <input v-model="w.name" maxlength="80"></label>
            <button type="submit" :disabled="busy">Save current MLP</button>
          </form>
          <h2>Test predictions</h2>
          <label for="model">Model</label>
          <select id="model" :value="evalModel" :disabled="busy" @change="act((ws, key) => evaluation(ws, key, $event.target.value))"><option v-for="name in w.evaluation.models" :key="name">{{ name }}</option></select>
          <details v-if="config">
            <summary>Model configuration</summary>
            <dl class="facts"><template v-for="(value, label) in config" :key="label"><dt>{{ label }}</dt><dd>{{ Array.isArray(value) ? value.join(', ') : value }}</dd></template></dl>
          </details>
          <PlotView :points="w.evaluation.plot" />
          <TableView :headers="['Source row', 'Actual', 'Predicted']" :rows="w.evaluation.rows" numeric />
          <div v-if="w.evaluation.pages > 1" class="actions">
            <button type="button" :disabled="busy || w.evaluation.page === 1" @click="act((ws, key) => evaluation(ws, key, evalModel, ws.evaluation.page - 1))">Previous</button>
            <span>{{ w.evaluation.page }} / {{ w.evaluation.pages }}</span>
            <button type="button" :disabled="busy || w.evaluation.page === w.evaluation.pages" @click="act((ws, key) => evaluation(ws, key, evalModel, ws.evaluation.page + 1))">Next</button>
          </div>
          <h2>Single prediction</h2>
          <form class="stack" novalidate @submit.prevent="predict">
            <div class="fields"><label v-for="(col, i) in w.state.selection.features" :key="col">{{ col }} <input v-model.number="w.sample[i]" type="number" step="any"></label></div>
            <div class="actions"><button type="submit" class="primary" :disabled="busy">Predict</button></div>
          </form>
          <TableView v-if="w.predictions" :headers="['Model', w.state.selection.target]" :rows="w.predictions" numeric />
        </section>
      </template>
    </main>
  </div>
</template>
