<script setup>
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { api, message, modelLink } from './api.js'
import { format } from './format.js'
import ModelEvaluation from './ModelEvaluation.vue'
import NewModel from './NewModel.vue'
import PlotView from './PlotView.vue'
import RunActions from './RunActions.vue'
import TableView from './TableView.vue'
import TrialTable from './TrialTable.vue'

const route = ref(location.hash)
const modelPath = computed(() => /^#\/models\/([a-f0-9]{16})(\/evaluation)?$/.exec(route.value))
const id = computed(() => modelPath.value?.[1])
const page = computed(() => route.value === '#/new' ? 'new' : modelPath.value?.[2] ? 'evaluation' : id.value ? 'details' : 'models')
const models = ref([])
const model = ref(null)
const rename = ref('')
const pendingDelete = ref(null)
const filter = ref('All')
const openTrials = ref({})
const visible = computed(() => models.value.filter(item => filter.value === 'All' || item.status === filter.value))
const busy = ref(false)
const error = ref('')
let refreshId = 0
let timer

function syncRoute() { route.value = location.hash }
function openModel(runId) { location.hash = modelLink(runId) }

async function refresh({ quiet = false } = {}) {
  if (!['models', 'details'].includes(page.value)) return
  const target = route.value, currentId = id.value, request = ++refreshId
  try {
    const items = await api(currentId ? `models/${currentId}` : 'models')
    if (route.value !== target || request !== refreshId) return
    if (currentId) {
      if (!model.value) rename.value = items.name
      model.value = items
    } else models.value = items
  } catch (failure) {
    if (!quiet && route.value === target && request === refreshId) error.value = message(failure)
  }
}

watch(route, () => {
  model.value = pendingDelete.value = null
  error.value = ''
  refresh()
})

onMounted(() => {
  window.addEventListener('hashchange', syncRoute)
  refresh()
  timer = setInterval(() => { if (!busy.value) refresh({ quiet: true }) }, 1200)
})
onUnmounted(() => {
  window.removeEventListener('hashchange', syncRoute)
  clearInterval(timer)
})

async function action(item, command, body = {}) {
  if (command === 'delete') { pendingDelete.value = item; return }
  if (busy.value) return
  busy.value = true
  error.value = ''
  const origin = route.value
  try {
    await api(`models/${item.id}/${command === 'confirm-delete' ? 'delete' : command}`, body)
    if (origin !== route.value) return
    if (command === 'confirm-delete' && id.value) location.hash = '/models'
    else await refresh()
    if (command === 'rename' && model.value) rename.value = model.value.name
  } catch (failure) {
    if (origin === route.value) error.value = message(failure)
  } finally {
    pendingDelete.value = null
    busy.value = false
  }
}
</script>

<template>
  <header class="site-header"><div>Regression Workbench</div></header>
  <div class="layout">
    <aside><nav aria-label="Navigation">
      <a href="#/models" :aria-current="page !== 'new' ? 'page' : null">Models</a>
      <a href="#/new" :aria-current="page === 'new' ? 'page' : null">New model</a>
    </nav></aside>
    <main>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
      <div v-if="pendingDelete" class="actions confirm" role="group" aria-label="Delete model">
        <span>Delete {{ pendingDelete.name }}?</span>
        <button type="button" :disabled="busy" @click="action(pendingDelete, 'confirm-delete')">Confirm delete</button>
        <button type="button" :disabled="busy" @click="pendingDelete = null">Cancel</button>
      </div>
      <NewModel v-if="page === 'new'" @created="openModel" />
      <ModelEvaluation v-else-if="page === 'evaluation'" :id="id" :key="id" />
      <section v-else-if="page === 'models'">
        <h1>Models</h1>
        <div class="actions"><a class="button primary" href="#/new">New model</a>
          <label for="filter">Status</label>
          <select id="filter" v-model="filter"><option v-for="status in ['All', 'Queued', 'Running', 'Pausing', 'Paused', 'Completed', 'Failed']" :key="status">{{ status }}</option></select>
        </div>
        <div class="table-scroll">
          <table>
            <thead><tr><th v-for="label in ['Name', 'Dataset', 'Algorithm', 'Status', 'Progress', 'Created (UTC)', 'Actions']" :key="label" scope="col">{{ label }}</th></tr></thead>
            <tbody>
              <template v-for="item in visible" :key="item.id">
                <tr>
                  <td><button v-if="item.trials?.length" type="button" class="trial-toggle"
                    :aria-expanded="Boolean(openTrials[item.id])" :aria-label="`Trials for ${item.name}`"
                    :aria-controls="`trials-${item.id}`" @click="openTrials[item.id] = !openTrials[item.id]">{{ openTrials[item.id] ? '▴' : '▾' }}</button>
                    <a :href="modelLink(item.id)">{{ item.name }}</a></td>
                  <td>{{ item.dataset }}</td><td>{{ item.algorithm_label }}</td><td>{{ item.status }}</td>
                  <td>{{ item.units_total ? `${item.units_done} / ${item.units_total} tasks` : `${item.epoch} / ${item.epochs}` }}</td>
                  <td>{{ item.created.slice(0, 19).replace('T', ' ') }}</td>
                  <td><RunActions :model="item" :busy="busy" @action="action" /></td>
                </tr>
                <tr v-if="item.trials?.length && openTrials[item.id]" class="trial-row" :id="`trials-${item.id}`">
                  <td colspan="7"><TrialTable :model="item" /></td>
                </tr>
              </template>
              <tr v-if="!visible.length"><td colspan="7">No models</td></tr>
            </tbody>
          </table>
        </div>
      </section>
      <section v-else-if="model">
        <h1>{{ model.name }}</h1>
        <div class="actions">
          <a href="#/models">Back to models</a>
          <a :href="`/api/models/${model.id}/config`" :download="`${model.id}-config.json`">Export configuration</a>
        </div>
        <RunActions :model="model" :busy="busy" details @action="action" />
        <form class="actions" novalidate @submit.prevent="action(model, 'rename', { name: rename })">
          <label for="rename">Name</label><input id="rename" v-model="rename" maxlength="80">
          <button type="submit" :disabled="busy">Rename</button>
        </form>
        <dl class="facts">
          <dt>ID</dt><dd>{{ model.id }}</dd><dt>Status</dt><dd>{{ model.status }}</dd>
          <template v-if="model.units_total"><dt>Experiment tasks</dt><dd>{{ model.units_done }} / {{ model.units_total }}</dd></template>
          <template v-if="model.active_unit || !model.units_total || model.status === 'Completed'">
            <dt>{{ model.active_unit ? `${model.active_unit[0]} ${model.active_unit[1]} epoch` : model.algorithm === 'mlp' ? 'Epoch / limit' : 'Progress' }}</dt>
            <dd>{{ model.epoch }} / {{ model.epochs }}</dd>
          </template>
          <template v-if="model.best_trial"><dt>Best trial</dt><dd>{{ model.best_trial }}</dd></template>
          <template v-if="model.best"><dt>Best epoch</dt><dd>{{ model.best }}</dd></template>
          <template v-if="model.status === 'Completed' && model.config.patience && model.epoch < model.epochs">
            <dt>Training ended</dt><dd>Early stopping</dd>
          </template>
          <template v-if="model.mae != null"><dt>Test MAE</dt><dd>{{ format(model.mae) }}</dd></template>
        </dl>
        <progress v-if="['Queued', 'Running', 'Pausing'].includes(model.status)"
          :value="model.units_total ? model.units_done : model.epoch" :max="model.units_total || model.epochs" aria-label="Training progress"></progress>
        <p v-if="model.error" class="error" role="alert">{{ model.error }}</p>
        <h2>Configuration</h2>
        <dl class="facts">
          <dt>Dataset</dt><dd>{{ model.dataset }}</dd><dt>Target</dt><dd>{{ model.target }}</dd><dt>Features</dt><dd>{{ model.features.join(', ') }}</dd>
          <dt>Task</dt><dd>{{ model.config.task || 'regression' }}</dd><dt>Training (%)</dt><dd>{{ model.config.train }}</dd><dt>Validation (%)</dt><dd>{{ model.config.validation }}</dd><dt>Random seed</dt><dd>{{ model.config.seed }}</dd>
          <dt>Algorithm</dt><dd>{{ model.algorithm_label }}</dd>
          <template v-if="model.algorithm === 'mlp'">
            <dt>Requested device</dt><dd>{{ (model.config.device || 'cpu').toUpperCase() }}</dd>
            <dt>Training device</dt><dd>{{ model.actual_device?.toUpperCase() || (model.config.device ? '—' : 'CPU') }}</dd>
            <dt>Hidden layers</dt><dd>{{ model.config.hidden.length }}</dd><dt>Activation</dt><dd>{{ model.activation }}</dd>
            <dt>Base learning rate</dt><dd>{{ model.config.rate }}</dd>
            <dt>Base dropout</dt><dd>{{ model.config.dropout || 'Off' }}</dd>
            <dt>Early stopping patience</dt><dd>{{ model.config.patience || 'Off' }}</dd>
            <dt>LR plateau patience</dt><dd>{{ model.config.lr_patience || 'Off' }}</dd>
          </template>
        </dl>
        <template v-if="model.trials?.length"><h2>Search trials</h2><TrialTable :model="model" /></template>
        <template v-if="model.folds?.length">
          <h2>Cross-validation</h2><TableView :headers="['Fold', 'Status', 'Epoch / limit', 'Error']"
            :rows="model.folds.map(fold => [fold.number, fold.status, `${fold.epoch} / ${model.epochs}`, fold.error || ''])" />
        </template>
        <template v-if="model.history.length">
          <h2>Loss by epoch</h2><PlotView :classification="model.config.task === 'classification'" :points="model.history" :epochs="model.history.length" :best="model.best" />
          <template v-if="model.history.some(row => row.length > 3)">
            <h2>Learning rate by epoch</h2><PlotView :points="model.history.filter(row => row.length > 3)" :epochs="model.history.length" rate />
          </template>
          <details><summary>Epoch history</summary><TableView :headers="model.history.some(row => row.length > 3) ? ['Epoch', 'Training loss', 'Validation loss', 'Learning rate'] : ['Epoch', 'Training loss', 'Validation loss']" :rows="model.history" numeric /></details>
        </template>
        <h2>Training record</h2>
        <TableView :headers="['Time (UTC)', 'Event']" :rows="model.events" />
      </section>
    </main>
  </div>
</template>
