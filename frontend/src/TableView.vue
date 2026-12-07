<script setup>
import { format } from './format.js'

defineProps({ headers: Array, rows: Array, numeric: { type: Boolean, default: false } })
</script>

<template>
  <div class="table-scroll">
    <table>
      <thead><tr><th v-for="(header, i) in headers" :key="i" scope="col">{{ header }}</th></tr></thead>
      <tbody>
        <tr v-for="(row, i) in rows" :key="i">
          <td v-for="(cell, j) in row" :key="j" :class="{ numeric: typeof cell === 'number' }">
            {{ numeric ? format(cell) : (cell ?? '—') }}
          </td>
        </tr>
      </tbody>
    </table>
  </div>
</template>
