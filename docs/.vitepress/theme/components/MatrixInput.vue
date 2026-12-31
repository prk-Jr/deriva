<script setup lang="ts">
/**
 * A small matrix of text boxes, one per entry. A typed entry is kept when it
 * parses (a decimal, or NaN / inf / -inf to watch them propagate); otherwise
 * the box is marked invalid with a message, and Escape restores the last value.
 */
import { computed, ref, toRaw, useId, watch } from 'vue'
import { parseEntry } from '../lib/attention.ts'

const props = defineProps<{
  name: string
  modelValue: readonly (readonly number[])[]
  rowLabels: readonly string[]
}>()
const emit = defineEmits<{ 'update:modelValue': [value: number[][]] }>()
const uid = useId()

const show = (x: number): string => (Number.isNaN(x) ? 'NaN' : x === Infinity ? 'inf' : x === -Infinity ? '-inf' : String(x))
const texts = ref<string[][]>([])
const invalid = ref<Set<string>>(new Set())
/** The matrix this component last emitted, to tell its own commits from outside changes. */
let emitted: number[][] | null = null
watch(
  () => props.modelValue,
  (m) => {
    // After one box is committed, the other invalid boxes keep their text until
    // they are committed or Escaped. Any other change (a new example, Reset)
    // starts every box afresh.
    const own = emitted !== null && toRaw(m) === emitted
    emitted = null
    texts.value = m.map((row, r) => row.map((x, c) => (own && invalid.value.has(`${r},${c}`) ? texts.value[r][c] : show(x))))
    if (!own) invalid.value = new Set()
  },
  { immediate: true, deep: true },
)
const columns = computed(() => props.modelValue[0]?.length ?? 0)
/**
 * A box being edited can lose focus after the matrix has shrunk (a smaller
 * example was chosen), so its change event may name a box that is gone.
 */
const exists = (i: number, c: number): boolean => texts.value[i]?.[c] !== undefined && props.modelValue[i]?.[c] !== undefined

function commit(i: number, c: number): void {
  if (!exists(i, c)) return
  const key = `${i},${c}`
  const value = parseEntry(texts.value[i][c])
  const next = new Set(invalid.value)
  if (value === null) {
    next.add(key)
    invalid.value = next
    return
  }
  next.delete(key)
  invalid.value = next
  if (Object.is(value, props.modelValue[i][c])) return
  emitted = props.modelValue.map((row, r) => row.map((x, k) => (r === i && k === c ? value : x)))
  emit('update:modelValue', emitted)
}
function revert(i: number, c: number): void {
  if (!exists(i, c)) return
  texts.value[i][c] = show(props.modelValue[i][c])
  const next = new Set(invalid.value)
  next.delete(`${i},${c}`)
  invalid.value = next
}
</script>

<template>
  <div class="mi">
    <p class="mi-name" :id="`${uid}-n`">{{ name }}</p>
    <div class="lab-scroll">
      <table class="mi-table" :aria-labelledby="`${uid}-n`">
        <thead>
          <tr><th scope="col"><span class="mi-sr">row</span></th><th v-for="c in columns" :key="c" scope="col">{{ c - 1 }}</th></tr>
        </thead>
        <tbody>
          <tr v-for="(row, i) in modelValue" :key="i">
            <th scope="row">{{ rowLabels[i] }}</th>
            <td v-for="(_, c) in row" :key="c">
              <input
                v-model="texts[i][c]" type="text" inputmode="decimal" autocomplete="off" spellcheck="false"
                class="mi-box" :aria-label="`${name} row ${i} (${rowLabels[i]}), column ${c}`"
                :aria-invalid="invalid.has(`${i},${c}`)"
                :aria-describedby="invalid.has(`${i},${c}`) ? `${uid}-err` : undefined"
                @change="commit(i, c)" @keydown.enter.prevent="commit(i, c)" @keydown.escape="revert(i, c)"
              />
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <p v-if="invalid.size > 0" :id="`${uid}-err`" class="lab-error" role="alert">
      Enter a number in every box of {{ name }} (NaN, inf and -inf are allowed). Escape restores the last value.
    </p>
  </div>
</template>

<style scoped>
.mi { min-width: 0; }
.mi-name { margin: 0.5rem 0 0.1rem; font-weight: 600; }
.lab table.mi-table { width: auto; margin: 0; }
.lab .mi-table th, .lab .mi-table td { padding: 0.15rem 0.2rem; border-top: 0; }
.lab .mi-table th { font-weight: 400; color: var(--vp-c-text-2); font-family: var(--vp-font-family-mono); }
.mi-box {
  width: 3.4rem; padding: 0.2rem 0.3rem; border: 1px solid var(--vp-c-divider); border-radius: 4px;
  background: var(--vp-c-bg); color: var(--vp-c-text-1); font-family: var(--vp-font-family-mono); font-size: 0.85rem;
}
.mi-box[aria-invalid='true'] { border-color: var(--vp-c-danger-1); }
.mi-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
</style>
