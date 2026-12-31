<script setup lang="ts">
/** Shape, strides, views and broadcasting over one flat storage. */
import { computed, ref, useId, watch } from 'vue'
import {
  broadcastShapes, broadcastView, contiguousView, elementCount, isContiguous, offsetOf, parseShape, slice, stretchedDimensions,
  transpose, visitOrder, type Result, type View,
} from '../lib/tensor.ts'
import TensorGrid from './TensorGrid.vue'

const props = withDefaults(
  defineProps<{
    /** Show the broadcasting section (hide it before broadcasting is taught). */
    broadcasting?: boolean
  }>(),
  { broadcasting: true },
)
const uid = useId()
const SHAPES: readonly (readonly number[])[] = [[6], [2, 3], [3, 4], [2, 3, 4]]
const shapeIndex = ref(2)
const dim = ref(0)
const start = ref(0)
const end = ref(SHAPES[2][0])
const step = ref(1)
const swapped = ref(false)
const picked = ref<number[]>([])

const base = computed(() => contiguousView(SHAPES[shapeIndex.value]))
const rank = computed(() => base.value.shape.length)
// The slice is applied first, then the transpose of the last two dimensions.
const result = computed<Result<View>>(() => {
  const s = slice(base.value, dim.value, start.value, end.value, step.value)
  if (!s.ok || !swapped.value || rank.value < 2) return s
  return { ok: true, value: transpose(s.value, rank.value - 2, rank.value - 1) }
})
const view = computed(() => (result.value.ok ? result.value.value : base.value))
const order = computed(() => visitOrder(view.value))
const readAt = computed(() => new Map(order.value.map((o, k) => [o, k])))
function fullRange(): void {
  start.value = 0
  end.value = base.value.shape[dim.value]
  step.value = 1
}
watch(shapeIndex, () => {
  dim.value = 0
  swapped.value = false
  fullRange()
})
watch(dim, fullRange)
const index = computed(() =>
  picked.value.length === rank.value && picked.value.every((i, d) => i < view.value.shape[d]) ? picked.value : view.value.shape.map(() => 0),
)
const marked = computed(() => offsetOf(view.value, index.value))
const formula = computed(() =>
  [String(view.value.offset), ...index.value.map((i, d) => `${i}×${view.value.strides[d]}`)].join(' + '),
)
const tuple = (xs: readonly number[]): string => `(${xs.join(', ')})`

// ----- broadcasting ----------------------------------------------------
const textA = ref('3,1')
const textB = ref('1,4')
const a = computed(() => parseShape(textA.value))
const b = computed(() => parseShape(textB.value))
const out = computed<Result<number[]> | null>(() => (a.value.ok && b.value.ok ? broadcastShapes(a.value.value, b.value.value) : null))
const views = computed(() =>
  a.value.ok && b.value.ok && out.value?.ok
    ? {
        a: contiguousView(a.value.value), b: contiguousView(b.value.value), out: contiguousView(out.value.value),
        ra: broadcastView(a.value.value, out.value.value), rb: broadcastView(b.value.value, out.value.value),
      }
    : null,
)
/** Whether either operand is actually stretched, so a stride 0 is worth explaining. */
const stretched = computed(() =>
  a.value.ok && b.value.ok && out.value?.ok
    ? stretchedDimensions(a.value.value, out.value.value).length + stretchedDimensions(b.value.value, out.value.value).length > 0
    : false,
)
const outIndex = ref<number[]>([])
const safeIndex = computed(() => {
  const shape = views.value?.out.shape ?? []
  return outIndex.value.length === shape.length && outIndex.value.every((i, d) => i < shape[d]) ? outIndex.value : shape.map(() => 0)
})
const pad = (shape: readonly number[], r: number): string[] => [...Array.from({ length: r - shape.length }, () => ''), ...shape.map(String)]
const aligned = computed(() => {
  if (!a.value.ok || !b.value.ok) return null
  const r = Math.max(a.value.value.length, b.value.value.length)
  return { r, a: pad(a.value.value, r), b: pad(b.value.value, r), out: out.value?.ok ? pad(out.value.value, r) : null }
})
</script>

<template>
  <figure class="lab" :aria-labelledby="`${uid}-c`">
    <p class="lab-heading">Shape, strides and memory</p>
    <div class="lab-controls">
      <label class="lab-field"><span>Base shape</span>
        <select v-model.number="shapeIndex"><option v-for="(s, i) in SHAPES" :key="i" :value="i">{{ tuple(s) }}</option></select>
      </label>
      <label class="lab-field"><span>Slice dimension of the base tensor</span>
        <select v-model.number="dim"><option v-for="(n, d) in base.shape" :key="d" :value="d">{{ d }} (size {{ n }})</option></select>
      </label>
      <label class="lab-field"><span>start</span><input v-model.number="start" type="number" min="0" :max="base.shape[dim] - 1" /></label>
      <label class="lab-field"><span>end (not included)</span><input v-model.number="end" type="number" min="1" :max="base.shape[dim]" /></label>
      <label class="lab-field"><span>step</span><input v-model.number="step" type="number" min="1" /></label>
    </div>
    <div class="lab-buttons">
      <button type="button" class="lab-button" :aria-pressed="swapped" :disabled="rank < 2" @click="swapped = !swapped">Transpose last two dimensions</button>
      <button type="button" class="lab-button" @click="swapped = false; fullRange()">Reset view</button>
    </div>
    <p v-if="swapped && rank >= 2" data-testid="slice-order">
      The slice is applied to the base tensor first, then the transpose swaps the last two dimensions: base dimension {{ rank - 2 }} is view dimension {{ rank - 1 }}, and base dimension {{ rank - 1 }} is view dimension {{ rank - 2 }}.
    </p>
    <p v-if="!result.ok" class="lab-error" role="alert">{{ result.error }}. The base tensor is shown instead.</p>
    <div class="lab-split">
      <div>
        <p class="lab-heading">The view</p>
        <TensorGrid :view="view" label="View elements" :marked="marked" @pick="(_, i) => (picked = i)" />
      </div>
      <table>
        <tbody>
          <tr><th scope="row">shape</th><td>{{ tuple(view.shape) }}</td></tr>
          <tr><th scope="row">strides</th><td>{{ tuple(view.strides) }}</td></tr>
          <tr><th scope="row">offset</th><td>{{ view.offset }}</td></tr>
          <tr><th scope="row">contiguous</th><td>{{ isContiguous(view) ? 'yes' : 'no' }}</td></tr>
          <tr><th scope="row">element [{{ index.join(', ') }}]</th><td>{{ formula }} = {{ marked }}</td></tr>
        </tbody>
      </table>
    </div>
    <p class="lab-heading">Flat memory ({{ elementCount(base.shape) }} elements, never moved)</p>
    <div class="te-memory">
      <div v-for="o in elementCount(base.shape)" :key="o" class="te-cell" :class="{ 'te-used': readAt.has(o - 1), 'te-on': marked === o - 1 }">
        <b>{{ o - 1 }}</b><span>{{ readAt.has(o - 1) ? `#${readAt.get(o - 1)}` : '·' }}</span>
      </div>
    </div>
    <p>Each element stores its own memory position. <span class="lab-mono">#k</span> is the order in which the view reads it, and a dot marks an element the view skips. Read order: <span class="lab-mono">{{ order.join(' ') }}</span></p>

    <template v-if="props.broadcasting">
    <p class="lab-heading">Broadcasting</p>
    <div class="lab-controls">
      <label class="lab-field"><span>Shape of A</span><input v-model="textA" type="text" /></label>
      <label class="lab-field"><span>Shape of B</span><input v-model="textB" type="text" /></label>
    </div>
    <p v-if="!a.ok" class="lab-error" role="alert">A: {{ a.error }}</p>
    <p v-if="!b.ok" class="lab-error" role="alert">B: {{ b.error }}</p>
    <div v-if="aligned" class="lab-scroll">
      <table>
        <tbody>
          <tr><th scope="row">A</th><td v-for="(s, d) in aligned.a" :key="d">{{ s || '(1)' }}</td></tr>
          <tr><th scope="row">B</th><td v-for="(s, d) in aligned.b" :key="d">{{ s || '(1)' }}</td></tr>
          <tr v-if="aligned.out"><th scope="row">result</th><td v-for="(s, d) in aligned.out" :key="d">{{ s }}</td></tr>
        </tbody>
      </table>
    </div>
    <p v-if="out && !out.ok" class="lab-error" role="alert">{{ out.error }}.</p>
    <template v-if="views">
      <p>
        Result element <span class="lab-mono">[{{ safeIndex.join(', ') }}]</span> reads A at memory {{ offsetOf(views.ra, safeIndex) }} and B at memory {{ offsetOf(views.rb, safeIndex) }}.
        Strides used for reading: A <span class="lab-mono">{{ tuple(views.ra.strides) }}</span>, B <span class="lab-mono">{{ tuple(views.rb.strides) }}</span>.<template v-if="stretched"> A stretched dimension has stride 0, so the same element is read again.</template>
      </p>
      <div class="lab-split">
        <div><p class="lab-heading">A</p><TensorGrid :view="views.a" label="A" :marked="offsetOf(views.ra, safeIndex)" /></div>
        <div><p class="lab-heading">B</p><TensorGrid :view="views.b" label="B" :marked="offsetOf(views.rb, safeIndex)" /></div>
        <div><p class="lab-heading">Result (pick an element)</p><TensorGrid :view="views.out" label="Result" :marked="offsetOf(views.out, safeIndex)" @pick="(_, i) => (outIndex = i)" /></div>
      </div>
    </template>
    </template>
    <figcaption :id="`${uid}-c`">Strides count elements, not bytes. Every grid shows memory positions in that tensor's own storage.</figcaption>
  </figure>
</template>

<style scoped>
.te-memory { display: flex; flex-wrap: wrap; gap: 2px; }
.te-cell { display: flex; flex-direction: column; align-items: center; width: 2.3rem; border: 1px solid var(--vp-c-divider); border-radius: 4px; font-family: var(--vp-font-family-mono); line-height: 1.3; color: var(--vp-c-text-2); transition: background 150ms; }
.te-cell span { font-size: 0.7rem; }
.te-used { background: var(--vp-c-brand-soft); color: var(--vp-c-text-1); }
.te-on { outline: 2px solid var(--deriva-viz-point); }
</style>
