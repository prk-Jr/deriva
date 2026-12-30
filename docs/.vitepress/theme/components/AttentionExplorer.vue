<script setup lang="ts">
/**
 * Scaled dot-product attention, one step at a time: raw scores, scaled scores,
 * the row-maximum shift, softmax weights and the outputs, with an optional
 * causal mask. The numbers come from ../lib/attention.ts, which follows the
 * Part X code operation for operation.
 */
import { computed, ref, useId, watch } from 'vue'
import { attention, formatEntry, strongestKeys, unshiftedFailures, unshiftedSoftmax } from '../lib/attention.ts'
import MatrixInput from './MatrixInput.vue'
import NumberControl from './NumberControl.vue'

const props = withDefaults(
  defineProps<{
    /** Offer the temperature control (taught with sampling, Part X theory lesson 7). */
    temperature?: boolean
  }>(),
  { temperature: true },
)
const uid = useId()

interface Preset {
  readonly name: string
  readonly note: string
  readonly tokens: readonly string[]
  readonly q: number[][]
  readonly k: number[][]
  readonly v: number[][]
  readonly causal: boolean
}
const X = [[1, 0], [0, 1], [1, 1]]
const scaled = (m: number[][], c: number): number[][] => m.map((r) => r.map((x) => x * c))
const oneHot = (i: number, n: number, c: number): number[] => Array.from({ length: n }, (_, j) => (j === i ? c : 0))
const PRESETS: readonly Preset[] = [
  {
    name: 'Theory lesson 3: Q = K = V = X',
    note: 'The hand-worked case of Theory lesson 3 and the attn_weights example: identity projections, so Q, K and V all equal X. Token a has feature 0, b has feature 1, ab has both.',
    tokens: ['a', 'b', 'ab'], q: X, k: X, v: X, causal: false,
  },
  {
    name: 'Look one back (the k-back idea, k = 1)',
    note: 'Each key marks its own position; each query asks for the position before it (position 0 asks for itself). V holds the token. With the causal mask on, each output copies the previous token, the lookup the k-back task must learn.',
    tokens: ['3', '1', '4', '1'],
    q: [0, 0, 1, 2].map((p) => oneHot(p, 4, 4)),
    k: [0, 1, 2, 3].map((p) => oneHot(p, 4, 4)),
    v: [[3], [1], [4], [1]],
    causal: true,
  },
  {
    name: 'Equal keys: a plain average',
    note: 'Every key is the same, so every score in a row is equal, every weight is 1/T, and each output is the average of the value rows.',
    tokens: ['a', 'b', 'ab'], q: X, k: [[1, 1], [1, 1], [1, 1]], v: X, causal: false,
  },
  {
    name: 'Large scores: why the shift matters',
    note: 'Q and K are 30 X, so the scores reach 1272.8. Without the shift e^1272.8 overflows to inf and inf / inf is NaN; with it every exponential is at most 1.',
    tokens: ['a', 'b', 'ab'], q: scaled(X, 30), k: scaled(X, 30), v: X, causal: false,
  },
]

const presetIndex = ref(0)
const q = ref<number[][]>([])
const k = ref<number[][]>([])
const v = ref<number[][]>([])
const causal = ref(false)
const tau = ref(1)
const query = ref(0)
function loadPreset(): void {
  const p = PRESETS[presetIndex.value]
  q.value = p.q.map((r) => [...r])
  k.value = p.k.map((r) => [...r])
  v.value = p.v.map((r) => [...r])
  causal.value = p.causal
  tau.value = 1
  query.value = Math.min(query.value, p.tokens.length - 1)
}
loadPreset()
watch(presetIndex, loadPreset)
const preset = computed(() => PRESETS[presetIndex.value])
const tokens = computed(() => preset.value.tokens)
const keyLabels = computed(() => tokens.value.map((t, j) => `${j} ${t}`))
const dk = computed(() => q.value[0]?.length ?? 0)

// ----- progressive reveal ----------------------------------------------
const STEPS = ['Inputs', 'Raw scores', 'Scaled scores', 'Row-maximum shift', 'Softmax weights', 'Outputs'] as const
const step = ref(0)
const atLeast = (s: number): boolean => step.value >= s

const temperature = computed(() => (props.temperature ? tau.value : 1))
const result = computed(() => attention(q.value, k.value, v.value, { causal: causal.value, temperature: temperature.value }))
const steps = computed(() => (result.value.ok ? result.value.value : null))
const unshifted = computed(() => {
  if (!steps.value) return null
  const w = unshiftedSoftmax(steps.value.scaled, steps.value.mask)
  return w.ok ? w.value : null
})
/**
 * Rows where only the unshifted weights are NaN, split by cause (an e^s that
 * overflows to inf, or a row whose every e^s underflows to 0), and the
 * largest difference elsewhere.
 */
const shiftReport = computed(() => {
  if (!steps.value || !unshifted.value) return null
  const causes = unshiftedFailures(steps.value.scaled, steps.value.mask)
  const overflow: number[] = []
  const underflow: number[] = []
  let largest = 0
  steps.value.weights.forEach((row, i) => {
    const plain = unshifted.value![i]
    if (row.some(Number.isNaN)) return
    if (plain.some(Number.isNaN)) (causes.ok && causes.value[i] === 'underflow' ? underflow : overflow).push(i)
    else row.forEach((w, j) => (largest = Math.max(largest, Math.abs(w - plain[j]))))
  })
  return { broken: overflow.length + underflow.length, overflow, underflow, largest }
})
const rowList = (rows: readonly number[]): string => `row${rows.length > 1 ? 's' : ''} ${rows.join(', ')}`

const f = (x: number): string => formatEntry(x)
const masked = (i: number, j: number): boolean => steps.value !== null && steps.value.mask[i][j] === 0
const vector = (row: readonly number[]): string => `[${row.map(f).join(', ')}]`
/** Heat for a weight cell: proportional to the weight, at most 45 % so the number stays readable. */
const heat = (w: number): Record<string, string> =>
  Number.isFinite(w) ? { background: `color-mix(in srgb, var(--vp-c-brand-1) ${Math.round(Math.min(Math.max(w, 0), 1) * 45)}%, var(--vp-c-bg))` } : {}

interface Table {
  readonly id: string
  readonly from: number
  readonly title: string
  readonly matrix: readonly (readonly number[])[]
  readonly columns: readonly string[]
  readonly heat?: boolean
  readonly sums?: boolean
}
const tables = computed<Table[]>(() => {
  const s = steps.value
  if (!s) return []
  const scale = temperature.value === 1 ? `÷ √${dk.value}` : `÷ (√${dk.value} · ${formatEntry(temperature.value, 2)})`
  return [
    { id: 'raw', from: 1, title: 'Raw scores S = Q Kᵀ (row: query, column: key)', matrix: s.raw, columns: keyLabels.value },
    { id: 'scaled', from: 2, title: `Scaled scores Q Kᵀ ${scale}`, matrix: s.scaled, columns: keyLabels.value },
    { id: 'shifted', from: 3, title: 'Shifted scores (s − m) · M, held-constant row maximum m', matrix: s.shifted, columns: keyLabels.value },
    { id: 'exp', from: 3, title: 'Exponentials e^(shifted) · M', matrix: s.exponentials, columns: keyLabels.value, sums: true },
    { id: 'weights', from: 4, title: 'Attention weights A (each row sums to 1)', matrix: s.weights, columns: keyLabels.value, heat: true, sums: true },
    { id: 'output', from: 5, title: 'Outputs A V (one row per query)', matrix: s.output, columns: v.value[0].map((_, c) => `col ${c}`) },
  ]
})
const rowSum = (row: readonly number[]): number => row.reduce((a, x) => a + x, 0)

// ----- the selected query ---------------------------------------------
const selected = computed(() => {
  const s = steps.value
  if (!s) return null
  const i = Math.min(query.value, s.weights.length - 1)
  const allowed = s.mask[i].map((m, j) => (m === 1 ? j : -1)).filter((j) => j >= 0)
  return { i, allowed, top: strongestKeys(s.weights[i], s.mask[i]), weights: s.weights[i], output: s.output[i] }
})
const keyName = (j: number): string => `${j} (${tokens.value[j]})`
const attendsText = computed(() => {
  const sel = selected.value
  if (!sel) return ''
  const who = `Query ${keyName(sel.i)}`
  if (sel.top === null) return `${who}: the weights are NaN.`
  if (sel.top.length === 1) return `${who} attends most to key ${keyName(sel.top[0])}.`
  if (sel.top.length === sel.allowed.length) return `${who} attends equally to all ${sel.allowed.length} allowed keys.`
  const names = sel.top.map(keyName)
  return `${who} attends equally to keys ${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}.`
})
const sumText = computed(() => {
  const sel = selected.value
  if (!sel) return ''
  return sel.allowed.map((j) => `${f(sel.weights[j])} · ${vector(v.value[j])}`).join(' + ')
})

const summary = computed(() => {
  if (!result.value.ok) return `Error: ${result.value.error}.`
  const s = steps.value!
  const sel = selected.value!
  const head = `Step ${step.value + 1} of ${STEPS.length}, ${STEPS[step.value]}. ${causal.value ? 'Causal mask on.' : 'No mask.'}`
  const who = `Query ${sel.i} (${tokens.value[sel.i]})`
  if (step.value === 0) return `${head} ${tokens.value.length} tokens, d_k = ${dk.value}.`
  if (step.value <= 2) {
    const m = step.value === 1 ? s.raw : s.scaled
    return `${head} ${who} scores: ${m[sel.i].map(f).join(', ')}.`
  }
  if (step.value === 3) return `${head} ${who} row maximum ${f(s.maxima[sel.i])}; shifted scores ${s.shifted[sel.i].map(f).join(', ')}.`
  const weights = sel.weights.map((w, j) => `key ${j} ${tokens.value[j]} ${masked(sel.i, j) ? 'masked' : f(w)}`).join(', ')
  if (step.value === 4) return `${head} ${who} weights: ${weights}. Row sum ${f(rowSum(sel.weights))}.`
  return `${head} ${who} output ${vector(sel.output)}, the weighted sum ${sumText.value}.`
})
</script>

<template>
  <figure class="lab" :aria-labelledby="`${uid}-c`">
    <p class="lab-heading">Attention, step by step</p>
    <div class="lab-controls">
      <label class="lab-field"><span>Example</span>
        <select v-model.number="presetIndex"><option v-for="(p, i) in PRESETS" :key="i" :value="i">{{ p.name }}</option></select>
      </label>
    </div>
    <p>{{ preset.note }}</p>
    <p>Tokens: <span v-for="(t, j) in tokens" :key="j" class="ae-token">{{ j }} {{ t }}</span></p>

    <div class="ae-inputs">
      <MatrixInput v-model="q" name="Q" :row-labels="keyLabels" />
      <MatrixInput v-model="k" name="K" :row-labels="keyLabels" />
      <MatrixInput v-model="v" name="V" :row-labels="keyLabels" />
    </div>
    <p>Row t of Q is the query of token t, row t of K its key and row t of V its value. Here d_k = {{ dk }}, the width of Q and K.</p>

    <div class="lab-buttons">
      <button type="button" class="lab-button" :aria-pressed="causal" @click="causal = !causal">Causal mask</button>
      <button type="button" class="lab-button" @click="loadPreset">Reset example</button>
    </div>

    <div class="lab-buttons" role="group" :aria-label="`Steps (step ${step + 1} of ${STEPS.length})`">
      <button type="button" class="lab-button" :aria-disabled="step === 0" @click="step = Math.max(step - 1, 0)">Previous step</button>
      <button type="button" class="lab-button" :aria-disabled="step === STEPS.length - 1" @click="step = Math.min(step + 1, STEPS.length - 1)">Next step</button>
      <button type="button" class="lab-button" :aria-disabled="step === STEPS.length - 1" @click="step = STEPS.length - 1">Show all steps</button>
    </div>
    <ol class="ae-steps">
      <li v-for="(name, s) in STEPS" :key="s" :class="{ 'ae-done': s <= step }" :aria-current="s === step ? 'step' : undefined">{{ name }}</li>
    </ol>

    <p v-if="!result.ok" class="lab-error" role="alert">{{ result.error }}.</p>
    <template v-else-if="steps">
      <fieldset v-if="atLeast(1)" class="ae-query">
        <legend>Query row to inspect</legend>
        <button
          v-for="(t, i) in tokens" :key="i" type="button" class="lab-button" :aria-pressed="selected?.i === i"
          @click="query = i"
        >{{ i }} {{ t }}</button>
      </fieldset>

      <div v-if="props.temperature && atLeast(2)" class="ae-tau">
        <NumberControl v-model="tau" label="Temperature τ" :min="0.1" :max="5" :step="0.1" :typed-min="0.01" :typed-max="100" />
        <p>τ divides the scaled scores once more. τ &lt; 1 sharpens the weights, τ &gt; 1 flattens them. The Part X attention has no τ; it is the sampling temperature of Theory lesson 7, shown here on attention scores. τ = 1 matches the course code.</p>
      </div>

      <template v-for="t in tables" :key="t.id">
        <section v-if="atLeast(t.from)" class="ae-block">
          <p class="lab-heading">{{ t.title }}</p>
          <div class="lab-scroll" role="region" tabindex="0" :aria-label="t.title">
            <table class="ae-matrix">
              <thead>
                <tr>
                  <th scope="col"><span class="ae-sr">query</span></th>
                  <th v-for="c in t.columns" :key="c" scope="col">{{ c }}</th>
                  <th v-if="t.sums" scope="col">sum</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="(row, i) in t.matrix" :key="i" :class="{ 'ae-picked': selected?.i === i }">
                  <th scope="row">{{ keyLabels[i] }}</th>
                  <td
                    v-for="(x, j) in row" :key="j"
                    :class="{ 'ae-masked': t.id !== 'output' && t.id !== 'raw' && masked(i, j), 'ae-nan': Number.isNaN(x) }"
                    :style="t.heat ? heat(x) : undefined"
                  >{{ f(x) }}<span v-if="t.id !== 'output' && t.id !== 'raw' && masked(i, j)" class="ae-sr"> masked</span></td>
                  <td v-if="t.sums" class="ae-sum">{{ f(rowSum(row)) }}</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div v-if="t.id === 'raw'" class="ae-note">
            <p>Entry (i, j) is the dot product of query i with key j. For query {{ selected!.i }}: {{ steps.raw[selected!.i].map(f).join(', ') }}.</p>
          </div>
          <div v-if="t.id === 'scaled'" class="ae-note">
            <p>Dividing by √d_k = {{ f(Math.sqrt(dk)) }} keeps typical scores near 1 whatever the width, so the softmax does not saturate.</p>
            <p v-if="causal">Dashed cells are masked: query i may only look at keys j ≤ i. They get weight 0 in the softmax.</p>
          </div>
          <div v-if="t.id === 'shifted'" class="ae-note">
            <p>Row maxima m over allowed keys: <span class="lab-mono">{{ steps.maxima.map(f).join(', ') }}</span>. Each allowed shifted score is at most 0, so each exponential is at most 1 and the largest is exactly 1.</p>
            <p v-if="causal">A masked score is multiplied by 0 before the exponential (e^0 = 1 cannot overflow) and its exponential by 0 after it, so its weight is exactly 0.</p>
          </div>
          <div v-if="t.id === 'exp' && shiftReport" class="ae-panel lab-panel">
            <p><strong>The shift does not change the weights.</strong> Softmax ignores a shared shift: e^(s − m) / Σ e^(s − m) = e^s / Σ e^s.</p>
            <p v-if="shiftReport.broken === 0">Without the shift the weights are the same: largest difference {{ shiftReport.largest.toExponential(1) }}, rounding only.</p>
            <template v-else>
              <p v-if="shiftReport.overflow.length">Without the shift, {{ rowList(shiftReport.overflow) }} would be NaN: e^s overflows to inf for s above about 709.78, and inf / inf is NaN.</p>
              <p v-if="shiftReport.underflow.length">Without the shift, {{ rowList(shiftReport.underflow) }} would be NaN: every e^s in the row underflows to 0 for s below about −745, and 0 / 0 is NaN.</p>
              <p>With the shift the largest exponential in each row is exactly 1, so the weights are finite.</p>
            </template>
          </div>
          <div v-if="t.id === 'weights' && selected" class="ae-note">
            <p>{{ attendsText }}</p>
            <ul class="ae-bars">
              <li v-for="(w, j) in selected.weights" :key="j">
                <span class="ae-bar-label">key {{ j }} {{ tokens[j] }}</span>
                <span class="ae-bar"><span :style="{ width: Number.isFinite(w) ? `${Math.max(w, 0) * 100}%` : '0' }" /></span>
                <span class="lab-mono">{{ masked(selected.i, j) ? 'masked' : f(w) }}</span>
              </li>
            </ul>
          </div>
          <div v-if="t.id === 'output' && selected" class="ae-panel lab-panel">
            <p>Output {{ selected.i }} is the weighted average of the value rows it may look at:</p>
            <p class="lab-mono">{{ sumText }} = {{ vector(selected.output) }}</p>
            <p v-if="selected.allowed.length < tokens.length">Masked keys contribute 0 · v, so they are left out.</p>
          </div>
        </section>
      </template>
    </template>

    <p class="lab-panel" role="status">{{ summary }}</p>
    <figcaption :id="`${uid}-c`">
      Numbers are shown to four decimals, as the Part X examples print them. NaN and inf are kept: a NaN in Q makes that query's row NaN, in K every row, and in V that output column.
    </figcaption>
  </figure>
</template>

<style scoped>
.ae-token { display: inline-block; margin: 0 0.3rem 0.2rem 0; padding: 0 0.4rem; border: 1px solid var(--vp-c-divider); border-radius: 4px; font-family: var(--vp-font-family-mono); }
.ae-inputs { display: flex; flex-wrap: wrap; gap: 0.25rem 1rem; }
.ae-steps { display: flex; flex-wrap: wrap; gap: 0.25rem 0.5rem; margin: 0 0 0.5rem; padding: 0; list-style: none; font-size: 0.8rem; color: var(--vp-c-text-2); counter-reset: step; }
.ae-steps li { margin: 0; padding: 0.1rem 0.4rem; border: 1px dashed var(--vp-c-divider); border-radius: 4px; counter-increment: step; }
.ae-steps li::before { content: counter(step) '. '; }
.ae-steps li.ae-done { border-style: solid; color: var(--vp-c-text-1); }
.ae-steps li[aria-current='step'] { border-color: var(--vp-c-brand-1); font-weight: 600; }
.ae-query { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.5rem 0; padding: 0.4rem 0.6rem 0.6rem; border: 1px solid var(--vp-c-divider); border-radius: 8px; }
.ae-query legend { padding: 0 0.3rem; color: var(--vp-c-text-2); }
.ae-tau { margin: 0.5rem 0; }
.ae-block { margin-top: 0.5rem; }
.lab table.ae-matrix { width: auto; font-size: 0.8rem; }
.lab .ae-matrix th, .lab .ae-matrix td { padding: 0.25rem 0.3rem; }
.lab .ae-matrix th { font-weight: 400; color: var(--vp-c-text-2); font-family: var(--vp-font-family-mono); white-space: nowrap; }
.lab .ae-matrix td { text-align: right; white-space: nowrap; border: 1px solid transparent; border-top-color: var(--vp-c-divider); }
.lab .ae-matrix td.ae-masked { border: 1px dashed var(--vp-c-text-3); color: var(--vp-c-text-2); }
.lab .ae-matrix td.ae-nan { color: var(--vp-c-danger-1); font-weight: 600; }
.lab .ae-matrix td.ae-sum { color: var(--vp-c-text-2); }
.lab .ae-matrix tr.ae-picked th { color: var(--vp-c-text-1); font-weight: 700; }
.lab .ae-matrix tr.ae-picked th::before { content: '▸ '; }
.lab .ae-matrix tr.ae-picked td { border-top: 2px solid var(--deriva-viz-point); border-bottom: 2px solid var(--deriva-viz-point); }
.ae-note p, .ae-panel p { margin: 0.3rem 0; }
.ae-bars { margin: 0.3rem 0; padding: 0; list-style: none; }
.ae-bars li { display: grid; grid-template-columns: minmax(4.5rem, auto) 1fr 4.5rem; align-items: center; gap: 0.5rem; margin: 0.15rem 0; }
.ae-bar-label { font-family: var(--vp-font-family-mono); color: var(--vp-c-text-2); }
.ae-bar { height: 0.7rem; border: 1px solid var(--vp-c-divider); border-radius: 3px; background: var(--vp-c-bg); }
.ae-bar span { display: block; height: 100%; background: var(--vp-c-brand-1); transition: width 200ms; }
.ae-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
</style>
