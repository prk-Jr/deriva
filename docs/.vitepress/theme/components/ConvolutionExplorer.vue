<script setup lang="ts">
/**
 * Part IX: a 3 × 3 filter slid over an 8 × 8 image, one output at a time.
 * Shows the window, its nine products and their sum, the output size formula,
 * the receptive field, the selection-matrix columns of one output, and an
 * optional 2 × 2 average pooling stage.
 */
import { computed, ref, useId, watch } from 'vue'
import {
  allFinite, averagePool, crossCorrelate, drawShape, geometry, inputRange, selectionColumns, terms, uncovered, weightProblem,
  type Geometry, type Layer,
} from '../lib/convolution.ts'
import { formatControlValue, parseNumberInput } from '../lib/controls.ts'
import { usePlayer } from '../lib/use-player.ts'
import ValueGrid from './ValueGrid.vue'

const props = withDefaults(
  defineProps<{
    /** Show the selection-matrix columns (theory 04). */
    matrix?: boolean
    /** Offer the average pooling stage (theory 06). */
    pooling?: boolean
  }>(),
  { matrix: true, pooling: true },
)
const uid = useId()
const SIDE = 8
const K = 3

// ----- input image -------------------------------------------------------
const blank = (): number[][] => Array.from({ length: SIDE }, () => new Array<number>(SIDE).fill(0))
const IMAGES: Record<string, () => number[][]> = {
  'Vertical edge (dark left, bright right)': () => blank().map((row) => row.map((_, x) => (x >= 4 ? 1 : 0))),
  'Plus shape': () => drawShape('Plus', 2, 2),
  'Cross shape': () => drawShape('Cross', 2, 2),
  'L shape': () => drawShape('Ell', 2, 2),
  'T shape': () => drawShape('Tee', 2, 2),
  'Single bright pixel': () => blank().map((row, y) => row.map((_, x) => (y === 3 && x === 3 ? 1 : 0))),
  Empty: blank,
}
const EDITED = 'Edited by hand'
const imageName = ref(Object.keys(IMAGES)[0])
const image = ref<number[][]>(IMAGES[imageName.value]())
watch(imageName, (name) => {
  if (name !== EDITED) image.value = IMAGES[name]()
})
function togglePixel(r: number, c: number): void {
  image.value = image.value.map((row, y) => row.map((v, x) => (y === r && x === c ? (v === 0 ? 1 : 0) : v)))
  imageName.value = EDITED
}

// ----- filter ------------------------------------------------------------
const rows3 = (row: number[]): number[][] => [row, row, row].map((r) => [...r])
const FILTERS: Record<string, () => number[][]> = {
  'Vertical edge (right minus left)': () => rows3([-1, 0, 1]),
  'Horizontal edge (bottom minus top)': () => [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
  'Blur (mean of the 9 pixels)': () => rows3([1 / 9, 1 / 9, 1 / 9]),
  'Identity (centre pixel only)': () => [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
}
const filterName = ref(Object.keys(FILTERS)[0])
const filter = ref<number[][]>(FILTERS[filterName.value]())
const show = (v: number): string => formatControlValue(v, 4)
const filterText = ref<string[][]>(filter.value.map((row) => row.map(show)))
const filterError = ref<string[][]>(filter.value.map((row) => row.map(() => '')))
function loadFilter(name: string): void {
  if (name === EDITED) return
  filter.value = FILTERS[name]()
  filterText.value = filter.value.map((row) => row.map(show))
  filterError.value = filter.value.map((row) => row.map(() => ''))
}
watch(filterName, loadFilter)
function commitWeight(r: number, c: number): void {
  const text = filterText.value[r][c]
  // Leaving an unedited box must not replace 1/9 by its rounded text.
  if (text === show(filter.value[r][c])) {
    filterError.value[r][c] = ''
    return
  }
  const value = parseNumberInput(text)
  const problem = weightProblem(value)
  if (problem !== null || value === null) {
    filterError.value[r][c] = `Row ${r}, column ${c}: ${problem}. The previous weight ${show(filter.value[r][c])} is still used.`
    return
  }
  filterError.value[r][c] = ''
  filter.value = filter.value.map((row, y) => row.map((v, x) => (y === r && x === c ? value : v)))
  filterName.value = EDITED
}
const filterErrors = computed(() => filterError.value.flat().filter(Boolean))

// ----- stride, padding, output -------------------------------------------
const step = ref(1)
const padding = ref(0)
const g = computed<Geometry>(() => {
  const r = geometry(SIDE, SIDE, K, step.value, padding.value)
  // Every choice offered (step 1–3, padding 0–2) fits an 8 × 8 image.
  if (!r.ok) throw new Error(r.error)
  return r.value
})
const map = computed<number[][]>(() => {
  const r = crossCorrelate(image.value, filter.value, step.value, padding.value)
  return r.ok ? r.value : []
})
const finite = computed(() => allFinite(map.value))
const unused = computed(() => uncovered(SIDE, K, step.value, padding.value))
const conv = computed<Layer>(() => ({ size: K, step: step.value, padding: padding.value }))
const POOL: Layer = { size: 2, step: 2, padding: 0 }

// ----- pooling -------------------------------------------------------------
const pool = ref(false)
const pooled = computed<number[][] | null>(() => {
  if (!props.pooling || !pool.value) return null
  const r = averagePool(map.value, POOL.size, POOL.step)
  return r.ok ? r.value : null
})

// ----- selection and step-through ------------------------------------------
type Stage = 'map' | 'pool'
const stage = ref<Stage>('map')
const sel = ref<[number, number]>([0, 0])
const grid = computed(() => (stage.value === 'pool' && pooled.value ? pooled.value : map.value))
const width = computed(() => grid.value[0]?.length ?? 1)
const total = computed(() => grid.value.length * width.value)
const position = computed(() => sel.value[0] * width.value + sel.value[1])
watch([grid, stage], () => {
  if (stage.value === 'pool' && !pooled.value) stage.value = 'map'
  const [r, c] = sel.value
  const h = grid.value.length
  if (r >= h || c >= width.value) sel.value = [Math.min(r, h - 1), Math.min(c, width.value - 1)]
})
function select(s: Stage, r: number, c: number): void {
  stage.value = s
  sel.value = [r, c]
}
function goTo(q: number): void {
  const clamped = Math.min(Math.max(0, q), total.value - 1)
  sel.value = [Math.floor(clamped / width.value), clamped % width.value]
}
const { playing, play, pause } = usePlayer(() => {
  if (position.value < total.value - 1) goTo(position.value + 1)
  return position.value < total.value - 1
}, 900)
function go(q: number): void {
  pause()
  goTo(q)
}
watch([step, padding, pool], pause)

// The feature-map cell whose window is shown: the selection, or for a pooled
// cell its top-left map cell (all four are highlighted in the map).
const mapCell = computed<[number, number]>(() => (stage.value === 'pool' ? [sel.value[0] * POOL.step, sel.value[1] * POOL.step] : sel.value))
const products = computed(() => terms(image.value, filter.value, g.value, mapCell.value[0], mapCell.value[1]))
const layers = computed<Layer[]>(() => (stage.value === 'pool' ? [conv.value, POOL] : [conv.value]))
const rowRange = computed(() => inputRange(layers.value, sel.value[0], SIDE))
const colRange = computed(() => inputRange(layers.value, sel.value[1], SIDE))
const inputMarked = computed(() => {
  const p = padding.value
  const set = new Set<string>()
  for (let y = rowRange.value.start; y <= rowRange.value.end; y += 1) {
    for (let x = colRange.value.start; x <= colRange.value.end; x += 1) set.add(`${y + p},${x + p}`)
  }
  return set
})
const mapMarked = computed(() => {
  const set = new Set<string>()
  if (stage.value !== 'pool') return set
  for (let dy = 0; dy < POOL.size; dy += 1) for (let dx = 0; dx < POOL.size; dx += 1) set.add(`${mapCell.value[0] + dy},${mapCell.value[1] + dx}`)
  return set
})
const mapCurrent = computed<[number, number] | null>(() => (stage.value === 'map' ? sel.value : null))
const poolCurrent = computed<[number, number] | null>(() => (stage.value === 'pool' ? sel.value : null))
const poolCells = computed(() => [...mapMarked.value].map((key) => key.split(',').map(Number)).map(([r, c]) => map.value[r]?.[c] ?? 0))
const selectedValue = computed(() => grid.value[sel.value[0]]?.[sel.value[1]] ?? 0)
const columns = computed(() => selectionColumns(g.value, sel.value[0], sel.value[1]))

// ----- display ---------------------------------------------------------------
/** Short text for a grid cell: at most two decimals. */
function cellText(v: number): string {
  if (!Number.isFinite(v)) return String(v)
  const rounded = Math.abs(v) >= 10 ? Number(v.toFixed(1)) : Number(v.toFixed(2))
  return String(rounded + 0)
}
const paren = (v: number): string => (v < 0 ? `(${show(v)})` : show(v))
const span = (a: number, b: number): string => (a === b ? `${a}` : `${a}–${b}`)
const regionText = computed(() => {
  const r = rowRange.value
  const c = colRange.value
  const side = r.end - r.start + 1
  const clipped = r.first !== r.start || r.last !== r.end || c.first !== c.start || c.last !== c.end
  return `input rows ${span(r.first, r.last)}, columns ${span(c.first, c.last)} (a ${side} × ${side} region${clipped ? ', cut short by the padding' : ''})`
})
const stageName = computed(() => (stage.value === 'pool' ? 'Pooled output' : 'Feature map'))
const summary = computed(() => {
  const [r, c] = sel.value
  const base = `${stageName.value} row ${r}, column ${c} of ${grid.value.length} by ${width.value}: value ${show(selectedValue.value)}.`
  return `${base} It can see ${regionText.value}.`
})
</script>

<template>
  <figure class="lab" :aria-labelledby="`${uid}-c`">
    <p class="lab-heading">1. Image and filter</p>
    <div class="lab-controls">
      <label class="lab-field"><span>Image</span>
        <select v-model="imageName">
          <option v-for="name in Object.keys(IMAGES)" :key="name" :value="name">{{ name }}</option>
          <option v-if="imageName === EDITED" :value="EDITED">{{ EDITED }}</option>
        </select>
      </label>
      <label class="lab-field"><span>Filter</span>
        <select v-model="filterName">
          <option v-for="name in Object.keys(FILTERS)" :key="name" :value="name">{{ name }}</option>
          <option v-if="filterName === EDITED" :value="EDITED">{{ EDITED }}</option>
        </select>
      </label>
    </div>
    <div class="lab-split">
      <div>
        <p class="lab-heading">Input, 8 × 8 (press a pixel to switch it between 0 and 1)</p>
        <ValueGrid
          :values="image" label="Input pixel" mode="toggle" :padding="padding" :marked="inputMarked"
          :format="cellText" @toggle="togglePixel"
        />
        <p v-if="padding > 0" class="cx-note">Dashed cells are padding: zeros added around the image, not data.</p>
      </div>
      <div>
        <p class="lab-heading">Filter weights K (bias 0)</p>
        <div class="cx-filter" role="group" aria-label="Filter weights">
          <template v-for="(row, r) in filterText" :key="r">
            <input
              v-for="(_, c) in row" :key="c" v-model="filterText[r][c]" type="text" inputmode="decimal" autocomplete="off"
              spellcheck="false" class="cx-weight" :aria-label="`Filter weight row ${r}, column ${c}`"
              :aria-invalid="filterError[r][c] !== ''" @change="commitWeight(r, c)" @keydown.enter.prevent="commitWeight(r, c)"
            />
          </template>
        </div>
        <p v-for="e in filterErrors" :key="e" class="lab-error" role="alert">{{ e }}</p>
        <p class="cx-note">Entry (0, 0) lies over the window's top-left pixel: the filter is not flipped (cross-correlation).</p>
      </div>
    </div>

    <p class="lab-heading">2. Stride and padding</p>
    <div class="lab-controls">
      <label class="lab-field"><span>Step s (convolution stride)</span>
        <select v-model.number="step"><option v-for="s in [1, 2, 3]" :key="s" :value="s">{{ s }}</option></select>
      </label>
      <label class="lab-field"><span>Padding p (zeros on each side)</span>
        <select v-model.number="padding"><option v-for="p in [0, 1, 2]" :key="p" :value="p">{{ p }}</option></select>
      </label>
    </div>
    <p class="lab-mono cx-formula">O = ⌊(N + 2p − k) / s⌋ + 1 = ⌊(8 + {{ 2 * padding }} − 3) / {{ step }}⌋ + 1 = {{ g.outHeight }}</p>
    <p class="cx-note">
      The output is {{ g.outHeight }} × {{ g.outWidth }}.
      <template v-if="unused.length">Input row{{ unused.length > 1 ? 's' : '' }} and column{{ unused.length > 1 ? 's' : '' }} {{ unused.join(' and ') }} {{ unused.length > 1 ? 'are' : 'is' }} never covered by any window, so {{ unused.length > 1 ? 'they do' : 'it does' }} not affect the output.</template>
    </p>

    <p class="lab-heading">3. Feature map: select an output, or step through the positions</p>
    <div class="lab-buttons" role="group" aria-label="Sliding window">
      <button type="button" class="lab-button" :aria-disabled="position === 0" @click="position === 0 || go(0)">Restart</button>
      <button type="button" class="lab-button" :aria-disabled="position === 0" @click="position === 0 || go(position - 1)">Previous</button>
      <button type="button" class="lab-button" :disabled="!playing && position >= total - 1" @click="playing ? pause() : play()">{{ playing ? 'Pause' : 'Play' }}</button>
      <button type="button" class="lab-button" :aria-disabled="position >= total - 1" @click="position >= total - 1 || go(position + 1)">Next</button>
    </div>
    <p class="cx-note">Position {{ position + 1 }} of {{ total }} ({{ stage === 'pool' ? 'pooled output' : 'feature map' }}).</p>
    <p v-if="!finite" class="lab-error">
      Some outputs are not finite numbers. NaN means a weight or pixel was not a number; Infinity means a sum grew beyond the largest
      64-bit float (about 1.8e308). The engine would print the same values.
    </p>
    <div class="lab-split">
      <div>
        <p class="lab-heading">Feature map, {{ g.outHeight }} × {{ g.outWidth }}</p>
        <ValueGrid
          :values="map" label="Feature map" mode="select" :current="mapCurrent" :marked="mapMarked" :format="cellText"
          @select="(r, c) => select('map', r, c)"
        />
      </div>
      <div class="lab-panel">
        <p><b>{{ stage === 'pool' ? `Map cell (${mapCell[0]}, ${mapCell[1]}), the first of the four` : `Output (${sel[0]}, ${sel[1]})` }}</b>: nine products, then their sum.</p>
        <div class="cx-products" aria-label="Products of weight and pixel" role="group">
          <div v-for="t in products" :key="`${t.dy}${t.dx}`" class="cx-term" :class="{ 'cx-pad': !t.at }">
            <span>{{ paren(t.weight) }} × {{ t.at ? show(t.pixel) : '0 pad' }}</span>
            <b>{{ show(t.product) }}</b>
          </div>
        </div>
        <p class="lab-mono">sum = {{ show(map[mapCell[0]]?.[mapCell[1]] ?? 0) }}</p>
        <p>Receptive field: {{ regionText }}.</p>
      </div>
    </div>

    <template v-if="props.matrix">
      <p class="lab-heading">4. The same window as selection-matrix columns</p>
      <template v-if="stage === 'map'">
        <p>
          The selection matrix S has {{ g.height * g.width }} rows, one per pixel <span class="lab-mono">y·8 + x</span>, and
          {{ g.outHeight * g.outWidth }} × 9 = {{ g.outHeight * g.outWidth * 9 }} columns. Output ({{ sel[0] }}, {{ sel[1] }}) is position
          q = {{ position }}, so it owns columns {{ columns[0].column }} to {{ columns[8].column }}. Each holds one 1, or none on the padding.
        </p>
        <div class="lab-scroll">
          <table>
            <thead><tr><th scope="col">column</th><th scope="col">entry (dy, dx)</th><th scope="col">row with the 1</th><th scope="col">selects</th></tr></thead>
            <tbody>
              <tr v-for="(col, i) in columns" :key="col.column">
                <td>{{ col.column }}</td><td>({{ col.dy }}, {{ col.dx }})</td>
                <td>{{ col.row === null ? 'none (padding)' : col.row }}</td><td>{{ show(products[i].pixel) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </template>
      <p v-else>Select a feature-map cell to see its columns.</p>
    </template>

    <template v-if="props.pooling">
      <p class="lab-heading">{{ props.matrix ? 5 : 4 }}. Average pooling</p>
      <label class="cx-check"><input v-model="pool" type="checkbox" /> Add 2 × 2 average pooling with step 2 after the convolution</label>
      <div v-if="pooled" class="lab-split">
        <div>
          <p class="lab-heading">Pooled output, {{ pooled.length }} × {{ pooled[0]?.length ?? 0 }}</p>
          <ValueGrid :values="pooled" label="Pooled output" mode="select" :current="poolCurrent" :format="cellText" @select="(r, c) => select('pool', r, c)" />
        </div>
        <div class="lab-panel">
          <template v-if="stage === 'pool'">
            <p><b>Pooled ({{ sel[0] }}, {{ sel[1] }})</b> is the mean of the four highlighted map cells:</p>
            <p class="lab-mono">({{ poolCells.map(paren).join(' + ') }}) / 4 = {{ show(selectedValue) }}</p>
          </template>
          <p v-else>Select a pooled cell to see which four map cells it averages and how far into the input it can see.</p>
          <p v-if="map.length % 2 === 1" class="cx-note">The map side {{ map.length }} is odd, so its last row and column are not pooled.</p>
        </div>
      </div>
    </template>

    <p class="cx-sr" :aria-live="playing ? 'off' : 'polite'">{{ summary }}</p>
    <figcaption :id="`${uid}-c`">Convolution of one channel with one 3 × 3 filter and bias 0. Indices start at 0. Cells show numbers rounded to two decimals; the sums use full precision. Weights are limited to ±1e6.</figcaption>
  </figure>
</template>

<style scoped>
.cx-note { margin: 0.25rem 0; color: var(--vp-c-text-2); }
.cx-formula { overflow-wrap: anywhere; }
.cx-filter { display: grid; grid-template-columns: repeat(3, minmax(0, 4.5rem)); gap: 4px; margin: 0.25rem 0 0.5rem; }
.cx-weight {
  width: 100%; min-width: 0; padding: 0.3rem 0.35rem; border: 1px solid var(--vp-c-divider); border-radius: 6px;
  background: var(--vp-c-bg); color: var(--vp-c-text-1); font-family: var(--vp-font-family-mono); font-size: 0.8rem; text-align: right;
}
.cx-weight[aria-invalid='true'] { border-color: var(--vp-c-danger-1); }
.cx-products { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 3px; margin: 0.4rem 0; }
.cx-term {
  display: flex; flex-direction: column; align-items: center; padding: 0.2rem; border: 1px solid var(--vp-c-divider); border-radius: 4px;
  font-family: var(--vp-font-family-mono); font-size: 0.72rem; line-height: 1.35; text-align: center; overflow-wrap: anywhere;
}
.cx-term b::before { content: '= '; font-weight: 400; }
.cx-pad { border-style: dashed; color: var(--vp-c-text-2); }
.cx-check { display: flex; gap: 0.5rem; align-items: center; margin: 0.25rem 0 0.5rem; }
.cx-check input { accent-color: var(--vp-c-brand-1); }
/* Read by screen readers, not shown. */
.cx-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
</style>
