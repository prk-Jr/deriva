<script setup lang="ts">
/**
 * Interactive derivative explorer.
 *
 * Progressive reveal (PRD §5.1): the `reveal` prop controls how much is shown,
 * so a lesson can use the explorer before the concepts behind later layers
 * have been introduced.
 *
 *   - "function": curve, selected point and f(x). Used in the Functions lesson.
 *   - "secant":   adds a step h, the second point and the secant slope.
 *   - "full":     adds the tangent, the exact derivative, the central
 *                 difference and the error of each estimate.
 */
import { computed, onBeforeUnmount, onMounted, ref, useId, watch } from 'vue'
import {
  EXAMPLE_FUNCTIONS,
  centralDifference,
  compactTick,
  findFunction,
  forwardDifference,
  lineAcross,
  niceTicks,
  sampleCurve,
  viewWindow,
  type Estimate,
  type Point,
} from '../lib/finite-difference.ts'
import NumberControl from './NumberControl.vue'

type Reveal = 'function' | 'secant' | 'full'

const props = withDefaults(
  defineProps<{
    reveal?: Reveal
    initialFunction?: string
    /** Restrict the selector to these function ids. */
    functions?: string[]
  }>(),
  { reveal: 'full', initialFunction: 'square', functions: undefined },
)

// useId() gives the same id during server rendering and hydration.
const uid = useId()

// ----- state -----------------------------------------------------------
const available = computed(() =>
  props.functions
    ? EXAMPLE_FUNCTIONS.filter((fn) => props.functions?.includes(fn.id))
    : EXAMPLE_FUNCTIONS,
)
const functionId = ref(findFunction(props.initialFunction).id)
const fn = computed(() => findFunction(functionId.value))
const x = ref(fn.value.defaultX)
/** The step h. Its slider is logarithmic; any positive value can be typed. */
const h = ref(0.3)
const showCentral = ref(true)

watch(functionId, () => {
  x.value = fn.value.defaultX
})

// NumberControl rounds slider positions (dragging back to the middle of
// [-3, 3] gives exactly 0, not 4.4e-16), so the corner of |x| is reachable.
// Typed values such as 1e-12 are kept exactly.

const showSecant = computed(() => props.reveal !== 'function')
const showFull = computed(() => props.reveal === 'full')

// ----- maths -----------------------------------------------------------
const fx = computed(() => fn.value.f(x.value))
const pointDefined = computed(() => Number.isFinite(fx.value))
const exact = computed(() => fn.value.df(x.value))
const forward = computed<Estimate>(() => forwardDifference(fn.value.f, x.value, h.value))
const central = computed<Estimate>(() => centralDifference(fn.value.f, x.value, h.value))

// ----- view window -----------------------------------------------------
// The window depends only on the function, so axes stay still while the
// learner drags x or h. A typed x just outside the function's usual range
// widens the window; one far outside gets a window centred on it, so the
// y-range fits the curve near the point (see viewWindow).
const view = computed(() => {
  const [xMin, xMax] = viewWindow(fn.value.xRange, x.value, Number.isFinite(fn.value.f(x.value)))
  const ys = sampleCurve(fn.value.f, xMin, xMax, 200)
    .flat()
    .map((p) => p.y)
    .filter(Number.isFinite)
  // An empty window (no defined point) still needs a finite y-range.
  let yMin = ys.length ? Math.min(...ys) : -1
  let yMax = ys.length ? Math.max(...ys) : 1
  if (yMax - yMin < 1e-9) {
    yMin -= 1
    yMax += 1
  }
  const yPad = (yMax - yMin) * 0.12
  return { xMin, xMax, yMin: yMin - yPad, yMax: yMax + yPad }
})

const W = 640
const H = 400
const xTicks = computed(() => niceTicks(view.value.xMin, view.value.xMax, 8))
const yTicks = computed(() => niceTicks(view.value.yMin, view.value.yMax, 6))
/** Phones enlarge the axis labels (see the style block), so the margin must grow with them. */
const narrow = ref(false)
onMounted(() => {
  const query = window.matchMedia('(max-width: 520px)')
  const update = (): void => { narrow.value = query.matches }
  update()
  query.addEventListener('change', update)
  onBeforeUnmount(() => query.removeEventListener('change', update))
})
/** The left margin fits the longest y label (monospace digits are about 0.62 em wide). */
const M = computed(() => {
  const chars = Math.max(1, ...yTicks.value.map((t) => compactTick(t).length))
  const font = narrow.value ? 24 : 13
  return { left: Math.max(44, Math.ceil(chars * font * 0.62) + 14), right: 16, top: 16, bottom: 32 }
})

function sx(v: number): number {
  const { xMin, xMax } = view.value
  const m = M.value
  return m.left + ((v - xMin) / (xMax - xMin)) * (W - m.left - m.right)
}
function sy(v: number): number {
  const { yMin, yMax } = view.value
  const m = M.value
  return H - m.bottom - ((v - yMin) / (yMax - yMin)) * (H - m.top - m.bottom)
}

const curvePaths = computed(() =>
  sampleCurve(fn.value.f, view.value.xMin, view.value.xMax, 400).map((segment) =>
    segment
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.x).toFixed(2)},${sy(p.y).toFixed(2)}`)
      .join(''),
  ),
)

const xAxisY = computed(() => sy(Math.min(Math.max(0, view.value.yMin), view.value.yMax)))
const yAxisX = computed(() => sx(Math.min(Math.max(0, view.value.xMin), view.value.xMax)))

function linePath(point: Point, slope: number): string {
  const [a, b] = lineAcross(point, slope, view.value.xMin, view.value.xMax)
  return `M${sx(a.x)},${sy(a.y)}L${sx(b.x)},${sy(b.y)}`
}

const here = computed<Point>(() => ({ x: x.value, y: fx.value }))
const tangentPath = computed(() =>
  showFull.value && pointDefined.value && exact.value !== null
    ? linePath(here.value, exact.value)
    : null,
)
const forwardPath = computed(() =>
  showSecant.value && pointDefined.value && forward.value.ok
    ? linePath(here.value, forward.value.value)
    : null,
)
const centralPath = computed(() =>
  showFull.value && showCentral.value && pointDefined.value && central.value.ok
    ? linePath(here.value, central.value.value)
    : null,
)

/** The second sample point x + h used by the forward difference. */
const stepPoint = computed<Point | null>(() => {
  const y = fn.value.f(x.value + h.value)
  return showSecant.value && Number.isFinite(y) ? { x: x.value + h.value, y } : null
})

// ----- formatting ------------------------------------------------------
function fmt(v: number): string {
  if (!Number.isFinite(v)) return String(v)
  if (v !== 0 && (Math.abs(v) < 1e-4 || Math.abs(v) >= 1e6)) return v.toExponential(6)
  return Number(v.toPrecision(10)).toString()
}
function fmtError(estimate: Estimate): string {
  if (!estimate.ok || exact.value === null) return '—'
  return Math.abs(estimate.value - exact.value).toExponential(2)
}
// ----- screen-reader summary -------------------------------------------
// The plot is drawn, so a hidden live summary states what it shows. It
// updates 600 ms after the last change, so dragging a slider does not read
// out every intermediate value.
const summaryNow = computed(() => {
  const parts = [`At x = ${fmt(x.value)}: f(x) = ${fmt(fx.value)}`]
  if (showSecant.value) {
    parts.push(forward.value.ok ? `forward estimate ${fmt(forward.value.value)} with h = ${fmt(h.value)}` : `forward estimate unavailable: ${forward.value.reason}`)
  }
  if (showFull.value) {
    if (showCentral.value) parts.push(central.value.ok ? `central estimate ${fmt(central.value.value)}` : `central estimate unavailable: ${central.value.reason}`)
    parts.push(exact.value === null ? 'no exact derivative here' : `exact derivative ${fmt(exact.value)}`)
  }
  return `${parts.join('; ')}.`
})
const summary = ref('')
let summaryTimer: ReturnType<typeof setTimeout> | undefined
watch(summaryNow, (text) => {
  clearTimeout(summaryTimer)
  summaryTimer = setTimeout(() => (summary.value = text), 600)
})
onBeforeUnmount(() => clearTimeout(summaryTimer))
// A power-of-ten step (0.01 for every built-in function) keeps round values
// such as x = 2 reachable; a step like range / 400 = 0.015 would skip them.
const xStep = computed(() => {
  const span = fn.value.xRange[1] - fn.value.xRange[0]
  return 10 ** Math.floor(Math.log10(span / 400))
})
</script>

<template>
  <figure class="dx" :aria-labelledby="`${uid}-caption`">
    <div class="dx-controls">
      <label class="dx-field" v-if="available.length > 1">
        <span>Function</span>
        <select v-model="functionId">
          <option v-for="option in available" :key="option.id" :value="option.id">
            {{ option.label }}
          </option>
        </select>
      </label>

      <NumberControl
        v-model="x"
        label="Point x"
        :min="fn.xRange[0]"
        :max="fn.xRange[1]"
        :step="xStep"
        :typed-min="-100"
        :typed-max="100"
      />

      <NumberControl v-if="showSecant" v-model="h" label="Step h" scale="log" :min="-12" :max="0" :typed-max="1e3" />

      <label class="dx-check" v-if="showFull">
        <input type="checkbox" v-model="showCentral" />
        <span>Show central difference</span>
      </label>
    </div>

    <svg
      class="dx-plot"
      :viewBox="`0 0 ${W} ${H}`"
      role="img"
      :aria-label="`Graph of ${fn.label} with the point at x = ${fmt(x)} highlighted`"
    >
      <rect :x="0" :y="0" :width="W" :height="H" class="dx-bg" rx="8" />

      <g class="dx-grid">
        <line v-for="t in xTicks" :key="`gx${t}`" :x1="sx(t)" :x2="sx(t)" :y1="M.top" :y2="H - M.bottom" />
        <line v-for="t in yTicks" :key="`gy${t}`" :y1="sy(t)" :y2="sy(t)" :x1="M.left" :x2="W - M.right" />
      </g>

      <g class="dx-axis">
        <line :x1="M.left" :x2="W - M.right" :y1="xAxisY" :y2="xAxisY" />
        <line :y1="M.top" :y2="H - M.bottom" :x1="yAxisX" :x2="yAxisX" />
        <text v-for="t in xTicks" :key="`tx${t}`" :x="sx(t)" :y="H - M.bottom + 20" text-anchor="middle">
          {{ compactTick(t) }}
        </text>
        <text v-for="t in yTicks" :key="`ty${t}`" :x="M.left - 8" :y="sy(t) + 4" text-anchor="end">
          {{ compactTick(t) }}
        </text>
      </g>

      <svg :x="M.left" :y="M.top" :width="W - M.left - M.right" :height="H - M.top - M.bottom" :viewBox="`${M.left} ${M.top} ${W - M.left - M.right} ${H - M.top - M.bottom}`" overflow="hidden">
        <path v-for="(d, i) in curvePaths" :key="`c${i}`" :d="d" class="dx-curve" />
        <path v-if="centralPath" :d="centralPath" class="dx-line dx-central" />
        <path v-if="forwardPath" :d="forwardPath" class="dx-line dx-forward" />
        <path v-if="tangentPath" :d="tangentPath" class="dx-line dx-tangent" />
        <circle v-if="stepPoint" :cx="sx(stepPoint.x)" :cy="sy(stepPoint.y)" r="5" class="dx-step" />
        <circle v-if="pointDefined" :cx="sx(x)" :cy="sy(fx)" r="6" class="dx-point" />
      </svg>
    </svg>

    <div class="dx-legend" aria-hidden="true">
      <span class="dx-key dx-key-curve">curve</span>
      <span class="dx-key dx-key-point">point (x, f(x))</span>
      <span v-if="showSecant" class="dx-key dx-key-forward">forward secant</span>
      <span v-if="showFull && showCentral" class="dx-key dx-key-central">central secant</span>
      <span v-if="showFull" class="dx-key dx-key-tangent">tangent</span>
    </div>

    <table class="dx-readout">
      <tbody>
        <tr>
          <th scope="row">f(x)</th>
          <td>
            <span v-if="pointDefined">{{ fmt(fx) }}</span>
            <span v-else>undefined (x is outside the domain)</span>
          </td>
          <td></td>
        </tr>
        <tr v-if="showSecant">
          <th scope="row">
            forward <span class="dx-formula">(f(x+h) − f(x)) / h</span>
          </th>
          <td>
            <span v-if="forward.ok">{{ fmt(forward.value) }}</span>
            <span v-else class="dx-reason">{{ forward.reason }}</span>
          </td>
          <td v-if="showFull" class="dx-err">error {{ fmtError(forward) }}</td>
          <td v-else></td>
        </tr>
        <tr v-if="showFull && showCentral">
          <th scope="row">
            central <span class="dx-formula">(f(x+h) − f(x−h)) / 2h</span>
          </th>
          <td>
            <span v-if="central.ok">{{ fmt(central.value) }}</span>
            <span v-else class="dx-reason">{{ central.reason }}</span>
          </td>
          <td class="dx-err">error {{ fmtError(central) }}</td>
        </tr>
        <tr v-if="showFull">
          <th scope="row">
            exact <span class="dx-formula">{{ fn.derivativeLabel }}</span>
          </th>
          <td>
            <span v-if="exact !== null">{{ fmt(exact) }}</span>
            <span v-else>no derivative at this point</span>
          </td>
          <td></td>
        </tr>
      </tbody>
    </table>

    <figcaption :id="`${uid}-caption`" class="dx-caption">
      <slot>
        <template v-if="reveal === 'function'">
          Drag the slider or type a value for x. The point moves along the curve, and f(x) is
          computed in your browser.
        </template>
        <template v-else-if="reveal === 'secant'">
          Drag the sliders or type values. The forward secant joins (x, f(x)) and (x + h, f(x + h));
          its slope is the estimate in the table.
        </template>
        <template v-else>
          Drag the sliders. All numbers are computed in your browser with the same formulas
          and validation rules as the Rust code you build in the implementation lesson.
        </template>
      </slot>
    </figcaption>
    <p class="dx-sr" aria-live="polite">{{ summary }}</p>
  </figure>
</template>

<style scoped>
/* Read by screen readers, not shown. */
.dx-sr {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}
/* The shared .lab focus rule does not reach this figure (class "dx"). */
.dx :focus-visible {
  outline: 2px solid var(--vp-c-brand-1);
  outline-offset: 1px;
}
.dx {
  margin: 1.5rem 0;
  padding: 1rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  background: var(--vp-c-bg-soft);
}
.dx-controls {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(220px, 100%), 1fr));
  gap: 0.75rem 1rem;
  align-items: end;
  margin-bottom: 0.75rem;
}
.dx-field {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
  font-size: 0.875rem;
  color: var(--vp-c-text-2);
}
.dx-field output {
  font-family: var(--vp-font-family-mono);
  color: var(--vp-c-text-1);
}
.dx-field select {
  padding: 0.35rem 0.5rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: 6px;
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
}
.dx-range input {
  width: 100%;
  accent-color: var(--vp-c-brand-1);
}
.dx-check {
  display: flex;
  gap: 0.5rem;
  align-items: center;
  font-size: 0.875rem;
  color: var(--vp-c-text-2);
}
.dx-check input {
  accent-color: var(--deriva-viz-central);
}
.dx-plot {
  display: block;
  width: 100%;
  height: auto;
}
.dx-bg {
  fill: var(--deriva-viz-surface);
}
.dx-grid line {
  stroke: var(--deriva-viz-grid);
  stroke-width: 1;
}
.dx-axis line {
  stroke: var(--deriva-viz-axis);
  stroke-width: 1.25;
}
.dx-axis text {
  fill: var(--vp-c-text-2);
  font-size: 13px;
  font-family: var(--vp-font-family-mono);
}
.dx-curve {
  fill: none;
  stroke: var(--deriva-viz-curve);
  stroke-width: 3;
  stroke-linejoin: round;
}
.dx-line {
  fill: none;
  stroke-width: 2;
  transition: d 120ms ease-out;
}
.dx-tangent {
  stroke: var(--deriva-viz-tangent);
}
.dx-forward {
  stroke: var(--deriva-viz-forward);
  stroke-dasharray: 7 5;
}
.dx-central {
  stroke: var(--deriva-viz-central);
  stroke-dasharray: 2 4;
}
.dx-point {
  fill: var(--deriva-viz-point);
  stroke: var(--deriva-viz-surface);
  stroke-width: 2;
}
.dx-step {
  fill: var(--deriva-viz-surface);
  stroke: var(--deriva-viz-forward);
  stroke-width: 2.5;
}
.dx-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 0.25rem 1rem;
  margin: 0.5rem 0 0.25rem;
  font-size: 0.8rem;
  color: var(--vp-c-text-2);
}
.dx-key::before {
  content: '';
  display: inline-block;
  width: 1.25rem;
  height: 0;
  margin-right: 0.35rem;
  vertical-align: middle;
  border-top: 3px solid currentColor;
}
.dx-key-curve::before { border-color: var(--deriva-viz-curve); }
.dx-key-point::before { width: 0.6rem; height: 0.6rem; border: none; border-radius: 50%; background: var(--deriva-viz-point); }
.dx-key-forward::before { border-top: 2px dashed var(--deriva-viz-forward); }
.dx-key-central::before { border-top: 2px dotted var(--deriva-viz-central); }
.dx-key-tangent::before { border-top: 2px solid var(--deriva-viz-tangent); }
.dx-readout {
  display: table;
  width: 100%;
  margin: 0.5rem 0 0;
  font-size: 0.875rem;
  border-collapse: collapse;
}
.dx-readout tr {
  background: transparent !important;
  border: none;
}
.dx-readout th,
.dx-readout td {
  padding: 0.35rem 0.5rem;
  border: none;
  border-top: 1px solid var(--vp-c-divider);
  text-align: left;
  vertical-align: top;
}
.dx-readout th {
  font-weight: 600;
  white-space: nowrap;
}
.dx-readout td {
  font-family: var(--vp-font-family-mono);
  word-break: break-word;
}
.dx-formula {
  display: block;
  font-weight: 400;
  font-size: 0.75rem;
  color: var(--vp-c-text-2);
  white-space: normal;
}
.dx-err {
  color: var(--vp-c-text-2);
  white-space: nowrap;
}
.dx-reason {
  font-family: var(--vp-font-family-base);
  color: var(--vp-c-danger-1);
}
.dx-caption {
  margin-top: 0.75rem;
  font-size: 0.8rem;
  color: var(--vp-c-text-2);
}
@media (max-width: 520px) {
  .dx {
    padding: 0.75rem;
  }
  /* The SVG scales down ~2x on phones; enlarge labels to stay readable. */
  .dx-axis text {
    font-size: 24px;
  }
  .dx-readout {
    font-size: 0.8rem;
  }
  .dx-readout th {
    white-space: normal;
  }
  .dx-readout td {
    white-space: nowrap;
    word-break: normal;
  }
  .dx-readout td .dx-reason {
    white-space: normal;
  }
}
@media (prefers-reduced-motion: reduce) {
  .dx-line {
    transition: none;
  }
}
</style>
