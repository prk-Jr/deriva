<script setup lang="ts">
/** Function of two variables seen from above, its gradient, and gradient descent. */
import { computed, ref, useId, watch } from 'vue'
import type { Estimate } from '../lib/finite-difference.ts'
import { niceTicks } from '../lib/finite-difference.ts'
import { formatNumber } from '../lib/graph-snapshot.ts'
import {
  SURFACES, contourLevels, contourSegments, findSurface, gradientDescent, norm, numericalGradient, sampleGrid, shade,
  type Vec2,
} from '../lib/gradient.ts'
import { usePlayer } from '../lib/use-player.ts'

const uid = useId()
const surfaceId = ref(SURFACES[0].id)
const surface = computed(() => findSurface(surfaceId.value))
const start = ref<Vec2>(surface.value.start)
const rateExponent = ref(-1)
const hExponent = ref(-5)
const steps = ref(0)
const rate = computed(() => Number((10 ** rateExponent.value).toPrecision(3)))
const MAX_STEPS = 500

// The whole path is a function of the start, the rate and the step count.
const path = computed(() => gradientDescent(surface.value, start.value, rate.value, steps.value))
const here = computed(() => path.value.steps[path.value.steps.length - 1])
const numeric = computed(() => numericalGradient(surface.value.f, here.value.point.x, here.value.point.y, 10 ** hExponent.value))

function advance(): boolean {
  if (path.value.diverged || steps.value >= MAX_STEPS) return false
  steps.value += 1
  return true
}
const { playing, pause, toggle } = usePlayer(advance, 120)
function reset(): void {
  pause()
  steps.value = 0
}
watch(surfaceId, () => {
  reset()
  start.value = surface.value.start
  rateExponent.value = Math.log10(surface.value.learningRate)
})
watch(rateExponent, reset)

// ----- drawing ---------------------------------------------------------
const W = 600
const H = 430
const M = { l: 44, r: 12, t: 12, b: 32 }
const sx = (x: number): number => M.l + ((x - surface.value.xRange[0]) / (surface.value.xRange[1] - surface.value.xRange[0])) * (W - M.l - M.r)
const sy = (y: number): number => H - M.b - ((y - surface.value.yRange[0]) / (surface.value.yRange[1] - surface.value.yRange[0])) * (H - M.t - M.b)
const CELLS = 30
const heat = computed(() => {
  const s = surface.value
  const dx = (s.xRange[1] - s.xRange[0]) / CELLS
  const dy = (s.yRange[1] - s.yRange[0]) / CELLS
  const grid = sampleGrid(s.f, [s.xRange[0] + dx / 2, s.xRange[1] - dx / 2], [s.yRange[0] + dy / 2, s.yRange[1] - dy / 2], CELLS - 1, CELLS - 1)
  return grid.ys.flatMap((y, j) =>
    grid.xs.map((x, i) => ({
      key: `${i},${j}`, x: sx(x - dx / 2), y: sy(y + dy / 2),
      opacity: (0.05 + 0.6 * shade(grid.values[j][i], grid.min, grid.max)).toFixed(3),
    })),
  )
})
const cellW = (W - M.l - M.r) / CELLS + 0.4
const cellH = (H - M.t - M.b) / CELLS + 0.4
const contours = computed(() => {
  const s = surface.value
  const grid = sampleGrid(s.f, s.xRange, s.yRange, 80, 80)
  return contourLevels(grid.min, grid.max, 9).map((level) =>
    contourSegments(grid, level)
      .map(([a, b]) => `M${sx(a.x).toFixed(1)},${sy(a.y).toFixed(1)}L${sx(b.x).toFixed(1)},${sy(b.y).toFixed(1)}`)
      .join(''),
  )
})
const xTicks = computed(() => niceTicks(...surface.value.xRange, 6))
const yTicks = computed(() => niceTicks(...surface.value.yRange, 5))
const pathLine = computed(() => path.value.steps.map((s) => `${sx(s.point.x).toFixed(1)},${sy(s.point.y).toFixed(1)}`).join(' '))
/** Direction is exact; length is compressed, because gradients span many magnitudes. */
const arrow = computed(() => {
  const g = here.value.grad
  const vx = g.x * (sx(1) - sx(0))
  const vy = g.y * (sy(1) - sy(0))
  const n = Math.hypot(vx, vy)
  if (n < 1e-9) return null
  const length = 24 + 18 * Math.min(4, Math.log10(1 + norm(g)))
  const p = here.value.point
  return { x1: sx(p.x), y1: sy(p.y), x2: sx(p.x) + (vx / n) * length, y2: sy(p.y) + (vy / n) * length }
})

// ----- moving the point ------------------------------------------------
const clamp = (v: number, [lo, hi]: readonly [number, number]): number => Number(Math.min(hi, Math.max(lo, v)).toFixed(3))
function move(x: number, y: number): void {
  reset()
  start.value = { x: clamp(x, surface.value.xRange), y: clamp(y, surface.value.yRange) }
}
const svg = ref<SVGSVGElement | null>(null)
let dragging = false
function drag(event: PointerEvent): void {
  if (!dragging || !svg.value) return
  const box = svg.value.getBoundingClientRect()
  const px = ((event.clientX - box.left) / box.width) * W
  const py = ((event.clientY - box.top) / box.height) * H
  const { xRange, yRange } = surface.value
  move(
    xRange[0] + ((px - M.l) / (W - M.l - M.r)) * (xRange[1] - xRange[0]),
    yRange[0] + ((H - M.b - py) / (H - M.t - M.b)) * (yRange[1] - yRange[0]),
  )
}
function grab(event: PointerEvent): void {
  dragging = true
  svg.value?.setPointerCapture(event.pointerId)
}
function release(): void {
  dragging = false
}
const show = (e: Estimate): string => (e.ok ? formatNumber(e.value) : e.reason)
const error = (e: Estimate, exact: number): string => (e.ok ? Math.abs(e.value - exact).toExponential(1) : '')
</script>

<template>
  <figure class="lab" :aria-labelledby="`${uid}-c`">
    <div class="lab-controls">
      <label class="lab-field"><span>Function</span>
        <select v-model="surfaceId"><option v-for="s in SURFACES" :key="s.id" :value="s.id">{{ s.label }}</option></select>
      </label>
      <label class="lab-field"><span>start x = <output>{{ formatNumber(start.x) }}</output></span>
        <input type="range" :min="surface.xRange[0]" :max="surface.xRange[1]" step="0.01" :value="start.x" @input="move(Number(($event.target as HTMLInputElement).value), start.y)" />
      </label>
      <label class="lab-field"><span>start y = <output>{{ formatNumber(start.y) }}</output></span>
        <input type="range" :min="surface.yRange[0]" :max="surface.yRange[1]" step="0.01" :value="start.y" @input="move(start.x, Number(($event.target as HTMLInputElement).value))" />
      </label>
      <label class="lab-field"><span>learning rate η = <output>{{ formatNumber(rate) }}</output></span>
        <input v-model.number="rateExponent" type="range" min="-4" max="0" step="0.05" :aria-valuetext="formatNumber(rate)" />
      </label>
      <label class="lab-field"><span>step h = <output>1e{{ hExponent }}</output></span>
        <input v-model.number="hExponent" type="range" min="-12" max="0" step="1" :aria-valuetext="`1e${hExponent}`" />
      </label>
    </div>
    <p>{{ surface.note }}</p>
    <svg ref="svg" class="lab-plot ge-plot" :viewBox="`0 0 ${W} ${H}`" role="group" :aria-label="`${surface.label} seen from above`" @pointermove="drag" @pointerup="release" @pointercancel="release">
      <defs>
        <marker :id="`${uid}-a`" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0L8,4L0,8z" class="ge-head" /></marker>
        <clipPath :id="`${uid}-p`"><rect :x="M.l" :y="M.t" :width="W - M.l - M.r" :height="H - M.t - M.b" /></clipPath>
      </defs>
      <rect :width="W" :height="H" rx="8" class="lab-bg" />
      <rect v-for="c in heat" :key="c.key" :x="c.x" :y="c.y" :width="cellW" :height="cellH" class="ge-heat" :opacity="c.opacity" />
      <path v-for="(d, i) in contours" :key="i" :d="d" class="ge-contour" />
      <text v-for="t in xTicks" :key="`x${t}`" class="lab-muted" :x="sx(t)" :y="H - 8" text-anchor="middle">{{ t }}</text>
      <text v-for="t in yTicks" :key="`y${t}`" class="lab-muted" :x="M.l - 6" :y="sy(t) + 4" text-anchor="end">{{ t }}</text>
      <g :clip-path="`url(#${uid}-p)`">
        <polyline :points="pathLine" class="ge-path" />
        <circle v-for="(s, i) in path.steps.slice(-60)" :key="i" :cx="sx(s.point.x)" :cy="sy(s.point.y)" r="2.5" class="ge-dot" />
      </g>
      <line v-if="arrow" v-bind="arrow" class="ge-arrow" :marker-end="`url(#${uid}-a)`" />
      <circle :cx="sx(here.point.x)" :cy="sy(here.point.y)" r="9" class="ge-point" tabindex="0" role="button"
        :aria-label="`Point at x ${formatNumber(here.point.x)}, y ${formatNumber(here.point.y)}. Drag it or use the arrow keys.`"
        @pointerdown.prevent="grab"
        @keydown.left.prevent="move(here.point.x - 0.1, here.point.y)" @keydown.right.prevent="move(here.point.x + 0.1, here.point.y)"
        @keydown.up.prevent="move(here.point.x, here.point.y + 0.1)" @keydown.down.prevent="move(here.point.x, here.point.y - 0.1)" />
    </svg>
    <div class="lab-buttons">
      <button type="button" class="lab-button" :disabled="path.diverged || steps >= MAX_STEPS" @click="pause(); advance()">Step</button>
      <button type="button" class="lab-button" :disabled="!playing && (path.diverged || steps >= MAX_STEPS)" @click="toggle">{{ playing ? 'Pause' : 'Play' }}</button>
      <button type="button" class="lab-button" :disabled="steps === 0" @click="reset">Reset</button>
    </div>
    <p :aria-live="playing ? 'off' : 'polite'">
      Step {{ path.steps.length - 1 }}: f = <span class="lab-mono">{{ formatNumber(here.value) }}</span>, |∇f| = <span class="lab-mono">{{ formatNumber(norm(here.grad)) }}</span>.
      <span v-if="path.diverged" class="lab-error">Diverged: the next point is more than a million units away or is not finite.</span>
    </p>
    <div class="lab-scroll">
      <table>
        <thead><tr><th scope="col">at ({{ formatNumber(here.point.x) }}, {{ formatNumber(here.point.y) }})</th><th scope="col">exact</th><th scope="col">central difference</th><th scope="col">error</th></tr></thead>
        <tbody>
          <tr><th scope="row">∂f/∂x</th><td>{{ formatNumber(here.grad.x) }}</td><td>{{ show(numeric.x) }}</td><td>{{ error(numeric.x, here.grad.x) }}</td></tr>
          <tr><th scope="row">∂f/∂y</th><td>{{ formatNumber(here.grad.y) }}</td><td>{{ show(numeric.y) }}</td><td>{{ error(numeric.y, here.grad.y) }}</td></tr>
        </tbody>
      </table>
    </div>
    <figcaption :id="`${uid}-c`">
      Darker means higher, on a logarithmic scale. Each contour line joins points with equal f. The arrow points along the gradient {{ surface.gradLabel }}, the direction of steepest increase. Its length is compressed so that small gradients stay visible. Because the two axes may be scaled differently, the arrow need not look perpendicular to the contours.
    </figcaption>
  </figure>
</template>

<style scoped>
.ge-heat { fill: var(--deriva-viz-curve); pointer-events: none; }
.ge-contour { fill: none; stroke: var(--vp-c-text-2); stroke-width: 0.8; opacity: 0.55; }
.ge-path { fill: none; stroke: var(--deriva-viz-point); stroke-width: 2; }
.ge-dot { fill: var(--deriva-viz-point); }
.ge-arrow { stroke: var(--deriva-viz-tangent); stroke-width: 3; }
.ge-head { fill: var(--deriva-viz-tangent); }
.ge-point { fill: var(--deriva-viz-point); stroke: var(--deriva-viz-surface); stroke-width: 2; cursor: grab; touch-action: none; }
.ge-point:focus-visible { stroke: var(--vp-c-text-1); }
</style>
