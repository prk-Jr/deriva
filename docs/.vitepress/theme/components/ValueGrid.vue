<script setup lang="ts">
/**
 * A grid of numbers for the Convolution Explorer, optionally surrounded by a
 * border of padding zeros. Real cells are buttons; padding cells are not.
 *
 * Roving tabindex, as in TensorGrid: the grid is one tab stop and arrow keys,
 * Home and End move between cells. In "toggle" mode a click, Enter or Space
 * switches a pixel between 0 and 1 (focus alone changes nothing). In "select"
 * mode focusing or clicking a cell selects it.
 *
 * Cell text is fitted to the measured cell width (fitCellText), so a large
 * value reads 9e6 rather than a clipped "00000". The full value is the
 * cell's accessible name and tooltip.
 */
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import type { Grid } from '../lib/convolution.ts'
import { fitCellText, fullCellText } from '../lib/controls.ts'

const props = withDefaults(
  defineProps<{
    values: Grid
    label: string
    mode: 'toggle' | 'select'
    padding?: number
    /** Highlighted cells, as "row,column" in padded coordinates. */
    marked?: ReadonlySet<string>
    /** Selected real cell (select mode). */
    current?: readonly [number, number] | null
  }>(),
  { padding: 0, marked: () => new Set<string>(), current: null },
)
const emit = defineEmits<{ toggle: [row: number, column: number]; select: [row: number, column: number] }>()

const rows = computed(() => props.values.length)
const columns = computed(() => props.values[0]?.length ?? 0)
const side = computed(() => columns.value + 2 * props.padding)
const scale = computed(() => Math.max(1e-12, ...props.values.flat().map((v) => (Number.isFinite(v) ? Math.abs(v) : 0))))

interface Cell { key: string; pr: number; pc: number; real: boolean; r: number; c: number; v: number }
const cells = computed<Cell[]>(() => {
  const out: Cell[] = []
  const p = props.padding
  for (let pr = 0; pr < rows.value + 2 * p; pr += 1) {
    for (let pc = 0; pc < side.value; pc += 1) {
      const r = pr - p
      const c = pc - p
      const real = r >= 0 && c >= 0 && r < rows.value && c < columns.value
      out.push({ key: `${pr},${pc}`, pr, pc, real, r, c, v: real ? props.values[r][c] : 0 })
    }
  }
  return out
})

// ----- fitting the text ----------------------------------------------------
/** Characters that fit in one cell; 5 until the grid has been measured. */
const maxChars = ref(5)
const root = ref<HTMLElement | null>(null)
let observer: ResizeObserver | undefined
function measure(): void {
  const grid = root.value
  const cell = grid?.querySelector<HTMLElement>('.vg-cell')
  if (!grid || !cell) return
  const font = Number.parseFloat(getComputedStyle(cell).fontSize) || 11
  // Monospace digits are about 0.6 em wide; keep 3 px for the border.
  maxChars.value = Math.max(1, Math.floor((cell.getBoundingClientRect().width - 3) / (font * 0.6)))
}
onMounted(() => {
  measure()
  observer = new ResizeObserver(measure)
  if (root.value) observer.observe(root.value)
})
onBeforeUnmount(() => observer?.disconnect())
watch(side, () => requestAnimationFrame(measure))
const text = (v: number): string => fitCellText(v, maxChars.value)
/** Cell style: the magnitude tint, and a smaller font when even the shortest form is too long (-4e-2 in a 4-character cell). */
function cellStyle(v: number): Record<string, string> {
  const length = text(v).length
  return length > maxChars.value ? { ...tint(v), '--fit': (maxChars.value / length).toFixed(3) } : tint(v)
}

const active = ref(0)
const indexOf = (r: number, c: number): number => r * columns.value + c
watch(
  () => props.current,
  (now) => {
    if (now) active.value = indexOf(now[0], now[1])
  },
  { immediate: true },
)
watch([rows, columns], () => {
  const count = rows.value * columns.value
  if (active.value >= count) active.value = props.current ? indexOf(props.current[0], props.current[1]) : 0
})

const buttons = new Map<number, HTMLButtonElement>()
function move(event: KeyboardEvent, r: number, c: number): void {
  const to: Record<string, [number, number]> = {
    ArrowRight: [r, c + 1],
    ArrowLeft: [r, c - 1],
    ArrowDown: [r + 1, c],
    ArrowUp: [r - 1, c],
    Home: [0, 0],
    End: [rows.value - 1, columns.value - 1],
  }
  const target = to[event.key]
  if (!target) return
  const [tr, tc] = target
  if (tr < 0 || tc < 0 || tr >= rows.value || tc >= columns.value) return
  event.preventDefault()
  active.value = indexOf(tr, tc)
  buttons.get(active.value)?.focus()
}
function onFocus(cell: Cell): void {
  active.value = indexOf(cell.r, cell.c)
  if (props.mode === 'select') emit('select', cell.r, cell.c)
}
function onClick(cell: Cell): void {
  if (props.mode === 'toggle') emit('toggle', cell.r, cell.c)
  else emit('select', cell.r, cell.c)
}
const isCurrent = (cell: Cell): boolean => props.current !== null && props.current[0] === cell.r && props.current[1] === cell.c
/** Light tint by magnitude, teal for positive and orange for negative, kept light enough for text contrast. */
function tint(v: number): Record<string, string> {
  if (!Number.isFinite(v) || v === 0) return {}
  const share = Math.round((Math.abs(v) / scale.value) * 38)
  const hue = v > 0 ? 'var(--deriva-viz-curve)' : 'var(--deriva-viz-point)'
  return { background: `color-mix(in srgb, ${hue} ${share}%, var(--vp-c-bg))` }
}
</script>

<template>
  <div
    ref="root" class="vg" role="group" :aria-label="`${label} (arrow keys move between cells)`"
    :style="{ gridTemplateColumns: `repeat(${side}, minmax(0, 1fr))`, maxWidth: `${side * 2.4}rem` }"
  >
    <template v-for="cell in cells" :key="cell.key">
      <button
        v-if="cell.real" type="button" class="vg-cell"
        :ref="(el) => { if (el) buttons.set(indexOf(cell.r, cell.c), el as HTMLButtonElement) }"
        :class="{ 'vg-marked': marked.has(cell.key), 'vg-current': isCurrent(cell), 'vg-nan': !Number.isFinite(cell.v) }"
        :style="cellStyle(cell.v)"
        :tabindex="indexOf(cell.r, cell.c) === active ? 0 : -1"
        :aria-pressed="mode === 'toggle' ? cell.v !== 0 : undefined"
        :aria-current="mode === 'select' && isCurrent(cell) ? 'true' : undefined"
        :aria-label="`${label} row ${cell.r}, column ${cell.c}: ${fullCellText(cell.v)}`"
        :title="fullCellText(cell.v)"
        @click="onClick(cell)" @focus="onFocus(cell)" @keydown="move($event, cell.r, cell.c)"
      >{{ text(cell.v) }}</button>
      <span v-else class="vg-cell vg-pad" :class="{ 'vg-marked': marked.has(cell.key) }" aria-hidden="true">0</span>
    </template>
  </div>
</template>

<style scoped>
.vg { display: grid; gap: 2px; width: 100%; margin: 0.25rem 0 0.5rem; padding: 3px; }
.vg-cell {
  display: flex; align-items: center; justify-content: center; aspect-ratio: 1; min-width: 0; padding: 0;
  border: 1px solid var(--vp-c-divider); border-radius: 3px; background: var(--vp-c-bg);
  font-family: var(--vp-font-family-mono); font-size: calc(0.7rem * var(--fit, 1)); line-height: 1; color: var(--vp-c-text-1);
  overflow: hidden; transition: background 150ms;
}
/* Padding: dashed, muted and not a button, so it reads as "not data" without colour. */
.vg-pad { border-style: dashed; background: transparent; color: var(--vp-c-text-2); }
.vg-marked { box-shadow: inset 0 0 0 2px var(--deriva-viz-tangent); font-weight: 700; }
.vg-current { outline: 2px solid var(--deriva-viz-point); outline-offset: 0; font-weight: 700; }
.vg-nan { color: var(--vp-c-danger-1); }
@media (max-width: 520px) { .vg-cell { font-size: calc(0.62rem * var(--fit, 1)); } }
</style>
