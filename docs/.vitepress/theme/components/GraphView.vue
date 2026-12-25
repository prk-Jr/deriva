<script setup lang="ts">
/**
 * Draws a graph snapshot. Operations sit inside their own nodes. The caller
 * decides what is revealed: with `grads` null, no gradient field exists.
 */
import { computed, ref, useId, watch } from 'vue'
import { formatNumber, layoutGraph, type Snapshot, type SnapshotNode } from '../lib/graph-snapshot.ts'

const props = withDefaults(
  defineProps<{
    snapshot: Snapshot
    grads: ReadonlyMap<string, number> | null
    /** Nodes whose gradient has received more than one contribution: their written-out sum. */
    sums?: ReadonlyMap<string, string>
    active?: string | null
    /** Backward flow from consumer `node` to its input `target`. */
    flow?: { node: string; target: string; slot: number; label: string } | null
    selected?: string | null
  }>(),
  { sums: () => new Map(), active: null, flow: null, selected: null },
)
const emit = defineEmits<{ select: [id: string] }>()
const uid = useId()

const NW = 124
const NH = 84
const GX = 72
const GY = 34
const PAD = 46
const layout = computed(() => layoutGraph(props.snapshot))
const width = computed(() => layout.value.layers * (NW + GX) - GX + 2 * 16)
const height = computed(() => layout.value.rows * (NH + GY) - GY + 2 * PAD)

/** Top-left corner; each column is centred vertically. */
const positions = computed(() => {
  const counts = new Map<number, number>()
  for (const n of layout.value.nodes.values()) counts.set(n.layer, (counts.get(n.layer) ?? 0) + 1)
  return new Map(
    [...layout.value.nodes.values()].map((n) => {
      const used = (counts.get(n.layer) ?? 1) * (NH + GY) - GY
      return [n.id, { x: 16 + n.layer * (NW + GX), y: (height.value - used) / 2 + n.row * (NH + GY), layer: n.layer }]
    }),
  )
})

const edges = computed(() =>
  props.snapshot.nodes.flatMap((n) =>
    n.inputs.map((from, slot) => {
      const a = positions.value.get(from)!
      const b = positions.value.get(n.id)!
      const x1 = a.x + NW
      const y1 = a.y + NH / 2
      const x2 = b.x
      const y2 = b.y + (NH * (slot + 1)) / (n.inputs.length + 1)
      const mid = (x1 + x2) / 2
      // An edge that skips a column goes round the outside instead of through nodes.
      const lane = y1 <= height.value / 2 ? 24 : height.value - 24
      const d =
        b.layer - a.layer > 1
          ? `M${x1},${y1} C${x1 + 40},${y1} ${x1 + 20},${lane} ${x1 + 60},${lane} L${x2 - 60},${lane} C${x2 - 20},${lane} ${x2 - 40},${y2} ${x2},${y2}`
          : `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`
      const on = props.flow?.node === n.id && props.flow.target === from && props.flow.slot === slot
      return {
        key: `${n.id}:${slot}`, d, on, from,
        lx: mid, ly: b.layer - a.layer > 1 ? lane - 6 : (y1 + y2) / 2 - 24,
      }
    }),
  ),
)
const flowEdge = computed(() => edges.value.find((e) => e.on) ?? null)

// Wide graphs scroll inside their frame: keep the node being executed (and
// the input receiving its contribution) in view. The page never scrolls.
const frame = ref<HTMLElement | null>(null)
watch(
  () => [props.active, props.flow?.target, props.snapshot] as const,
  ([active, target]) => {
    const el = frame.value
    if (!el) return
    const xs = [active, target].flatMap((id) => {
      const p = id ? positions.value.get(id) : undefined
      return p ? [p.x + NW / 2] : []
    })
    const centre = xs.length > 0 ? (xs.reduce((a, b) => a + b, 0) / xs.length) * (el.scrollWidth / width.value) : 0
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    el.scrollTo({ left: Math.max(0, centre - el.clientWidth / 2), behavior: still ? 'auto' : 'smooth' })
  },
  { flush: 'post' },
)

/**
 * The accessible name starts with the node's visible text (label, id, value
 * and grad as drawn, to 4 digits), so speech and voice control match what is
 * on screen, then adds the operation, the full-precision numbers and any
 * accumulation shown under the node. Each drawn <text> ends with a space
 * inside its expression: Vue removes whitespace between and at the end of
 * elements, and without it the words would
 * run together ("avalue") for tools that read the visible text.
 */
function describe(n: SnapshotNode): string {
  const shown = (x: number): string => formatNumber(Number(x.toPrecision(4)))
  const visible = [n.label, ...(n.label !== n.id ? [n.id] : []), `value ${shown(n.value)}`]
  if (props.grads) visible.push(`grad ${shown(props.grads.get(n.id) ?? 0)}`)
  const what = n.op === 'input' ? `input ${n.label}` : `${n.op} of ${n.inputs.join(' and ')}`
  const grad = props.grads ? `, gradient ${formatNumber(props.grads.get(n.id) ?? 0)}` : ''
  const sum = props.sums.has(n.id) ? `, ${props.sums.get(n.id)}` : ''
  return `${visible.join(' ')}. ${what}, value ${formatNumber(n.value)}${grad}${sum}`
}
</script>

<template>
  <div ref="frame" class="lab-scroll" tabindex="0" role="region" aria-label="Computational graph (scrolls sideways on narrow screens)">
    <svg :viewBox="`0 0 ${width} ${height}`" :style="{ minWidth: `${width * 0.8}px`, maxWidth: `${width * 1.2}px` }" role="group" :aria-label="`Graph of ${snapshot.graph_id}`">
      <defs>
        <marker :id="`${uid}-f`" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
          <path d="M0,0L8,4L0,8z" class="gv-arrow" />
        </marker>
        <marker :id="`${uid}-b`" viewBox="0 0 8 8" refX="1" refY="4" markerWidth="5" markerHeight="5" orient="auto">
          <path d="M8,0L0,4L8,8z" class="gv-arrow-back" />
        </marker>
      </defs>
      <rect :width="width" :height="height" rx="8" class="lab-bg" />
      <path
        v-for="e in edges" :key="e.key" :d="e.d" :class="['gv-edge', { 'gv-flow': e.on }]"
        :marker-end="e.on ? undefined : `url(#${uid}-f)`" :marker-start="e.on ? `url(#${uid}-b)` : undefined"
      />
      <g
        v-for="n in snapshot.nodes" :key="n.id" role="button" tabindex="0" :aria-label="describe(n)" :aria-pressed="selected === n.id"
        :transform="`translate(${positions.get(n.id)!.x},${positions.get(n.id)!.y})`"
        :class="['gv-node', n.op === 'input' ? 'gv-input' : 'gv-op', { 'gv-active': active === n.id, 'gv-target': flow?.target === n.id, 'gv-selected': selected === n.id, 'gv-summed': sums.has(n.id) }]"
        @click="emit('select', n.id)" @keydown.enter.prevent="emit('select', n.id)" @keydown.space.prevent="emit('select', n.id)"
      >
        <rect class="gv-box" :width="NW" :height="NH" :rx="n.op === 'input' ? 20 : 6" />
        <text :x="NW / 2" y="22" text-anchor="middle" class="gv-title">{{ `${n.label} ` }}</text>
        <text v-if="n.label !== n.id" :x="NW - 8" y="16" text-anchor="end" class="gv-id">{{ `${n.id} ` }}</text>
        <text :x="NW / 2" y="45" text-anchor="middle">{{ `value ${formatNumber(Number(n.value.toPrecision(4)))} ` }}</text>
        <template v-if="grads">
          <line x1="12" :x2="NW - 12" y1="53" y2="53" class="gv-rule" />
          <text :x="NW / 2" y="71" text-anchor="middle" class="gv-grad">{{ `grad ${formatNumber(Number((grads.get(n.id) ?? 0).toPrecision(4)))} ` }}</text>
        </template>
        <text v-if="sums.has(n.id)" :x="NW / 2" :y="NH + 16" text-anchor="middle" class="gv-grad">{{ `${sums.get(n.id)} ` }}</text>
      </g>
      <text v-if="flowEdge" :x="flowEdge.lx" :y="flowEdge.ly" text-anchor="middle" class="gv-label">{{ flow?.label }}</text>
    </svg>
  </div>
</template>

<style scoped>
.gv-edge { fill: none; stroke: var(--deriva-viz-axis); stroke-width: 1.5; }
.gv-flow { stroke: var(--lab-backward); stroke-width: 3; stroke-dasharray: 8 6; animation: gv-back 0.8s linear infinite; }
/* Paths run forward, so a growing offset moves the dashes backward. */
@keyframes gv-back { to { stroke-dashoffset: 14; } }
.gv-arrow { fill: var(--deriva-viz-axis); }
.gv-arrow-back { fill: var(--lab-backward); }
.gv-node { cursor: pointer; }
.gv-box { fill: var(--vp-c-bg); stroke: var(--lab-forward); stroke-width: 1.5; transition: stroke 200ms; }
.gv-input .gv-box { stroke: var(--deriva-viz-axis); }
.gv-title { font-size: 18px !important; font-weight: 700; }
.lab svg text.gv-id { font-size: 11px; fill: var(--vp-c-text-2); }
.lab svg text.gv-grad, .lab svg text.gv-label { fill: var(--lab-backward); }
.lab svg text.gv-label { font-weight: 700; paint-order: stroke; stroke: var(--deriva-viz-surface); stroke-width: 5px; }
.gv-rule { stroke: var(--vp-c-divider); }
.gv-summed .gv-grad { font-weight: 700; }
.gv-selected .gv-box { stroke-dasharray: 5 3; stroke-width: 2.5; }
.gv-target .gv-box { stroke: var(--lab-backward); stroke-width: 3; }
.gv-active .gv-box { stroke: var(--lab-active); stroke-width: 3.5; }
.gv-node:focus-visible .gv-box { stroke: var(--vp-c-brand-1); stroke-width: 4; }
</style>
