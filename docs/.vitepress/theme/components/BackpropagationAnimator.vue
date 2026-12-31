<script setup lang="ts">
/** PRD §5.2 stages D to F: steps through the backward pass of a snapshot. */
import { computed, ref, useId, watch } from 'vue'
import { accumulationNote, formatNumber, localDerivative, nodeMap, replay } from '../lib/graph-snapshot.ts'
import { usePlayer } from '../lib/use-player.ts'
import { useSnapshot } from '../lib/use-snapshot.ts'
import GraphView from './GraphView.vue'
import SnapshotPicker from './SnapshotPicker.vue'

const uid = useId()
const { example, snapshot, errors, openFile } = useSnapshot()
/** Number of steps already executed. */
const done = ref(0)
const selected = ref<string | null>(null)
const total = computed(() => snapshot.value?.steps.length ?? 0)
/** A loaded snapshot with no backward steps has nothing to play, so playback is hidden. */
const playable = computed(() => !snapshot.value || total.value > 0)

const { playing, play, pause } = usePlayer(() => {
  if (done.value < total.value) done.value += 1
  return done.value < total.value
}, 1800)
function go(to: number): void {
  pause()
  done.value = Math.min(Math.max(0, to), total.value)
}
watch(snapshot, () => {
  go(0)
  selected.value = null
})

const state = computed(() => (snapshot.value ? replay(snapshot.value, done.value) : null))
const before = computed(() => (snapshot.value ? replay(snapshot.value, Math.max(0, done.value - 1)) : null))
const step = computed(() => (done.value > 0 ? (snapshot.value?.steps[done.value - 1] ?? null) : null))

/** An input used twice (x × x) gets two steps with the same target: the first is slot 0, and so on. */
const slot = computed(() => {
  const s = snapshot.value
  const now = step.value
  if (!s || now?.kind !== 'propagate') return -1
  const slots = (nodeMap(s).get(now.node)?.inputs ?? []).flatMap((id, i) => (id === now.target ? [i] : []))
  const earlier = s.steps.slice(0, done.value - 1).filter((p) => p.kind === 'propagate' && p.node === now.node && p.target === now.target)
  return slots[Math.min(earlier.length, slots.length - 1)]
})
const rule = computed(() => {
  const s = snapshot.value
  const now = step.value
  if (!s || now?.kind !== 'propagate') return ''
  const nodes = nodeMap(s)
  const node = nodes.get(now.node)
  if (!node) return ''
  return localDerivative(node.op, node.inputs.map((id) => nodes.get(id)?.value ?? NaN), slot.value, node.value).rule
})
const accumulation = computed(() => {
  const now = step.value
  return now?.kind === 'propagate' ? accumulationNote(before.value?.history.get(now.target) ?? [], now.node, now.target) : null
})
const flow = computed(() => {
  const now = step.value
  return now?.kind === 'propagate'
    ? { node: now.node, target: now.target, slot: slot.value, label: `+ ${paren(Number(now.contribution.toPrecision(4)))}` }
    : null
})
const paren = (x: number): string => (x < 0 ? `(${formatNumber(x)})` : formatNumber(x))
function sum(id: string): string {
  return (state.value?.history.get(id) ?? []).map((c, i) => (i === 0 ? formatNumber(c.amount) : paren(c.amount))).join(' + ')
}
const sums = computed(() => {
  const out = new Map<string, string>()
  for (const [id, list] of state.value?.history ?? []) {
    if (list.length > 1) out.set(id, `${list.map((c, i) => (i === 0 ? '' : '+ ') + paren(Number(c.amount.toPrecision(3)))).join(' ')}`)
  }
  return out
})
const detail = computed(() => snapshot.value?.nodes.find((n) => n.id === selected.value) ?? null)
</script>

<template>
  <figure class="lab" :aria-labelledby="`${uid}-c`">
    <SnapshotPicker v-model:example="example" :errors="errors" @file="openFile" />
    <p v-if="snapshot && total === 0" class="lab-error">This snapshot has no backward steps. Open it in the Computational Graph Inspector instead.</p>
    <div v-if="playable" class="lab-buttons" role="group" aria-label="Playback">
      <button type="button" class="lab-button" :aria-disabled="done === 0" @click="done === 0 || go(0)">Restart</button>
      <button type="button" class="lab-button" :aria-disabled="done === 0" @click="done === 0 || go(done - 1)">Previous</button>
      <button type="button" class="lab-button" :aria-disabled="!playing && done >= total" @click="playing ? pause() : done >= total || play()">{{ playing ? 'Pause' : 'Play' }}</button>
      <button type="button" class="lab-button" :aria-disabled="done >= total" @click="done >= total || go(done + 1)">Next</button>
    </div>
    <div v-if="playable" class="lab-panel" :aria-live="playing ? 'off' : 'polite'">
      <p><b>Step {{ done }} of {{ total }}</b></p>
      <template v-if="!step"><p>The forward values are known and every gradient is 0. Press Next to seed the output.</p></template>
      <template v-else-if="step.kind === 'seed'">
        <p>Seed: the gradient of {{ step.node }} becomes 1, because d{{ step.node }}/d{{ step.node }} = 1.</p>
      </template>
      <template v-else>
        <p>{{ step.node }} sends a contribution to its input {{ step.target }}.</p>
        <p class="lab-mono">local derivative: {{ rule }}</p>
        <p class="lab-mono">contribution = grad({{ step.node }}) × local = {{ formatNumber(state?.grads.get(step.node) ?? 0) }} × {{ paren(step.local_derivative) }} = {{ formatNumber(step.contribution) }}</p>
        <p class="lab-mono">grad({{ step.target }}) = {{ formatNumber(before?.grads.get(step.target) ?? 0) }} + {{ paren(step.contribution) }} = {{ formatNumber(step.grad_after) }}</p>
        <p v-if="accumulation"><b>Accumulation:</b> {{ accumulation }}</p>
      </template>
      <p v-if="done === total && total > 0">The backward pass is complete.</p>
    </div>
    <GraphView
      v-if="snapshot && state" :snapshot="snapshot" :grads="state.grads" :sums="sums" :active="step?.node ?? null"
      :flow="flow" :selected="selected" @select="selected = $event"
    />
    <p v-else-if="!errors.length">Loading the example…</p>
    <div class="lab-legend" aria-hidden="true">
      <span style="--key: var(--lab-active)">active node</span>
      <span style="--key: var(--lab-backward)">gradient flow and receiving node</span>
      <span style="--key: var(--lab-forward)">operation</span>
      <span style="--key: var(--deriva-viz-axis)">input</span>
    </div>
    <div class="lab-panel" aria-live="polite">
      <template v-if="detail">
        <p><b>Node {{ detail.id }}</b> ({{ detail.op }}), value <span class="lab-mono">{{ formatNumber(detail.value) }}</span></p>
        <p class="lab-mono">grad({{ detail.id }}) = {{ state?.history.get(detail.id)?.length ? `${sum(detail.id)} = ` : '' }}{{ formatNumber(state?.grads.get(detail.id) ?? 0) }}</p>
        <p v-for="c in state?.history.get(detail.id)" :key="c.step">step {{ c.step + 1 }}: <span class="lab-mono">{{ formatNumber(c.amount) }}</span> from {{ c.from === detail.id ? 'the seed' : c.from }}</p>
      </template>
      <p v-else>Select a node to see every contribution it has received.</p>
    </div>
    <figcaption :id="`${uid}-c`">The steps are replayed from the snapshot file. Displayed numbers are rounded.</figcaption>
  </figure>
</template>
