<script setup lang="ts">
/** PRD §5.2 stages A to C: forward values, then gradient fields, then the seed. */
import { computed, ref, useId, watch } from 'vue'
import { formatNumber, outputs } from '../lib/graph-snapshot.ts'
import { useSnapshot } from '../lib/use-snapshot.ts'
import GraphView from './GraphView.vue'
import SnapshotPicker from './SnapshotPicker.vue'

type InspectorStage = 'A' | 'B' | 'C'
const props = withDefaults(
  defineProps<{
    /** Offer only these stages, for a lesson that comes before gradients are taught. */
    stages?: InspectorStage[]
  }>(),
  { stages: () => ['A', 'B', 'C'] },
)
const uid = useId()
const { example, snapshot, errors, openFile } = useSnapshot()
const first = (): InspectorStage => props.stages[0] ?? 'A'
const stage = ref<InspectorStage>(first())
const selected = ref<string | null>(null)
watch(snapshot, () => {
  stage.value = first()
  selected.value = null
})

const output = computed(() => {
  const s = snapshot.value
  if (!s) return null
  const seed = s.steps.find((step) => step.kind === 'seed')
  return seed ? seed.node : outputs(s).length === 1 ? outputs(s)[0].id : null
})
const grads = computed(() => {
  const s = snapshot.value
  if (!s || stage.value === 'A') return null
  return new Map(s.nodes.map((n) => [n.id, stage.value === 'C' && n.id === output.value ? 1 : 0]))
})
const detail = computed(() => snapshot.value?.nodes.find((n) => n.id === selected.value) ?? null)
const detailInputs = computed(() =>
  detail.value?.inputs.map((id) => `${id} = ${formatNumber(snapshot.value?.nodes.find((n) => n.id === id)?.value ?? NaN)}`).join(', '),
)
const ALL_STAGES: readonly { id: InspectorStage; title: string }[] = [
  { id: 'A', title: 'A: Forward values' },
  { id: 'B', title: 'B: Gradient fields' },
  { id: 'C', title: 'C: Seed the output' },
]
const STAGES = computed(() => ALL_STAGES.filter((s) => props.stages.includes(s.id)))
</script>

<template>
  <figure class="lab" :aria-labelledby="`${uid}-c`">
    <SnapshotPicker v-model:example="example" :errors="errors" @file="openFile" />
    <div class="lab-buttons" role="group" aria-label="Stage">
      <button v-for="s in STAGES" :key="s.id" type="button" class="lab-button" :aria-pressed="stage === s.id" :disabled="!snapshot || (s.id === 'C' && !output)" @click="stage = s.id">
        {{ s.title }}
      </button>
    </div>
    <div class="lab-panel" aria-live="polite">
      <p v-if="stage === 'A'">
        Each node holds one value. Rounded nodes are inputs. The other nodes hold an operation, and the arrows entering a node are the values it uses.
      </p>
      <p v-else-if="stage === 'B'">
        Each node now has a second field, its gradient: how fast the output changes when that node's value changes and the other inputs stay fixed. No gradient has been computed yet, so every field starts at 0.
      </p>
      <p v-else>
        The gradient of the output <b>{{ output }}</b> is set to 1. If {{ output }} changes by some small amount, {{ output }} changes by exactly that amount, so d{{ output }}/d{{ output }} = 1. Every other gradient is still 0.
      </p>
    </div>
    <GraphView v-if="snapshot" :snapshot="snapshot" :grads="grads" :active="stage === 'C' ? output : null" :selected="selected" @select="selected = $event" />
    <p v-else-if="!errors.length">Loading the example…</p>
    <div class="lab-panel" aria-live="polite">
      <template v-if="detail">
        <p><b>Node {{ detail.id }}</b> ({{ detail.op }})</p>
        <p class="lab-mono">inputs: {{ detailInputs || 'none, its value is given' }}</p>
        <p class="lab-mono">value: {{ formatNumber(detail.value) }}</p>
        <p v-if="grads" class="lab-mono">gradient: {{ formatNumber(grads.get(detail.id) ?? 0) }}</p>
      </template>
      <p v-else>Select a node to inspect it.</p>
    </div>
    <figcaption :id="`${uid}-c`">
      Graphs are read from JSON snapshots in the Deriva format, version 1. Displayed numbers are rounded.
    </figcaption>
  </figure>
</template>
