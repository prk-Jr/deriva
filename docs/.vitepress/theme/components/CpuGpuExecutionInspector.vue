<script setup lang="ts">
/** Steps through the execution model in lib/execution-model.ts. It measures nothing. */
import { computed, ref, useId, watch } from 'vue'
import { buildTimeline, type Device, type Operation } from '../lib/execution-model.ts'
import { usePlayer } from '../lib/use-player.ts'

const props = withDefaults(
  defineProps<{
    /** Offer CPU threads only (Part V, before GPU blocks are taught in Part VI). */
    cpuOnly?: boolean
  }>(),
  { cpuOnly: false },
)
const uid = useId()
const device = ref<Device>('cpu')
const operation = ref<Operation>('elementwise')
const elements = ref(10)
const workers = ref(4)
const at = ref(0)
const frames = computed(() =>
  buildTimeline({ device: device.value, operation: operation.value, elements: elements.value, workers: workers.value }),
)
const frame = computed(() => frames.value[Math.min(at.value, frames.value.length - 1)])
const last = computed(() => frames.value.length - 1)
const { playing, play, pause } = usePlayer(() => {
  if (at.value < last.value) at.value += 1
  return at.value < last.value
}, 1800)
function go(to: number): void {
  pause()
  at.value = Math.min(Math.max(0, to), last.value)
}
// Flush before rendering: the old position may not exist in the new timeline.
watch([device, operation, elements, workers], () => go(0))
</script>

<template>
  <figure class="lab" :aria-labelledby="`${uid}-c`">
    <p class="ex-model"><b>This is a model, not a measurement.</b> It shows how work can be divided. It says nothing about how long anything takes.</p>
    <div class="lab-controls">
      <label v-if="!props.cpuOnly" class="lab-field"><span>Device</span><select v-model="device"><option value="cpu">CPU threads</option><option value="gpu">GPU blocks</option></select></label>
      <label class="lab-field"><span>Operation</span><select v-model="operation"><option value="elementwise">element-wise: out[i] = 2 × in[i]</option><option value="reduction">reduction: sum of in[i]</option></select></label>
      <label class="lab-field"><span>elements = <output>{{ elements }}</output></span><input v-model.number="elements" type="range" min="1" max="16" step="1" aria-label="Elements" /></label>
      <label class="lab-field"><span>{{ device === 'cpu' ? 'threads' : 'threads per block' }}</span><select v-model.number="workers"><option v-for="w in [1, 2, 4, 8]" :key="w" :value="w">{{ w }}</option></select></label>
    </div>
    <div class="lab-buttons" role="group" aria-label="Playback">
      <button type="button" class="lab-button" :aria-disabled="at === 0" @click="at === 0 || go(0)">Restart</button>
      <button type="button" class="lab-button" :aria-disabled="at === 0" @click="at === 0 || go(at - 1)">Previous</button>
      <button type="button" class="lab-button" :aria-disabled="!playing && at >= last" @click="playing ? pause() : at >= last || play()">{{ playing ? 'Pause' : 'Play' }}</button>
      <button type="button" class="lab-button" :aria-disabled="at >= last" @click="at >= last || go(at + 1)">Next</button>
    </div>
    <div class="lab-panel" :aria-live="playing ? 'off' : 'polite'">
      <p><b>{{ at + 1 }}/{{ frames.length }} [{{ frame.phase }}] {{ frame.title }}</b></p>
      <p>{{ frame.detail }}</p>
    </div>
    <div v-for="row in frame.rows" :key="row.label" :class="['ex-row', `ex-${row.place}`]">
      <div class="ex-label">{{ row.label }}</div>
      <ul class="ex-cells">
        <li v-for="(c, i) in row.cells" :key="i" :class="['ex-cell', `ex-s-${c.state}`]" :aria-label="`${c.text || 'empty'}, ${c.state}`">{{ c.text }}</li>
      </ul>
    </div>
    <div class="lab-legend" aria-hidden="true">
      <span style="--key: var(--deriva-viz-point)">active (solid border)</span><span style="--key: var(--vp-c-brand-soft)">done</span><span style="--key: var(--vp-c-divider)">idle or empty (dashed)</span>
    </div>
    <figcaption :id="`${uid}-c`">A bracketed number such as [3] is an element index. Other numbers are stored values.</figcaption>
  </figure>
</template>

<style scoped>
.ex-model { margin: 0 0 0.75rem; padding: 0.5rem 0.75rem; border: 1px solid var(--deriva-viz-forward); border-radius: 6px; }
.ex-row { margin: 0.4rem 0; padding: 0.3rem 0.5rem; border-left: 3px solid var(--deriva-viz-axis); }
.ex-device { border-left-color: var(--deriva-viz-tangent); }
.ex-worker { border-left-color: var(--deriva-viz-curve); }
.ex-label { font-size: 0.8rem; }
.ex-cells { display: flex; flex-wrap: wrap; gap: 3px; margin: 0.2rem 0 0 !important; padding: 0 !important; list-style: none !important; }
.ex-cell { min-width: 2.3rem; min-height: 1.9rem; margin: 0 !important; padding: 0 0.25rem; border: 1px solid var(--vp-c-divider); border-radius: 4px; background: var(--vp-c-bg); font-family: var(--vp-font-family-mono); line-height: 1.8rem !important; text-align: center; transition: background 200ms, border-color 200ms; }
.ex-s-active { border: 2px solid var(--deriva-viz-point); font-weight: 700; }
.ex-s-done { background: var(--vp-c-brand-soft); }
.ex-s-idle, .ex-s-empty { border-style: dashed; color: var(--vp-c-text-2); background: transparent; }
</style>
