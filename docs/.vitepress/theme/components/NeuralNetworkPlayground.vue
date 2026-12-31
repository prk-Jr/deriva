<script setup lang="ts">
/** Trains a tiny network in the browser; see lib/mlp.ts for the mathematics. */
import { computed, ref, shallowRef, useId, watch } from 'vue'
import { formatNumber } from '../lib/graph-snapshot.ts'
import { DEFAULTS, accuracy, createNetwork, loss, makeDataset, predict, trainStep, type DatasetId } from '../lib/mlp.ts'
import { usePlayer } from '../lib/use-player.ts'
import NumberControl from './NumberControl.vue'

const props = withDefaults(
  defineProps<{
    /**
     * "network" shows only the seeded, untrained network and its predictions,
     * for a lesson that comes before training and the loss are taught.
     * "full" adds the learning rate, training buttons and the loss curve.
     */
    reveal?: 'network' | 'full'
  }>(),
  { reveal: 'full' },
)
const training = computed(() => props.reveal === 'full')
const uid = useId()
const dataset = ref<DatasetId>('xor')
const hidden = ref<number>(DEFAULTS.hidden)
const seed = ref<number>(DEFAULTS.seed)
const rate = ref<number>(DEFAULTS.learningRate)
const data = computed(() => makeDataset(dataset.value))
const network = shallowRef(createNetwork(hidden.value, seed.value))
const losses = shallowRef<readonly number[]>([loss(network.value, data.value)])
const steps = computed(() => losses.value.length - 1)
const MAX_STEPS = 3000
/** No further training applies. Buttons use aria-disabled, so keyboard focus stays on them. */
const finished = computed(() => steps.value >= MAX_STEPS)

function train(count: number): boolean {
  let net = network.value
  const added: number[] = []
  for (let i = 0; i < count && steps.value + added.length < MAX_STEPS; i += 1) {
    net = trainStep(net, data.value, rate.value).network
    added.push(loss(net, data.value))
  }
  network.value = net
  losses.value = [...losses.value, ...added]
  return steps.value < MAX_STEPS
}
const { playing, pause, toggle } = usePlayer(() => train(10), 100)
function reset(): void {
  pause()
  network.value = createNetwork(hidden.value, seed.value)
  losses.value = [loss(network.value, data.value)]
}
watch([dataset, hidden, seed, rate], reset)

// ----- decision map ----------------------------------------------------
const S = 320
const R = 1.6
const CELLS = 32
const px = (v: number): number => ((v + R) / (2 * R)) * S
const map = computed(() =>
  Array.from({ length: CELLS * CELLS }, (_, k) => {
    const i = k % CELLS
    const j = Math.floor(k / CELLS)
    const p = predict(network.value, [-R + ((i + 0.5) / CELLS) * 2 * R, R - ((j + 0.5) / CELLS) * 2 * R])
    return { x: (i * S) / CELLS, y: (j * S) / CELLS, one: p >= 0.5, opacity: (0.08 + 0.8 * Math.abs(p - 0.5)).toFixed(3) }
  }),
)
// ----- loss curve ------------------------------------------------------
const CW = 320
const CH = 200
const top = computed(() => Math.max(...losses.value, 0.1))
const curve = computed(() => {
  const n = losses.value.length
  const stride = Math.max(1, Math.ceil(n / 300))
  return losses.value
    .map((l, i) => ({ l, i }))
    .filter(({ i }) => i % stride === 0 || i === n - 1)
    .map(({ l, i }) => `${(44 + (i / Math.max(1, n - 1)) * (CW - 54)).toFixed(1)},${(CH - 28 - (l / top.value) * (CH - 42)).toFixed(1)}`)
    .join(' ')
})
// ----- architecture ----------------------------------------------------
const AH = 300
const hy = (j: number): number => ((j + 0.5) / hidden.value) * AH
const ready = computed(() => network.value.w1.length === hidden.value)
const links = computed(() => {
  if (!ready.value) return []
  const list = network.value.w1.flatMap((w, j) => [
    ...w.map((v, i) => ({ v, x1: 60, y1: AH * (i === 0 ? 0.3 : 0.7), x2: 160, y2: hy(j) })),
    { v: network.value.w2[j], x1: 160, y1: hy(j), x2: 260, y2: AH / 2 },
  ])
  return list.map((l) => ({ ...l, width: 0.6 + Math.min(6, 1.4 * Math.abs(l.v)) }))
})
const current = computed(() => losses.value[losses.value.length - 1])
</script>

<template>
  <figure class="lab" :aria-labelledby="`${uid}-c`">
    <div class="lab-controls">
      <label class="lab-field"><span>Dataset</span>
        <select v-model="dataset"><option value="xor">XOR (4 points)</option><option value="rings">Disc and ring (80 points)</option></select>
      </label>
      <label class="lab-field"><span>hidden units = <output>{{ hidden }}</output></span><input v-model.number="hidden" type="range" min="1" max="8" step="1" aria-label="Hidden units" /></label>
      <NumberControl v-if="training" v-model="rate" label="Learning rate" scale="log" :min="-2" :max="1" :typed-max="100" />
      <label class="lab-field"><span>seed</span>
        <select v-model.number="seed"><option v-for="s in 5" :key="s" :value="s">{{ s }}</option></select>
      </label>
    </div>
    <div v-if="training" class="lab-buttons">
      <button type="button" class="lab-button" :aria-disabled="finished" @click="finished || (pause(), train(1))">Step</button>
      <button type="button" class="lab-button" :aria-disabled="finished" @click="finished || (pause(), train(100))">100 steps</button>
      <button type="button" class="lab-button" :aria-disabled="!playing && finished" @click="!playing && finished || toggle()">{{ playing ? 'Pause' : 'Play' }}</button>
      <button type="button" class="lab-button" @click="reset">Reset</button>
    </div>
    <p v-if="!training" aria-live="polite">
      Seeded, untrained weights (seed {{ seed }}): the network classifies <span class="lab-mono">{{ Math.round(accuracy(network, data) * data.length) }}/{{ data.length }}</span> points correctly.
    </p>
    <p v-else :aria-live="playing ? 'off' : 'polite'">
      Step {{ steps }}: loss <span class="lab-mono">{{ current.toFixed(5) }}</span>, correctly classified <span class="lab-mono">{{ Math.round(accuracy(network, data) * data.length) }}/{{ data.length }}</span>.
      <template v-if="steps >= MAX_STEPS">The playground stops at {{ MAX_STEPS }} steps.</template>
    </p>
    <div class="lab-split">
      <div>
        <p class="lab-heading">Decision map</p>
        <svg :viewBox="`0 0 ${S} ${S}`" role="img" aria-label="Predicted class over the input plane, with the training points">
          <rect :width="S" :height="S" class="lab-bg" />
          <rect v-for="(c, k) in map" :key="k" :x="c.x" :y="c.y" :width="S / CELLS + 0.3" :height="S / CELLS + 0.3" :class="c.one ? 'nn-one' : 'nn-zero'" :opacity="c.opacity" />
          <template v-for="(d, k) in data" :key="k">
            <circle v-if="d.t === 1" :cx="px(d.x[0])" :cy="S - px(d.x[1])" r="5" class="nn-one nn-pt" />
            <rect v-else :x="px(d.x[0]) - 4.5" :y="S - px(d.x[1]) - 4.5" width="9" height="9" class="nn-zero nn-pt" />
          </template>
        </svg>
        <div class="lab-legend">
          <span style="--key: var(--lab-class1)">class 1 (circles)</span><span style="--key: var(--lab-class0)">class 0 (squares)</span>
        </div>
      </div>
      <div>
        <p class="lab-heading">Network</p>
        <svg :viewBox="`0 0 320 ${AH}`" role="img" :aria-label="`Two inputs, ${hidden} tanh units and one sigmoid output. Line width shows the size of each weight.`">
          <rect width="320" :height="AH" rx="8" class="lab-bg" />
          <line v-for="(l, k) in links" :key="k" :x1="l.x1" :x2="l.x2" :y1="l.y1" :y2="l.y2" :stroke-width="l.width" :class="l.v >= 0 ? 'nn-pos' : 'nn-neg'" />
          <g v-for="i in 2" :key="`i${i}`"><circle cx="60" :cy="AH * (i === 1 ? 0.3 : 0.7)" r="16" class="nn-unit" /><text x="60" :y="AH * (i === 1 ? 0.3 : 0.7) + 4" text-anchor="middle">x{{ i }}</text></g>
          <circle v-for="j in hidden" :key="`h${j}`" cx="160" :cy="hy(j - 1)" r="13" class="nn-unit" />
          <text v-for="j in hidden" :key="`t${j}`" x="160" :y="hy(j - 1) + 4" text-anchor="middle">h{{ j }}</text>
          <circle cx="260" :cy="AH / 2" r="18" class="nn-unit" /><text x="260" :y="AH / 2 + 4" text-anchor="middle">p</text>
        </svg>
        <div class="lab-legend"><span class="nn-key" style="--key: var(--lab-weight-pos)">positive weight (blue, solid)</span><span class="nn-key nn-key-neg" style="--key: var(--lab-weight-neg)">negative weight (magenta, dashed)</span></div>
      </div>
      <div v-if="training">
        <p class="lab-heading">Loss</p>
        <svg :viewBox="`0 0 ${CW} ${CH}`" role="img" :aria-label="`Loss curve, currently ${formatNumber(current)} after ${steps} steps`">
          <rect :width="CW" :height="CH" rx="8" class="lab-bg" />
          <line x1="44" :x2="CW - 10" :y1="CH - 28" :y2="CH - 28" class="nn-axis" /><line x1="44" x2="44" y1="14" :y2="CH - 28" class="nn-axis" />
          <text x="38" y="20" text-anchor="end" class="lab-muted">{{ top.toFixed(2) }}</text><text x="38" :y="CH - 25" text-anchor="end" class="lab-muted">0</text>
          <text x="44" :y="CH - 9" class="lab-muted">0</text><text :x="CW - 10" :y="CH - 9" text-anchor="end" class="lab-muted">step {{ steps }}</text>
          <polyline :points="curve" class="nn-curve" />
        </svg>
      </div>
    </div>
    <figcaption v-if="!training" :id="`${uid}-c`">
      The seeded weights before any training. Changing a setting rebuilds the network from its seed, so the same seed always gives the same weights. The decision map shows the rounded class the network predicts; a fainter colour means the prediction is closer to 0.5.
    </figcaption>
    <figcaption v-else :id="`${uid}-c`">
      Full-batch gradient descent on the mean binary cross-entropy. Changing any setting starts again from the seeded weights, so every run can be repeated. The decision map shows the rounded class; a fainter colour means the prediction is closer to 0.5.
    </figcaption>
  </figure>
</template>

<style scoped>
.nn-one { fill: var(--lab-class1); }
.nn-zero { fill: var(--lab-class0); }
.nn-pt { stroke: var(--vp-c-bg); stroke-width: 2; }
.nn-pos { stroke: var(--lab-weight-pos); }
.nn-neg { stroke: var(--lab-weight-neg); stroke-dasharray: 6 4; }
.lab-legend .nn-key::before { width: 1.4rem; height: 0; border-top: 3px solid var(--key); border-radius: 0; background: none; vertical-align: 0.25em; }
.lab-legend .nn-key-neg::before { border-top-style: dashed; }
.nn-unit { fill: var(--vp-c-bg); stroke: var(--deriva-viz-axis); stroke-width: 1.5; }
.nn-axis { stroke: var(--deriva-viz-axis); }
.nn-curve { fill: none; stroke: var(--deriva-viz-curve); stroke-width: 2; }
</style>
