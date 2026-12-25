<script setup lang="ts">
/**
 * A slider paired with a text box. Drag for quick exploration, or type an
 * exact value (plain decimal or scientific notation such as 1e-8).
 *
 * The slider's range is a convenient span, not a limit: typed values may go
 * beyond it, within `typedMin`/`typedMax`. A log slider stops at 1–9 times each
 * power of ten, so every value it shows is a round number.
 */
import { computed, ref, useId, watch } from 'vue'
import {
  formatControlValue,
  logStopCount,
  logStopIndex,
  logStopValue,
  parseNumberInput,
  rejectReason,
} from '../lib/controls.ts'

interface Props {
  label: string
  modelValue: number
  /** Linear: slider ends. Log: powers of ten, e.g. min -12 and max 0 for 1e-12 to 1. */
  min: number
  max: number
  scale?: 'linear' | 'log'
  /** Linear slider step. */
  step?: number
  /** Bounds for typed values; for a log control values must also be greater than 0. */
  typedMin?: number
  typedMax?: number
}
const props = withDefaults(defineProps<Props>(), {
  scale: 'linear',
  step: 0.01,
  typedMin: undefined,
  typedMax: undefined,
})
const emit = defineEmits<{ 'update:modelValue': [value: number] }>()

const id = useId()
const isLog = computed(() => props.scale === 'log')
/** Enough digits that a typed value such as 3.14159 is shown as typed, not rounded. */
const BOX_DIGITS = 12
const synced = ref(formatControlValue(props.modelValue, BOX_DIGITS))
const text = ref(synced.value)
const error = ref<string | null>(null)

// Keep the box in step with changes from the slider or the parent.
watch(
  () => props.modelValue,
  (value) => {
    synced.value = formatControlValue(value, BOX_DIGITS)
    text.value = synced.value
    error.value = null
  },
)

const sliderMin = computed(() => (isLog.value ? 0 : props.min))
const sliderMax = computed(() => (isLog.value ? logStopCount(props.min, props.max) - 1 : props.max))
const sliderStep = computed(() => (isLog.value ? 1 : props.step))
const sliderValue = computed(() =>
  isLog.value
    ? logStopIndex(props.modelValue, props.min, props.max)
    : Math.min(Math.max(props.modelValue, props.min), props.max),
)

function onSlide(event: Event): void {
  const raw = Number((event.target as HTMLInputElement).value)
  // Linear range inputs compute min + n·step in floating point; round away the noise.
  const value = isLog.value ? logStopValue(raw, props.min, props.max) : Number(raw.toFixed(10))
  emit('update:modelValue', value)
}

function commit(): void {
  // Enter or blur on unedited text must not re-commit (and restart training, for example).
  if (text.value === synced.value) return
  const value = parseNumberInput(text.value)
  const reason = rejectReason(value, { min: props.typedMin, max: props.typedMax, positive: isLog.value })
  if (reason !== null || value === null) {
    error.value = reason
    return
  }
  error.value = null
  if (value === props.modelValue) text.value = synced.value
  else emit('update:modelValue', value)
}

function revert(): void {
  if (error.value === null) return
  text.value = synced.value
  error.value = null
}
</script>

<template>
  <div class="nc">
    <label class="nc-label" :for="`${id}-box`">{{ label }}</label>
    <div class="nc-row">
      <input
        class="nc-slider"
        type="range"
        :min="sliderMin"
        :max="sliderMax"
        :step="sliderStep"
        :value="sliderValue"
        :aria-label="`${label} slider`"
        :aria-valuetext="formatControlValue(modelValue)"
        @input="onSlide"
      />
      <input
        :id="`${id}-box`"
        v-model="text"
        class="nc-box"
        type="text"
        inputmode="decimal"
        autocomplete="off"
        spellcheck="false"
        :aria-invalid="error !== null"
        :aria-describedby="error !== null ? `${id}-err` : undefined"
        @change="commit"
        @keydown.enter.prevent="commit"
        @keydown.escape="revert"
      />
    </div>
    <p v-if="error !== null" :id="`${id}-err`" class="nc-error" role="alert">{{ error }}</p>
  </div>
</template>

<style scoped>
.nc { display: flex; flex-direction: column; gap: 0.25rem; min-width: 0; font-size: 0.875rem; color: var(--vp-c-text-2); }
.nc-row { display: flex; align-items: center; gap: 0.5rem; min-width: 0; }
.nc-slider { flex: 1 1 auto; min-width: 0; accent-color: var(--vp-c-brand-1); }
.nc-box {
  flex: 0 0 6.5rem; width: 6.5rem; min-width: 0; padding: 0.25rem 0.4rem;
  border: 1px solid var(--vp-c-divider); border-radius: 6px;
  background: var(--vp-c-bg); color: var(--vp-c-text-1);
  font-family: var(--vp-font-family-mono); font-size: 0.85rem;
}
.nc-box:focus, .nc-slider:focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 1px; }
.nc-box[aria-invalid='true'] { border-color: var(--vp-c-danger-1); }
.nc-error { margin: 0; font-size: 0.8rem; color: var(--vp-c-danger-1); }
</style>
