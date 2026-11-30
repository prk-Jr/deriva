<script setup lang="ts">
/** A tensor drawn as one grid per leading index. Cells hold the stored value. */
import { computed } from 'vue'
import { elementCount, indices, offsetOf, type View } from '../lib/tensor.ts'

const props = defineProps<{ view: View; label: string; marked: number | null }>()
const emit = defineEmits<{ pick: [offset: number, index: number[]] }>()
const columns = computed(() => props.view.shape[props.view.shape.length - 1] ?? 1)
const blocks = computed(() => {
  const all = indices(props.view.shape)
  const size = elementCount(props.view.shape.slice(-2))
  return Array.from({ length: all.length / size }, (_, b) => all.slice(b * size, (b + 1) * size))
})
</script>

<template>
  <div class="lab-scroll">
    <div v-for="(block, b) in blocks" :key="b" class="tg-block">
      <div v-if="view.shape.length > 2" class="tg-name">[{{ b }}, :, :]</div>
      <div class="tg-grid" :style="{ gridTemplateColumns: `repeat(${columns}, 2.3rem)` }" role="group" :aria-label="label">
        <button
          v-for="index in block" :key="index.join()" type="button" class="tg-cell"
          :class="{ 'tg-on': marked === offsetOf(view, index) }" :aria-label="`index [${index.join(', ')}], memory ${offsetOf(view, index)}`"
          @click="emit('pick', offsetOf(view, index), index)" @focus="emit('pick', offsetOf(view, index), index)" @mouseenter="emit('pick', offsetOf(view, index), index)"
        >{{ offsetOf(view, index) }}</button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.tg-block { margin: 0.25rem 0 0.5rem; padding: 3px; }
.tg-name { font-family: var(--vp-font-family-mono); color: var(--vp-c-text-2); }
.tg-grid { display: grid; gap: 2px; width: max-content; }
.tg-cell { height: 2.1rem; border: 1px solid var(--vp-c-divider); border-radius: 4px; background: var(--vp-c-bg); font-family: var(--vp-font-family-mono); color: var(--vp-c-text-1); }
.tg-on { border: 2px solid var(--deriva-viz-point); background: var(--vp-c-brand-soft); font-weight: 700; }
</style>
