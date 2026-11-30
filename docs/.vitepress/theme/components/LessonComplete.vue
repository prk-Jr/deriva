<script setup lang="ts">
/**
 * "Mark complete" checkbox shown at the end of every trackable page.
 * Only the learner sets it; see theme/progress.ts.
 */
import { onMounted, ref } from 'vue'
import { loadCompleted, setCompleted } from '../progress'

const props = defineProps<{ path: string }>()
const completed = ref(false)
const ready = ref(false)

onMounted(() => {
  completed.value = loadCompleted().has(props.path)
  ready.value = true
})

function toggle(event: Event): void {
  const checked = (event.target as HTMLInputElement).checked
  completed.value = checked
  setCompleted(props.path, checked)
}
</script>

<template>
  <section class="lesson-complete" aria-label="Lesson progress">
    <label>
      <input type="checkbox" :checked="completed" :disabled="!ready" @change="toggle" />
      <span>
        <strong>Mark complete</strong>
        <span class="hint">
          Tick this once you have met the completion criteria above. It adds a ✓ to the
          sidebar, the roadmap and your Learning Progress page. Saved only in this browser.
        </span>
      </span>
    </label>
  </section>
</template>

<style scoped>
.lesson-complete {
  margin: 2.5rem 0 1rem;
  padding: 1rem 1.1rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: 10px;
  background: var(--vp-c-bg-soft);
}
label {
  display: flex;
  gap: 0.75rem;
  align-items: flex-start;
  cursor: pointer;
}
input {
  margin-top: 0.3rem;
  width: 1.1rem;
  height: 1.1rem;
  accent-color: var(--deriva-completed);
  flex-shrink: 0;
}
.hint {
  display: block;
  margin-top: 0.2rem;
  font-size: 0.85rem;
  color: var(--vp-c-text-2);
}
</style>
