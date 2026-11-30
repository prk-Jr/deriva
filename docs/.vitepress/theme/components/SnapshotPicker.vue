<script setup lang="ts">
/** Example selector and file input shared by the two graph instruments. */
import { SNAPSHOT_EXAMPLES } from '../lib/graph-snapshot.ts'

defineProps<{ example: string; errors: string[] }>()
const emit = defineEmits<{ 'update:example': [file: string]; file: [event: Event] }>()
function choose(event: Event): void {
  emit('update:example', (event.target as HTMLSelectElement).value)
}
</script>

<template>
  <div class="lab-controls">
    <label class="lab-field">
      <span>Predefined example</span>
      <select :value="example" @change="choose">
        <option v-if="example === ''" value="" disabled>(your file)</option>
        <option v-for="e in SNAPSHOT_EXAMPLES" :key="e.file" :value="e.file">{{ e.title }}</option>
      </select>
    </label>
    <label class="lab-field">
      <span>Or open a snapshot file (stays in your browser)</span>
      <input type="file" accept=".json,application/json" @change="emit('file', $event)" />
    </label>
  </div>
  <div v-if="errors.length" class="lab-panel lab-error" role="alert">
    <p>This snapshot was not shown:</p>
    <ul><li v-for="e in errors" :key="e">{{ e }}</li></ul>
  </div>
</template>
