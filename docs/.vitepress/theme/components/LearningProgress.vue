<script setup lang="ts">
/**
 * The learner's progress, computed from the curriculum and the items they
 * have marked complete in this browser. It shows counts and lists, never
 * percentages: an item is complete only when the learner says so.
 */
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { withBase } from 'vitepress'
import { parts, partItems, trackables, type Kind } from '../../curriculum'
import { PROGRESS_EVENT, loadCompleted, parseProgressImport, saveCompleted, setCompleted } from '../progress'

const completed = ref<Set<string>>(new Set())
const loaded = ref(false)
const refresh = (): void => {
  completed.value = loadCompleted()
  loaded.value = true
}
onMounted(() => {
  refresh()
  window.addEventListener(PROGRESS_EVENT, refresh)
  window.addEventListener('storage', refresh)
})
onUnmounted(() => {
  window.removeEventListener(PROGRESS_EVENT, refresh)
  window.removeEventListener('storage', refresh)
})

const all = trackables()
const isDone = (link?: string): boolean => !!link && completed.value.has(link)

const kinds: { kind: Kind; label: string }[] = [
  { kind: 'theory', label: 'Theory lessons' },
  { kind: 'implementation', label: 'Implementation lessons' },
  { kind: 'exercises', label: 'Exercise sets' },
  { kind: 'experiments', label: 'Experiment sets' },
  { kind: 'checkpoint', label: 'Part checkpoints' },
  { kind: 'research', label: 'Research items' },
]

/** Completed / available-but-not-completed / upcoming, per kind, across the course. */
const byKind = computed(() =>
  kinds.map(({ kind, label }) => {
    const items = parts.flatMap((p) => partItems(p)).filter((i) => i.kind === kind)
    const done = items.filter((i) => isDone(i.link)).length
    const available = items.filter((i) => i.link && !isDone(i.link)).length
    return { label, done, available, upcoming: items.length - done - available }
  }),
)

/** The next item to study in a track: the first available one not yet completed. */
function nextOf(kind: Kind) {
  return all.find((t) => t.kind === kind && !isDone(t.link))
}
const nextTheory = computed(() => nextOf('theory'))
const nextImplementation = computed(() => nextOf('implementation'))

/** The current milestone: the first part with available work not yet completed. */
const currentPart = computed(() => parts.find((p) => all.some((t) => t.part === p.id && !isDone(t.link))))

const perPart = computed(() =>
  parts
    .map((part) => {
      const items = partItems(part)
      const cell = (kind: Kind) => {
        const of = items.filter((i) => i.kind === kind)
        return {
          done: of.filter((i) => isDone(i.link)).length,
          written: of.filter((i) => i.link).length,
          total: of.length,
        }
      }
      const cp = part.checkpoint
      return {
        part,
        theory: cell('theory'),
        implementation: cell('implementation'),
        practice: (() => {
          const of = items.filter((i) => i.kind === 'exercises' || i.kind === 'experiments' || i.kind === 'research')
          return { done: of.filter((i) => isDone(i.link)).length, written: of.filter((i) => i.link).length, total: of.length }
        })(),
        checkpoint: !cp ? '—' : isDone(cp.link) ? 'Completed' : cp.link ? 'Available' : 'Upcoming',
      }
    }),
)

const completedItems = computed(() => all.filter((t) => isDone(t.link)))
const completedExperiments = computed(() => completedItems.value.filter((t) => t.kind === 'experiments'))
const importInput = ref<HTMLInputElement | null>(null)
const transferStatus = ref('')

function downloadProgress(): void {
  const paths = completedItems.value.map((item) => item.link).sort()
  const file = new Blob([`${JSON.stringify(paths, null, 2)}\n`], { type: 'application/json' })
  const url = URL.createObjectURL(file)
  const link = document.createElement('a')
  link.href = url
  link.download = 'deriva-progress.json'
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 0)
}

async function importProgress(event: Event): Promise<void> {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return
  input.value = ''

  let imported: Set<string> | null
  try {
    imported = parseProgressImport(await file.text())
  } catch {
    transferStatus.value = 'Could not read the selected file.'
    return
  }
  if (!imported) {
    transferStatus.value = 'Choose a JSON list containing only available lesson paths from this course.'
    return
  }
  const merged = new Set([...loadCompleted(), ...imported])
  transferStatus.value = saveCompleted(merged) ? 'Progress imported.' : 'Could not save progress in this browser.'
}

function clearAll(): void {
  if (!window.confirm('Clear every completion mark saved in this browser?')) return
  for (const t of all) setCompleted(t.link, false)
}
</script>

<template>
  <div class="progress">
    <p v-if="!loaded" class="progress-note">Loading your progress from this browser…</p>

    <section class="progress-milestone">
      <h2 id="current-milestone">Current learning milestone</h2>
      <p v-if="currentPart">
        <strong>Part {{ currentPart.id }} · {{ currentPart.title }}</strong>
        <span class="progress-muted"> (Release {{ currentPart.release }})</span>
      </p>
      <p v-else>You have completed everything written so far. New lessons will appear here as they are published.</p>
      <div class="progress-next">
        <div>
          <h3>Next theory lesson</h3>
          <a v-if="nextTheory" :href="withBase(nextTheory.link)">{{ nextTheory.title }}</a>
          <span v-else class="progress-muted">All available theory lessons completed.</span>
        </div>
        <div>
          <h3>Next implementation lesson</h3>
          <a v-if="nextImplementation" :href="withBase(nextImplementation.link)">{{ nextImplementation.title }}</a>
          <span v-else class="progress-muted">All available implementation lessons completed.</span>
        </div>
      </div>
      <p class="progress-note">
        Theory and implementation are tracked independently: you can complete a theory lesson
        before, after or without its implementation companion.
      </p>
    </section>

    <h2 id="overview">Whole course</h2>
    <table tabindex="0" aria-label="Whole-course progress">
      <thead>
        <tr><th>Kind</th><th>Completed</th><th>Available</th><th>Upcoming</th></tr>
      </thead>
      <tbody>
        <tr v-for="row in byKind" :key="row.label">
          <th scope="row">{{ row.label }}</th>
          <td>{{ row.done }}</td>
          <td>{{ row.available }}</td>
          <td>{{ row.upcoming }}</td>
        </tr>
      </tbody>
    </table>
    <p class="progress-note">
      <em>Available</em> counts items written but not yet marked complete. <em>Upcoming</em> items
      are planned and not written yet.
    </p>

    <h2 id="by-part">By part</h2>
    <p class="progress-note">Each cell shows <em>completed / written / planned</em>.</p>
    <div class="progress-scroll">
      <!-- VitePress tables scroll themselves, so the table takes keyboard focus. -->
      <table tabindex="0" aria-label="Progress by part (scrolls sideways on narrow screens)">
        <thead>
          <tr><th>Part</th><th>Theory</th><th>Implementation</th><th>Practice / Research</th><th>Checkpoint</th></tr>
        </thead>
        <tbody>
          <tr v-for="row in perPart" :key="row.part.id">
            <th scope="row">{{ row.part.id }} · {{ row.part.title }}</th>
            <td>{{ row.theory.done }} / {{ row.theory.written }} / {{ row.theory.total }}</td>
            <td>{{ row.implementation.done }} / {{ row.implementation.written }} / {{ row.implementation.total }}</td>
            <td>{{ row.practice.done }} / {{ row.practice.written }} / {{ row.practice.total }}</td>
            <td :class="`cp-${row.checkpoint.toLowerCase()}`">{{ row.checkpoint }}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <h2 id="completed-experiments">Completed experiments</h2>
    <ul v-if="completedExperiments.length">
      <li v-for="t in completedExperiments" :key="t.link">
        <a :href="withBase(t.link)">{{ t.title }}</a> <span class="progress-muted">(Part {{ t.part }})</span>
      </li>
    </ul>
    <p v-else class="progress-muted">None marked yet. Record what you found in the <a :href="withBase('/research-notes/')">research journal</a>.</p>

    <h2 id="completed-items">Everything you have completed</h2>
    <ul v-if="completedItems.length">
      <li v-for="t in completedItems" :key="t.link">
        <a :href="withBase(t.link)">{{ t.title }}</a>
        <span class="progress-muted"> · Part {{ t.part }} · {{ t.kind }}</span>
      </li>
    </ul>
    <p v-else class="progress-muted">Nothing marked complete yet. Use the <strong>Mark complete</strong> checkbox at the end of a lesson.</p>

    <div v-if="loaded" class="progress-actions">
      <button type="button" @click="downloadProgress">Download progress</button>
      <button type="button" @click="importInput?.click()">Import progress</button>
      <input ref="importInput" type="file" accept=".json,application/json" hidden @change="importProgress" />
      <button v-if="completedItems.length" type="button" class="progress-reset" @click="clearAll">Clear all completion marks</button>
    </div>
    <p v-if="loaded" class="progress-note" role="status">{{ transferStatus }}</p>
  </div>
</template>

<style scoped>
.progress-milestone {
  padding: 1rem 1.25rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  background: var(--vp-c-bg-soft);
}
.progress-milestone h2 {
  margin-top: 0;
  padding-top: 0;
  border-top: none;
}
.progress-next {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 0.5rem 1.5rem;
}
.progress-next h3 {
  margin: 0.5rem 0 0.2rem;
  font-size: 0.8rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--vp-c-text-2);
  font-family: var(--vp-font-family-base);
}
.progress-muted {
  color: var(--vp-c-text-2);
}
.progress-note {
  font-size: 0.875rem;
  color: var(--vp-c-text-2);
}
.progress-scroll {
  overflow-x: auto;
}
.progress-scroll td {
  white-space: nowrap;
}
.cp-completed {
  color: var(--deriva-completed);
  font-weight: 600;
}
.cp-available {
  color: var(--vp-c-brand-1);
}
.cp-upcoming {
  color: var(--vp-c-text-2);
}
.progress-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin: 1rem 0;
}
.progress-actions button {
  padding: 0.35rem 0.8rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: 6px;
  font-size: 0.85rem;
  color: var(--vp-c-text-2);
}
.progress-actions button:hover {
  border-color: var(--vp-c-brand-1);
  color: var(--vp-c-brand-1);
}
.progress-actions .progress-reset:hover {
  border-color: var(--vp-c-danger-1);
  color: var(--vp-c-danger-1);
}
</style>
