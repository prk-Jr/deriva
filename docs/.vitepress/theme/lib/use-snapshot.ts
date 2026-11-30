/** Loads a predefined or learner-supplied graph snapshot in the browser. */
import { withBase } from 'vitepress'
import { onMounted, ref, shallowRef, watch, type Ref, type ShallowRef } from 'vue'
import { SNAPSHOT_EXAMPLES, checkConsistency, parseSnapshot, type Snapshot } from './graph-snapshot.ts'

export interface SnapshotLoader {
  readonly example: Ref<string>
  readonly snapshot: ShallowRef<Snapshot | null>
  readonly errors: Ref<string[]>
  openFile: (event: Event) => Promise<void>
}

export function useSnapshot(): SnapshotLoader {
  const example = ref(SNAPSHOT_EXAMPLES[0].file)
  const snapshot = shallowRef<Snapshot | null>(null)
  const errors = ref<string[]>([])
  // Only the most recent request may set the result.
  let request = 0

  async function load(text: () => Promise<string>): Promise<void> {
    const id = (request += 1)
    let found: string[] = []
    let next: Snapshot | null = null
    try {
      const result = parseSnapshot(JSON.parse(await text()) as unknown)
      if (result.ok) {
        found = checkConsistency(result.snapshot)
        if (found.length === 0) next = result.snapshot
      } else found = [...result.errors]
    } catch (error: unknown) {
      found = [error instanceof Error ? error.message : 'the snapshot could not be read']
    }
    if (id !== request) return
    snapshot.value = next
    errors.value = found
  }

  const loadExample = (file: string): Promise<void> =>
    load(async () => {
      const response = await fetch(withBase(`/snapshots/${file}`))
      if (!response.ok) throw new Error(`could not load ${file} (HTTP ${response.status})`)
      return response.text()
    })

  onMounted(() => {
    void loadExample(example.value)
  })
  watch(example, (file) => {
    if (file !== '') void loadExample(file)
  })

  async function openFile(event: Event): Promise<void> {
    const input = event.target as HTMLInputElement
    const file = input.files?.[0]
    if (!file) return
    example.value = ''
    await load(() => file.text())
    input.value = ''
  }
  return { example, snapshot, errors, openFile }
}
