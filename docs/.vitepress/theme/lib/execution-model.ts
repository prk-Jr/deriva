/**
 * An educational MODEL of how work is divided on a CPU and on a GPU. It
 * contains no timings and predicts no performance: one "round" means only
 * that the model draws those element operations side by side.
 *
 * buildTimeline returns every frame the CPU/GPU Execution Inspector shows.
 * A frame is a list of rows of cells, so the component only has to draw.
 */
export type Operation = 'elementwise' | 'reduction'
export type Device = 'cpu' | 'gpu'
export type CellState = 'empty' | 'idle' | 'ready' | 'active' | 'done'
/**
 * Every cell state, in the order the legend lists them, with a sample text and
 * what tells it apart besides colour.
 */
export const CELL_STATES: readonly { readonly state: CellState; readonly sample: string; readonly label: string }[] = [
  { state: 'active', sample: '3', label: 'active: used in this step (thick border, bold)' },
  { state: 'ready', sample: '3', label: 'ready: holds a value or an element index, not used in this step (thin border)' },
  { state: 'done', sample: '3', label: 'done: already processed (shaded, ✓)' },
  { state: 'idle', sample: 'idle', label: 'idle: a thread with no element (dashed)' },
  { state: 'empty', sample: '', label: 'empty: no value yet, or no longer needed (dashed, blank)' },
]
export type Phase = 'prepare' | 'transfer' | 'compute' | 'combine' | 'done'

export interface Cell {
  readonly text: string
  readonly state: CellState
}
export interface Row {
  readonly label: string
  readonly place: 'host' | 'device' | 'worker'
  readonly cells: readonly Cell[]
}
export interface Frame {
  readonly phase: Phase
  readonly title: string
  readonly detail: string
  readonly rows: readonly Row[]
  /** Input element indices processed in this frame. */
  readonly processed: readonly number[]
}
export interface ModelConfig {
  readonly device: Device
  readonly operation: Operation
  readonly elements: number
  /** CPU threads, or GPU threads per block (a power of two). */
  readonly workers: number
}

/** Contiguous ranges [start, end) whose sizes differ by at most one. */
export function partition(elements: number, workers: number): [number, number][] {
  const base = Math.floor(elements / workers)
  const extra = elements % workers
  let start = 0
  return Array.from({ length: workers }, (_, w): [number, number] => {
    const range: [number, number] = [start, start + base + (w < extra ? 1 : 0)]
    start = range[1]
    return range
  })
}

/** Input values are 1, 2, …, N. The element-wise operation doubles each one. */
export const inputValues = (elements: number): number[] => Array.from({ length: elements }, (_, i) => i + 1)

const show = (values: readonly (number | null)[], active: ReadonlySet<number> = new Set()): Cell[] =>
  values.map((v, i): Cell => ({
    text: v === null ? '' : String(v),
    state: active.has(i) ? 'active' : v === null ? 'empty' : 'ready',
  }))

function cpuTimeline(c: ModelConfig): Frame[] {
  const input = inputValues(c.elements)
  const ranges = partition(c.elements, c.workers)
  const out: (number | null)[] = input.map(() => null)
  const partial = ranges.map(() => 0)
  const reduce = c.operation === 'reduction'
  const frames: Frame[] = []
  let result: number | null = null
  const rows = (processed: ReadonlySet<number>, finished: number): Row[] => [
    { label: 'Memory: input', place: 'host', cells: show(input, processed) },
    ...ranges.map(([s, e], w): Row => ({
      label: reduce ? `Thread ${w} (partial sum ${partial[w]})` : `Thread ${w}`,
      place: 'worker',
      cells: s === e
        ? [{ text: 'idle', state: 'idle' }]
        : Array.from({ length: e - s }, (_, k): Cell => ({
            text: `[${s + k}]`,
            state: processed.has(s + k) ? 'active' : k < finished ? 'done' : 'ready',
          })),
    })),
    reduce
      ? { label: 'Memory: result', place: 'host', cells: show([result]) }
      : { label: 'Memory: output', place: 'host', cells: show(out, processed) },
  ]
  const none = new Set<number>()
  frames.push({
    phase: 'prepare', title: 'Partition the index range', processed: [], rows: rows(none, 0),
    detail: `${c.elements} elements are split into contiguous chunks, one per thread. Chunk sizes differ by at most one. All threads share the same memory, so nothing is copied.`,
  })
  const longest = Math.max(...ranges.map(([s, e]) => e - s))
  for (let k = 0; k < longest; k += 1) {
    const active = ranges.flatMap(([s, e]) => (s + k < e ? [s + k] : []))
    ranges.forEach(([s, e], w) => {
      if (s + k < e) {
        if (reduce) partial[w] += input[s + k]
        else out[s + k] = input[s + k] * 2
      }
    })
    frames.push({
      phase: 'compute', title: `Round ${k + 1} of ${longest}`, processed: active, rows: rows(new Set(active), k),
      detail: reduce
        ? 'Each thread adds its next element to its own partial sum. No partial sum is shared, so no lock is needed.'
        : 'Each thread doubles its next element. No two threads write the same output element, so no lock is needed. Real threads do not advance in lockstep.',
    })
  }
  if (reduce) {
    let total = 0
    partial.forEach((p, w) => {
      total += p
      result = total
      frames.push({
        phase: 'combine', title: `Combine partial sum ${w}`, processed: [], rows: rows(none, c.elements),
        detail: `After every thread has finished, one thread adds the partial sums: ${total - p} + ${p} = ${total}.`,
      })
    })
  }
  frames.push({
    phase: 'done', title: 'Finished', processed: [], rows: rows(none, c.elements),
    detail: reduce ? `The sum is ${String(result)}.` : 'Every output element has been written exactly once.',
  })
  return frames
}

/**
 * What the launch frame says about threads with no element. An element-wise
 * kernel lets them skip all work; a reduction keeps them participating,
 * because every thread of a block must reach each barrier.
 */
export function launchTail(c: Pick<ModelConfig, 'operation' | 'elements' | 'workers'>, blocks: number): string {
  const spare = blocks * c.workers - c.elements
  if (spare === 0) return 'Here every thread has an element.'
  const who = `Threads whose index is ${c.elements} or more`
  return c.operation === 'reduction'
    ? `${who} have no element, but they still take part: they load 0, the identity of +, and reach every barrier.`
    : `${who} must skip reading and writing.`
}

function gpuTimeline(c: ModelConfig): Frame[] {
  const input = inputValues(c.elements)
  const blocks = Math.ceil(c.elements / c.workers)
  const reduce = c.operation === 'reduction'
  const device: (number | null)[] = input.map(() => null)
  const out: (number | null)[] = Array.from({ length: reduce ? blocks : c.elements }, () => null)
  const host: (number | null)[] = out.map(() => null)
  const shared: (number | null)[][] = Array.from({ length: blocks }, () => Array.from({ length: c.workers }, () => null))
  let result: number | null = null
  const frames: Frame[] = []
  const add = (
    phase: Phase, title: string, detail: string,
    mark: { input?: boolean; device?: boolean; out?: boolean; host?: boolean; worker?: (b: number, t: number) => CellState } = {},
    processed: readonly number[] = [],
  ): void => {
    const all = (on: boolean | undefined, values: readonly unknown[]): Set<number> => new Set(on ? values.map((_, i) => i) : [])
    frames.push({
      phase, title, detail, processed,
      rows: [
        { label: 'Host memory: input', place: 'host', cells: show(input, all(mark.input, input)) },
        { label: 'Device memory: input', place: 'device', cells: show(device, all(mark.device, device)) },
        ...shared.map((block, b): Row => ({
          label: reduce ? `Block ${b}: shared memory` : `Block ${b}: threads`,
          place: 'worker',
          cells: block.map((v, t): Cell => {
            const i = b * c.workers + t
            // In a reduction every thread takes part, so none is drawn idle; a
            // shared-memory slot with no value yet (or no longer) is empty.
            const state = mark.worker?.(b, t) ?? (reduce ? (v === null ? 'empty' : 'ready') : i >= c.elements ? 'idle' : 'ready')
            return { text: reduce ? (v === null ? '' : String(v)) : i < c.elements ? `[${i}]` : 'idle', state }
          }),
        })),
        { label: reduce ? 'Device memory: block sums' : 'Device memory: output', place: 'device', cells: show(out, all(mark.out, out)) },
        { label: reduce ? 'Host memory: block sums' : 'Host memory: output', place: 'host', cells: show(host, all(mark.host, host)) },
        ...(reduce ? [{ label: 'Host memory: result', place: 'host' as const, cells: show([result]) }] : []),
      ],
    })
  }
  const exists = (b: number, t: number): boolean => b * c.workers + t < c.elements
  const everyInput = input.map((_, i) => i)
  const run = (b: number, t: number): CellState => (exists(b, t) ? 'active' : 'idle')

  add('prepare', 'Data starts in host memory', 'The model assumes a GPU with its own memory. Device memory is allocated but holds no data yet.')
  input.forEach((v, i) => { device[i] = v })
  add('transfer', 'Copy the input to device memory', 'Host to device transfer. The kernel can read only device memory.', { input: true, device: true })
  add('prepare', `Launch the kernel: ${blocks} block${blocks === 1 ? '' : 's'} of ${c.workers} threads`,
    `Number of blocks = ceil(${c.elements} / ${c.workers}) = ${blocks}. Each thread computes its element index as block × ${c.workers} + thread. ${launchTail(c, blocks)}`)
  if (!reduce) {
    input.forEach((v, i) => { out[i] = v * 2 })
    add('compute', 'Every thread doubles one element',
      'The model draws all blocks together. A real GPU schedules blocks onto its compute units as they become free, in no promised order.',
      { device: true, out: true, worker: run }, everyInput)
  } else {
    // Threads past the end of the input contribute the identity of +, 0.
    shared.forEach((block, b) => block.forEach((_, t) => { block[t] = exists(b, t) ? input[b * c.workers + t] : 0 }))
    add('compute', 'Load one element per thread into shared memory',
      'Each block has its own shared memory. Threads past the end of the input store 0, which does not change a sum, so every thread is active.',
      { device: true, worker: () => 'active' }, everyInput)
    for (let stride = c.workers / 2; stride >= 1; stride /= 2) {
      for (const block of shared) {
        for (let t = 0; t < stride; t += 1) block[t] = (block[t] ?? 0) + (block[t + stride] ?? 0)
        for (let t = stride; t < stride * 2; t += 1) block[t] = null
      }
      add('compute', `Tree step: stride ${stride}`,
        `${stride === 1 ? 'Thread 0' : `Threads 0 to ${stride - 1}`} of each block add${stride === 1 ? 's' : ''} the value ${stride} place${stride === 1 ? '' : 's'} to the right. A barrier then makes every thread in the block wait, so no one reads a value before it is written.`,
        { worker: (_b, t) => (t < stride ? 'active' : 'empty') })
    }
    shared.forEach((block, b) => { out[b] = block[0] })
    add('compute', 'Each block writes its sum to device memory', 'Thread 0 of each block holds the sum of that block.',
      { out: true, worker: (_b, t) => (t === 0 ? 'active' : 'empty') })
  }
  out.forEach((v, i) => { host[i] = v })
  add('transfer', reduce ? 'Copy the block sums to host memory' : 'Copy the output to host memory',
    'Device to host transfer. The program can read the values only after this copy.', { out: true, host: true })
  if (reduce) {
    result = out.reduce<number>((s, v) => s + (v ?? 0), 0)
    add('combine', 'The host adds the block sums', `${out.join(' + ')} = ${result}. With many blocks, a second kernel would usually do this step instead.`, { host: true })
  }
  add('done', 'Finished', reduce ? `The sum is ${String(result)}.` : 'Every output element has been written exactly once.')
  return frames
}

export function buildTimeline(config: ModelConfig): Frame[] {
  const { elements, workers, device } = config
  if (!Number.isInteger(elements) || elements < 1) throw new RangeError('elements must be a positive integer')
  if (!Number.isInteger(workers) || workers < 1) throw new RangeError('workers must be a positive integer')
  if (device === 'gpu' && !Number.isInteger(Math.log2(workers))) throw new RangeError('the block size must be a power of two')
  return device === 'cpu' ? cpuTimeline(config) : gpuTimeline(config)
}
