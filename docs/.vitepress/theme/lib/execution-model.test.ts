/** Tests for the CPU/GPU execution model. */
import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { CELL_STATES, buildTimeline, launchTail, partition, type Frame, type ModelConfig } from './execution-model.ts'

const texts = (frame: Frame, label: RegExp): string[] =>
  (frame.rows.find((r) => label.test(r.label))?.cells ?? []).map((c) => c.text)
const last = (frames: Frame[]): Frame => frames[frames.length - 1]

describe('partition', () => {
  it('covers the range once with sizes differing by at most one', () => {
    for (let n = 1; n <= 30; n += 1) {
      for (let w = 1; w <= 8; w += 1) {
        const ranges = partition(n, w)
        assert.deepEqual(ranges.flatMap(([s, e]) => Array.from({ length: e - s }, (_, k) => s + k)), Array.from({ length: n }, (_, i) => i))
        const sizes = ranges.map(([s, e]) => e - s)
        assert.ok(Math.max(...sizes) - Math.min(...sizes) <= 1)
      }
    }
  })
  it('gives the first chunks the extra elements', () => {
    assert.deepEqual(partition(10, 4), [[0, 3], [3, 6], [6, 8], [8, 10]])
  })
})

describe('timelines', () => {
  it('process every element exactly once and end with the right result', () => {
    for (const device of ['cpu', 'gpu'] as const) {
      for (const operation of ['elementwise', 'reduction'] as const) {
        for (const elements of [1, 8, 10, 16]) {
          for (const workers of [1, 2, 4, 8]) {
            const c: ModelConfig = { device, operation, elements, workers }
            const frames = buildTimeline(c)
            const name = JSON.stringify(c)
            assert.deepEqual(frames.flatMap((f) => f.processed).sort((a, b) => a - b), Array.from({ length: elements }, (_, i) => i), name)
            const expected = operation === 'reduction'
              ? [String((elements * (elements + 1)) / 2)]
              : Array.from({ length: elements }, (_, i) => String(2 * (i + 1)))
            const label = operation === 'reduction' ? /result$/ : device === 'cpu' ? /Memory: output/ : /Host memory: output/
            assert.deepEqual(texts(last(frames), label), expected, name)
          }
        }
      }
    }
  })

  it('only the GPU model has transfers, one in each direction', () => {
    const count = (device: 'cpu' | 'gpu'): number =>
      buildTimeline({ device, operation: 'elementwise', elements: 10, workers: 4 }).filter((f) => f.phase === 'transfer').length
    assert.equal(count('cpu'), 0)
    assert.equal(count('gpu'), 2)
  })

  it('a block of 8 sums with 3 tree steps and spare threads load 0 instead of idling', () => {
    const frames = buildTimeline({ device: 'gpu', operation: 'reduction', elements: 10, workers: 8 })
    const steps = frames.filter((f) => f.title.startsWith('Tree step'))
    assert.deepEqual(steps.map((f) => f.title), ['Tree step: stride 4', 'Tree step: stride 2', 'Tree step: stride 1'])
    assert.deepEqual(texts(steps[0], /^Block 0/), ['6', '8', '10', '12', '', '', '', ''])
    const load = frames.find((f) => f.title.startsWith('Load')) as Frame
    const loaded = load.rows.filter((r) => r.place === 'worker').flatMap((r) => r.cells)
    assert.equal(loaded.length, 16)
    assert.ok(loaded.every((c) => c.state === 'active'))
    assert.deepEqual(texts(load, /^Block 1/), ['9', '10', '0', '0', '0', '0', '0', '0'])
    const states = (f: Frame): string[] => f.rows.filter((r) => r.place === 'worker').flatMap((r) => r.cells.map((c) => c.state))
    assert.ok(frames.every((f) => !states(f).includes('idle')), 'no reduction frame draws a thread idle')
    assert.deepEqual(texts(last(frames), /Host memory: block sums/), ['36', '19'])
  })

  it('the launch frame tells element-wise tail threads to skip and reduction tail threads to load 0', () => {
    const launch = (operation: 'elementwise' | 'reduction', elements: number): string =>
      (buildTimeline({ device: 'gpu', operation, elements, workers: 8 }).find((f) => f.title.startsWith('Launch')) as Frame).detail
    assert.match(launch('elementwise', 10), /index is 10 or more must skip reading and writing/)
    assert.doesNotMatch(launch('reduction', 10), /skip|no work/)
    assert.match(launch('reduction', 10), /load 0, the identity of \+, and reach every barrier/)
    assert.match(launch('reduction', 16), /every thread has an element/)
    assert.equal(launchTail({ operation: 'elementwise', elements: 1, workers: 1 }, 1), 'Here every thread has an element.')
  })

  it('element-wise tail threads stay idle while they compute', () => {
    const frames = buildTimeline({ device: 'gpu', operation: 'elementwise', elements: 10, workers: 8 })
    const compute = frames.find((f) => f.phase === 'compute') as Frame
    const block1 = compute.rows.find((r) => /^Block 1/.test(r.label))?.cells ?? []
    assert.deepEqual(block1.map((c) => c.state), ['active', 'active', 'idle', 'idle', 'idle', 'idle', 'idle', 'idle'])
  })

  it('earlier frames are not changed by later ones', () => {
    const frames = buildTimeline({ device: 'gpu', operation: 'elementwise', elements: 4, workers: 2 })
    assert.deepEqual(texts(frames[0], /Device memory: input/), ['', '', '', ''])
    assert.deepEqual(texts(frames[1], /Device memory: input/), ['1', '2', '3', '4'])
  })

  it('rejects impossible configurations', () => {
    const bad = (c: Partial<ModelConfig>): void => {
      assert.throws(() => buildTimeline({ device: 'gpu', operation: 'reduction', elements: 8, workers: 4, ...c }), RangeError)
    }
    bad({ workers: 3 })
    bad({ workers: 0 })
    bad({ elements: 0 })
    bad({ elements: 1.5 })
  })
})

describe('legend', () => {
  it('lists every cell state the figure can show, once', () => {
    const seen = new Set<string>()
    for (const device of ['cpu', 'gpu'] as const) {
      for (const operation of ['elementwise', 'reduction'] as const) {
        for (let elements = 1; elements <= 16; elements += 1) {
          for (const workers of [1, 2, 4, 8]) {
            for (const frame of buildTimeline({ device, operation, elements, workers })) {
              for (const row of frame.rows) {
                for (const cell of row.cells) {
                  seen.add(cell.state)
                  // The legend says a blank cell is empty, and an empty cell is blank.
                  assert.equal(cell.text === '', cell.state === 'empty', `${device} ${operation} ${elements}/${workers} ${frame.title}: ${row.label} "${cell.text}" is ${cell.state}`)
                }
              }
            }
          }
        }
      }
    }
    const listed = CELL_STATES.map((s) => s.state)
    assert.equal(new Set(listed).size, listed.length)
    assert.deepEqual([...seen].sort(), [...listed].sort())
  })
})
