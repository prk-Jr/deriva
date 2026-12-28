/**
 * Tests for the Convolution Explorer arithmetic.
 *
 * Fixtures marked "printed by" come from running the course's own Rust
 * examples in `deriva/crates/deriva-vision/examples/` with
 * `cargo run -p deriva-vision --example <name>`.
 */
import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  allFinite, averagePool, columnOf, crossCorrelate, drawShape, geometry, inputRange, MAX_WEIGHT, outputSize, receptiveField,
  render, selectionColumns, selectionMatrix, source, terms, uncovered, vecMat, weightProblem, type Geometry, type Grid,
} from './convolution.ts'
import type { Result } from './tensor.ts'

function value<T>(r: Result<T>): T {
  assert.ok(r.ok, r.ok ? '' : r.error)
  return r.value
}
function error(r: Result<unknown>): string {
  assert.equal(r.ok, false, 'expected an error')
  return r.ok ? '' : r.error
}
const ramp = (h: number, w: number): number[][] => Array.from({ length: h }, (_, y) => Array.from({ length: w }, (_, x) => y * w + x + 1))
const reshape = (xs: readonly number[], columns: number): number[][] =>
  Array.from({ length: xs.length / columns }, (_, r) => xs.slice(r * columns, (r + 1) * columns))

describe('output size', () => {
  it('matches the table printed by vision_patches', () => {
    // Printed by vision_patches: height width size step padding -> output.
    const table: [number, number, number, number, number, string][] = [
      [4, 4, 3, 1, 0, '2x2'],
      [4, 4, 3, 1, 1, '4x4'],
      [7, 6, 3, 2, 1, '4x3'],
      [8, 8, 2, 2, 0, '4x4'],
    ]
    for (const [h, w, k, s, p, printed] of table) {
      const g = value(geometry(h, w, k, s, p))
      assert.equal(`${g.outHeight}x${g.outWidth}`, printed)
    }
  })
  it('keeps the 8 × 8 image the same size with padding 1', () => {
    assert.equal(value(outputSize(8, 3, 1, 1)), 8)
    assert.equal(value(outputSize(8, 3, 1, 0)), 6)
    assert.equal(value(outputSize(8, 3, 2, 0)), 3)
  })
  it('rejects impossible sizes with clear errors', () => {
    assert.match(error(outputSize(4, 3, 0, 0)), /step must be a whole number of at least 1/)
    assert.match(error(outputSize(0, 3, 1, 0)), /length/)
    assert.match(error(outputSize(4, 2.5, 1, 0)), /window size/)
    assert.match(error(outputSize(4, 3, 1, -1)), /padding/)
    assert.match(error(outputSize(4, 3, 1, Number.NaN)), /padding/)
    assert.match(error(outputSize(2, 5, 1, 1)), /does not fit in 4 padded pixels/)
    assert.equal(value(outputSize(2, 3, 1, 1)), 2)
  })
  it('lists the trailing pixels no window covers', () => {
    // Theory 02 §6: N = 6, k = 3, s = 2, p = 0 covers columns 0 to 4.
    assert.deepEqual(uncovered(6, 3, 2, 0), [5])
    assert.deepEqual(uncovered(8, 3, 2, 0), [7])
    assert.deepEqual(uncovered(8, 3, 1, 0), [])
    // The leftover column of 7 × 6, k 3, s 2, p 1 is padding, not a pixel.
    assert.deepEqual(uncovered(6, 3, 2, 1), [])
    assert.deepEqual(uncovered(8, 3, 3, 0), [6, 7])
  })
})

describe('window sources', () => {
  it('skip the padding, as the crate test sources_skip_the_padding', () => {
    const w = value(geometry(4, 4, 3, 1, 1))
    assert.equal(source(w, 0, 0, 0, 0), null)
    assert.deepEqual(source(w, 0, 0, 1, 1), [0, 0])
    assert.deepEqual(source(w, 3, 3, 1, 1), [3, 3])
    assert.equal(source(w, 3, 3, 2, 1), null)
    assert.deepEqual(source(value(geometry(5, 5, 2, 2, 0)), 1, 2, 1, 0), [3, 4])
  })
})

describe('cross-correlation', () => {
  // vision_conv: dark left, bright right, and the filter [-1, 0, 1] in every row.
  const edge = Array.from({ length: 5 }, () => [0, 0, 1, 1, 1])
  const vertical = Array.from({ length: 3 }, () => [-1, 0, 1])

  it('gives the feature map printed by vision_conv', () => {
    // Printed by vision_conv: output [[3, 3, 0], [3, 3, 0], [3, 3, 0]].
    assert.deepEqual(value(crossCorrelate(edge, vertical, 1, 0)), [[3, 3, 0], [3, 3, 0], [3, 3, 0]])
  })
  it('shows the products of one position, row by row', () => {
    const g = value(geometry(5, 5, 3, 1, 0))
    const t = terms(edge, vertical, g, 0, 0)
    assert.deepEqual(t.map((x) => x.product), [0, 0, 1, 0, 0, 1, 0, 0, 1])
    assert.ok(t.every((x) => !Object.is(x.product, -0)), 'no negative zero')
    assert.deepEqual(t[4], { dy: 1, dx: 1, at: [1, 1], pixel: 0, weight: 0, product: 0 })
  })
  it('does not flip the filter (theory 02 §3, crate test a_single_bright_pixel_shows_the_filter_flipped)', () => {
    const pixel = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    const filter = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    assert.deepEqual(value(crossCorrelate(pixel, filter, 1, 1)), [[9, 8, 7], [6, 5, 4], [3, 2, 1]])
  })
  it('adds the bias and handles stride and padding', () => {
    const out = value(crossCorrelate(ramp(4, 4), [[1, 0, 0], [0, 0, 0], [0, 0, 0]], 2, 1, 0.5))
    // Entry (0, 0) of each window: padding for the first row and column.
    assert.deepEqual(out, [[0.5, 0.5], [0.5, 6.5]])
  })
  it('keeps NaN visible, even when the NaN weight lies on the padding', () => {
    const nanWeight = [[Number.NaN, 0, 0], [0, 0, 0], [0, 0, 0]]
    const out = value(crossCorrelate(ramp(3, 3), nanWeight, 1, 1))
    assert.ok(out.flat().every(Number.isNaN), 'every window multiplies the NaN weight')
    assert.equal(allFinite(out), false)
    const nanPixel = ramp(3, 3)
    nanPixel[1][1] = Number.NaN
    const map = value(crossCorrelate(nanPixel, vertical, 1, 1))
    // Only windows that contain pixel (1, 1) see it.
    assert.ok(Number.isNaN(map[0][0]) && Number.isNaN(map[2][2]))
    assert.ok(Number.isNaN(value(averagePool(map, 2, 1))[0][0]))
  })
  it('overflows with huge weights, so the instrument bounds typed weights', () => {
    // Two weights of 1e308 over bright pixels: 2e308 is beyond the largest f64.
    const huge = [[1e308, 1e308, 0], [0, 0, 0], [0, 0, 0]]
    const bright = Array.from({ length: 3 }, () => [1, 1, 1])
    const out = value(crossCorrelate(bright, huge, 1, 0))
    assert.equal(out[0][0], Infinity)
    assert.equal(allFinite(out), false)
    assert.match(weightProblem(1e308) ?? '', /between -1e6 and 1e6/)
    assert.match(weightProblem(-2e6) ?? '', /overflow/)
    assert.match(weightProblem(null) ?? '', /enter a number/)
    assert.equal(weightProblem(MAX_WEIGHT), null)
    assert.equal(weightProblem(-0.5), null)
    // At the bound, the largest possible 8 × 8 sum stays finite.
    const max = Array.from({ length: 3 }, () => [MAX_WEIGHT, MAX_WEIGHT, MAX_WEIGHT])
    assert.ok(allFinite(value(crossCorrelate(ramp(8, 8).map((r) => r.map(() => 1)), max, 1, 2))))
  })
  it('rejects malformed images and filters', () => {
    assert.match(error(crossCorrelate([], vertical, 1, 0)), /empty/)
    assert.match(error(crossCorrelate([[1, 2], [3]], vertical, 1, 0)), /same length/)
    assert.match(error(crossCorrelate(edge, [[1, 2]], 1, 0)), /square/)
    assert.match(error(crossCorrelate(edge, vertical, 0, 0)), /step/)
  })
})

describe('selection matrix', () => {
  const g4 = value(geometry(4, 4, 3, 1, 0))

  it('has the shape and ones printed by vision_patches', () => {
    // Printed by vision_patches: selection: [16, 36], 36 ones in 576 entries.
    const s = selectionMatrix(g4)
    assert.deepEqual([s.length, s[0].length], [16, 36])
    assert.equal(s.flat().filter((v) => v === 1).length, 36)
    assert.ok(s.flat().every((v) => v === 0 || v === 1))
  })
  it('copies out the patches printed by vision_patches', () => {
    const patches = reshape(vecMat(ramp(4, 4).flat(), selectionMatrix(g4)), 9)
    // Printed by vision_patches: patches (one row per position).
    assert.deepEqual(patches, [
      [1, 2, 3, 5, 6, 7, 9, 10, 11],
      [2, 3, 4, 6, 7, 8, 10, 11, 12],
      [5, 6, 7, 9, 10, 11, 13, 14, 15],
      [6, 7, 8, 10, 11, 12, 14, 15, 16],
    ])
  })
  it('gives each column at most one 1, with padding columns empty', () => {
    const g: Geometry = value(geometry(4, 5, 3, 2, 1))
    const s = selectionMatrix(g)
    for (let j = 0; j < s[0].length; j += 1) assert.ok(s.reduce((n, row) => n + row[j], 0) <= 1)
    const cols = selectionColumns(g, 0, 0)
    assert.deepEqual(cols.map((c) => c.column), [0, 1, 2, 3, 4, 5, 6, 7, 8])
    assert.deepEqual(cols.map((c) => c.row), [null, null, null, null, 0, 1, null, 5, 6])
    assert.equal(columnOf(g, 1, 2, 0, 0), (1 * 3 + 2) * 9)
  })
  it('reproduces both gradients printed by vision_conv', () => {
    const g = value(geometry(5, 5, 3, 1, 0))
    const s = selectionMatrix(g)
    const image = Array.from({ length: 5 }, () => [0, 0, 1, 1, 1]).flat()
    // Weight gradient = sum of the 9 patches. Printed by vision_conv.
    const patches = reshape(vecMat(image, s), 9)
    const weightGrad = patches.reduce((acc, p) => acc.map((a, i) => a + p[i]))
    assert.deepEqual(reshape(weightGrad, 3), [[3, 6, 9], [3, 6, 9], [3, 6, 9]])
    // Image gradient = S times the filter repeated for every position. Printed by vision_conv.
    const repeated = Array.from({ length: 9 }, () => [-1, 0, 1, -1, 0, 1, -1, 0, 1]).flat()
    const imageGrad = s.map((row) => row.reduce((sum, v, j) => sum + v * repeated[j], 0) + 0)
    assert.deepEqual(reshape(imageGrad, 5), [
      [-1, -1, 0, 1, 1],
      [-2, -2, 0, 2, 2],
      [-3, -3, 0, 3, 3],
      [-2, -2, 0, 2, 2],
      [-1, -1, 0, 1, 1],
    ])
  })
})

describe('average pooling', () => {
  it('gives both channels printed by vision_pool', () => {
    // Printed by vision_pool: channel 0 [[3.5, 5.5], [11.5, 13.5]], channel 1 [[0, 2], [0, 2]].
    assert.deepEqual(value(averagePool(ramp(4, 4), 2, 2)), [[3.5, 5.5], [11.5, 13.5]])
    const second: Grid = Array.from({ length: 4 }, () => [0, 0, 4, 0])
    assert.deepEqual(value(averagePool(second, 2, 2)), [[0, 2], [0, 2]])
    // Printed by vision_pool: global means [8.5, 1.0].
    assert.deepEqual([value(averagePool(ramp(4, 4), 4, 1))[0][0], value(averagePool(second, 4, 1))[0][0]], [8.5, 1])
  })
  it('rejects a window larger than the map', () => {
    assert.match(error(averagePool([[1]], 2, 2)), /does not fit/)
  })
})

describe('receptive field', () => {
  const conv = { size: 3, step: 1, padding: 1 }
  const pool = { size: 2, step: 2, padding: 0 }
  it('grows 3, 4, 8 through the capstone stack (theory 02 §7)', () => {
    assert.deepEqual(receptiveField([conv]), { side: 3, jump: 1 })
    assert.deepEqual(receptiveField([conv, pool]), { side: 4, jump: 2 })
    assert.deepEqual(receptiveField([conv, pool, conv]), { side: 8, jump: 2 })
  })
  it('locates the input region of one output, clipped by the padding', () => {
    // Output 0 of a padded 3 × 3 convolution sees -1..1: pixel -1 is padding.
    assert.deepEqual(inputRange([conv], 0, 8), { start: -1, end: 1, first: 0, last: 1 })
    // Pooled output 1 covers map cells 2 and 3, whose windows span input 1..4.
    assert.deepEqual(inputRange([conv, pool], 1, 8), { start: 1, end: 4, first: 1, last: 4 })
    const r = inputRange([conv, pool, conv], 2, 8)
    assert.equal(r.end - r.start + 1, receptiveField([conv, pool, conv]).side)
    assert.deepEqual(inputRange([{ size: 3, step: 2, padding: 0 }], 2, 8), { start: 4, end: 6, first: 4, last: 6 })
  })
})

describe('shapes', () => {
  it('draw as printed by vision_shapes at row 2, column 2', () => {
    // Printed by vision_shapes (the clean Plus and Tee).
    assert.equal(render(drawShape('Plus', 2, 2)), ['........', '........', '...#....', '..###...', '...#....', '........', '........', '........'].join('\n'))
    assert.equal(render(drawShape('Tee', 2, 2)), ['........', '........', '..###...', '...#....', '...#....', '........', '........', '........'].join('\n'))
    for (const shape of ['Plus', 'Cross', 'Ell', 'Tee'] as const) {
      assert.equal(drawShape(shape, 2, 2).flat().reduce((a, b) => a + b), 5, `${shape} has 5 pixels`)
    }
  })
})
