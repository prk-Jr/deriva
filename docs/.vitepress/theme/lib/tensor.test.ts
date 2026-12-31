/** Tests for the Tensor Explorer shape arithmetic. */
import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  stretchedDimensions,
  broadcastShapes, broadcastView, contiguousView, indices, isContiguous, offsetOf, parseShape,
  rowMajorStrides, slice, transpose, visitOrder, type Result,
} from './tensor.ts'

function value<T>(r: Result<T>): T {
  assert.ok(r.ok, r.ok ? '' : r.error)
  return r.value
}
function error(r: Result<unknown>): string {
  assert.equal(r.ok, false, 'expected an error')
  return r.ok ? '' : r.error
}

describe('layout', () => {
  it('computes row-major strides and offsets', () => {
    assert.deepEqual(rowMajorStrides([2, 3, 4]), [12, 4, 1])
    assert.deepEqual(rowMajorStrides([]), [])
    assert.equal(offsetOf(contiguousView([2, 3, 4]), [1, 2, 3]), 23)
  })
  it('enumerates indices in row-major order', () => {
    assert.deepEqual(indices([2, 2]), [[0, 0], [0, 1], [1, 0], [1, 1]])
    assert.deepEqual(indices([]), [[]])
  })
  it('reads a fresh tensor in memory order', () => {
    assert.deepEqual(visitOrder(contiguousView([2, 3])), [0, 1, 2, 3, 4, 5])
  })
})

describe('views', () => {
  const base = contiguousView([3, 4])
  it('transpose swaps shape and strides only', () => {
    const t = transpose(base, 0, 1)
    assert.deepEqual(t, { shape: [4, 3], strides: [1, 4], offset: 0 })
    assert.equal(isContiguous(t), false)
    assert.deepEqual(visitOrder(t).slice(0, 4), [0, 4, 8, 1])
    assert.deepEqual(transpose(t, 0, 1), base)
  })
  it('a row slice stays contiguous and a column slice does not', () => {
    assert.equal(isContiguous(value(slice(base, 0, 1, 3, 1))), true)
    const columns = value(slice(base, 1, 1, 3, 1))
    assert.deepEqual(columns, { shape: [3, 2], strides: [4, 1], offset: 1 })
    assert.equal(isContiguous(columns), false)
  })
  it('a stepped slice multiplies the stride', () => {
    const s = value(slice(base, 1, 0, 4, 2))
    assert.deepEqual(s, { shape: [3, 2], strides: [4, 2], offset: 0 })
    assert.deepEqual(visitOrder(s), [0, 2, 4, 6, 8, 10])
  })
  it('rejects invalid slices', () => {
    assert.match(error(slice(base, 1, 2, 2, 1)), /start < end/)
    assert.match(error(slice(base, 1, 0, 5, 1)), /≤ 4/)
    assert.match(error(slice(base, 1, 0, 4, 0)), /positive/)
    assert.match(error(slice(base, 2, 0, 1, 1)), /does not exist/)
  })
  it('ignores strides of size-1 dimensions when testing contiguity', () => {
    assert.equal(isContiguous({ shape: [1, 4], strides: [99, 1], offset: 0 }), true)
  })
})

describe('broadcasting', () => {
  it('follows the right-aligned rule', () => {
    assert.deepEqual(value(broadcastShapes([3, 1], [1, 4])), [3, 4])
    assert.deepEqual(value(broadcastShapes([2, 3], [3])), [2, 3])
    assert.deepEqual(value(broadcastShapes([], [2, 3])), [2, 3])
    assert.deepEqual(value(broadcastShapes([5, 1, 2], [4, 1])), [5, 4, 2])
  })
  it('rejects incompatible shapes and names the dimension', () => {
    assert.match(error(broadcastShapes([2, 3], [2])), /aligned dimension 1 has sizes 3 and 2/)
  })
  it('gives stretched dimensions stride 0', () => {
    const v = broadcastView([3, 1], [3, 4])
    assert.deepEqual(v.strides, [1, 0])
    assert.deepEqual(visitOrder(v), [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    assert.deepEqual(visitOrder(broadcastView([3], [2, 3])), [0, 1, 2, 0, 1, 2])
  })
  it('names only the dimensions that are really stretched', () => {
    assert.deepEqual(stretchedDimensions([6, 6, 6], [6, 6, 6]), [])
    assert.deepEqual(stretchedDimensions([3], [1, 3]), [])
    assert.deepEqual(stretchedDimensions([1], [1]), [])
    assert.deepEqual(stretchedDimensions([3], [2, 3]), [0])
    assert.deepEqual(stretchedDimensions([1, 3], [2, 3]), [0])
    assert.deepEqual(stretchedDimensions([3, 1], [3, 4]), [1])
    assert.deepEqual(stretchedDimensions([], [2, 3]), [0, 1])
  })
})

describe('parseShape', () => {
  it('accepts lists and the scalar', () => {
    assert.deepEqual(value(parseShape(' 2, 3 ')), [2, 3])
    assert.deepEqual(value(parseShape('')), [])
  })
  it('rejects bad input', () => {
    for (const t of ['0', '2,', 'a', '-1', '1.5']) assert.match(error(parseShape(t)), /positive whole/)
    assert.match(error(parseShape('1,1,1,1')), /at most 3/)
    assert.match(error(parseShape('7')), /at most 6/)
  })
})
