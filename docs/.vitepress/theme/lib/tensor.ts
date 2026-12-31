/**
 * Shape and stride arithmetic for the Tensor Explorer.
 *
 * A view is (shape, strides, offset) over one flat storage. Transposing and
 * slicing change only those three; no element moves. Strides count elements,
 * not bytes.
 */
export interface View {
  readonly shape: readonly number[]
  readonly strides: readonly number[]
  readonly offset: number
}

export type Result<T> = { readonly ok: true; readonly value: T } | { readonly ok: false; readonly error: string }

export function elementCount(shape: readonly number[]): number {
  return shape.reduce((n, d) => n * d, 1)
}

/** Row-major strides: the last dimension is adjacent in memory. */
export function rowMajorStrides(shape: readonly number[]): number[] {
  return shape.map((_, d) => elementCount(shape.slice(d + 1)))
}

export function contiguousView(shape: readonly number[]): View {
  return { shape: [...shape], strides: rowMajorStrides(shape), offset: 0 }
}

export function offsetOf(view: View, index: readonly number[]): number {
  return index.reduce((at, i, d) => at + i * view.strides[d], view.offset)
}

/** Every index of `shape` in row-major order. A scalar has one empty index. */
export function indices(shape: readonly number[]): number[][] {
  return shape.reduce<number[][]>(
    (all, size) => all.flatMap((prefix) => Array.from({ length: size }, (_, i) => [...prefix, i])),
    [[]],
  )
}

/** Memory offsets visited when the view is read in row-major order. */
export function visitOrder(view: View): number[] {
  return indices(view.shape).map((index) => offsetOf(view, index))
}

export function transpose(view: View, a: number, b: number): View {
  const swap = (xs: readonly number[]): number[] => xs.map((x, d) => (d === a ? xs[b] : d === b ? xs[a] : x))
  return { shape: swap(view.shape), strides: swap(view.strides), offset: view.offset }
}

/** Elements start, start + step, … below `end` along one dimension. */
export function slice(view: View, dim: number, start: number, end: number, step: number): Result<View> {
  const size = view.shape[dim]
  if (size === undefined) return { ok: false, error: `dimension ${dim} does not exist` }
  if (![start, end, step].every(Number.isInteger) || step < 1) {
    return { ok: false, error: 'start and end must be integers and step a positive integer' }
  }
  if (start < 0 || end > size || start >= end) {
    return { ok: false, error: `need 0 ≤ start < end ≤ ${size}, got ${start}..${end}` }
  }
  return {
    ok: true,
    value: {
      shape: view.shape.map((s, d) => (d === dim ? Math.ceil((end - start) / step) : s)),
      strides: view.strides.map((s, d) => (d === dim ? s * step : s)),
      offset: view.offset + start * view.strides[dim],
    },
  }
}

/**
 * Row-major contiguous: reading in index order visits consecutive memory.
 * The stride of a dimension of size 1 is irrelevant and is ignored.
 */
export function isContiguous(view: View): boolean {
  const expected = rowMajorStrides(view.shape)
  return view.shape.every((size, d) => size === 1 || view.strides[d] === expected[d])
}

export const MAX_DIMS = 3
export const MAX_DIM_SIZE = 6

/** Parses "2, 3" into a shape the explorer can draw. An empty text is a scalar. */
export function parseShape(text: string): Result<number[]> {
  if (text.trim() === '') return { ok: true, value: [] }
  const parts = text.split(',').map((p) => p.trim())
  if (!parts.every((p) => /^[1-9]\d*$/.test(p))) {
    return { ok: false, error: `"${text}" is not a list of positive whole numbers such as 2,3` }
  }
  if (parts.length > MAX_DIMS) return { ok: false, error: `this explorer draws at most ${MAX_DIMS} dimensions` }
  const shape = parts.map(Number)
  if (shape.some((d) => d > MAX_DIM_SIZE)) {
    return { ok: false, error: `this explorer draws dimensions of at most ${MAX_DIM_SIZE}` }
  }
  return { ok: true, value: shape }
}

/** Broadcast: align on the right; sizes must match or one of them must be 1. */
export function broadcastShapes(a: readonly number[], b: readonly number[]): Result<number[]> {
  const rank = Math.max(a.length, b.length)
  const out: number[] = []
  for (let d = 0; d < rank; d += 1) {
    const x = a[d - rank + a.length] ?? 1
    const y = b[d - rank + b.length] ?? 1
    if (x !== y && x !== 1 && y !== 1) {
      return {
        ok: false,
        error: `shapes (${a.join(', ')}) and (${b.join(', ')}) are incompatible: aligned dimension ${d} has sizes ${x} and ${y}, and neither is 1`,
      }
    }
    out.push(x === 1 ? y : x)
  }
  return { ok: true, value: out }
}

/**
 * The dimensions of `target` that broadcasting stretches when reading `shape`:
 * the target size is not 1 and the source dimension is 1 or missing. A missing
 * dimension of target size 1 is not stretched, although its stride is also 0.
 */
export function stretchedDimensions(shape: readonly number[], target: readonly number[]): number[] {
  const pad = target.length - shape.length
  return target.flatMap((size, d) => (size !== 1 && (d < pad || shape[d - pad] === 1) ? [d] : []))
}

/** A view of `shape` read as if it had shape `target`; stretched dimensions get stride 0. */
export function broadcastView(shape: readonly number[], target: readonly number[]): View {
  const strides = rowMajorStrides(shape)
  const pad = target.length - shape.length
  return {
    shape: [...target],
    strides: target.map((size, d) => (d < pad || (shape[d - pad] === 1 && size !== 1) ? 0 : strides[d - pad])),
    offset: 0,
  }
}
