/**
 * Convolution arithmetic for the Convolution Explorer (Part IX).
 *
 * Mirrors the course's `deriva-vision` crate: a square window of `size`
 * pixels slides over an image surrounded by `padding` zeros, moving `step`
 * pixels at a time (the convolution stride). The layer computes
 * cross-correlation: the filter is laid over each window as it is, not
 * flipped. Indices start at 0.
 *
 * Padding pixels are multiplied like any other pixel (0 × weight), so a NaN
 * weight gives a NaN output even where the window lies on the padding.
 */
import type { Result } from './tensor.ts'

export type Grid = readonly (readonly number[])[]

/** Where a window can go over one channel, as `Window::new` in the crate. */
export interface Geometry {
  readonly height: number
  readonly width: number
  readonly size: number
  readonly step: number
  readonly padding: number
  readonly outHeight: number
  readonly outWidth: number
}

const fail = (error: string): { ok: false; error: string } => ({ ok: false, error })

/** Positions along one axis: ⌊(length + 2·padding − size) / step⌋ + 1. */
export function outputSize(length: number, size: number, step: number, padding: number): Result<number> {
  for (const [what, n] of [['length', length], ['window size', size], ['step', step]] as const) {
    if (!Number.isInteger(n) || n < 1) return fail(`the ${what} must be a whole number of at least 1, got ${n}`)
  }
  if (!Number.isInteger(padding) || padding < 0) return fail(`the padding must be a whole number of at least 0, got ${padding}`)
  const padded = length + 2 * padding
  if (size > padded) return fail(`a window of ${size} does not fit in ${padded} padded pixels`)
  return { ok: true, value: Math.floor((padded - size) / step) + 1 }
}

export function geometry(height: number, width: number, size: number, step: number, padding: number): Result<Geometry> {
  const rows = outputSize(height, size, step, padding)
  if (!rows.ok) return rows
  const columns = outputSize(width, size, step, padding)
  if (!columns.ok) return columns
  return { ok: true, value: { height, width, size, step, padding, outHeight: rows.value, outWidth: columns.value } }
}

/** The input pixel under window entry (dy, dx) at output (oy, ox), or null on the padding. */
export function source(g: Geometry, oy: number, ox: number, dy: number, dx: number): readonly [number, number] | null {
  const y = oy * g.step + dy - g.padding
  const x = ox * g.step + dx - g.padding
  return y >= 0 && x >= 0 && y < g.height && x < g.width ? [y, x] : null
}

/** Pixels at the end of an axis that no window position covers (0-based input indices). */
export function uncovered(length: number, size: number, step: number, padding: number): number[] {
  const count = outputSize(length, size, step, padding)
  if (!count.ok) return []
  const lastPadded = (count.value - 1) * step + size - 1
  const first = lastPadded + 1 - padding
  return Array.from({ length: Math.max(0, length - first) }, (_, i) => first + i)
}

function checkImage(image: Grid): Result<[number, number]> {
  const height = image.length
  const width = image[0]?.length ?? 0
  if (height === 0 || width === 0) return fail('the image is empty')
  if (image.some((row) => row.length !== width)) return fail('every image row must have the same length')
  return { ok: true, value: [height, width] }
}

function checkFilter(filter: Grid): Result<number> {
  const size = filter.length
  if (size === 0 || filter.some((row) => row.length !== size)) return fail('the filter must be square')
  return { ok: true, value: size }
}

/** One term of the sum at an output position. */
export interface Term {
  readonly dy: number
  readonly dx: number
  /** Input pixel under this weight, or null if it lies on the padding. */
  readonly at: readonly [number, number] | null
  readonly pixel: number
  readonly weight: number
  readonly product: number
}

/** The k² products whose sum (plus the bias) is output (oy, ox), row by row. */
export function terms(image: Grid, filter: Grid, g: Geometry, oy: number, ox: number): Term[] {
  const out: Term[] = []
  for (let dy = 0; dy < g.size; dy += 1) {
    for (let dx = 0; dx < g.size; dx += 1) {
      const at = source(g, oy, ox, dy, dx)
      const pixel = at ? image[at[0]][at[1]] : 0
      const weight = filter[dy][dx]
      // `+ 0` turns -0 (from -1 × 0) into 0, so the display never shows "-0".
      out.push({ dy, dx, at, pixel, weight, product: weight * pixel + 0 })
    }
  }
  return out
}

/** Cross-correlation of one channel with one square filter, plus a bias. */
export function crossCorrelate(image: Grid, filter: Grid, step: number, padding: number, bias = 0): Result<number[][]> {
  const shape = checkImage(image)
  if (!shape.ok) return shape
  const size = checkFilter(filter)
  if (!size.ok) return size
  const g = geometry(shape.value[0], shape.value[1], size.value, step, padding)
  if (!g.ok) return g
  const value = Array.from({ length: g.value.outHeight }, (_, oy) =>
    Array.from({ length: g.value.outWidth }, (_, ox) =>
      terms(image, filter, g.value, oy, ox).reduce((sum, t) => sum + t.product, bias) + 0,
    ),
  )
  return { ok: true, value }
}

/**
 * Largest weight magnitude the instrument accepts. With pixels in [0, 1]
 * and nine terms, sums stay far below the largest `f64` (about 1.8e308);
 * without a bound, two weights of 1e308 over bright pixels overflow to Infinity.
 */
export const MAX_WEIGHT = 1e6

/** Why a typed weight is not accepted, or null if it is. */
export function weightProblem(value: number | null): string | null {
  if (value === null) return 'enter a number, such as -1 or 0.5'
  if (Math.abs(value) > MAX_WEIGHT) return `enter a weight between -1e6 and 1e6 (larger sums can overflow to Infinity)`
  return null
}

/** True when every value is finite: no NaN, Infinity or -Infinity. */
export function allFinite(grid: Grid): boolean {
  return grid.every((row) => row.every(Number.isFinite))
}

/** Column number of window entry (dy, dx) at output (oy, ox): q·k² + dy·k + dx, q = oy·O_W + ox. */
export function columnOf(g: Geometry, oy: number, ox: number, dy: number, dx: number): number {
  return (oy * g.outWidth + ox) * g.size * g.size + dy * g.size + dx
}

/** One column of the selection matrix: which input row (pixel y·W + x) holds its 1. */
export interface SelectionColumn {
  readonly column: number
  readonly dy: number
  readonly dx: number
  /** Row with the single 1, or null: the entry is on the padding and the column is all zeros. */
  readonly row: number | null
}

/** The k² columns of the selection matrix that belong to output (oy, ox). */
export function selectionColumns(g: Geometry, oy: number, ox: number): SelectionColumn[] {
  const out: SelectionColumn[] = []
  for (let dy = 0; dy < g.size; dy += 1) {
    for (let dx = 0; dx < g.size; dx += 1) {
      const at = source(g, oy, ox, dy, dx)
      out.push({ column: columnOf(g, oy, ox, dy, dx), dy, dx, row: at ? at[0] * g.width + at[1] : null })
    }
  }
  return out
}

/**
 * The 0/1 selection matrix of `selection_matrix` in the crate: one row per
 * input pixel, one column per window entry per position. A row vector of
 * pixels times it is the row of all patches.
 */
export function selectionMatrix(g: Geometry): number[][] {
  const columns = g.outHeight * g.outWidth * g.size * g.size
  const s = Array.from({ length: g.height * g.width }, () => new Array<number>(columns).fill(0))
  for (let oy = 0; oy < g.outHeight; oy += 1) {
    for (let ox = 0; ox < g.outWidth; ox += 1) {
      for (const c of selectionColumns(g, oy, ox)) if (c.row !== null) s[c.row][c.column] = 1
    }
  }
  return s
}

/** Row vector times matrix. */
export function vecMat(x: readonly number[], m: Grid): number[] {
  const columns = m[0]?.length ?? 0
  return Array.from({ length: columns }, (_, j) => x.reduce((sum, xi, i) => sum + xi * m[i][j], 0) + 0)
}

/** Average of every `size × size` window, moving `step` pixels, without padding. */
export function averagePool(map: Grid, size: number, step: number): Result<number[][]> {
  const shape = checkImage(map)
  if (!shape.ok) return shape
  const g = geometry(shape.value[0], shape.value[1], size, step, 0)
  if (!g.ok) return g
  const area = size * size
  const value = Array.from({ length: g.value.outHeight }, (_, oy) =>
    Array.from({ length: g.value.outWidth }, (_, ox) => {
      let sum = 0
      for (let dy = 0; dy < size; dy += 1) for (let dx = 0; dx < size; dx += 1) sum += map[oy * step + dy][ox * step + dx]
      return sum / area
    }),
  )
  return { ok: true, value }
}

/** One sliding-window layer: window side, step and padding. */
export interface Layer {
  readonly size: number
  readonly step: number
  readonly padding: number
}

/**
 * Receptive field side `r` and jump `j` (input pixels between neighbouring
 * outputs) after a stack of layers, by r ← r + (k − 1)·j, j ← j·s from r = j = 1.
 */
export function receptiveField(layers: readonly Layer[]): { side: number; jump: number } {
  return layers.reduce(({ side, jump }, l) => ({ side: side + (l.size - 1) * jump, jump: jump * l.step }), { side: 1, jump: 1 })
}

/**
 * Input indices along one axis that output index `o` of the last layer can see.
 * `start`/`end` may fall on the padding (negative or ≥ length); `first`/`last`
 * are clipped to the real pixels.
 */
export function inputRange(layers: readonly Layer[], o: number, length: number): { start: number; end: number; first: number; last: number } {
  let start = o
  let end = o
  for (let i = layers.length - 1; i >= 0; i -= 1) {
    const l = layers[i]
    start = start * l.step - l.padding
    end = end * l.step - l.padding + l.size - 1
  }
  return { start, end, first: Math.max(0, start), last: Math.min(length - 1, end) }
}

/** The synthetic shapes of Part IX (`deriva_vision::shapes`): `#` is ink. */
export const SHAPES = {
  Plus: ['.#.', '###', '.#.'],
  Cross: ['#.#', '.#.', '#.#'],
  Ell: ['#..', '#..', '###'],
  Tee: ['###', '.#.', '.#.'],
} as const

export type ShapeName = keyof typeof SHAPES

/** A `side × side` image of zeros with a shape drawn in ones, top-left corner at (top, left). */
export function drawShape(shape: ShapeName, top: number, left: number, side = 8): number[][] {
  const image = Array.from({ length: side }, () => new Array<number>(side).fill(0))
  SHAPES[shape].forEach((row, dy) => {
    for (let dx = 0; dx < row.length; dx += 1) if (row[dx] === '#') image[top + dy][left + dx] = 1
  })
  return image
}

/** The image as text, as `render` in the crate: `#` above 0.5, `+` above 0.25, `.` otherwise. */
export function render(image: Grid): string {
  return image.map((row) => row.map((v) => (v > 0.5 ? '#' : v > 0.25 ? '+' : '.')).join('')).join('\n')
}
