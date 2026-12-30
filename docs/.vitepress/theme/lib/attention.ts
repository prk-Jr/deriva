/**
 * Scaled dot-product attention for the Attention Explorer, step by step.
 *
 * The arithmetic follows the Part X code (`deriva-attention`, softmax.rs and
 * attention.rs) operation for operation, so the browser shows the numbers the
 * learner's engine prints:
 *
 * - scores are (Q Kᵀ) · (1 / √d_k), a multiplication by the reciprocal;
 * - each row is shifted by its largest *allowed* score, a maximum that keeps NaN;
 * - the shifted score is multiplied by the mask before the exponential and the
 *   exponential by the mask after it, so masked weights are exactly 0 and a
 *   NaN or infinite score anywhere in a row, masked or not, makes the row NaN.
 *
 * The optional temperature τ divides the scaled scores once more. It is not in
 * the Part X code; τ = 1 leaves the scores untouched and matches it.
 */

export type Matrix = readonly (readonly number[])[]
export type Result<T> = { readonly ok: true; readonly value: T } | { readonly ok: false; readonly error: string }

const ok = <T>(value: T): Result<T> => ({ ok: true, value })
const fail = <T>(error: string): Result<T> => ({ ok: false, error })

/** Why `m` is not a non-empty rectangular matrix, or null if it is. */
export function matrixProblem(name: string, m: Matrix): string | null {
  if (m.length === 0) return `${name} has no rows`
  const columns = m[0].length
  if (columns === 0) return `${name} has no columns`
  const ragged = m.findIndex((row) => row.length !== columns)
  if (ragged >= 0) return `${name} row ${ragged} has ${m[ragged].length} entries, but row 0 has ${columns}`
  return null
}

/** [rows, columns] of a matrix already checked by `matrixProblem`. */
export const shapeOf = (m: Matrix): [number, number] => [m.length, m[0].length]

/** A · Bᵀ: entry (i, j) is the dot product of row i of A with row j of B, summed from column 0. */
function timesTransposed(a: Matrix, b: Matrix): number[][] {
  return a.map((ra) => b.map((rb) => ra.reduce((sum, x, c) => sum + x * rb[c], 0)))
}

/** The raw scores Q Kᵀ, shape [rows of Q, rows of K]. Q and K need the same width d_k. */
export function rawScores(q: Matrix, k: Matrix): Result<number[][]> {
  const problem = matrixProblem('Q', q) ?? matrixProblem('K', k)
  if (problem) return fail(problem)
  if (q[0].length !== k[0].length) {
    return fail(`Q has width ${q[0].length} but K has width ${k[0].length}; a query and a key need the same width d_k`)
  }
  return ok(timesTransposed(q, k))
}

/** Scores · (1/√d_k), then ÷ τ when τ ≠ 1. τ must be a finite number greater than 0. */
export function scaleScores(scores: Matrix, dk: number, temperature = 1): Result<number[][]> {
  if (!Number.isInteger(dk) || dk < 1) return fail(`d_k must be a positive whole number, not ${dk}`)
  if (!(temperature > 0) || !Number.isFinite(temperature)) return fail(`the temperature must be a finite number greater than 0, not ${temperature}`)
  const factor = 1 / Math.sqrt(dk)
  return ok(scores.map((row) => row.map((s) => (temperature === 1 ? s * factor : (s * factor) / temperature))))
}

/** The [len, len] causal mask: 1 where column j ≤ row i, 0 above the diagonal. */
export function causalMask(len: number): number[][] {
  return Array.from({ length: len }, (_, i) => Array.from({ length: len }, (_, j) => (j <= i ? 1 : 0)))
}

/** A mask of ones: every query may look at every key. */
export function fullMask(rows: number, columns: number): number[][] {
  return Array.from({ length: rows }, () => Array.from({ length: columns }, () => 1))
}

/** Why `mask` cannot be used with `scores`, or null. Same rules and order as `masked_softmax`. */
export function maskProblem(scores: Matrix, mask: Matrix): string | null {
  const problem = matrixProblem('the scores', scores)
  if (problem) return problem
  const [rows, columns] = shapeOf(scores)
  if (mask.length !== rows || mask.some((r) => r.length !== columns)) return `the mask must have the scores' shape [${rows}, ${columns}]`
  for (const row of mask) {
    const bad = row.find((k) => k !== 0 && k !== 1)
    if (bad !== undefined) return `a mask entry is ${bad}; it must be 0 or 1`
  }
  const empty = mask.findIndex((row) => !row.includes(1))
  if (empty >= 0) return `mask row ${empty} allows no position, and a softmax over nothing has no answer`
  return null
}

/** The largest allowed score of each row. NaN if an allowed score is NaN (f64::max would hide it). */
export function allowedMaxima(scores: Matrix, mask: Matrix): number[] {
  return scores.map((row, i) => {
    let best = -Infinity
    row.forEach((s, j) => {
      if (mask[i][j] === 1 && (Number.isNaN(s) || s > best)) best = s
    })
    return best
  })
}

/** Every quantity of the masked softmax, row by row. */
export interface SoftmaxSteps {
  /** m_i, the largest allowed score of row i (held constant). */
  readonly maxima: number[]
  /** (s_ij − m_i) · M_ij: allowed entries are at most 0, masked entries are 0 (or NaN). */
  readonly shifted: number[][]
  /** e^shifted · M_ij: masked entries are exactly 0 unless the score was NaN or infinite. */
  readonly exponentials: number[][]
  /** The sum of each row of `exponentials`, at least 1 for finite scores. */
  readonly totals: number[]
  /** exponentials / totals: each row sums to 1. */
  readonly weights: number[][]
}

/** Softmax of each row over the positions where `mask` is 1, computed as in `masked_softmax`. */
export function maskedSoftmax(scores: Matrix, mask: Matrix): Result<SoftmaxSteps> {
  const problem = maskProblem(scores, mask)
  if (problem) return fail(problem)
  const maxima = allowedMaxima(scores, mask)
  const shifted = scores.map((row, i) => row.map((s, j) => (s - maxima[i]) * mask[i][j]))
  const exponentials = shifted.map((row, i) => row.map((x, j) => Math.exp(x) * mask[i][j]))
  const totals = exponentials.map((row) => row.reduce((sum, e) => sum + e, 0))
  const weights = exponentials.map((row, i) => row.map((e) => e / totals[i]))
  return ok({ maxima, shifted, exponentials, totals, weights })
}

/**
 * The same softmax without the shift: e^s · M / Σ e^s · M. Mathematically equal,
 * but e^s overflows to Infinity once s exceeds about 709.78, and the row
 * becomes Infinity / Infinity = NaN. Used only to compare with the shifted version.
 */
export function unshiftedSoftmax(scores: Matrix, mask: Matrix): Result<number[][]> {
  const problem = maskProblem(scores, mask)
  if (problem) return fail(problem)
  const exponentials = scores.map((row, i) => row.map((s, j) => Math.exp(s * mask[i][j]) * mask[i][j]))
  return ok(exponentials.map((row) => {
    const total = row.reduce((sum, e) => sum + e, 0)
    return row.map((e) => e / total)
  }))
}

/**
 * Why each row of the unshifted softmax fails, or null where it works:
 * "overflow" when an allowed e^s is Infinity (s above about 709.78), so the
 * row divides inf by inf; "underflow" when every allowed e^s rounds to 0
 * (s below about −745), so the row divides 0 by 0. Rows whose scores are
 * already NaN are null: the shift cannot rescue them either.
 */
export type ShiftFailure = 'overflow' | 'underflow' | null
export function unshiftedFailures(scores: Matrix, mask: Matrix): Result<ShiftFailure[]> {
  const problem = maskProblem(scores, mask)
  if (problem) return fail(problem)
  return ok(scores.map((row, i): ShiftFailure => {
    if (row.some(Number.isNaN)) return null
    const exponentials = row.map((s, j) => Math.exp(s * mask[i][j]) * mask[i][j])
    if (exponentials.some((e) => e === Infinity)) return 'overflow'
    return exponentials.reduce((sum, e) => sum + e, 0) === 0 ? 'underflow' : null
  }))
}

/** A · V: row i is Σ_j A_ij v_j, the weighted average of the value rows. */
export function weightedSum(weights: Matrix, values: Matrix): Result<number[][]> {
  const problem = matrixProblem('the weights', weights) ?? matrixProblem('V', values)
  if (problem) return fail(problem)
  if (weights[0].length !== values.length) {
    return fail(`there are ${weights[0].length} keys but V has ${values.length} rows; every key needs one value row`)
  }
  const width = values[0].length
  return ok(weights.map((row) => Array.from({ length: width }, (_, c) => row.reduce((sum, a, j) => sum + a * values[j][c], 0))))
}

export interface AttentionOptions {
  readonly causal: boolean
  readonly temperature?: number
}

export interface AttentionSteps extends SoftmaxSteps {
  readonly raw: number[][]
  readonly scaled: number[][]
  readonly mask: number[][]
  readonly output: number[][]
}

/** softmax(Q Kᵀ / (√d_k · τ), masked) · V, keeping every intermediate step. */
export function attention(q: Matrix, k: Matrix, v: Matrix, options: AttentionOptions): Result<AttentionSteps> {
  const raw = rawScores(q, k)
  if (!raw.ok) return raw
  const vProblem = matrixProblem('V', v)
  if (vProblem) return fail(vProblem)
  if (v.length !== k.length) return fail(`K has ${k.length} rows but V has ${v.length}; every key needs one value row`)
  if (options.causal && q.length !== k.length) return fail(`a causal mask needs as many queries as keys, not ${q.length} and ${k.length}`)
  const scaled = scaleScores(raw.value, q[0].length, options.temperature ?? 1)
  if (!scaled.ok) return scaled
  const mask = options.causal ? causalMask(q.length) : fullMask(q.length, k.length)
  const softmax = maskedSoftmax(scaled.value, mask)
  if (!softmax.ok) return softmax
  const output = weightedSum(softmax.value.weights, v)
  if (!output.ok) return output
  return ok({ raw: raw.value, scaled: scaled.value, mask, ...softmax.value, output: output.value })
}

/**
 * The allowed keys whose weight is within `tolerance` of the row's largest
 * allowed weight, so exact ties are all named. Null if an allowed weight is NaN.
 */
export function strongestKeys(weights: readonly number[], mask: readonly number[], tolerance = 1e-12): number[] | null {
  const allowed = weights.map((_, j) => j).filter((j) => mask[j] === 1)
  if (allowed.some((j) => Number.isNaN(weights[j]))) return null
  const best = Math.max(...allowed.map((j) => weights[j]))
  return allowed.filter((j) => best - weights[j] <= tolerance)
}

/** A number like the Rust examples ({:.4}), without the sign of a rounded zero; NaN and infinities spelled out. */
export function formatEntry(x: number, digits = 4): string {
  if (Number.isNaN(x)) return 'NaN'
  if (x === Infinity) return 'inf'
  if (x === -Infinity) return '-inf'
  const text = x.toFixed(digits)
  return /^-0\.?0*$/.test(text) ? text.slice(1) : text
}

/** Parse a matrix entry typed by the learner: a decimal, or NaN / inf / -inf to see them propagate. */
export function parseEntry(text: string): number | null {
  const t = text.trim().toLowerCase()
  if (t === 'nan') return NaN
  if (t === 'inf' || t === '+inf' || t === 'infinity') return Infinity
  if (t === '-inf' || t === '-infinity') return -Infinity
  if (!/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/.test(t)) return null
  const value = Number(t)
  return Number.isFinite(value) ? value : null
}
