/**
 * Number controls for the Visual Laboratory: parsing typed values, formatting
 * them for people, and mapping log-scale sliders onto readable values.
 *
 * A log slider stops at 1, 2, 3, …, 9 times each power of ten, so every value
 * it can show is a round number such as 0.3, 0.05 or 2e-9. Typed values are
 * not limited to those stops.
 */

/** Plain decimal or scientific notation, such as `0.05`, `-2`, `.5`, `1e-8`, `3.2E+4`. */
const NUMBER = /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i

/** Parse what a learner typed. Returns null for empty, partial or non-finite input. */
export function parseNumberInput(text: string): number | null {
  const trimmed = text.trim()
  if (!NUMBER.test(trimmed)) return null
  const value = Number(trimmed)
  return Number.isFinite(value) ? value : null
}

/**
 * Format for display: plain decimals for ordinary sizes and short scientific
 * notation (`1e-8`, `3.2e-9`) for very small or very large magnitudes.
 */
export function formatControlValue(value: number, significant = 4): string {
  if (!Number.isFinite(value)) return String(value)
  if (value === 0) return '0'
  const magnitude = Math.abs(value)
  if (magnitude >= 1e-3 && magnitude < 1e6) return Number(value.toPrecision(significant)).toString()
  const [mantissa, exponent] = value.toExponential(significant - 1).split('e')
  const trimmed = mantissa.includes('.') ? mantissa.replace(/\.?0+$/, '') : mantissa
  return `${trimmed}e${Number(exponent)}`
}

/** Number of slider positions for a log slider from 10^minExp to 10^maxExp. */
export function logStopCount(minExp: number, maxExp: number): number {
  return (maxExp - minExp) * 9 + 1
}

/** The value at slider position `index`: (1 + index mod 9) · 10^(minExp + ⌊index / 9⌋). */
export function logStopValue(index: number, minExp: number, maxExp: number): number {
  const last = logStopCount(minExp, maxExp) - 1
  const i = Math.min(Math.max(Math.round(index), 0), last)
  const decade = minExp + Math.floor(i / 9)
  const digit = 1 + (i % 9)
  // Build the value from its decimal text so 3e-1 is exactly 0.3, not 0.30000000000000004.
  return Number(`${digit}e${decade}`)
}

/** The slider position closest to `value` on a log scale (clamped to the slider's ends). */
export function logStopIndex(value: number, minExp: number, maxExp: number): number {
  const last = logStopCount(minExp, maxExp) - 1
  if (!(value > 0)) return 0
  let best = 0
  let bestDistance = Infinity
  for (let i = 0; i <= last; i += 1) {
    const distance = Math.abs(Math.log10(logStopValue(i, minExp, maxExp)) - Math.log10(value))
    if (distance < bestDistance) {
      best = i
      bestDistance = distance
    }
  }
  return best
}

export interface Bounds {
  readonly min?: number
  readonly max?: number
  /** Require value > 0 (used for step sizes and learning rates). */
  readonly positive?: boolean
}

/** Why a typed value is not accepted, or null if it is. */
export function rejectReason(value: number | null, bounds: Bounds): string | null {
  if (value === null) return 'Enter a number, such as 0.05 or 1e-8.'
  if (bounds.positive && !(value > 0)) return 'Enter a number greater than 0.'
  if (bounds.min !== undefined && value < bounds.min) return `Enter a number of at least ${formatControlValue(bounds.min)}.`
  if (bounds.max !== undefined && value > bounds.max) return `Enter a number of at most ${formatControlValue(bounds.max)}.`
  return null
}
