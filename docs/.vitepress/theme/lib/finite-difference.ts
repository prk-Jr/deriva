/**
 * Finite-difference maths for the Visual Laboratory.
 *
 * This mirrors the formulas and validation rules of the Rust code built in
 * the course (`crates/deriva-core/src/differentiation.rs` in
 * docs/course/implementation/01-numerical-derivatives.md). JavaScript
 * numbers are IEEE-754 double-precision values, the same format as Rust's
 * `f64`, so the browser shows the same rounding behaviour the Rust tests
 * check. The visualization never calls Rust code: the two are kept
 * independent on purpose (see docs/architecture).
 */

export type RealFunction = (x: number) => number

/** An example function offered by the explorer. */
export interface ExampleFunction {
  readonly id: string
  /** Plain-text label, used in selectors and screen-reader output. */
  readonly label: string
  readonly f: RealFunction
  /** The exact derivative, or `null` where the derivative does not exist. */
  readonly df: (x: number) => number | null
  /** Range of x the slider offers. */
  readonly xRange: readonly [number, number]
  readonly defaultX: number
  /** Short explanation of the derivative rule, shown in full mode. */
  readonly derivativeLabel: string
}

export const EXAMPLE_FUNCTIONS: readonly ExampleFunction[] = [
  {
    id: 'square',
    label: 'f(x) = x²',
    f: (x) => x * x,
    df: (x) => 2 * x,
    xRange: [-3, 3],
    defaultX: 1,
    derivativeLabel: "f'(x) = 2x",
  },
  {
    id: 'cubic',
    label: 'f(x) = x³ − 2x',
    f: (x) => x ** 3 - 2 * x,
    df: (x) => 3 * x * x - 2,
    xRange: [-2.2, 2.2],
    defaultX: 1.5,
    derivativeLabel: "f'(x) = 3x² − 2",
  },
  {
    id: 'sin',
    label: 'f(x) = sin(x)',
    f: Math.sin,
    df: Math.cos,
    xRange: [-6.2, 6.2],
    defaultX: 1,
    derivativeLabel: "f'(x) = cos(x)",
  },
  {
    id: 'exp',
    label: 'f(x) = eˣ',
    f: Math.exp,
    df: Math.exp,
    xRange: [-3, 2],
    defaultX: 0.5,
    derivativeLabel: "f'(x) = eˣ",
  },
  {
    id: 'abs',
    label: 'f(x) = |x|',
    f: Math.abs,
    df: (x) => (x === 0 ? null : Math.sign(x)),
    xRange: [-3, 3],
    defaultX: 0,
    derivativeLabel: "f'(x) = −1 for x < 0, +1 for x > 0, undefined at 0",
  },
  {
    id: 'sqrt',
    label: 'f(x) = √x',
    f: Math.sqrt,
    df: (x) => (x > 0 ? 1 / (2 * Math.sqrt(x)) : null),
    xRange: [0, 4],
    defaultX: 1,
    derivativeLabel: "f'(x) = 1 / (2√x) for x > 0",
  },
]

export function findFunction(id: string): ExampleFunction {
  return EXAMPLE_FUNCTIONS.find((fn) => fn.id === id) ?? EXAMPLE_FUNCTIONS[0]
}

/** Result of a finite-difference estimate: a value, or the reason there is none. */
export type Estimate =
  | { readonly ok: true; readonly value: number }
  | { readonly ok: false; readonly reason: string }

function validate(x: number, h: number): Estimate | null {
  if (!Number.isFinite(x)) {
    return { ok: false, reason: `cannot differentiate at a non-finite point (x = ${x})` }
  }
  if (!Number.isFinite(h) || h <= 0) {
    return { ok: false, reason: `step must be finite and greater than zero (h = ${h})` }
  }
  return null
}

function evaluate(f: RealFunction, at: number): Estimate {
  const value = f(at)
  return Number.isFinite(value)
    ? { ok: true, value }
    : { ok: false, reason: `function returned a non-finite value ${value} at ${at}` }
}

function finite(value: number): Estimate {
  return Number.isFinite(value)
    ? { ok: true, value }
    : { ok: false, reason: `finite-difference estimate is not finite (${value})` }
}

/** Mirrors Rust `sample_point`: the sample must be finite and differ from x. */
function samplePoint(x: number, h: number, at: number): Estimate {
  if (!Number.isFinite(at)) {
    return { ok: false, reason: `step h = ${h.toExponential()} is so large that x ± h overflows (x = ${x})` }
  }
  if (at === x) {
    return {
      ok: false,
      reason: `step h = ${h.toExponential()} is too small to change x = ${x} in f64 arithmetic`,
    }
  }
  return { ok: true, value: at }
}

/** Forward difference: (f(x + h) − f(x)) / h. */
export function forwardDifference(f: RealFunction, x: number, h: number): Estimate {
  const invalid = validate(x, h)
  if (invalid) return invalid
  const right = samplePoint(x, h, x + h)
  if (!right.ok) return right
  const fRight = evaluate(f, right.value)
  if (!fRight.ok) return fRight
  const fHere = evaluate(f, x)
  if (!fHere.ok) return fHere
  return finite((fRight.value - fHere.value) / h)
}

/** Central difference: (f(x + h) − f(x − h)) / (2h). */
export function centralDifference(f: RealFunction, x: number, h: number): Estimate {
  const invalid = validate(x, h)
  if (invalid) return invalid
  const right = samplePoint(x, h, x + h)
  if (!right.ok) return right
  const left = samplePoint(x, h, x - h)
  if (!left.ok) return left
  const fRight = evaluate(f, right.value)
  if (!fRight.ok) return fRight
  const fLeft = evaluate(f, left.value)
  if (!fLeft.ok) return fLeft
  // Same as dividing by 2h, without overflowing when h is huge (see Rust code).
  return finite(((fRight.value - fLeft.value) / h) * 0.5)
}

/** A 2-D point in mathematical coordinates. */
export interface Point {
  readonly x: number
  readonly y: number
}

/**
 * Samples `f` on `[xMin, xMax]` and splits the curve wherever the function is
 * undefined, so the plot never draws a line across a gap in the domain.
 */
export function sampleCurve(
  f: RealFunction,
  xMin: number,
  xMax: number,
  samples: number,
): Point[][] {
  const segments: Point[][] = []
  let current: Point[] = []
  for (let i = 0; i <= samples; i += 1) {
    const x = xMin + ((xMax - xMin) * i) / samples
    const y = f(x)
    if (Number.isFinite(y)) {
      current.push({ x, y })
    } else if (current.length > 0) {
      segments.push(current)
      current = []
    }
  }
  if (current.length > 0) segments.push(current)
  return segments
}

/** "Nice" tick positions (multiples of 1, 2 or 5 × 10ⁿ) covering [min, max]. */
export function niceTicks(min: number, max: number, targetCount: number): number[] {
  if (!(max > min) || targetCount < 1) return []
  const rough = (max - min) / targetCount
  const magnitude = 10 ** Math.floor(Math.log10(rough))
  const residual = rough / magnitude
  // Round the rough step up to the next 1, 2, 5 or 10 (× magnitude).
  const step = (residual <= 1 ? 1 : residual <= 2 ? 2 : residual <= 5 ? 5 : 10) * magnitude
  const ticks: number[] = []
  for (let t = Math.ceil(min / step) * step; t <= max + step * 1e-9; t += step) {
    // Snap away floating-point noise such as 0.30000000000000004.
    ticks.push(Number(t.toPrecision(12)))
  }
  return ticks
}

/**
 * A short axis label. Ordinary numbers keep their digits; very large or very
 * small ones use at most three significant digits and an exponent without a
 * plus sign, so 1e47 stays "1e47" rather than "1e+47" or 48 digits.
 */
export function compactTick(t: number): string {
  if (t === 0 || !Number.isFinite(t)) return String(t)
  const a = Math.abs(t)
  if (a >= 1e-3 && a < 1e5) return String(t)
  const [mantissa, exponent] = t.toExponential().split('e')
  return `${Number(Number(mantissa).toPrecision(3))}e${Number(exponent)}`
}

/**
 * The x interval to draw for a point x on a function usually shown over
 * `usual`. Inside the usual range the window is the usual range. A point just
 * outside widens it; a point far outside (the widened window would be more
 * than twice as wide) gets a window of the usual width centred on it, so the
 * curve near the point is not squashed by values far away. A point outside
 * the domain (`defined` false) is never centred on, because the window would
 * hold no curve at all: the widened window shows the curve and how far away
 * the point is. 8% padding is added on both sides.
 */
export function viewWindow(usual: readonly [number, number], x: number, defined = true): [number, number] {
  const span = usual[1] - usual[0]
  let lo = Math.min(usual[0], x)
  let hi = Math.max(usual[1], x)
  if (defined && hi - lo > 2 * span) {
    lo = x - span / 2
    hi = x + span / 2
  }
  const pad = (hi - lo) * 0.08
  return [lo - pad, hi + pad]
}

/** The two end points of the straight line through `point` with `slope`, across [xMin, xMax]. */
export function lineAcross(point: Point, slope: number, xMin: number, xMax: number): [Point, Point] {
  return [
    { x: xMin, y: point.y + slope * (xMin - point.x) },
    { x: xMax, y: point.y + slope * (xMax - point.x) },
  ]
}
