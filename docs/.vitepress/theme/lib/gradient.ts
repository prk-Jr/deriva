/**
 * Maths for the Gradient Explorer: functions of two variables, their exact
 * gradients, numerical partial derivatives, gradient descent, and the grid
 * sampling and contour tracing used to draw the surface from above.
 *
 * Partial derivatives are estimated with the same central difference the
 * learner builds in Part I (`centralDifference` from finite-difference.ts),
 * applied to one variable at a time while the other is held fixed.
 */
import { centralDifference, type Estimate } from './finite-difference.ts'

export type Function2 = (x: number, y: number) => number

/** A 2-D vector in mathematical coordinates. */
export interface Vec2 {
  readonly x: number
  readonly y: number
}

export interface Surface {
  readonly id: string
  /** Plain-text label for selectors and screen readers. */
  readonly label: string
  readonly f: Function2
  /** Exact gradient (∂f/∂x, ∂f/∂y). */
  readonly grad: (x: number, y: number) => Vec2
  readonly gradLabel: string
  readonly xRange: readonly [number, number]
  readonly yRange: readonly [number, number]
  readonly start: Vec2
  /** A learning rate that converges from `start`. */
  readonly learningRate: number
  /** Short description of the shape. */
  readonly note: string
}

export const SURFACES: readonly Surface[] = [
  {
    id: 'bowl',
    label: 'f(x, y) = x² + 3y²',
    f: (x, y) => x * x + 3 * y * y,
    grad: (x, y) => ({ x: 2 * x, y: 6 * y }),
    gradLabel: '∇f = (2x, 6y)',
    xRange: [-3, 3],
    yRange: [-2, 2],
    start: { x: -2.5, y: 1.5 },
    learningRate: 0.1,
    note: 'An elongated bowl with one minimum at (0, 0). It is steeper along y than along x.',
  },
  {
    id: 'rosenbrock',
    label: 'f(x, y) = (1 − x)² + 100(y − x²)²',
    f: (x, y) => (1 - x) ** 2 + 100 * (y - x * x) ** 2,
    grad: (x, y) => ({
      x: -2 * (1 - x) - 400 * x * (y - x * x),
      y: 200 * (y - x * x),
    }),
    gradLabel: '∇f = (−2(1 − x) − 400x(y − x²), 200(y − x²))',
    xRange: [-2, 2],
    yRange: [-1, 3],
    start: { x: -1.5, y: 2 },
    learningRate: 0.001,
    note: 'The Rosenbrock function: a curved, flat-bottomed valley with its minimum at (1, 1).',
  },
  {
    id: 'saddle',
    label: 'f(x, y) = x² − y²',
    f: (x, y) => x * x - y * y,
    grad: (x, y) => ({ x: 2 * x, y: -2 * y }),
    gradLabel: '∇f = (2x, −2y)',
    xRange: [-2, 2],
    yRange: [-2, 2],
    start: { x: 1.5, y: 0.01 },
    learningRate: 0.1,
    note: 'A saddle: (0, 0) has zero gradient but is a minimum along x and a maximum along y.',
  },
]

export function findSurface(id: string): Surface {
  return SURFACES.find((s) => s.id === id) ?? SURFACES[0]
}

/** Central-difference estimates of ∂f/∂x (y held fixed) and ∂f/∂y (x held fixed). */
export function numericalGradient(
  f: Function2,
  x: number,
  y: number,
  h: number,
): { readonly x: Estimate; readonly y: Estimate } {
  return {
    x: centralDifference((t) => f(t, y), x, h),
    y: centralDifference((t) => f(x, t), y, h),
  }
}

export function norm(v: Vec2): number {
  return Math.hypot(v.x, v.y)
}

export interface DescentStep {
  readonly point: Vec2
  readonly value: number
  readonly grad: Vec2
}

export interface DescentPath {
  readonly steps: readonly DescentStep[]
  /** True when the iterates left any sensible region or became non-finite. */
  readonly diverged: boolean
}

/** Iterates are called diverged once a coordinate exceeds this magnitude. */
export const DIVERGENCE_LIMIT = 1e6

/**
 * Gradient descent: p_{k+1} = p_k − η ∇f(p_k), for `iterations` updates.
 * Returns the starting point plus every iterate, stopping early on divergence.
 */
export function gradientDescent(
  surface: Pick<Surface, 'f' | 'grad'>,
  start: Vec2,
  learningRate: number,
  iterations: number,
): DescentPath {
  const steps: DescentStep[] = []
  let p = start
  for (let k = 0; k <= iterations; k += 1) {
    const value = surface.f(p.x, p.y)
    const g = surface.grad(p.x, p.y)
    const finite = [p.x, p.y, value, g.x, g.y].every(Number.isFinite)
    if (!finite || Math.abs(p.x) > DIVERGENCE_LIMIT || Math.abs(p.y) > DIVERGENCE_LIMIT) {
      return { steps, diverged: true }
    }
    steps.push({ point: p, value, grad: g })
    if (k === iterations) break
    p = { x: p.x - learningRate * g.x, y: p.y - learningRate * g.y }
  }
  return { steps, diverged: false }
}

/** f sampled on an (nx + 1) × (ny + 1) lattice; values[j][i] is at (xs[i], ys[j]). */
export interface Grid {
  readonly xs: readonly number[]
  readonly ys: readonly number[]
  readonly values: readonly (readonly number[])[]
  readonly min: number
  readonly max: number
}

export function sampleGrid(
  f: Function2,
  xRange: readonly [number, number],
  yRange: readonly [number, number],
  nx: number,
  ny: number,
): Grid {
  const xs = Array.from({ length: nx + 1 }, (_, i) => xRange[0] + ((xRange[1] - xRange[0]) * i) / nx)
  const ys = Array.from({ length: ny + 1 }, (_, j) => yRange[0] + ((yRange[1] - yRange[0]) * j) / ny)
  const values = ys.map((y) => xs.map((x) => f(x, y)))
  const flat = values.flat()
  return { xs, ys, values, min: Math.min(...flat), max: Math.max(...flat) }
}

/**
 * Maps a value to [0, 1] for shading. A logarithmic scale is used so that a
 * surface with a huge range (Rosenbrock) still shows structure near its minimum.
 */
export function shade(value: number, min: number, max: number): number {
  if (!(max > min)) return 0
  const t = Math.log1p(value - min) / Math.log1p(max - min)
  return Math.min(1, Math.max(0, t))
}

/** Contour levels spaced evenly on the same logarithmic scale as `shade`. */
export function contourLevels(min: number, max: number, count: number): number[] {
  if (!(max > min) || count < 1) return []
  const top = Math.log1p(max - min)
  return Array.from({ length: count }, (_, k) => min + Math.expm1((top * (k + 1)) / (count + 1)))
}

export type Segment = readonly [Vec2, Vec2]

/**
 * Marching squares: the line segments where the sampled surface crosses
 * `level`. Each grid cell is examined on its own; crossing points on the cell
 * edges are found by linear interpolation.
 */
export function contourSegments(grid: Grid, level: number): Segment[] {
  const segments: Segment[] = []
  const { xs, ys, values } = grid
  const cross = (a: Vec2, va: number, b: Vec2, vb: number): Vec2 => {
    const t = (level - va) / (vb - va)
    return { x: a.x + t * (b.x - a.x), y: a.y + t * (b.y - a.y) }
  }
  for (let j = 0; j + 1 < ys.length; j += 1) {
    for (let i = 0; i + 1 < xs.length; i += 1) {
      // Corners counter-clockwise from bottom-left.
      const corners: [Vec2, number][] = [
        [{ x: xs[i], y: ys[j] }, values[j][i]],
        [{ x: xs[i + 1], y: ys[j] }, values[j][i + 1]],
        [{ x: xs[i + 1], y: ys[j + 1] }, values[j + 1][i + 1]],
        [{ x: xs[i], y: ys[j + 1] }, values[j + 1][i]],
      ]
      const points: Vec2[] = []
      for (let e = 0; e < 4; e += 1) {
        const [pa, va] = corners[e]
        const [pb, vb] = corners[(e + 1) % 4]
        if ((va < level) !== (vb < level)) points.push(cross(pa, va, pb, vb))
      }
      if (points.length === 2) segments.push([points[0], points[1]])
      else if (points.length === 4) {
        // Saddle cell: pair crossings using the cell-centre value.
        const centre = (corners[0][1] + corners[1][1] + corners[2][1] + corners[3][1]) / 4
        const firstBelow = corners[0][1] < level
        if ((centre < level) === firstBelow) {
          segments.push([points[0], points[1]], [points[2], points[3]])
        } else {
          segments.push([points[0], points[3]], [points[1], points[2]])
        }
      }
    }
  }
  return segments
}
