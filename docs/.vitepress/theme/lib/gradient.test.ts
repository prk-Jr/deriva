/** Tests for the Gradient Explorer maths (run with `npm test` from docs/). */
import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  SURFACES,
  contourLevels,
  contourSegments,
  findSurface,
  gradientDescent,
  numericalGradient,
  sampleGrid,
  shade,
} from './gradient.ts'

function ok(estimate: { ok: boolean; value?: number; reason?: string }): number {
  assert.ok(estimate.ok, estimate.reason)
  return estimate.value as number
}

describe('surfaces', () => {
  it('every exact gradient agrees with central differences', () => {
    for (const s of SURFACES) {
      for (const [x, y] of [
        [0.3, -0.7],
        [-1.2, 0.9],
        [s.start.x, s.start.y],
      ]) {
        const exact = s.grad(x, y)
        const num = numericalGradient(s.f, x, y, 1e-5)
        const tol = 1e-5 * Math.max(1, Math.abs(exact.x), Math.abs(exact.y))
        assert.ok(Math.abs(ok(num.x) - exact.x) < tol, `${s.id} ∂x at (${x},${y})`)
        assert.ok(Math.abs(ok(num.y) - exact.y) < tol, `${s.id} ∂y at (${x},${y})`)
      }
    }
  })

  it('the bowl gradient at (1, 1) is (2, 6)', () => {
    assert.deepEqual(findSurface('bowl').grad(1, 1), { x: 2, y: 6 })
  })

  it('falls back to the first surface for unknown ids', () => {
    assert.equal(findSurface('nope').id, SURFACES[0].id)
  })
})

describe('gradient descent', () => {
  const bowl = findSurface('bowl')

  it('takes the documented first step on the bowl', () => {
    // p1 = (1, 1) − 0.1 · (2, 6) = (0.8, 0.4)
    const path = gradientDescent(bowl, { x: 1, y: 1 }, 0.1, 1)
    const p1 = path.steps[1].point
    assert.ok(Math.abs(p1.x - 0.8) < 1e-15 && Math.abs(p1.y - 0.4) < 1e-15)
  })

  it('converges on the bowl with η = 0.1', () => {
    const path = gradientDescent(bowl, bowl.start, 0.1, 100)
    assert.equal(path.diverged, false)
    assert.equal(path.steps.length, 101)
    assert.ok(path.steps[100].value < 1e-8, `final value ${path.steps[100].value}`)
  })

  it('oscillates without converging at η = 1/3 and diverges above it', () => {
    // Along y the update is y ← (1 − 6η) y: |1 − 6η| = 1 at η = 1/3.
    const edge = gradientDescent(bowl, { x: 0, y: 1 }, 1 / 3, 10)
    assert.ok(Math.abs(Math.abs(edge.steps[10].point.y) - 1) < 1e-12)
    const blowUp = gradientDescent(bowl, bowl.start, 0.4, 200)
    assert.equal(blowUp.diverged, true)
    assert.ok(blowUp.steps.length < 200)
  })

  it('makes slow progress along the Rosenbrock valley with its default rate', () => {
    const r = findSurface('rosenbrock')
    const path = gradientDescent(r, r.start, r.learningRate, 2000)
    assert.equal(path.diverged, false)
    const first = path.steps[0].value
    const last = path.steps[path.steps.length - 1].value
    // Measured: 12.5 → about 0.195 after 2000 steps.
    assert.ok(last < first / 50, `${first} → ${last}`)
    assert.ok(last > 0.1, 'should not have reached the minimum yet')
  })

  it('the saddle start escapes along y', () => {
    const s = findSurface('saddle')
    const path = gradientDescent(s, s.start, s.learningRate, 30)
    const end = path.steps[path.steps.length - 1].point
    assert.ok(Math.abs(end.x) < 0.01 && Math.abs(end.y) > 1, `end ${end.x}, ${end.y}`)
  })
})

describe('drawing helpers', () => {
  it('samples a grid with its extremes', () => {
    const g = sampleGrid((x, y) => x + y, [0, 1], [0, 2], 2, 4)
    assert.deepEqual(g.xs, [0, 0.5, 1])
    assert.equal(g.values.length, 5)
    assert.equal(g.min, 0)
    assert.equal(g.max, 3)
  })

  it('shade maps min to 0 and max to 1', () => {
    assert.equal(shade(5, 5, 50), 0)
    assert.equal(shade(50, 5, 50), 1)
    assert.equal(shade(1, 1, 1), 0)
  })

  it('contour levels lie strictly inside the range and increase', () => {
    const levels = contourLevels(0, 100, 5)
    assert.equal(levels.length, 5)
    assert.ok(levels.every((l, i) => l > 0 && l < 100 && (i === 0 || l > levels[i - 1])))
  })

  it('the level-1 contour of x² + y² is the unit circle', () => {
    const g = sampleGrid((x, y) => x * x + y * y, [-2, 2], [-2, 2], 40, 40)
    const segments = contourSegments(g, 1)
    assert.ok(segments.length > 20)
    for (const seg of segments) {
      for (const p of seg) assert.ok(Math.abs(Math.hypot(p.x, p.y) - 1) < 0.02)
    }
  })

  it('handles saddle cells', () => {
    const g = sampleGrid((x, y) => x * y, [-1, 1], [-1, 1], 1, 1)
    assert.equal(contourSegments(g, 0.1).length, 2)
  })
})
