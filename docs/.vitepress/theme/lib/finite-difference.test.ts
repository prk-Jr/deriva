/**
 * Tests for the Visual Laboratory maths, run with Node's built-in test runner:
 *
 *     cd docs && npm test
 *
 * Several cases use exactly the same inputs as the Rust tests in the
 * implementation lesson, so the browser and the Rust code are checked against
 * the same expectations.
 */
import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  EXAMPLE_FUNCTIONS,
  centralDifference,
  compactTick,
  findFunction,
  forwardDifference,
  lineAcross,
  niceTicks,
  sampleCurve,
  viewWindow,
} from './finite-difference.ts'

const square = (x: number): number => x * x

function value(estimate: ReturnType<typeof forwardDifference>): number {
  assert.ok(estimate.ok, estimate.ok ? '' : estimate.reason)
  return estimate.value
}

function reason(estimate: ReturnType<typeof forwardDifference>): string {
  assert.equal(estimate.ok, false, 'expected an error')
  return estimate.ok ? '' : estimate.reason
}

describe('finite differences (mirrors deriva-core)', () => {
  it('forward difference on x² overshoots by exactly h', () => {
    assert.equal(value(forwardDifference(square, 3, 0.5)), 6.5)
  })

  it('central difference is exact on x²', () => {
    assert.equal(value(centralDifference(square, 3, 0.5)), 6)
  })

  it('agrees with the Rust example output for sin at x = 1, h = 1e-3', () => {
    // Values printed by `cargo run --example numerical_derivative` (the
    // example built in the implementation lesson).
    //
    // Agreement is checked to a tolerance, not bit-for-bit. The difference
    // formulas are identical, but `Math.sin` in the browser and `f64::sin`
    // in Rust (which calls the platform maths library) are not required to
    // round identically in the last bit. Subtracting two nearly equal sine
    // values and dividing by a small h magnifies that last-bit difference;
    // on the machine where this was written the central estimates differed
    // around the 13th significant digit.
    const tolerance = 1e-11
    const forward = value(forwardDifference(Math.sin, 1, 1e-3))
    const central = value(centralDifference(Math.sin, 1, 1e-3))
    assert.ok(Math.abs(forward - 0.539881480360327) < tolerance, `forward ${forward}`)
    assert.ok(Math.abs(central - 0.540302215817745) < tolerance, `central ${central}`)
  })

  it('rejects invalid steps and points', () => {
    for (const h of [0, -0, -1e-3, Number.NaN, Number.POSITIVE_INFINITY]) {
      assert.match(reason(forwardDifference(square, 1, h)), /greater than zero/, `forward h=${h}`)
      assert.match(reason(centralDifference(square, 1, h)), /greater than zero/, `central h=${h}`)
    }
    assert.match(reason(forwardDifference(square, Number.NaN, 1e-3)), /non-finite point/)
    assert.match(reason(centralDifference(square, Number.NaN, 1e-3)), /non-finite point/)
  })

  it('rejects steps too small to change x', () => {
    assert.match(reason(forwardDifference(square, 1, 1e-17)), /too small/)
    assert.match(reason(centralDifference(square, 1, 1e-17)), /too small/)
  })

  it('central difference refuses when only the left sample collapses onto x', () => {
    const x = -2
    const h = 1.5e-16
    assert.notEqual(x + h, x)
    assert.equal(x - h, x)
    assert.equal(forwardDifference(square, x, h).ok, true)
    assert.match(reason(centralDifference(square, x, h)), /too small/)
  })

  it('rejects steps whose sample points overflow', () => {
    assert.match(reason(forwardDifference(Math.atan, Number.MAX_VALUE, 1e300)), /overflows/)
    assert.match(reason(centralDifference(Math.atan, -Number.MAX_VALUE, 1e300)), /overflows/)
  })

  it('central difference handles huge steps without overflowing 2h', () => {
    const slope = value(centralDifference((x) => x * 1e-10, 0, Number.MAX_VALUE))
    assert.ok(Math.abs(slope - 1e-10) < 1e-24, `slope ${slope}`)
  })

  it('reports a non-finite value at the right-hand sample', () => {
    const reciprocal = (x: number): number => 1 / x
    assert.match(reason(forwardDifference(reciprocal, -1e-3, 1e-3)), /non-finite value Infinity at 0/)
    assert.match(reason(centralDifference(reciprocal, -1e-3, 1e-3)), /non-finite value Infinity at 0/)
  })

  it('reports an overflowing quotient', () => {
    const step = (x: number): number => (x > 0 ? Number.MAX_VALUE : -Number.MAX_VALUE)
    assert.match(reason(centralDifference(step, 0, 1)), /estimate is not finite/)
  })

  it('reports evaluation outside the domain instead of returning NaN', () => {
    assert.match(reason(centralDifference(Math.sqrt, 0, 1e-4)), /non-finite value NaN at -0.0001/)
  })
})

describe('example functions', () => {
  it('every analytic derivative agrees with the central difference', () => {
    for (const fn of EXAMPLE_FUNCTIONS) {
      const [lo, hi] = fn.xRange
      for (const x of [lo + 0.37 * (hi - lo), lo + 0.81 * (hi - lo)]) {
        const exact = fn.df(x)
        assert.notEqual(exact, null, `${fn.id} should be differentiable at ${x}`)
        const estimate = value(centralDifference(fn.f, x, 1e-5))
        assert.ok(
          Math.abs(estimate - (exact as number)) < 1e-6,
          `${fn.id} at ${x}: ${estimate} vs ${exact}`,
        )
      }
    }
  })

  it('marks non-differentiable points as null', () => {
    assert.equal(findFunction('abs').df(0), null)
    assert.equal(findFunction('sqrt').df(0), null)
  })

  it('falls back to the first function for unknown ids', () => {
    assert.equal(findFunction('does-not-exist').id, EXAMPLE_FUNCTIONS[0].id)
  })
})

describe('plot helpers', () => {
  it('splits curves where the function is undefined', () => {
    const segments = sampleCurve((x) => (x < 0 ? Number.NaN : x), -1, 1, 20)
    assert.equal(segments.length, 1)
    assert.ok(segments[0].every((p) => p.x >= 0))
  })

  it('produces nice, noise-free ticks', () => {
    assert.deepEqual(niceTicks(0, 1, 5), [0, 0.2, 0.4, 0.6, 0.8, 1])
    assert.deepEqual(niceTicks(-3, 3, 6), [-3, -2, -1, 0, 1, 2, 3])
    assert.deepEqual(niceTicks(1, 1, 5), [])
  })

  it('labels ticks compactly, with at most six characters for huge or tiny values', () => {
    assert.equal(compactTick(0), '0')
    assert.equal(compactTick(-2.5), '-2.5')
    assert.equal(compactTick(10000), '10000')
    assert.equal(compactTick(1e47), '1e47')
    assert.equal(compactTick(1.5e44), '1.5e44')
    assert.equal(compactTick(-2e5), '-2e5')
    assert.equal(compactTick(0.0002), '2e-4')
    assert.equal(compactTick(123456789), '1.23e8')
    for (const t of niceTicks(0, Math.exp(108), 6)) assert.ok(compactTick(t).length <= 6, compactTick(t))
  })

  it('keeps the usual window, widens it a little, or centres on a far point', () => {
    const near = (a: number[], b: number[]): void => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-12, `${a} vs ${b}`))
    near(viewWindow([-3, 3], 1), [-3.48, 3.48])
    near(viewWindow([-3, 3], 5), [-3.64, 5.64])
    near(viewWindow([-3, 3], 100), [96.52, 103.48])
    near(viewWindow([-3, 3], -100), [-103.48, -96.52])
  })

  it('does not centre on a far point outside the domain, so the curve stays in view', () => {
    const sqrt = findFunction('sqrt')
    for (const x of [-50, -100]) {
      const [lo, hi] = viewWindow(sqrt.xRange, x, Number.isFinite(sqrt.f(x)))
      assert.ok(lo < x && hi > sqrt.xRange[1], `${x}: [${lo}, ${hi}]`)
      assert.ok(sampleCurve(sqrt.f, lo, hi, 200).flat().length > 0)
    }
  })

  it('a far point on eˣ is drawn with the curve around it, not squashed against the axis', () => {
    const exp = findFunction('exp')
    const [lo, hi] = viewWindow(exp.xRange, 100)
    const ys = sampleCurve(exp.f, lo, hi, 200).flat().map((p) => p.y)
    const share = (exp.f(100) - Math.min(...ys)) / (Math.max(...ys) - Math.min(...ys))
    assert.ok(share > 0.01 && share < 0.5, `f(100) sits at ${share} of the y-range`)
  })

  it('draws a line through a point with the requested slope', () => {
    const [a, b] = lineAcross({ x: 1, y: 1 }, 2, -1, 3)
    assert.deepEqual(a, { x: -1, y: -3 })
    assert.deepEqual(b, { x: 3, y: 5 })
  })
})
