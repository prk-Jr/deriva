/**
 * Tests for the Attention Explorer maths.
 *
 * Fixtures marked "attn_weights" are the numbers printed by the Part X example
 * `cargo run -p deriva-attention --example attn_weights` (four decimals), which
 * Implementation lesson 2 (Scaled Dot-Product Attention, step 6) also records.
 */
import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  allowedMaxima, attention, causalMask, formatEntry, fullMask, maskedSoftmax, parseEntry, rawScores, scaleScores,
  strongestKeys, unshiftedFailures, unshiftedSoftmax, weightedSum, type Matrix, type Result,
} from './attention.ts'

function value<T>(r: Result<T>): T {
  assert.ok(r.ok, r.ok ? '' : r.error)
  return r.value
}
function error(r: Result<unknown>): string {
  assert.equal(r.ok, false, 'expected an error')
  return r.ok ? '' : r.error
}
/** Equal to the printed four decimals: within half a unit of the last digit. */
function close(actual: Matrix, printed: Matrix): void {
  assert.equal(actual.length, printed.length)
  actual.forEach((row, i) => row.forEach((x, j) => assert.ok(Math.abs(x - printed[i][j]) <= 5e-5, `[${i}][${j}] = ${x}, printed ${printed[i][j]}`)))
}
const rowSums = (m: Matrix): number[] => m.map((r) => r.reduce((s, x) => s + x, 0))

// attn_weights: the input X; the head's projections are identities, so Q = K = V = X.
const X = [[1, 0], [0, 1], [1, 1]]

describe('scores', () => {
  it('scales Q Kᵀ by 1/√d_k (attn_weights "scores")', () => {
    const scaled = value(scaleScores(value(rawScores(X, X)), 2))
    close(scaled, [[0.7071, 0, 0.7071], [0, 0.7071, 0.7071], [0.7071, 0.7071, 1.4142]])
    // Multiplication by the reciprocal, as in the Rust code: bit for bit.
    assert.equal(scaled[0][0], 1 * (1 / Math.sqrt(2)))
  })
  it('divides by the temperature, and τ = 1 changes nothing', () => {
    const raw = value(rawScores(X, X))
    assert.deepEqual(value(scaleScores(raw, 2, 1)), value(scaleScores(raw, 2)))
    close(value(scaleScores(raw, 2, 2)), [[0.3536, 0, 0.3536], [0, 0.3536, 0.3536], [0.3536, 0.3536, 0.7071]])
  })
  it('rejects mismatched or malformed inputs with a reason', () => {
    assert.match(error(rawScores(X, [[1, 2, 3]])), /width 2 but K has width 3/)
    assert.match(error(rawScores([], X)), /Q has no rows/)
    assert.match(error(rawScores([[1, 2], [3]], X)), /Q row 1 has 1 entries/)
    assert.match(error(rawScores([[]], X)), /Q has no columns/)
    assert.match(error(scaleScores([[1]], 2, 0)), /temperature/)
    assert.match(error(scaleScores([[1]], 2, -1)), /temperature/)
    assert.match(error(scaleScores([[1]], 2, NaN)), /temperature/)
    assert.match(error(scaleScores([[1]], 0)), /d_k/)
  })
})

describe('masks', () => {
  it('builds the lower-triangular causal mask', () => {
    assert.deepEqual(causalMask(3), [[1, 0, 0], [1, 1, 0], [1, 1, 1]])
    assert.deepEqual(fullMask(2, 3), [[1, 1, 1], [1, 1, 1]])
  })
  it('takes the maximum over allowed scores only, keeping NaN', () => {
    // The Rust unit test maxima_ignore_masked_scores_but_not_nan.
    const maxima = allowedMaxima([[1, 9], [NaN, 2]], [[1, 0], [1, 1]])
    assert.equal(maxima[0], 1)
    assert.ok(Number.isNaN(maxima[1]))
  })
  it('rejects masks that masked_softmax rejects', () => {
    assert.match(error(maskedSoftmax([[1, 2]], [[1]])), /shape \[1, 2\]/)
    assert.match(error(maskedSoftmax([[1, 2]], [[1, 0.5]])), /0\.5; it must be 0 or 1/)
    assert.match(error(maskedSoftmax([[1, 2], [3, 4]], [[1, 0], [0, 0]])), /mask row 1 allows no position/)
  })
})

describe('masked softmax', () => {
  it('matches attn_weights without and with the causal mask', () => {
    const scaled = value(scaleScores(value(rawScores(X, X)), 2))
    const full = value(maskedSoftmax(scaled, fullMask(3, 3))).weights
    close(full, [[0.4011, 0.1978, 0.4011], [0.1978, 0.4011, 0.4011], [0.2483, 0.2483, 0.5035]])
    const causal = value(maskedSoftmax(scaled, causalMask(3))).weights
    close(causal, [[1, 0, 0], [0.3302, 0.6698, 0], [0.2483, 0.2483, 0.5035]])
    for (const s of [...rowSums(full), ...rowSums(causal)]) assert.ok(Math.abs(s - 1) < 1e-12)
  })
  it('gives masked positions weight exactly 0', () => {
    const { weights, exponentials } = value(maskedSoftmax([[0, 1000], [1, 2]], causalMask(2)))
    assert.equal(weights[0][1], 0)
    assert.equal(exponentials[0][1], 0)
  })
  it('shifts so the largest allowed exponential is exactly 1', () => {
    const steps = value(maskedSoftmax([[0, 0], [1, 2]], causalMask(2)))
    assert.deepEqual(steps.maxima, [0, 2])
    assert.deepEqual(steps.shifted, [[0, 0], [-1, 0]])
    assert.equal(steps.exponentials[1][1], 1)
    assert.ok(steps.totals.every((t) => t >= 1))
  })
  it('is unchanged by a shared shift or a huge masked score (attn_weights stability lines)', () => {
    for (const scores of [[[0, 0], [1, 2]], [[1000, 0], [1001, 1002]], [[0, 1000], [1, 2]]]) {
      close(value(maskedSoftmax(scores, causalMask(2))).weights, [[1, 0], [0.2689, 0.7311]])
    }
  })
  it('agrees with the unshifted formula for small scores, which overflows to NaN for large ones', () => {
    const small = [[0.5, -1, 2]]
    const shifted = value(maskedSoftmax(small, fullMask(1, 3))).weights
    value(unshiftedSoftmax(small, fullMask(1, 3)))[0].forEach((w, j) => assert.ok(Math.abs(w - shifted[0][j]) < 1e-15))
    const large = [[1000, 1002]]
    close(value(maskedSoftmax(large, fullMask(1, 2))).weights, [[0.1192, 0.8808]])
    assert.ok(value(unshiftedSoftmax(large, fullMask(1, 2)))[0].every(Number.isNaN))
  })
  it('tells overflow from underflow in the unshifted softmax', () => {
    const scores = [[1000, 1002], [-2000, -2001], [1, 2], [-2000, 0]]
    assert.deepEqual(value(unshiftedFailures(scores, fullMask(4, 2))), ['overflow', 'underflow', null, null])
    // Every unshifted row that fails is NaN, and the shifted weights are finite.
    const plain = value(unshiftedSoftmax(scores, fullMask(4, 2)))
    assert.ok(plain[0].every(Number.isNaN) && plain[1].every(Number.isNaN))
    assert.ok(value(maskedSoftmax(scores, fullMask(4, 2))).weights.flat().every(Number.isFinite))
    // A masked key does not count: row 1 has one allowed key, which underflows alone.
    assert.deepEqual(value(unshiftedFailures([[0, 5000], [-2000, 5000]], causalMask(2))), [null, 'overflow'])
    assert.deepEqual(value(unshiftedFailures([[-2000, 5000]], [[1, 0]])), ['underflow'])
    assert.deepEqual(value(unshiftedFailures([[NaN, 1]], fullMask(1, 2))), [null])
  })

  it('makes a row NaN for a NaN or infinite score, allowed or masked, and leaves other rows alone', () => {
    const mask = causalMask(2)
    for (const bad of [NaN, Infinity, -Infinity]) {
      // Masked entry (row 0, column 1): (bad − m) · 0 is NaN for NaN and ±inf.
      const masked = value(maskedSoftmax([[0, bad], [1, 2]], mask)).weights
      assert.ok(masked[0].every(Number.isNaN), `masked ${bad}`)
      close([masked[1]], [[0.2689, 0.7311]])
    }
    for (const bad of [NaN, Infinity]) {
      const allowed = value(maskedSoftmax([[0, 0], [bad, 2]], mask)).weights
      assert.ok(allowed[1].every(Number.isNaN), `allowed ${bad}`)
      assert.deepEqual(allowed[0], [1, 0])
    }
  })
})

describe('output', () => {
  it('matches attn_weights "output" without and with the causal mask', () => {
    close(value(attention(X, X, X, { causal: false })).output, [[0.8022, 0.5989], [0.5989, 0.8022], [0.7517, 0.7517]])
    close(value(attention(X, X, X, { causal: true })).output, [[1, 0], [0.3302, 0.6698], [0.7517, 0.7517]])
  })
  it('is the weighted average of the value rows', () => {
    assert.deepEqual(value(weightedSum([[0.25, 0.75]], [[4, 0], [0, 8]])), [[1, 6]])
    assert.match(error(weightedSum([[0.5, 0.5]], [[1]])), /2 keys but V has 1 rows/)
  })
  it('keeps every intermediate step and checks shapes', () => {
    const steps = value(attention(X, X, X, { causal: true, temperature: 1 }))
    assert.deepEqual(steps.raw, [[1, 0, 1], [0, 1, 1], [1, 1, 2]])
    assert.deepEqual(steps.mask, causalMask(3))
    assert.match(error(attention(X, X, [[1, 2]], { causal: false })), /K has 3 rows but V has 1/)
    assert.match(error(attention([[1, 0]], X, X, { causal: true })), /causal mask needs as many queries as keys/)
    assert.equal(value(attention([[1, 0]], X, X, { causal: false })).weights[0].length, 3)
    assert.match(error(attention(X, X, X, { causal: false, temperature: 0 })), /temperature/)
  })
  it('passes a NaN in V through to the outputs that read it', () => {
    const out = value(attention(X, X, [[NaN, 0], [0, 1], [1, 1]], { causal: true })).output
    assert.ok(out.every((row) => Number.isNaN(row[0])))
    assert.equal(out[0][1], 0)
  })
})

describe('strongest keys', () => {
  it('names one key, every tied key, or none for a NaN row', () => {
    assert.deepEqual(strongestKeys([0.3302, 0.6698, 0], [1, 1, 0]), [1])
    const tied = value(attention(X, X, X, { causal: false })).weights[0]
    assert.deepEqual(strongestKeys(tied, [1, 1, 1]), [0, 2])
    assert.deepEqual(strongestKeys([1 / 3, 1 / 3, 1 / 3], [1, 1, 1]), [0, 1, 2])
    assert.deepEqual(strongestKeys([0.2, 0.8, 0], [1, 0, 1]), [0])
    assert.equal(strongestKeys([NaN, NaN], [1, 1]), null)
  })
})

describe('text', () => {
  it('formats entries like the Rust examples, without the sign of a rounded zero', () => {
    assert.equal(formatEntry(0.70710678), '0.7071')
    // Rust's {:7.4} prints -0.0000 here; the explorer drops the sign of a rounded zero.
    assert.equal(formatEntry(-0.00001), '0.0000')
    assert.equal(formatEntry(-0), '0.0000')
    assert.equal(formatEntry(NaN), 'NaN')
    assert.equal(formatEntry(Infinity), 'inf')
    assert.equal(formatEntry(-Infinity), '-inf')
  })
  it('parses typed entries, including NaN and infinities', () => {
    assert.equal(parseEntry(' 1.5 '), 1.5)
    assert.equal(parseEntry('-2e1'), -20)
    assert.ok(Number.isNaN(parseEntry('NaN') ?? 0))
    assert.equal(parseEntry('inf'), Infinity)
    assert.equal(parseEntry('-inf'), -Infinity)
    assert.equal(parseEntry(''), null)
    assert.equal(parseEntry('1e'), null)
    assert.equal(parseEntry('1e999'), null)
  })
})
