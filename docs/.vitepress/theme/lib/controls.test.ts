import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  formatControlValue,
  logStopCount,
  logStopIndex,
  logStopValue,
  parseNumberInput,
  rejectReason,
} from './controls.ts'

describe('parseNumberInput', () => {
  it('accepts plain decimals and scientific notation', () => {
    assert.equal(parseNumberInput('0.05'), 0.05)
    assert.equal(parseNumberInput(' -2 '), -2)
    assert.equal(parseNumberInput('.5'), 0.5)
    assert.equal(parseNumberInput('1e-8'), 1e-8)
    assert.equal(parseNumberInput('3.2E+4'), 32000)
  })
  it('rejects empty, partial and non-finite input', () => {
    for (const text of ['', ' ', '1e-', '-', '.', 'e5', 'abc', '1,5', 'Infinity', 'NaN', '1e400']) {
      assert.equal(parseNumberInput(text), null, text)
    }
  })
})

describe('formatControlValue', () => {
  it('uses plain decimals for ordinary sizes', () => {
    assert.equal(formatControlValue(0.3), '0.3')
    assert.equal(formatControlValue(0.05), '0.05')
    assert.equal(formatControlValue(0.001), '0.001')
    assert.equal(formatControlValue(1), '1')
    assert.equal(formatControlValue(-2.5), '-2.5')
    assert.equal(formatControlValue(10 ** -0.5), '0.3162')
  })
  it('uses short scientific notation for tiny and huge values', () => {
    assert.equal(formatControlValue(1e-8), '1e-8')
    assert.equal(formatControlValue(3.2e-9), '3.2e-9')
    assert.equal(formatControlValue(1e-12), '1e-12')
    assert.equal(formatControlValue(2.5e7), '2.5e7')
  })
  it('shows typed values in full when asked for twelve digits', () => {
    assert.equal(formatControlValue(3.14159, 12), '3.14159')
    assert.equal(formatControlValue(0.12345, 12), '0.12345')
    assert.equal(formatControlValue(1.2345e-9, 12), '1.2345e-9')
    assert.equal(formatControlValue(0.3, 12), '0.3')
    assert.equal(formatControlValue(1e-8, 12), '1e-8')
  })
  it('handles zero and non-finite values', () => {
    assert.equal(formatControlValue(0), '0')
    assert.equal(formatControlValue(-0), '0')
    assert.equal(formatControlValue(Number.NaN), 'NaN')
  })
})

describe('log slider stops', () => {
  it('covers 1 to 9 times each power of ten and ends on the top power', () => {
    assert.equal(logStopCount(-12, 0), 109)
    assert.equal(logStopValue(0, -12, 0), 1e-12)
    assert.equal(logStopValue(108, -12, 0), 1)
    assert.equal(logStopValue(107, -12, 0), 0.9)
    assert.equal(logStopValue(101, -12, 0), 0.3)
    assert.equal(logStopValue(-5, -12, 0), 1e-12)
    assert.equal(logStopValue(500, -12, 0), 1)
  })
  it('gives every stop a short, round label', () => {
    for (let i = 0; i < logStopCount(-12, 0); i += 1) {
      assert.match(formatControlValue(logStopValue(i, -12, 0)), /^(\d(\.\d+)?|\de-\d+)$/)
    }
  })
  it('maps values back to the nearest stop', () => {
    for (let i = 0; i < logStopCount(-4, 1); i += 1) {
      assert.equal(logStopIndex(logStopValue(i, -4, 1), -4, 1), i)
    }
    assert.equal(logStopValue(logStopIndex(0.31, -12, 0), -12, 0), 0.3)
    assert.equal(logStopIndex(1e-20, -12, 0), 0)
    assert.equal(logStopIndex(50, -12, 0), 108)
    assert.equal(logStopIndex(0, -12, 0), 0)
  })
})

describe('rejectReason', () => {
  it('accepts values inside the bounds', () => {
    assert.equal(rejectReason(0.05, { positive: true }), null)
    assert.equal(rejectReason(-3, { min: -3, max: 3 }), null)
  })
  it('explains why a value is rejected', () => {
    assert.match(rejectReason(null, {}) ?? '', /Enter a number/)
    assert.match(rejectReason(0, { positive: true }) ?? '', /greater than 0/)
    assert.match(rejectReason(-1, { positive: true }) ?? '', /greater than 0/)
    assert.match(rejectReason(5, { max: 3 }) ?? '', /at most 3/)
    assert.match(rejectReason(-5, { min: -3 }) ?? '', /at least -3/)
  })
})
