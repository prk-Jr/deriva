/** Tests for the Neural Network Playground. Thresholds come from measured runs. */
import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  DATASET_IDS, DEFAULTS, accuracy, createNetwork, gradients, loss, makeDataset, mulberry32,
  predict, trainStep, type DatasetId, type Network,
} from './mlp.ts'

function train(id: DatasetId, hidden: number, steps: number, rate: number = DEFAULTS.learningRate): Network {
  const data = makeDataset(id)
  let net = createNetwork(hidden, DEFAULTS.seed)
  for (let i = 0; i < steps; i += 1) net = trainStep(net, data, rate).network
  return net
}

/** Every parameter of a network in one list, and a way back. */
const flat = (n: Network): number[] => [...n.w1.flat(), ...n.b1, ...n.w2, n.b2]
function unflat(p: readonly number[], h: number): Network {
  return {
    w1: Array.from({ length: h }, (_, j): [number, number] => [p[2 * j], p[2 * j + 1]]),
    b1: p.slice(2 * h, 3 * h),
    w2: p.slice(3 * h, 4 * h),
    b2: p[4 * h],
  }
}

describe('generator and data', () => {
  it('mulberry32 is deterministic and in [0, 1)', () => {
    const r = mulberry32(1)
    assert.equal(r(), 0.6270739405881613)
    assert.equal(r(), 0.002735721180215478)
    for (let i = 0; i < 1000; i += 1) {
      const v = r()
      assert.ok(v >= 0 && v < 1)
    }
  })
  it('datasets are reproducible, and the rings classes do not overlap', () => {
    for (const id of DATASET_IDS) assert.deepEqual(makeDataset(id), makeDataset(id))
    for (const d of makeDataset('rings')) {
      const radius = Math.hypot(...d.x)
      assert.ok(d.t === 1 ? radius <= 0.5 : radius >= 0.85 - 1e-12)
    }
  })
})

describe('gradients', () => {
  it('agree with central differences for every parameter', () => {
    for (const id of DATASET_IDS) {
      const data = makeDataset(id)
      const net = createNetwork(3, 5)
      const p = flat(net)
      flat(gradients(net, data)).forEach((g, i) => {
        const at = (d: number): number => loss(unflat(p.map((v, k) => (k === i ? v + d : v)), 3), data)
        const numeric = (at(1e-5) - at(-1e-5)) / 2e-5
        assert.ok(Math.abs(numeric - g) < 1e-8, `${id} parameter ${i}: ${numeric} vs ${g}`)
      })
    }
  })
  it('loss stays finite for extreme logits', () => {
    const net: Network = { w1: [[0, 0]], b1: [0], w2: [0], b2: 1000 }
    assert.equal(loss(net, [{ x: [0, 0], t: 0 }]), 1000)
    assert.equal(loss(net, [{ x: [0, 0], t: 1 }]), 0)
  })
})

describe('training', () => {
  it('solves XOR from the default settings', () => {
    const data = makeDataset('xor')
    assert.ok(Math.abs(loss(createNetwork(4, 1), data) - 0.78239) < 1e-5)
    assert.equal(DEFAULTS.hidden, 4)
    assert.equal(DEFAULTS.seed, 1)
    const net = train('xor', DEFAULTS.hidden, 500)
    const final = loss(net, data)
    assert.ok(Math.abs(final - 0.005) < 1e-5, `loss after 500 steps: ${final}`)
    for (const d of data) assert.ok(Math.abs(predict(net, d.x) - d.t) < 0.02)
  })
  it('cannot solve XOR with one hidden unit', () => {
    const data = makeDataset('xor')
    const net = train('xor', 1, 2000)
    assert.equal(accuracy(net, data), 0.75)
    assert.ok(Math.abs(loss(net, data) - 0.47856) < 1e-5)
  })
  it('separates the rings from the default settings', () => {
    const data = makeDataset('rings')
    const net = train('rings', DEFAULTS.hidden, 2000)
    assert.equal(accuracy(net, data), 1)
    assert.ok(Math.abs(loss(net, data) - 0.0095) < 1e-5, `${loss(net, data)}`)
  })
  it('a learning rate that is too large gets stuck (XOR, 2 hidden units, rate 10)', () => {
    const net = train('xor', 2, 500, 10)
    assert.ok(loss(net, makeDataset('xor')) > 0.89)
  })
  it('a step does not modify the network it was given', () => {
    const net = createNetwork(4, 1)
    const copy = structuredClone(net)
    trainStep(net, makeDataset('xor'), 0.5)
    assert.deepEqual(net, copy)
  })
})
