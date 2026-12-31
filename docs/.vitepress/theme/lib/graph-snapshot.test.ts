/** Tests for the graph snapshot format and the predefined example files. */
import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import { describe, it } from 'node:test'
import {
  OPS, SNAPSHOT_EXAMPLES, accumulationNote, checkConsistency, evaluateOp, forwardValues, layoutGraph,
  localDerivative, outputs, parseSnapshot, replay, ARITY, type Snapshot,
} from './graph-snapshot.ts'

const dir = new URL('../../../public/snapshots/', import.meta.url)
const raw = (file: string): Record<string, any> => JSON.parse(readFileSync(new URL(file, dir), 'utf8'))
function load(file: string): Snapshot {
  const result = parseSnapshot(raw(file))
  assert.ok(result.ok, result.ok ? '' : result.errors.join('; '))
  return result.snapshot
}
function errors(edit: (json: Record<string, any>) => void): string {
  const json = raw('mul-add.json')
  edit(json)
  const result = parseSnapshot(json)
  assert.equal(result.ok, false, 'expected a parse error')
  return result.ok ? '' : result.errors.join('; ')
}

describe('predefined snapshots', () => {
  it('every file is listed and every listed file exists', () => {
    const files = readdirSync(dir).filter((f) => f.endsWith('.json')).sort()
    assert.deepEqual(files, SNAPSHOT_EXAMPLES.map((e) => e.file).sort())
  })

  for (const { file } of SNAPSHOT_EXAMPLES) {
    it(`${file}: topological, consistent, one output`, () => {
      const s = load(file)
      assert.deepEqual(checkConsistency(s), [])
      assert.equal(outputs(s).length, 1)
      const order = s.nodes.map((n) => n.id)
      for (const n of s.nodes) {
        for (const input of n.inputs) assert.ok(order.indexOf(input) < order.indexOf(n.id))
      }
    })

    it(`${file}: replaying every step reproduces the final gradients`, () => {
      const s = load(file)
      const { grads } = replay(s, s.steps.length)
      for (const n of s.nodes) assert.equal(grads.get(n.id), n.grad, n.id)
    })

    it(`${file}: input gradients agree with finite differences of the forward pass`, () => {
      const s = load(file)
      const out = outputs(s)[0].id
      const h = 1e-5
      for (const n of s.nodes.filter((m) => m.op === 'input')) {
        const at = (v: number): number => forwardValues(s, new Map([[n.id, v]])).get(out) as number
        const numeric = (at(n.value + h) - at(n.value - h)) / (2 * h)
        assert.ok(Math.abs(numeric - (n.grad as number)) < 1e-8, `${n.id}: ${numeric} vs ${n.grad}`)
      }
    })
  }

  it('tanh neuron: the numbers printed by Part II, Micrograd-Style Experiments', () => {
    // Output of `cargo run --quiet --example micrograd_neuron`, to six decimals.
    const s = load('tanh-neuron.json')
    const node = (id: string) => s.nodes.find((n) => n.id === id)
    assert.equal(node('o')?.value.toFixed(6), '0.604368')
    const printed: Record<string, [number, string]> = {
      x1: [2, '-1.904219'], w1: [-3, '1.269479'], x2: [0, '0.634740'], w2: [1, '0.000000'], b: [6.7, '0.634740'],
    }
    for (const [id, [value, grad]] of Object.entries(printed)) {
      assert.equal(node(id)?.value, value, id)
      assert.equal(node(id)?.grad?.toFixed(6), grad, id)
    }
  })

  it('PRD example: d = 8, dd/da = 4, dd/db = 2, with accumulation 1 + 3 at a', () => {
    const s = load('mul-add.json')
    const { grads, history } = replay(s, s.steps.length)
    assert.equal(s.nodes.find((n) => n.id === 'd')?.value, 8)
    assert.equal(grads.get('a'), 4)
    assert.equal(grads.get('b'), 2)
    assert.deepEqual(history.get('a')?.map((c) => c.amount), [1, 3])
    assert.equal(replay(s, 0).grads.get('d'), 0)
    assert.equal(replay(s, 1).grads.get('d'), 1)
    assert.equal(replay(s, 3).grads.get('a'), 1)
  })

  it('difference of squares accumulates at both inputs', () => {
    const { history } = replay(load('difference-of-squares.json'), 99)
    assert.equal(history.get('a')?.length, 2)
    assert.equal(history.get('b')?.length, 2)
  })
})

describe('validation', () => {
  it('rejects malformed snapshots', () => {
    assert.equal(parseSnapshot(null).ok, false)
    assert.equal(parseSnapshot([]).ok, false)
    assert.match(errors((j) => { j.version = 2 }), /unsupported version 2/)
    assert.match(errors((j) => { j.format = 'x' }), /format must be/)
    assert.match(errors((j) => { j.nodes.reverse() }), /topological order/)
    assert.match(errors((j) => { j.nodes[1].id = 'a' }), /duplicate id/)
    assert.match(errors((j) => { j.nodes[0].value = null }), /finite number/)
    assert.match(errors((j) => { j.nodes[2].inputs = ['a'] }), /takes 2 input/)
    assert.match(errors((j) => { j.nodes[2].op = 'constructor' }), /not a known operation/)
    assert.match(errors((j) => { j.stage = 'forward' }), /must be null in a forward/)
    assert.match(errors((j) => { j.steps[1].target = 'zz' }), /target must name a node/)
  })

  it('accepts forward and gradients stages', () => {
    for (const [stage, grad] of [['forward', null], ['gradients', 0]] as const) {
      const json = raw('mul-add.json')
      json.stage = stage
      json.steps = []
      for (const n of json.nodes) n.grad = grad
      assert.equal(parseSnapshot(json).ok, true, stage)
    }
  })

  it('consistency checks catch wrong numbers and overwritten gradients', () => {
    const tampered = (edit: (j: Record<string, any>) => void): string => {
      const json = raw('mul-add.json')
      edit(json)
      return checkConsistency(json as Snapshot).join('; ')
    }
    assert.match(tampered((j) => { j.nodes[3].value = 9 }), /value 9 but add gives 8/)
    assert.match(tampered((j) => { j.steps[3].local_derivative = 2 }), /local derivative 2/)
    assert.match(tampered((j) => { j.steps[3].grad_after = 3 }), /grad_after 3 but replay gives 4/)
    assert.match(tampered((j) => { j.nodes[0].grad = 3 }), /grad 3 but replaying the steps gives 4/)
    assert.match(tampered((j) => { j.steps = [j.steps[0], j.steps[3], j.steps[1]] }), /after it has already propagated/)
  })
})

describe('rules and layout', () => {
  it('every local derivative agrees with a central difference', () => {
    for (const op of OPS.filter((o) => o !== 'input')) {
      const args = [1.5, 2.5].slice(0, ARITY[op])
      args.forEach((_, slot) => {
        const at = (d: number): number => evaluateOp(op, args.map((a, i) => (i === slot ? a + d : a)))
        const numeric = (at(1e-6) - at(-1e-6)) / 2e-6
        const exact = localDerivative(op, args, slot, evaluateOp(op, args)).value
        assert.ok(Math.abs(numeric - exact) < 1e-7, `${op}[${slot}]: ${numeric} vs ${exact}`)
      })
    }
  })

  it('lays every edge out left to right with no overlapping nodes', () => {
    for (const { file } of SNAPSHOT_EXAMPLES) {
      const s = load(file)
      const { nodes } = layoutGraph(s)
      assert.equal(new Set([...nodes.values()].map((n) => `${n.layer},${n.row}`)).size, s.nodes.length)
      for (const n of s.nodes) {
        for (const i of n.inputs) assert.ok(nodes.get(i)!.layer < nodes.get(n.id)!.layer)
      }
    }
  })
})

describe('pow with a zero exponent', () => {
  it('has derivative 0 with respect to the base, even at base 0', () => {
    // v·u^(v−1) alone would give 0 × ∞ = NaN, but x⁰ is constant.
    for (const u of [0, 2, -3]) assert.equal(localDerivative('pow', [u, 0], 0, 1).value, 0)
  })
})

describe('log outside its domain', () => {
  it('has a NaN slope where its value is NaN, like the Rust engines', () => {
    // 1/u alone would give the finite −1 at u = −1 and hide the failure.
    assert.ok(Number.isNaN(evaluateOp('log', [-1])))
    assert.ok(Number.isNaN(localDerivative('log', [-1], 0, Number.NaN).value))
    assert.equal(localDerivative('log', [4], 0, Math.log(4)).value, 0.25)
  })

  it('has slope +∞ at both zeros: −0 is the same point as 0', () => {
    for (const u of [0, -0]) assert.equal(localDerivative('log', [u], 0, -Infinity).value, Infinity)
  })
})

describe('accumulation note', () => {
  const from = (...nodes: string[]) => nodes.map((n, step) => ({ step, from: n, amount: 1 }))
  it('says nothing for a first contribution', () => {
    assert.equal(accumulationNote([], 'y', 'x'), null)
  })
  it('names another path when the earlier contribution came from a different node', () => {
    const note = accumulationNote(from('d'), 'n0', 'a') ?? ''
    assert.match(note, /^a already held a contribution from another path\. The new one is added to it and does not replace it\.$/)
  })
  it('names the other operand when the same node uses the input twice (x × x)', () => {
    assert.equal(
      accumulationNote(from('y'), 'y', 'x'),
      'x already held a contribution from the other operand of y: y uses x twice, so each use sends its own contribution. The new one is added to it and does not replace it.',
    )
  })
  it('names both when an input is used twice by one node and also elsewhere (x × x + x)', () => {
    assert.equal(
      accumulationNote(from('s', 'y'), 'y', 'x'),
      'x already held contributions from another path and from the other operand of y (y uses x twice, so each use sends its own contribution). The new one is added to them and does not replace them.',
    )
  })
})
