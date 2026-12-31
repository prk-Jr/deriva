/**
 * The Deriva graph snapshot format, version 1 (PRD §6.7), and everything the
 * Computational Graph Inspector and the Backpropagation Animator compute from
 * it: validation, replaying the backward steps, local-derivative rules and a
 * layered layout.
 *
 * The format is plain JSON and does not depend on Vue. A snapshot can be
 * written by hand (the predefined examples in docs/public/snapshots/) or
 * exported by the Rust engine the learner builds in Part II.
 */

export const SNAPSHOT_FORMAT = 'deriva-graph-snapshot'
export const SNAPSHOT_VERSION = 1

export const OPS = ['input', 'add', 'sub', 'mul', 'div', 'neg', 'pow', 'exp', 'log', 'tanh', 'relu'] as const
export type Op = (typeof OPS)[number]

/** Number of inputs each operation takes. `pow` is x^y with two inputs. */
export const ARITY: Readonly<Record<Op, number>> = {
  input: 0,
  add: 2,
  sub: 2,
  mul: 2,
  div: 2,
  neg: 1,
  pow: 2,
  exp: 1,
  log: 1,
  tanh: 1,
  relu: 1,
}

export type Stage = 'forward' | 'gradients' | 'backward'

export interface SnapshotNode {
  readonly id: string
  readonly op: Op
  readonly label: string
  readonly inputs: readonly string[]
  readonly value: number
  readonly grad: number | null
}

export interface SeedStep {
  readonly kind: 'seed'
  readonly node: string
  readonly grad_after: number
  readonly note?: string
}

export interface PropagateStep {
  readonly kind: 'propagate'
  /** The node whose gradient is being pushed backwards. */
  readonly node: string
  /** The input of `node` that receives a contribution. */
  readonly target: string
  readonly local_derivative: number
  readonly contribution: number
  readonly grad_after: number
  readonly note?: string
}

export type Step = SeedStep | PropagateStep

export interface Snapshot {
  readonly format: typeof SNAPSHOT_FORMAT
  readonly version: typeof SNAPSHOT_VERSION
  readonly graph_id: string
  readonly stage: Stage
  readonly nodes: readonly SnapshotNode[]
  readonly steps: readonly Step[]
  readonly metadata: Readonly<Record<string, unknown>>
}

export type ParseResult =
  | { readonly ok: true; readonly snapshot: Snapshot }
  | { readonly ok: false; readonly errors: readonly string[] }

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v)
}

/**
 * Checks the structure of untrusted JSON and returns a typed snapshot or a
 * list of every problem found. Nodes must appear in topological order: each
 * node's inputs must be listed before it.
 */
export function parseSnapshot(json: unknown): ParseResult {
  const errors: string[] = []
  if (!isRecord(json)) return { ok: false, errors: ['snapshot must be a JSON object'] }
  if (json.format !== SNAPSHOT_FORMAT) errors.push(`format must be "${SNAPSHOT_FORMAT}"`)
  if (json.version !== SNAPSHOT_VERSION) errors.push(`unsupported version ${String(json.version)} (expected ${SNAPSHOT_VERSION})`)
  if (typeof json.graph_id !== 'string') errors.push('graph_id must be a string')
  const stage = json.stage
  if (stage !== 'forward' && stage !== 'gradients' && stage !== 'backward') {
    errors.push('stage must be "forward", "gradients" or "backward"')
  }
  if (!Array.isArray(json.nodes) || json.nodes.length === 0) {
    errors.push('nodes must be a non-empty array')
    return { ok: false, errors }
  }
  const seen = new Set<string>()
  json.nodes.forEach((raw: unknown, i: number) => {
    const where = `nodes[${i}]`
    if (!isRecord(raw)) {
      errors.push(`${where} must be an object`)
      return
    }
    const id = raw.id
    if (typeof id !== 'string' || id === '') errors.push(`${where}.id must be a non-empty string`)
    else if (seen.has(id)) errors.push(`${where}: duplicate id "${id}"`)
    if (typeof raw.label !== 'string') errors.push(`${where}.label must be a string`)
    if (!OPS.includes(raw.op as Op)) errors.push(`${where}.op "${String(raw.op)}" is not a known operation`)
    if (!isFiniteNumber(raw.value)) errors.push(`${where}.value must be a finite number`)
    if (raw.grad !== null && !isFiniteNumber(raw.grad)) errors.push(`${where}.grad must be a finite number or null`)
    if (stage === 'forward' && raw.grad !== null) errors.push(`${where}.grad must be null in a forward snapshot`)
    if (stage !== 'forward' && raw.grad === null) errors.push(`${where}.grad must be a number in a ${String(stage)} snapshot`)
    if (stage === 'gradients' && raw.grad !== 0) errors.push(`${where}.grad must be 0 before the backward pass`)
    if (!Array.isArray(raw.inputs) || !raw.inputs.every((x: unknown) => typeof x === 'string')) {
      errors.push(`${where}.inputs must be an array of node ids`)
    } else {
      if (OPS.includes(raw.op as Op) && raw.inputs.length !== ARITY[raw.op as Op]) {
        errors.push(`${where}: ${String(raw.op)} takes ${ARITY[raw.op as Op]} input(s), got ${raw.inputs.length}`)
      }
      for (const input of raw.inputs as string[]) {
        if (!seen.has(input)) errors.push(`${where}: input "${input}" is not an earlier node (nodes must be in topological order)`)
      }
    }
    if (typeof id === 'string') seen.add(id)
  })
  if (!Array.isArray(json.steps)) errors.push('steps must be an array')
  else {
    json.steps.forEach((raw: unknown, i: number) => {
      const where = `steps[${i}]`
      if (!isRecord(raw)) {
        errors.push(`${where} must be an object`)
        return
      }
      if (raw.kind !== 'seed' && raw.kind !== 'propagate') errors.push(`${where}.kind must be "seed" or "propagate"`)
      if (typeof raw.node !== 'string' || !seen.has(raw.node)) errors.push(`${where}.node must name a node`)
      if (!isFiniteNumber(raw.grad_after)) errors.push(`${where}.grad_after must be a finite number`)
      if (raw.note !== undefined && typeof raw.note !== 'string') errors.push(`${where}.note must be a string`)
      if (raw.kind === 'propagate') {
        if (typeof raw.target !== 'string' || !seen.has(raw.target)) errors.push(`${where}.target must name a node`)
        if (!isFiniteNumber(raw.local_derivative)) errors.push(`${where}.local_derivative must be a finite number`)
        if (!isFiniteNumber(raw.contribution)) errors.push(`${where}.contribution must be a finite number`)
      }
    })
  }
  if (json.metadata !== undefined && !isRecord(json.metadata)) errors.push('metadata must be an object')
  if (errors.length > 0) return { ok: false, errors }
  return { ok: true, snapshot: { ...(json as unknown as Snapshot), metadata: (json.metadata as Record<string, unknown>) ?? {} } }
}

export function nodeMap(snapshot: Snapshot): ReadonlyMap<string, SnapshotNode> {
  return new Map(snapshot.nodes.map((n) => [n.id, n]))
}

/** Nodes that no other node uses: the outputs of the graph. */
export function outputs(snapshot: Snapshot): SnapshotNode[] {
  const used = new Set(snapshot.nodes.flatMap((n) => n.inputs))
  return snapshot.nodes.filter((n) => !used.has(n.id))
}

/** Forward rule of each operation. */
export function evaluateOp(op: Op, args: readonly number[]): number {
  const [u, v] = args
  switch (op) {
    case 'input':
      return Number.NaN
    case 'add':
      return u + v
    case 'sub':
      return u - v
    case 'mul':
      return u * v
    case 'div':
      return u / v
    case 'neg':
      return -u
    case 'pow':
      return u ** v
    case 'exp':
      return Math.exp(u)
    case 'log':
      return Math.log(u)
    case 'tanh':
      return Math.tanh(u)
    case 'relu':
      return u > 0 ? u : 0
  }
}

/**
 * ∂(output)/∂(input in `slot`) for one operation, given its input values and
 * its own output value, with the rule written out for display.
 */
export function localDerivative(
  op: Op,
  args: readonly number[],
  slot: number,
  out: number,
): { readonly value: number; readonly rule: string } {
  const [u, v] = args
  const f = (x: number): string => formatNumber(x)
  switch (op) {
    case 'input':
      return { value: Number.NaN, rule: 'an input has no inputs' }
    case 'add':
      return { value: 1, rule: slot === 0 ? '∂(u + v)/∂u = 1' : '∂(u + v)/∂v = 1' }
    case 'sub':
      return slot === 0 ? { value: 1, rule: '∂(u − v)/∂u = 1' } : { value: -1, rule: '∂(u − v)/∂v = −1' }
    case 'mul':
      return slot === 0
        ? { value: v, rule: `∂(u × v)/∂u = v = ${f(v)}` }
        : { value: u, rule: `∂(u × v)/∂v = u = ${f(u)}` }
    case 'div':
      return slot === 0
        ? { value: 1 / v, rule: `∂(u / v)/∂u = 1/v = ${f(1 / v)}` }
        : { value: -(u / v) / v, rule: `∂(u / v)/∂v = −u/v² = ${f(-(u / v) / v)}` }
    case 'neg':
      return { value: -1, rule: '∂(−u)/∂u = −1' }
    case 'pow':
      // x⁰ is constant; the general rule would give 0 × ∞ = NaN at x = 0.
      if (slot === 0 && v === 0) return { value: 0, rule: '∂(u⁰)/∂u = 0 because u⁰ is constant' }
      return slot === 0
        ? { value: v * u ** (v - 1), rule: `∂(uᵛ)/∂u = v·uᵛ⁻¹ = ${f(v * u ** (v - 1))}` }
        : { value: out * Math.log(u), rule: `∂(uᵛ)/∂v = uᵛ·ln u = ${f(out * Math.log(u))}` }
    case 'exp':
      return { value: out, rule: `∂(eᵘ)/∂u = eᵘ = ${f(out)}` }
    case 'log':
      // ln is NaN below zero, so its slope is too (1/u alone would be finite).
      if (u < 0) return { value: Number.NaN, rule: `∂(ln u)/∂u is undefined for u = ${f(u)} < 0` }
      // Math.abs turns −0 into 0, the same point: slope +∞ there, not −∞.
      return { value: 1 / Math.abs(u), rule: `∂(ln u)/∂u = 1/u = ${f(1 / Math.abs(u))}` }
    case 'tanh':
      return { value: 1 - out * out, rule: `∂tanh(u)/∂u = 1 − tanh²(u) = 1 − ${f(out)}² = ${f(1 - out * out)}` }
    case 'relu':
      return { value: u > 0 ? 1 : 0, rule: `∂relu(u)/∂u = ${u > 0 ? '1 because u > 0' : '0 because u ≤ 0'}` }
  }
}

/** A short decimal for display: at most 6 significant digits, no trailing noise. */
export function formatNumber(x: number): string {
  if (!Number.isFinite(x)) return String(x)
  if (Object.is(x, -0)) return '0'
  return Number(x.toPrecision(6)).toString()
}

/** What one step did to the gradient of the node that received it. */
export interface Contribution {
  readonly step: number
  /** The node the contribution came from (itself for the seed). */
  readonly from: string
  readonly amount: number
}

export interface ReplayState {
  /** Gradient of each node after the replayed steps. */
  readonly grads: ReadonlyMap<string, number>
  /** Every contribution each node has received so far, in order. */
  readonly history: ReadonlyMap<string, readonly Contribution[]>
}

/** Applies steps[0 .. count) to all-zero gradients. */
export function replay(snapshot: Snapshot, count: number): ReplayState {
  const grads = new Map(snapshot.nodes.map((n) => [n.id, 0]))
  const history = new Map<string, Contribution[]>(snapshot.nodes.map((n) => [n.id, []]))
  snapshot.steps.slice(0, count).forEach((step, i) => {
    if (step.kind === 'seed') {
      grads.set(step.node, step.grad_after)
      history.get(step.node)?.push({ step: i, from: step.node, amount: step.grad_after })
    } else {
      grads.set(step.target, (grads.get(step.target) ?? 0) + step.contribution)
      history.get(step.target)?.push({ step: i, from: step.node, amount: step.contribution })
    }
  })
  return { grads, history }
}

/**
 * The accumulation note for a propagate step from `node` to `target`, given
 * the contributions `target` held before it, or null if it held none. An
 * earlier contribution from `node` itself came through its other operand slot
 * (`node` uses `target` twice, as in x × x); one from any other node came
 * through another path.
 */
export function accumulationNote(prior: readonly Contribution[], node: string, target: string): string | null {
  if (prior.length === 0) return null
  const same = prior.some((c) => c.from === node)
  const other = prior.some((c) => c.from !== node)
  const twice = `${node} uses ${target} twice, so each use sends its own contribution`
  if (same && other) {
    return `${target} already held contributions from another path and from the other operand of ${node} (${twice}). The new one is added to them and does not replace them.`
  }
  return same
    ? `${target} already held a contribution from the other operand of ${node}: ${twice}. The new one is added to it and does not replace it.`
    : `${target} already held a contribution from another path. The new one is added to it and does not replace it.`
}

const close = (a: number, b: number): boolean => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a), Math.abs(b))

/**
 * Semantic checks beyond `parseSnapshot`: forward values follow from the
 * operations, every step's local derivative and contribution follow from the
 * rules, `grad_after` matches the replay, and replaying all steps reproduces
 * the final gradients of a backward snapshot. Returns the problems found.
 */
export function checkConsistency(snapshot: Snapshot): string[] {
  const problems: string[] = []
  const nodes = nodeMap(snapshot)
  for (const n of snapshot.nodes) {
    if (n.op === 'input') continue
    const args = n.inputs.map((id) => nodes.get(id)?.value ?? Number.NaN)
    const expected = evaluateOp(n.op, args)
    if (!close(expected, n.value)) problems.push(`node ${n.id}: value ${n.value} but ${n.op} gives ${expected}`)
  }
  const grads = new Map(snapshot.nodes.map((n) => [n.id, 0]))
  const propagated = new Set<string>()
  snapshot.steps.forEach((step, i) => {
    if (step.kind === 'seed') {
      if (i !== 0) problems.push(`step ${i}: seed must be the first step`)
      grads.set(step.node, step.grad_after)
      return
    }
    const node = nodes.get(step.node)
    if (!node) return
    propagated.add(step.node)
    if (propagated.has(step.target)) {
      problems.push(`step ${i}: ${step.target} receives a contribution after it has already propagated`)
    }
    const slots = node.inputs.flatMap((id, slot) => (id === step.target ? [slot] : []))
    if (slots.length === 0) {
      problems.push(`step ${i}: ${step.target} is not an input of ${step.node}`)
      return
    }
    const args = node.inputs.map((id) => nodes.get(id)?.value ?? Number.NaN)
    const rules = slots.map((slot) => localDerivative(node.op, args, slot, node.value).value)
    if (!rules.some((r) => close(r, step.local_derivative))) {
      problems.push(`step ${i}: local derivative ${step.local_derivative} but the ${node.op} rule gives ${rules.join(' or ')}`)
    }
    const upstream = grads.get(step.node) ?? 0
    if (!close(upstream * step.local_derivative, step.contribution)) {
      problems.push(`step ${i}: contribution ${step.contribution} ≠ grad(${step.node}) ${upstream} × local ${step.local_derivative}`)
    }
    const after = (grads.get(step.target) ?? 0) + step.contribution
    grads.set(step.target, after)
    if (!close(after, step.grad_after)) problems.push(`step ${i}: grad_after ${step.grad_after} but replay gives ${after}`)
  })
  if (snapshot.stage === 'backward') {
    for (const n of snapshot.nodes) {
      const g = grads.get(n.id) ?? 0
      if (n.grad === null || !close(g, n.grad)) problems.push(`node ${n.id}: grad ${n.grad} but replaying the steps gives ${g}`)
    }
  }
  return problems
}

/** Recomputes every node value from new input values (for gradient checking). */
export function forwardValues(snapshot: Snapshot, inputs: ReadonlyMap<string, number>): Map<string, number> {
  const values = new Map<string, number>()
  for (const n of snapshot.nodes) {
    values.set(
      n.id,
      n.op === 'input' ? (inputs.get(n.id) ?? n.value) : evaluateOp(n.op, n.inputs.map((id) => values.get(id) ?? Number.NaN)),
    )
  }
  return values
}

export interface LayoutNode {
  readonly id: string
  /** Column: 0 for the earliest nodes, increasing towards the output. */
  readonly layer: number
  /** Row within the column. */
  readonly row: number
}

export interface Layout {
  readonly nodes: ReadonlyMap<string, LayoutNode>
  readonly layers: number
  readonly rows: number
}

/**
 * Layered layout: an operation sits one column after its latest input; an
 * input sits one column before its earliest consumer, so a bias added near
 * the end is drawn next to where it is used. Rows follow topological order.
 */
export function layoutGraph(snapshot: Snapshot): Layout {
  const layer = new Map<string, number>()
  for (const n of snapshot.nodes) {
    if (n.op !== 'input') layer.set(n.id, 1 + Math.max(...n.inputs.map((id) => layer.get(id) ?? 0)))
  }
  for (const n of snapshot.nodes) {
    if (n.op !== 'input') continue
    const consumers = snapshot.nodes.filter((m) => m.inputs.includes(n.id)).map((m) => layer.get(m.id) ?? 1)
    layer.set(n.id, consumers.length > 0 ? Math.min(...consumers) - 1 : 0)
  }
  const shift = Math.min(...layer.values())
  const rowsUsed = new Map<number, number>()
  const nodes = new Map<string, LayoutNode>()
  for (const n of snapshot.nodes) {
    const l = (layer.get(n.id) ?? 0) - shift
    const row = rowsUsed.get(l) ?? 0
    rowsUsed.set(l, row + 1)
    nodes.set(n.id, { id: n.id, layer: l, row })
  }
  return {
    nodes,
    layers: Math.max(...[...nodes.values()].map((n) => n.layer)) + 1,
    rows: Math.max(...rowsUsed.values()),
  }
}

/** The predefined examples shipped in docs/public/snapshots/. */
export const SNAPSHOT_EXAMPLES: readonly { readonly file: string; readonly title: string }[] = [
  { file: 'mul-add.json', title: 'd = (a × b) + a' },
  { file: 'difference-of-squares.json', title: 'e = (a + b) × (a − b)' },
  { file: 'tanh-neuron.json', title: 'o = tanh(x₁w₁ + x₂w₂ + b)' },
]
