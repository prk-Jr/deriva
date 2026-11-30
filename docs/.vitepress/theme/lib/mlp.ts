/**
 * The network behind the Neural Network Playground: 2 inputs → H tanh units →
 * 1 sigmoid output, trained by full-batch gradient descent on the mean binary
 * cross-entropy. All randomness comes from a seeded generator, so the same
 * settings always give the same run.
 */
export interface Sample {
  readonly x: readonly [number, number]
  /** Class label. */
  readonly t: 0 | 1
}

/** Parameters. w1[j] holds the two input weights of hidden unit j. */
export interface Network {
  readonly w1: readonly (readonly [number, number])[]
  readonly b1: readonly number[]
  readonly w2: readonly number[]
  readonly b2: number
}

export interface TrainResult {
  readonly network: Network
  /** Loss before the update. */
  readonly loss: number
}

/** Mulberry32: a tiny 32-bit seeded generator of numbers in [0, 1). Not for cryptography. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), a | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export const DEFAULTS = { seed: 1, hidden: 4, learningRate: 0.5 } as const

export const DATASET_IDS = ['xor', 'rings'] as const
export type DatasetId = (typeof DATASET_IDS)[number]

/** XOR: four points. Rings: an inner disc (class 1) surrounded by a ring (class 0). */
export function makeDataset(id: DatasetId): Sample[] {
  if (id === 'xor') {
    return [
      { x: [-1, -1], t: 0 },
      { x: [-1, 1], t: 1 },
      { x: [1, -1], t: 1 },
      { x: [1, 1], t: 0 },
    ]
  }
  const random = mulberry32(7)
  return Array.from({ length: 80 }, (_, i): Sample => {
    const t = i % 2 === 0 ? 1 : 0
    const radius = t === 1 ? 0.5 * Math.sqrt(random()) : 0.85 + 0.4 * random()
    const angle = 2 * Math.PI * random()
    return { x: [radius * Math.cos(angle), radius * Math.sin(angle)], t }
  })
}

/** Weights uniform in [−1, 1), biases zero. */
export function createNetwork(hidden: number, seed: number): Network {
  const random = mulberry32(seed)
  const u = (): number => 2 * random() - 1
  const w1 = Array.from({ length: hidden }, (): [number, number] => [u(), u()])
  const w2 = Array.from({ length: hidden }, u)
  return { w1, b1: new Array<number>(hidden).fill(0), w2, b2: 0 }
}

interface Forward {
  readonly hidden: readonly number[]
  readonly logit: number
}

function forward(n: Network, x: readonly [number, number]): Forward {
  const hidden = n.w1.map((w, j) => Math.tanh(w[0] * x[0] + w[1] * x[1] + n.b1[j]))
  return { hidden, logit: hidden.reduce((s, h, j) => s + h * n.w2[j], n.b2) }
}

function sigmoid(z: number): number {
  return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z))
}

/** Probability the network assigns to class 1. */
export function predict(n: Network, x: readonly [number, number]): number {
  return sigmoid(forward(n, x).logit)
}

/** Cross-entropy from the logit, log(1 + e^z) − t·z, written to avoid overflow. */
function sampleLoss(z: number, t: number): number {
  return Math.max(z, 0) - t * z + Math.log1p(Math.exp(-Math.abs(z)))
}

export function loss(n: Network, data: readonly Sample[]): number {
  return data.reduce((s, d) => s + sampleLoss(forward(n, d.x).logit, d.t), 0) / data.length
}

export function accuracy(n: Network, data: readonly Sample[]): number {
  return data.filter((d) => (predict(n, d.x) >= 0.5 ? 1 : 0) === d.t).length / data.length
}

/** Hand-written backward pass: the gradient of the mean loss, in the shape of a Network. */
export function gradients(n: Network, data: readonly Sample[]): Network {
  const w1 = n.w1.map((): [number, number] => [0, 0])
  const b1 = n.b1.map(() => 0)
  const w2 = n.w2.map(() => 0)
  let b2 = 0
  for (const d of data) {
    const { hidden, logit } = forward(n, d.x)
    // Sigmoid and cross-entropy together: ∂loss/∂logit = p − t.
    const dz = (sigmoid(logit) - d.t) / data.length
    b2 += dz
    hidden.forEach((h, j) => {
      w2[j] += dz * h
      const da = dz * n.w2[j] * (1 - h * h)
      b1[j] += da
      w1[j][0] += da * d.x[0]
      w1[j][1] += da * d.x[1]
    })
  }
  return { w1, b1, w2, b2 }
}

/** One full-batch gradient-descent update. */
export function trainStep(n: Network, data: readonly Sample[], rate: number): TrainResult {
  const g = gradients(n, data)
  return {
    loss: loss(n, data),
    network: {
      w1: n.w1.map((w, j): [number, number] => [w[0] - rate * g.w1[j][0], w[1] - rate * g.w1[j][1]]),
      b1: n.b1.map((b, j) => b - rate * g.b1[j]),
      w2: n.w2.map((w, j) => w - rate * g.w2[j]),
      b2: n.b2 - rate * g.b2,
    },
  }
}
