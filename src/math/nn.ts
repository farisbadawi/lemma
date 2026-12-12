// A tiny fully-connected network: 2 inputs → H hidden units → 1 sigmoid output.
// Every intermediate is returned so the interface can show the complete forward and backward pass.
import { sigmoid, bceFromLogit } from './ml'
import { mulberry32, randn } from './prob'

export type Act = 'tanh' | 'relu' | 'sigmoid'
export const ACT: Record<Act, { f: (z: number) => number; df: (z: number) => number; tex: string; dtex: string }> = {
  tanh: { f: Math.tanh, df: (z) => 1 - Math.tanh(z) ** 2, tex: '\\tanh(z)', dtex: '1-\\tanh^2(z)' },
  relu: { f: (z) => Math.max(0, z), df: (z) => (z > 0 ? 1 : 0), tex: '\\max(0,z)', dtex: '\\mathbb{1}[z>0]' },
  sigmoid: { f: sigmoid, df: (z) => sigmoid(z) * (1 - sigmoid(z)), tex: '\\sigma(z)', dtex: '\\sigma(z)(1-\\sigma(z))' },
}

export type Net = { W1: number[][]; b1: number[]; W2: number[]; b2: number; act: Act }

/** Xavier/Glorot-style init: weights ~ N(0, 1/fan_in). Seeded, so "reset" is reproducible. */
export function initNet(H: number, act: Act, seed = 1, scale = 1): Net {
  const r = mulberry32(seed)
  return {
    W1: Array.from({ length: H }, () => [randn(r) * scale * Math.SQRT1_2, randn(r) * scale * Math.SQRT1_2]),
    b1: new Array(H).fill(0),
    W2: Array.from({ length: H }, () => (randn(r) * scale) / Math.sqrt(H)),
    b2: 0,
    act,
  }
}

export type Fwd = { x: number[]; z1: number[]; a1: number[]; z2: number; p: number }

/** z1 = W1 x + b1,  a1 = φ(z1),  z2 = w2·a1 + b2,  p = σ(z2). */
export function forward(n: Net, x: number[]): Fwd {
  const z1 = n.W1.map((w, j) => w[0] * x[0] + w[1] * x[1] + n.b1[j])
  const a1 = z1.map(ACT[n.act].f)
  const z2 = a1.reduce((s, a, j) => s + a * n.W2[j], n.b2)
  return { x, z1, a1, z2, p: sigmoid(z2) }
}

export type Grads = { W1: number[][]; b1: number[]; W2: number[]; b2: number; dz2: number; da1: number[]; dz1: number[] }

/**
 * Backpropagation for loss L = BCE(σ(z2), y):
 *  dz2 = p − y                    (sigmoid + cross-entropy simplify)
 *  dW2_j = dz2 · a1_j,  db2 = dz2
 *  da1_j = dz2 · W2_j
 *  dz1_j = da1_j · φ'(z1_j)
 *  dW1_jk = dz1_j · x_k,  db1_j = dz1_j
 */
export function backward(n: Net, f: Fwd, y: number): Grads {
  const dz2 = f.p - y
  const W2 = f.a1.map((a) => dz2 * a)
  const da1 = n.W2.map((w) => dz2 * w)
  const dz1 = da1.map((d, j) => d * ACT[n.act].df(f.z1[j]))
  return { W1: dz1.map((d) => [d * f.x[0], d * f.x[1]]), b1: dz1, W2, b2: dz2, dz2, da1, dz1 }
}

export const loss = (n: Net, X: number[][], Y: number[]) => X.reduce((s, x, i) => s + bceFromLogit(forward(n, x).z2, Y[i]), 0) / X.length
export const accuracy = (n: Net, X: number[][], Y: number[]) => X.reduce((s, x, i) => s + ((forward(n, x).p > 0.5 ? 1 : 0) === Y[i] ? 1 : 0), 0) / X.length

/** One full-batch gradient descent step on the average loss. Returns a new network. */
export function trainStep(n: Net, X: number[][], Y: number[], lr: number): Net {
  const H = n.W2.length
  const gW1 = Array.from({ length: H }, () => [0, 0])
  const gb1 = new Array(H).fill(0)
  const gW2 = new Array(H).fill(0)
  let gb2 = 0
  X.forEach((x, i) => {
    const g = backward(n, forward(n, x), Y[i])
    for (let j = 0; j < H; j++) {
      gW1[j][0] += g.W1[j][0]
      gW1[j][1] += g.W1[j][1]
      gb1[j] += g.b1[j]
      gW2[j] += g.W2[j]
    }
    gb2 += g.b2
  })
  const k = lr / X.length
  return {
    act: n.act,
    W1: n.W1.map((w, j) => [w[0] - k * gW1[j][0], w[1] - k * gW1[j][1]]),
    b1: n.b1.map((b, j) => b - k * gb1[j]),
    W2: n.W2.map((w, j) => w - k * gW2[j]),
    b2: n.b2 - k * gb2,
  }
}

/** Small 2D datasets with labels in {0,1}. Seeded for reproducibility. */
export function dataset(kind: 'xor' | 'circle' | 'moons' | 'linear', n = 80, seed = 7): { X: number[][]; Y: number[] } {
  const r = mulberry32(seed)
  const X: number[][] = []
  const Y: number[] = []
  for (let i = 0; i < n; i++) {
    let x: number[]
    let y: number
    if (kind === 'xor') {
      x = [r() * 4 - 2, r() * 4 - 2]
      if (Math.abs(x[0]) < 0.15 || Math.abs(x[1]) < 0.15) x = [x[0] + 0.3 * Math.sign(x[0] || 1), x[1] + 0.3 * Math.sign(x[1] || 1)]
      y = x[0] * x[1] > 0 ? 1 : 0
    } else if (kind === 'circle') {
      const inner = i % 2 === 0
      const rad = inner ? r() * 0.9 : 1.4 + r() * 0.6
      const t = r() * Math.PI * 2
      x = [rad * Math.cos(t), rad * Math.sin(t)]
      y = inner ? 1 : 0
    } else if (kind === 'moons') {
      const top = i % 2 === 0
      const t = r() * Math.PI
      x = top ? [Math.cos(t) - 0.5, Math.sin(t) - 0.25] : [1 - Math.cos(t) - 0.5, 0.25 - Math.sin(t)]
      x = [x[0] * 1.3 + randn(r) * 0.12, x[1] * 1.3 + randn(r) * 0.12]
      y = top ? 1 : 0
    } else {
      x = [r() * 4 - 2, r() * 4 - 2]
      y = x[0] + 0.6 * x[1] + randn(r) * 0.3 > 0 ? 1 : 0
    }
    X.push(x)
    Y.push(y)
  }
  return { X, Y }
}
