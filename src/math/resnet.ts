// Gradient flow through deep plain and residual stacks, and the "learn the identity" landscape, for the ResNet lesson.
import { mulberry32, randn } from './prob'

export type ResAct = 'tanh' | 'relu' | 'sigmoid'
export type Kind = 'plain' | 'residual'
const sig = (z: number) => 1 / (1 + Math.exp(-z))
export const PHI: Record<ResAct, { f: (z: number) => number; df: (z: number) => number }> = {
  tanh: { f: Math.tanh, df: (z) => 1 - Math.tanh(z) ** 2 },
  relu: { f: (z) => Math.max(0, z), df: (z) => (z > 0 ? 1 : 0) },
  sigmoid: { f: sig, df: (z) => sig(z) * (1 - sig(z)) },
}

/** Seeded n×n weight matrices with entries ~ N(0, g²/n). The plain and residual stacks use the very same matrices. */
export function makeWeights(depth: number, n: number, g: number, seed = 1): number[][][] {
  const r = mulberry32(seed)
  return Array.from({ length: depth }, () => Array.from({ length: n }, () => Array.from({ length: n }, () => (randn(r) * g) / Math.sqrt(n))))
}

/** A seeded batch: inputs and targets ~ N(0, I). */
export function batch(n: number, B: number, seed = 11) {
  const r = mulberry32(seed)
  const X = Array.from({ length: B }, () => Array.from({ length: n }, () => randn(r)))
  const Y = Array.from({ length: B }, () => Array.from({ length: n }, () => randn(r)))
  return { X, Y }
}

const matvec = (W: number[][], v: number[]) => W.map((row) => row.reduce((s, w, k) => s + w * v[k], 0))
const matTvec = (W: number[][], v: number[]) => W[0].map((_, k) => W.reduce((s, row, i) => s + row[k] * v[i], 0))

/**
 * One example through the stack, then backpropagation of L = ½‖h_L − y‖².
 *  plain:    h_l = W_l φ(h_{l−1})                 ∂L/∂h_{l−1} = φ'(h_{l−1}) ⊙ W_lᵀ ∂L/∂h_l
 *  residual: h_l = h_{l−1} + β W_l φ(h_{l−1})     ∂L/∂h_{l−1} = ∂L/∂h_l + β φ'(h_{l−1}) ⊙ W_lᵀ ∂L/∂h_l
 * Returns h_0..h_L and the gradient vectors g_0..g_L (g_l = ∂L/∂h_l).
 */
export function gradVectors(Ws: number[][][], kind: Kind, act: ResAct, x: number[], y: number[], beta = 1) {
  const { f, df } = PHI[act]
  const hs = [x]
  for (const W of Ws) {
    const h = hs[hs.length - 1]
    const F = matvec(W, h.map(f))
    hs.push(kind === 'plain' ? F : h.map((v, i) => v + beta * F[i]))
  }
  const L = Ws.length
  const gs: number[][] = new Array(L + 1)
  gs[L] = hs[L].map((v, i) => v - y[i])
  for (let l = L; l >= 1; l--) {
    const h = hs[l - 1]
    const back = matTvec(Ws[l - 1], gs[l]).map((v, k) => v * df(h[k]))
    gs[l - 1] = kind === 'plain' ? back : back.map((v, k) => gs[l][k] + beta * v)
  }
  const loss = 0.5 * gs[L].reduce((s, v) => s + v * v, 0)
  return { hs, gs, loss }
}

/**
 * Gradient norm reaching each layer, over a batch: ‖∂L/∂h_l‖ (root of the summed squares), and the same divided by its value at the output.
 * `rel[l]` is the fraction of the error signal that survives the trip back from layer L to layer l.
 */
export function gradProfile(depth: number, act: ResAct, g: number, kind: Kind, opts: { n?: number; B?: number; seed?: number; beta?: number } = {}) {
  const { n = 16, B = 24, seed = 1, beta = 1 / Math.sqrt(depth) } = opts
  const Ws = makeWeights(depth, n, g, seed)
  const { X, Y } = batch(n, B)
  const sq = new Array(depth + 1).fill(0)
  let loss = 0
  X.forEach((x, b) => {
    const r = gradVectors(Ws, kind, act, x, Y[b], beta)
    r.gs.forEach((v, l) => (sq[l] += v.reduce((s, q) => s + q * q, 0)))
    loss += r.loss / B
  })
  const norms = sq.map(Math.sqrt)
  return { norms, rel: norms.map((v) => v / (norms[depth] || 1)), loss }
}

/** Average factor per layer: the geometric mean ρ with ρ^(L) = rel[0]. */
export const perLayerFactor = (rel: number[]) => Math.pow(Math.max(rel[0], 1e-300), 1 / (rel.length - 1))

/**
 * How well a one-unit block reproduces its input (the identity) on x ∈ [−2, 2].
 *  plain:    y = a·tanh(w x)
 *  residual: y = x + a·tanh(w x)
 * Returns the mean squared error against y = x.
 */
export function identityError(kind: Kind, w: number, a: number, m = 41) {
  let s = 0
  for (let i = 0; i < m; i++) {
    const x = -2 + (4 * i) / (m - 1)
    const F = a * Math.tanh(w * x)
    const y = kind === 'plain' ? F : x + F
    s += (y - x) ** 2
  }
  return s / m
}

/** The scalar block of the diagram: F(x) = w₂ tanh(w₁ x), y = x + F(x), and both derivatives. */
export function scalarBlock(x: number, w1: number, w2: number) {
  const t = Math.tanh(w1 * x)
  const F = w2 * t
  const dF = w2 * w1 * (1 - t * t)
  return { F, y: x + F, dF, dy: 1 + dF }
}
