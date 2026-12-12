// One transformer block (multi-head attention, MLP, residual adds, layer norm) with every intermediate exposed,
// plus the closed-form parameter count used by the shapes figure.
import { attention } from './attention'
import { matmul, type Mat } from './linalg'
import { mulberry32, randn } from './prob'

export const addM = (A: Mat, B: Mat): Mat => A.map((r, i) => r.map((v, j) => v + B[i][j]))
const addBias = (X: Mat, b: number[]): Mat => X.map((r) => r.map((v, j) => v + b[j]))
export const relu = (X: Mat): Mat => X.map((r) => r.map((v) => Math.max(0, v)))

/** Mean and standard deviation of one row (one token's features). */
export function rowStats(r: number[]) {
  const mean = r.reduce((s, v) => s + v, 0) / r.length
  const sd = Math.sqrt(r.reduce((s, v) => s + (v - mean) ** 2, 0) / r.length)
  return { mean, sd }
}

/** Layer norm: each row (one token) is shifted to mean 0 and scaled to variance 1, then γ ⊙ x̂ + β. */
export function layerNorm(X: Mat, gamma?: number[], beta?: number[], eps = 1e-5): Mat {
  return X.map((r) => {
    const { mean, sd } = rowStats(r)
    const s = Math.sqrt(sd * sd + eps)
    return r.map((v, j) => (gamma ? gamma[j] : 1) * ((v - mean) / s) + (beta ? beta[j] : 0))
  })
}

/** Sinusoidal positions: P[pos][2i] = sin(pos / 10000^(2i/d)), P[pos][2i+1] = cos(pos / 10000^(2i/d)). */
export function sinusoid(n: number, d: number): Mat {
  return Array.from({ length: n }, (_, pos) =>
    Array.from({ length: d }, (_, j) => {
      const w = pos / Math.pow(10000, (2 * Math.floor(j / 2)) / d)
      return j % 2 === 0 ? Math.sin(w) : Math.cos(w)
    }),
  )
}

export type Head = { Wq: Mat; Wk: Mat; Wv: Mat }
export type BlockParams = { heads: Head[]; Wo: Mat; W1: Mat; b1: number[]; W2: Mat; b2: number[] }

/** h heads, each scaled dot-product attention on its own d×(d/h) projections; outputs concatenated, then mixed by W_O. */
export function multiHead(X: Mat, heads: Head[], Wo: Mat, causal = false) {
  const per = heads.map((h) => attention(X, h.Wq, h.Wk, h.Wv, { causal }))
  const concat = X.map((_, i) => per.flatMap((p) => p.out[i]))
  return { per, concat, out: matmul(concat, Wo) }
}

/** Position-wise MLP: ReLU(x W₁ + b₁) W₂ + b₂, applied to every token row independently. */
export function mlp(X: Mat, p: BlockParams) {
  const pre = addBias(matmul(X, p.W1), p.b1)
  const hidden = relu(pre)
  return { pre, hidden, out: addBias(matmul(hidden, p.W2), p.b2) }
}

/** Seeded weights with scale 1/√fan_in so activations stay near unit size. */
export function initBlock(d: number, h: number, seed = 1, ff = 4): BlockParams {
  const r = mulberry32(seed)
  const W = (a: number, b: number) => Array.from({ length: a }, () => Array.from({ length: b }, () => randn(r) / Math.sqrt(a)))
  const dk = d / h
  const heads = Array.from({ length: h }, () => ({ Wq: W(d, dk), Wk: W(d, dk), Wv: W(d, dk) }))
  return { heads, Wo: W(d, d), W1: W(d, ff * d), b1: Array.from({ length: ff * d }, () => 0.1 * randn(r)), W2: W(ff * d, d), b2: Array(d).fill(0) }
}

/**
 * One block. Post-norm (2017 paper): H = LN(X + MHA(X)), Y = LN(H + MLP(H)).
 * Pre-norm (GPT-2 onward): H = X + MHA(LN(X)), Y = H + MLP(LN(H)).
 */
export function block(X: Mat, p: BlockParams, opts: { pre: boolean; causal?: boolean }) {
  const attIn = opts.pre ? layerNorm(X) : X
  const att = multiHead(attIn, p.heads, p.Wo, opts.causal)
  const sum1 = addM(X, att.out)
  const h1 = opts.pre ? sum1 : layerNorm(sum1)
  const mlpIn = opts.pre ? layerNorm(h1) : h1
  const ff = mlp(mlpIn, p)
  const sum2 = addM(h1, ff.out)
  const out = opts.pre ? sum2 : layerNorm(sum2)
  return { attIn, att, sum1, h1, mlpIn, ff, sum2, out }
}

/** Parameters in one block with MLP width ff·d: W_Q, W_K, W_V, W_O (+biases), W₁, W₂ (+biases), two layer norms (γ, β). */
export function blockParams(d: number, ff = 4) {
  const attn = 4 * d * d + 4 * d
  const mlpP = 2 * ff * d * d + ff * d + d
  const norms = 4 * d
  return { attn, mlp: mlpP, norms, total: attn + mlpP + norms }
}

/** A GPT-2 style model: token and position tables, L blocks, final layer norm (output layer tied to the token table). */
export function modelParams(d: number, L: number, vocab = 50257, ctx = 1024) {
  const b = blockParams(d)
  const emb = vocab * d + ctx * d
  const finalNorm = 2 * d
  return { ...b, emb, finalNorm, blocks: L * b.total, total: emb + L * b.total + finalNorm }
}
