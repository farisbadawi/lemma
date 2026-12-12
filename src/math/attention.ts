// Scaled dot-product attention with every intermediate exposed.
import { matmul, transpose, type Mat } from './linalg'
import { softmax } from './ml'

/**
 * Attention(Q, K, V) = softmax(Q Kᵀ / √d_k + M) V
 * M is −∞ above the diagonal when `causal` (a token may not look at later tokens).
 */
export function attention(X: Mat, Wq: Mat, Wk: Mat, Wv: Mat, opts: { causal?: boolean; scale?: boolean } = {}) {
  const Q = matmul(X, Wq)
  const K = matmul(X, Wk)
  const V = matmul(X, Wv)
  const dk = K[0].length
  const raw = matmul(Q, transpose(K))
  const s = opts.scale === false ? 1 : Math.sqrt(dk)
  const scores = raw.map((r, i) => r.map((v, j) => (opts.causal && j > i ? -Infinity : v / s)))
  const weights = scores.map((r) => softmax(r))
  const out = matmul(weights, V)
  return { Q, K, V, raw, scores, weights, out, dk }
}
