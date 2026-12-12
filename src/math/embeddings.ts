// Embeddings (lookup, cosine neighbours, analogies) and sinusoidal positional encodings.
import type { Mat, Vec } from './linalg'
import { add, cosine, sub } from './linalg'

/** A one-hot row vector of length V with a 1 at position i. */
export const oneHot = (i: number, V: number): Vec => Array.from({ length: V }, (_, k) => (k === i ? 1 : 0))

/** Row-vector times matrix, x E. With a one-hot x this returns row i of E. */
export const rowTimes = (x: Vec, E: Mat): Vec => E[0].map((_, j) => x.reduce((s, xi, i) => s + xi * E[i][j], 0))

/** Indices of all vectors ranked by cosine similarity to q (highest first), skipping `exclude`. */
export function neighbours(E: Mat, q: Vec, exclude: number[] = []) {
  return E.map((e, i) => ({ i, cos: cosine(e, q) }))
    .filter((r) => !exclude.includes(r.i) && Number.isFinite(r.cos))
    .sort((a, b) => b.cos - a.cos)
}

/** a is to b as c is to ?  Target t = e_b − e_a + e_c, answered by the nearest word other than a, b, c. */
export function analogy(E: Mat, a: number, b: number, c: number) {
  const t = add(sub(E[b], E[a]), E[c])
  const ranked = neighbours(E, t, [a, b, c])
  return { t, best: ranked[0]?.i ?? -1, cos: ranked[0]?.cos ?? NaN, ranked }
}

/** Angular frequency of the k-th sine/cosine pair: ω_k = 1 / base^(2k/d). */
export const omega = (k: number, d: number, base = 10000) => 1 / Math.pow(base, (2 * k) / d)

/** Sinusoidal positional encoding: PE(pos, 2k) = sin(pos ω_k), PE(pos, 2k+1) = cos(pos ω_k). */
export function posEnc(pos: number, d: number, base = 10000): Vec {
  const out: Vec = []
  for (let k = 0; k < d / 2; k++) {
    const w = omega(k, d, base)
    out.push(Math.sin(pos * w), Math.cos(pos * w))
  }
  return out
}

/** Similarity between two positions, PE(p)·PE(q) / (d/2), which equals the mean of cos((p − q) ω_k). Equals 1 when p = q. */
export function peSim(p: number, q: number, d: number, base = 10000) {
  const a = posEnc(p, d, base)
  const b = posEnc(q, d, base)
  return a.reduce((s, x, i) => s + x * b[i], 0) / (d / 2)
}

/** The same quantity from the closed form (depends only on the offset Δ = p − q). */
export const peSimOffset = (delta: number, d: number, base = 10000) => {
  let s = 0
  for (let k = 0; k < d / 2; k++) s += Math.cos(delta * omega(k, d, base))
  return s / (d / 2)
}
