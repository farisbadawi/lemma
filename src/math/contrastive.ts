// Contrastive learning on unit vectors: the symmetric InfoNCE loss (CLIP-style), its exact gradient,
// gradient steps that stay on the sphere, and the alignment / uniformity diagnostics.
import { dot, scale, sub, transpose, type Mat, type Vec } from './linalg'
import { softmax } from './ml'

export const unit = (v: Vec): Vec => {
  const n = Math.hypot(...v)
  return n > 0 ? v.map((x) => x / n) : v.map((_, i) => (i === 0 ? 1 : 0))
}

/** S_ij = a_i · b_j. For unit vectors this is the cosine similarity; the diagonal holds the positive pairs. */
export const simMatrix = (A: Mat, B: Mat): Mat => A.map((a) => B.map((b) => dot(a, b)))

/**
 * Symmetric InfoNCE with temperature τ.
 * Row i:    ℓ_i = −log softmax_j(S_ij/τ)[i]   (view a_i must pick its partner b_i out of all b's)
 * Column j: ℓ'_j = −log softmax_i(S_ij/τ)[j]  (view b_j must pick a_j out of all a's)
 * L = (Σ ℓ_i + Σ ℓ'_j) / (2N).
 */
export function infoNCE(A: Mat, B: Mat, tau: number) {
  const S = simMatrix(A, B)
  const N = A.length
  const Pr = S.map((r) => softmax(r.map((v) => v / tau)))
  const Pc = transpose(S).map((c) => softmax(c.map((v) => v / tau)))
  const rowLoss = Pr.map((p, i) => -Math.log(p[i]))
  const colLoss = Pc.map((p, j) => -Math.log(p[j]))
  const loss = (rowLoss.reduce((a, b) => a + b, 0) + colLoss.reduce((a, b) => a + b, 0)) / (2 * N)
  return { S, Pr, Pc, rowLoss, colLoss, loss }
}

/**
 * Exact gradient. With G_ij = ∂L/∂S_ij = [(Pr_ij − δ_ij) + (Pc_ji − δ_ij)] / (2Nτ):
 * ∂L/∂a_i = Σ_j G_ij b_j and ∂L/∂b_j = Σ_i G_ij a_i.
 */
export function infoNCEGrad(A: Mat, B: Mat, tau: number) {
  const r = infoNCE(A, B, tau)
  const N = A.length
  const G = r.S.map((row, i) => row.map((_, j) => (r.Pr[i][j] - (i === j ? 1 : 0) + r.Pc[j][i] - (i === j ? 1 : 0)) / (2 * N * tau)))
  const d = A[0].length
  const gA = A.map((_, i) => Array.from({ length: d }, (_, k) => B.reduce((s, b, j) => s + G[i][j] * b[k], 0)))
  const gB = B.map((_, j) => Array.from({ length: d }, (_, k) => A.reduce((s, a, i) => s + G[i][j] * a[k], 0)))
  return { ...r, G, gA, gB }
}

/** Remove the part of g along z: what is left is the direction of change that keeps |z| = 1. */
export const tangent = (z: Vec, g: Vec): Vec => sub(g, scale(z, dot(g, z)))

/** One gradient step for every embedding, moving along the sphere (tangent step, then renormalize). */
export function sphereStep(A: Mat, B: Mat, tau: number, lr: number) {
  const g = infoNCEGrad(A, B, tau)
  const upd = (z: Vec, gz: Vec) => unit(sub(z, scale(tangent(z, gz), lr)))
  return { A: A.map((a, i) => upd(a, g.gA[i])), B: B.map((b, j) => upd(b, g.gB[j])), loss: g.loss }
}

/** Alignment: mean squared distance between positive pairs (0 is perfect). */
export const alignment = (A: Mat, B: Mat) => A.reduce((s, a, i) => s + sub(a, B[i]).reduce((q, x) => q + x * x, 0), 0) / A.length

/** Uniformity (Wang and Isola 2020): log of the mean of exp(−2‖zᵢ − zⱼ‖²) over all distinct pairs. Lower means more evenly spread. */
export function uniformity(Z: Mat) {
  let s = 0
  let n = 0
  for (let i = 0; i < Z.length; i++)
    for (let j = i + 1; j < Z.length; j++) {
      s += Math.exp(-2 * sub(Z[i], Z[j]).reduce((q, x) => q + x * x, 0))
      n++
    }
  return Math.log(s / n)
}

/** InfoNCE for one anchor given its positive similarity and a list of negative similarities. */
export function anchorLoss(sPos: number, sNeg: number[], tau: number) {
  const p = softmax([sPos, ...sNeg].map((s) => s / tau))
  return { p, loss: -Math.log(p[0]), pull: (1 - p[0]) / tau, push: p.slice(1).map((v) => v / tau) }
}
