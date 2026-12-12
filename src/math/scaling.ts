// Feature scaling: how centring and rescaling inputs reshapes the loss bowl that gradient descent must cross.
import { eigSym2, solve, type Mat, type Vec } from './linalg'
import { mulberry32, randn } from './prob'

export type House = { size: number; rooms: number; price: number }

/** 40 seeded houses: size in m², number of rooms (correlated with size), price in thousands. */
export function makeHouses(seed = 21, n = 40): House[] {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => {
    const size = Math.round(45 + 150 * r())
    const rooms = Math.max(1, Math.min(6, Math.round(1 + (size - 45) / 40 + randn(r) * 1.5)))
    const price = Math.round(40 + 1.8 * size + 12 * rooms + randn(r) * 20)
    return { size, rooms, price }
  })
}

/** Mean and population standard deviation (divide by N, as scikit-learn's StandardScaler does). */
export function meanStd(xs: number[]) {
  const mu = xs.reduce((a, b) => a + b, 0) / xs.length
  const sigma = Math.sqrt(xs.reduce((a, x) => a + (x - mu) ** 2, 0) / xs.length)
  return { mu, sigma }
}

export const standardize = (xs: number[]) => {
  const { mu, sigma } = meanStd(xs)
  return xs.map((x) => (sigma > 0 ? (x - mu) / sigma : 0))
}

const feats = (h: House): Vec => [h.size, h.rooms]

/** Least squares with an intercept in raw units: price ≈ w₁·size + w₂·rooms + b. */
export function olsFit(H: House[]) {
  const X = H.map((h) => [...feats(h), 1])
  const XtX: Mat = [0, 1, 2].map((i) => [0, 1, 2].map((j) => X.reduce((s, r) => s + r[i] * r[j], 0)))
  const Xty = [0, 1, 2].map((i) => X.reduce((s, r, k) => s + r[i] * H[k].price, 0))
  const th = solve(XtX, Xty)!
  return { w: [th[0], th[1]], b: th[2] }
}

export const mse = (H: House[], z: (h: House) => Vec, w: Vec, b: number) => H.reduce((s, h) => s + (w[0] * z(h)[0] + w[1] * z(h)[1] + b - h.price) ** 2, 0) / H.length

/**
 * The 2-D problem gradient descent sees for features zⱼ = (xⱼ − c·μⱼ) / σⱼˢ, with the intercept held at its best value.
 * c = 0, s = 0 is raw data; c = 0, s = 1 divides by σ only; c = 1, s = 1 standardizes.
 * Exactly: L(w) − L* = (w − w*)ᵀ A (w − w*) with A = mean of z zᵀ, so the Hessian is 2A.
 */
export function sliceProblem(H: House[], center: number, scale: number) {
  const fit = olsFit(H)
  const n = H.length
  const st = [meanStd(H.map((h) => h.size)), meanStd(H.map((h) => h.rooms))]
  const m = st.map((q) => center * q.mu)
  const d = st.map((q) => Math.pow(q.sigma, scale))
  const z = (h: House): Vec => feats(h).map((x, j) => (x - m[j]) / d[j])
  const A: Mat = [0, 1].map((i) => [0, 1].map((j) => H.reduce((s, h) => s + z(h)[i] * z(h)[j], 0) / n))
  const wStar = fit.w.map((w, j) => w * d[j])
  const bStar = fit.b + fit.w[0] * m[0] + fit.w[1] * m[1]
  const { values } = eigSym2(A.map((r) => r.map((v) => 2 * v)))
  const Lstar = mse(H, z, wStar, bStar)
  return { A, wStar, bStar, m, d, z, Lstar, lmax: values[0], lmin: values[1], kappa: values[0] / values[1] }
}

/** Excess loss above the minimum: (w − w*)ᵀ A (w − w*). */
export const gap = (A: Mat, wStar: Vec, w: Vec) => {
  const u = w[0] - wStar[0]
  const v = w[1] - wStar[1]
  return A[0][0] * u * u + 2 * A[0][1] * u * v + A[1][1] * v * v
}

/** Gradient descent on the slice: w ← w − η·2A(w − w*). */
export function gdPath(A: Mat, wStar: Vec, w0: Vec, eta: number, n: number): Vec[] {
  const out: Vec[] = [[...w0]]
  let [x, y] = w0
  for (let t = 0; t < n; t++) {
    const u = x - wStar[0]
    const v = y - wStar[1]
    x -= eta * 2 * (A[0][0] * u + A[0][1] * v)
    y -= eta * 2 * (A[1][0] * u + A[1][1] * v)
    out.push([x, y])
  }
  return out
}

/** Steps until the excess loss L − L* falls below `tol` (Infinity if that takes more than `max` steps). */
export function stepsToConverge(A: Mat, wStar: Vec, w0: Vec, eta: number, tol: number, max = 5e6) {
  if (gap(A, wStar, w0) <= tol) return 0
  let u = w0[0] - wStar[0]
  let v = w0[1] - wStar[1]
  const a = 2 * eta * A[0][0]
  const b = 2 * eta * A[0][1]
  const c = 2 * eta * A[1][1]
  for (let t = 1; t <= max; t++) {
    const nu = u - (a * u + b * v)
    const nv = v - (b * u + c * v)
    u = nu
    v = nv
    if (A[0][0] * u * u + 2 * A[0][1] * u * v + A[1][1] * v * v <= tol) return t
  }
  return Infinity
}

/** Counts of xs in bins [lo + k·w, lo + (k+1)·w). */
export function histogram(xs: number[], lo: number, w: number, nb: number) {
  const out = new Array(nb).fill(0)
  for (const x of xs) {
    const k = Math.floor((x - lo) / w)
    if (k >= 0 && k < nb) out[k]++
  }
  return out
}
