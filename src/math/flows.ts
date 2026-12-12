// Normalizing flows in one and two dimensions: invertible maps plus the change-of-variables formula.
import { mulberry32, normalPdf, randn } from './prob'

/* ---------- 1D: x = h(a·z + b), with h(u) = u + α·tanh(u − c) ---------- */
export type Map1 = { a: number; b: number; alpha: number; c: number; nonlin: boolean }
const sech2 = (u: number) => 1 - Math.tanh(u) ** 2
const h = (p: Map1, u: number) => (p.nonlin ? u + p.alpha * Math.tanh(u - p.c) : u)
const dh = (p: Map1, u: number) => (p.nonlin ? 1 + p.alpha * sech2(u - p.c) : 1)

/** f(z) = h(a z + b). Monotone increasing when a > 0 and α > −1. */
export const f1 = (p: Map1, z: number) => h(p, p.a * z + p.b)
/** f′(z) = a · h′(a z + b), by the chain rule. */
export const df1 = (p: Map1, z: number) => p.a * dh(p, p.a * z + p.b)

/** Blend from the identity (λ = 0) to the full map (λ = 1). A mix of increasing maps stays increasing, so every stage is a valid flow. */
export const fLam = (p: Map1, lam: number, z: number) => (1 - lam) * z + lam * f1(p, z)
export const dfLam = (p: Map1, lam: number, z: number) => 1 - lam + lam * df1(p, z)

/** Inverse by bisection (f is monotone): the z with f_λ(z) = x. */
export function inv1(p: Map1, x: number, lam = 1) {
  let lo = -50
  let hi = 50
  for (let i = 0; i < 100; i++) {
    const m = (lo + hi) / 2
    if (fLam(p, lam, m) < x) lo = m
    else hi = m
  }
  return (lo + hi) / 2
}

/** Change of variables: p_x(x) = p_z(z) · |dz/dx| = p_z(z) / |f′(z)| with z = f⁻¹(x). */
export function px1(p: Map1, x: number, lam = 1) {
  const z = inv1(p, x, lam)
  return normalPdf(z) / Math.abs(dfLam(p, lam, z))
}

/** Standard normal quantile (inverse CDF), Acklam's rational approximation (relative error below 1.2e−9). */
export function probit(q: number) {
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239]
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155211507]
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783]
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416]
  const pl = 0.02425
  let x: number
  if (q < pl) {
    const u = Math.sqrt(-2 * Math.log(q))
    x = (((((c[0] * u + c[1]) * u + c[2]) * u + c[3]) * u + c[4]) * u + c[5]) / ((((d[0] * u + d[1]) * u + d[2]) * u + d[3]) * u + 1)
  } else if (q <= 1 - pl) {
    const u = q - 0.5
    const r = u * u
    x = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * u) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
  } else {
    const u = Math.sqrt(-2 * Math.log(1 - q))
    x = -(((((c[0] * u + c[1]) * u + c[2]) * u + c[3]) * u + c[4]) * u + c[5]) / ((((d[0] * u + d[1]) * u + d[2]) * u + d[3]) * u + 1)
  }
  return x
}

/* ---------- 2D: affine coupling layers ---------- */
/** Scale and shift networks, here tiny fixed functions of the conditioning coordinate. */
export const sFn = (S: number, u: number) => S * Math.tanh(u)
export const tFn = (T: number, u: number) => (T * (u * u - 1)) / 2

/**
 * One affine coupling layer. The conditioning coordinate passes through unchanged; the other one is
 * scaled by exp(s) and shifted by t, both computed from the conditioning coordinate.
 * flip = false: x₁ = z₁, x₂ = z₂·e^{s(z₁)} + t(z₁).  flip = true: the roles of the coordinates swap.
 * The Jacobian is triangular, so log|det J| = s.
 */
export function couple(S: number, T: number, flip: boolean, p: number[]) {
  const a = flip ? p[1] : p[0]
  const b = flip ? p[0] : p[1]
  const s = sFn(S, a)
  const nb = b * Math.exp(s) + tFn(T, a)
  return { x: flip ? [nb, a] : [a, nb], logdet: s }
}
export function uncouple(S: number, T: number, flip: boolean, x: number[]) {
  const a = flip ? x[1] : x[0]
  const b = flip ? x[0] : x[1]
  const s = sFn(S, a)
  const nb = (b - tFn(T, a)) * Math.exp(-s)
  return { z: flip ? [nb, a] : [a, nb], logdet: -s }
}

/** A stack of n coupling layers that alternate which coordinate they transform. */
export function flowFwd(S: number, T: number, n: number, z: number[]) {
  let p = z
  const logdets: number[] = []
  const path = [z]
  for (let k = 0; k < n; k++) {
    const r = couple(S, T, k % 2 === 1, p)
    p = r.x
    logdets.push(r.logdet)
    path.push(p)
  }
  return { x: p, logdets, path, logdet: logdets.reduce((a, b) => a + b, 0) }
}
export function flowInv(S: number, T: number, n: number, x: number[]) {
  let p = x
  let ld = 0
  for (let k = n - 1; k >= 0; k--) {
    const r = uncouple(S, T, k % 2 === 1, p)
    p = r.z
    ld += r.logdet
  }
  return { z: p, logdet: ld }
}
/** log p_x(x) = log p_z(f⁻¹(x)) + log|det J_{f⁻¹}(x)| = log p_z(z) − Σ log|det J_k|. */
export function logpx2(S: number, T: number, n: number, x: number[]) {
  const r = flowInv(S, T, n, x)
  return -Math.log(2 * Math.PI) - 0.5 * (r.z[0] ** 2 + r.z[1] ** 2) + r.logdet
}

/** Signed area of a polygon (shoelace formula). */
export function polyArea(pts: number[][]) {
  let a = 0
  for (let i = 0; i < pts.length; i++) {
    const [x1, y1] = pts[i]
    const [x2, y2] = pts[(i + 1) % pts.length]
    a += x1 * y2 - x2 * y1
  }
  return a / 2
}

/** Seeded standard-normal points in the plane: the base samples. */
export const BASE2 = (() => {
  const r = mulberry32(17)
  return Array.from({ length: 260 }, () => [randn(r), randn(r)])
})()
