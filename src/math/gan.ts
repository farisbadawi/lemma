// A one-dimensional GAN small enough to train live and inspect completely.
// Generator: x = g_θ(z), z ~ N(0, 1), either linear (a·z + b) or a 6-unit tanh MLP.
// Discriminator: logistic regression on fixed Gaussian bump features, D(x) = σ(w·φ(x) + c).
import { sigmoid } from './ml'
import { mulberry32, normalPdf, randn } from './prob'

export type RealKind = 'one' | 'two'
const MIX: Record<RealKind, { w: number; m: number; s: number }[]> = {
  one: [{ w: 1, m: 1.5, s: 0.6 }],
  two: [
    { w: 0.5, m: -2, s: 0.45 },
    { w: 0.5, m: 2, s: 0.45 },
  ],
}
export const realPdf = (k: RealKind, x: number) => MIX[k].reduce((s, c) => s + c.w * normalPdf(x, c.m, c.s), 0)
export function realSample(k: RealKind, r: () => number) {
  const comps = MIX[k]
  let u = r()
  for (const c of comps) {
    if (u < c.w) return c.m + c.s * randn(r)
    u -= c.w
  }
  const c = comps[comps.length - 1]
  return c.m + c.s * randn(r)
}

/* ---------- Discriminator ---------- */
export const CENTERS = Array.from({ length: 13 }, (_, i) => -6 + i)
export const RBF = 0.8
export const feats = (x: number) => CENTERS.map((c) => Math.exp(-((x - c) ** 2) / (2 * RBF * RBF)))
export type Disc = { w: number[]; c: number }
export const disc0 = (): Disc => ({ w: CENTERS.map(() => 0), c: 0 })
export const dLogit = (D: Disc, x: number) => feats(x).reduce((s, f, k) => s + f * D.w[k], D.c)
export const dProb = (D: Disc, x: number) => sigmoid(dLogit(D, x))
/** Slope of the discriminator's logit in x: the direction that makes a sample look more real. */
export const dLogitDx = (D: Disc, x: number) => feats(x).reduce((s, f, k) => s + D.w[k] * f * (-(x - CENTERS[k]) / (RBF * RBF)), 0)

/* ---------- Generator ---------- */
export type GenKind = 'linear' | 'mlp'
export const H = 6
/** Parameters as one flat vector. linear: [a, b]. mlp: [W(6), c(6), v(6), d]. */
export function gen0(kind: GenKind, seed = 1): number[] {
  if (kind === 'linear') return [0.5, -0.5]
  const r = mulberry32(seed)
  const W = Array.from({ length: H }, () => 1.2 * randn(r))
  const c = Array.from({ length: H }, () => 0.5 * randn(r))
  const v = Array.from({ length: H }, () => 0.3 * randn(r))
  return [...W, ...c, ...v, -0.5]
}
export function genX(kind: GenKind, th: number[], z: number) {
  if (kind === 'linear') return th[0] * z + th[1]
  let x = th[3 * H]
  for (let j = 0; j < H; j++) x += th[2 * H + j] * Math.tanh(th[j] * z + th[H + j])
  return x
}
/** ∂x/∂θ for one noise value z. */
export function genJac(kind: GenKind, th: number[], z: number): number[] {
  if (kind === 'linear') return [z, 1]
  const out = new Array(3 * H + 1).fill(0)
  for (let j = 0; j < H; j++) {
    const t = Math.tanh(th[j] * z + th[H + j])
    const v = th[2 * H + j]
    out[j] = v * (1 - t * t) * z
    out[H + j] = v * (1 - t * t)
    out[2 * H + j] = t
  }
  out[3 * H] = 1
  return out
}

/* ---------- Losses and training steps ---------- */
const log = (p: number) => Math.log(Math.max(p, 1e-12))
/** Discriminator loss −[log D(real) + log(1 − D(fake))], averaged. At D ≡ ½ it equals 2 ln 2 ≈ 1.386. */
export const dLoss = (D: Disc, real: number[], fake: number[]) => -(real.reduce((s, x) => s + log(dProb(D, x)), 0) / real.length + fake.reduce((s, x) => s + log(1 - dProb(D, x)), 0) / fake.length)
/** Generator loss: non-saturating −log D(fake), or the minimax log(1 − D(fake)). */
export const gLoss = (D: Disc, fake: number[], nonSat: boolean) => fake.reduce((s, x) => s + (nonSat ? -log(dProb(D, x)) : log(1 - dProb(D, x))), 0) / fake.length

export type GanState = { kind: GenKind; th: number[]; D: Disc; t: number; seed: number; hist: { d: number; g: number }[] }
export const DECAY = 1e-3

/** One gradient step for D on a fresh minibatch: logistic regression with real = 1, fake = 0. */
export function dStep(s: GanState, real: RealKind, lr: number, m = 64, nonSat = true): GanState {
  const r = mulberry32(s.seed)
  const xr = Array.from({ length: m }, () => realSample(real, r))
  const xf = Array.from({ length: m }, () => genX(s.kind, s.th, randn(r)))
  const gw = s.D.w.map((w) => DECAY * w)
  let gc = 0
  const add = (x: number, y: number) => {
    const f = feats(x)
    const e = (dProb(s.D, x) - y) / m // ∂BCE/∂logit = D − y
    for (let k = 0; k < f.length; k++) gw[k] += e * f[k]
    gc += e
  }
  xr.forEach((x) => add(x, 1))
  xf.forEach((x) => add(x, 0))
  const D = { w: s.D.w.map((w, k) => w - lr * gw[k]), c: s.D.c - lr * gc }
  return { ...s, D, seed: s.seed + 1, hist: [...s.hist.slice(-399), { d: dLoss(D, xr, xf), g: gLoss(D, xf, nonSat) }] }
}

/** One gradient step for G: move θ so that generated samples climb the discriminator's logit. */
export function gStep(s: GanState, lr: number, nonSat: boolean, m = 64): GanState {
  const r = mulberry32(s.seed)
  const g = s.th.map(() => 0)
  for (let i = 0; i < m; i++) {
    const z = randn(r)
    const x = genX(s.kind, s.th, z)
    const p = dProb(s.D, x)
    // d loss / dx:  non-saturating −log D → −(1 − D)·ℓ'(x);  minimax log(1 − D) → −D·ℓ'(x)
    const dx = -(nonSat ? 1 - p : p) * dLogitDx(s.D, x)
    const J = genJac(s.kind, s.th, z)
    for (let k = 0; k < g.length; k++) g[k] += (dx * J[k]) / m
  }
  return { ...s, th: s.th.map((v, k) => v - lr * g[k]), t: s.t + 1, seed: s.seed + 1 }
}

export function ganInit(kind: GenKind, seed = 1): GanState {
  return { kind, th: gen0(kind, seed), D: disc0(), t: 0, seed: 1000 + seed, hist: [] }
}

/** k discriminator steps, then one generator step: one round of the game. */
export function round(s: GanState, real: RealKind, k: number, lrD: number, lrG: number, nonSat: boolean) {
  let n = s
  for (let i = 0; i < k; i++) n = dStep(n, real, lrD, 64, nonSat)
  return gStep(n, lrG, nonSat)
}

/* ---------- Densities for plotting ---------- */
export const ZBANK = (() => {
  const r = mulberry32(42)
  return Array.from({ length: 1500 }, () => randn(r))
})()
export const XBANK = (k: RealKind) => {
  const r = mulberry32(43)
  return Array.from({ length: 1500 }, () => realSample(k, r))
}
export function histogram(xs: number[], lo: number, hi: number, bins: number) {
  const h = new Array(bins).fill(0)
  const w = (hi - lo) / bins
  for (const x of xs) {
    const i = Math.floor((x - lo) / w)
    if (i >= 0 && i < bins) h[i]++
  }
  return h.map((c) => c / (xs.length * w)) // a density: bars integrate to (the fraction in range)
}
/** Generator density: exact for the linear generator, kernel estimate for the MLP. */
export function genPdf(kind: GenKind, th: number[], x: number, xs?: number[]) {
  if (kind === 'linear') return normalPdf(x, th[1], Math.max(1e-3, Math.abs(th[0])))
  const pts = xs ?? ZBANK.map((z) => genX(kind, th, z))
  const bw = 0.15
  return pts.reduce((s, p) => s + normalPdf(x, p, bw), 0) / pts.length
}

/** The best possible discriminator for fixed densities: D*(x) = p_data / (p_data + p_g). */
export const dStar = (pd: number, pg: number) => (pd + pg > 1e-300 ? pd / (pd + pg) : 0.5)

/**
 * Value of the game at the optimal discriminator, by numerical integration:
 *  V(D*, G) = E_data[log D*] + E_g[log(1 − D*)] = −log 4 + 2·JSD(p_data ‖ p_g).
 */
export function valueAtOptimum(pd: (x: number) => number, pg: (x: number) => number, lo = -10, hi = 10, n = 4000) {
  const dx = (hi - lo) / n
  let v = 0
  for (let i = 0; i < n; i++) {
    const x = lo + (i + 0.5) * dx
    const a = pd(x)
    const b = pg(x)
    if (a > 0) v += a * Math.log(a / (a + b)) * dx
    if (b > 0) v += b * Math.log(b / (a + b)) * dx
  }
  return { V: v, jsd: (v + Math.log(4)) / 2 }
}
