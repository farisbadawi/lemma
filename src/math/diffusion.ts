// A 2D diffusion model whose "network" is the exact optimal denoiser for the training points.
// Forward: x_t = √ᾱ_t x₀ + √(1 − ᾱ_t) ε. Reverse: DDPM or DDIM steps driven by ε̂(x_t, t).
import { mulberry32, randn } from './prob'

export const T = 100
export type Sched = 'linear' | 'cosine'
export type Schedule = { beta: number[]; alpha: number[]; abar: number[] } // index 0..T; abar[0] = 1, beta[0] = 0

export function schedule(kind: Sched): Schedule {
  const beta = [0]
  const abar = [1]
  if (kind === 'linear') {
    for (let t = 1; t <= T; t++) {
      beta.push(0.001 + ((0.1 - 0.001) * (t - 1)) / (T - 1))
      abar.push(abar[t - 1] * (1 - beta[t]))
    }
  } else {
    const s = 0.008
    const f = (t: number) => Math.cos(((t / T + s) / (1 + s)) * (Math.PI / 2)) ** 2
    for (let t = 1; t <= T; t++) {
      beta.push(Math.min(0.999, 1 - f(t) / f(t - 1)))
      abar.push(abar[t - 1] * (1 - beta[t]))
    }
  }
  return { beta, alpha: beta.map((b) => 1 - b), abar }
}
export const SCHED: Record<Sched, Schedule> = { linear: schedule('linear'), cosine: schedule('cosine') }

/* ---------- Data ---------- */
export type DS = 'spiral' | 'moons'
function standardize(pts: number[][]) {
  const n = pts.length
  const m = [0, 1].map((k) => pts.reduce((s, p) => s + p[k], 0) / n)
  const v = pts.reduce((s, p) => s + (p[0] - m[0]) ** 2 + (p[1] - m[1]) ** 2, 0) / (2 * n)
  const sd = Math.sqrt(v)
  return pts.map((p) => [(p[0] - m[0]) / sd, (p[1] - m[1]) / sd])
}
export function makeData(ds: DS, n = 200): number[][] {
  const r = mulberry32(ds === 'spiral' ? 21 : 22)
  const pts: number[][] = []
  for (let i = 0; i < n; i++) {
    if (ds === 'spiral') {
      const u = Math.sqrt(r())
      const th = 1.5 * Math.PI * (0.35 + 1.6 * u)
      pts.push([th * Math.cos(th) + 0.25 * randn(r), th * Math.sin(th) + 0.25 * randn(r)])
    } else {
      const th = Math.PI * r()
      pts.push(i % 2 ? [Math.cos(th) + 0.06 * randn(r), Math.sin(th) + 0.06 * randn(r)] : [1 - Math.cos(th) + 0.06 * randn(r), 0.5 - Math.sin(th) + 0.06 * randn(r)])
    }
  }
  return standardize(pts)
}
export const DATA: Record<DS, number[][]> = { spiral: makeData('spiral'), moons: makeData('moons') }
/** One fixed noise vector per data point, so the forward process is a smooth path as t moves. */
export const EPS = (() => {
  const r = mulberry32(5)
  return Array.from({ length: 200 }, () => [randn(r), randn(r)])
})()

/** Closed form of the forward process. */
export const noised = (x0: number[], eps: number[], abar: number) => [Math.sqrt(abar) * x0[0] + Math.sqrt(1 - abar) * eps[0], Math.sqrt(abar) * x0[1] + Math.sqrt(1 - abar) * eps[1]]

/**
 * The exact optimal denoiser for a finite training set. The noised data distribution is the mixture
 * q_t(x) = (1/N) Σ_i N(x; √ᾱ x_i, (1 − ᾱ) I). Given x, each training point gets a posterior weight w_i,
 * x̂₀ = Σ w_i x_i is the best guess of the clean point, and ε̂ = (x − √ᾱ x̂₀)/√(1 − ᾱ) the best guess of the noise.
 * score = ∇ log q_t(x) = −ε̂ / √(1 − ᾱ).
 */
export function denoise(x: number[], data: number[][], abar: number) {
  const a = Math.sqrt(abar)
  const v = Math.max(1e-8, 1 - abar)
  let mx = -Infinity
  const lw = data.map((p) => {
    const l = -((x[0] - a * p[0]) ** 2 + (x[1] - a * p[1]) ** 2) / (2 * v)
    if (l > mx) mx = l
    return l
  })
  let Z = 0
  let g0 = 0
  let g1 = 0
  for (let i = 0; i < data.length; i++) {
    const w = Math.exp(lw[i] - mx)
    Z += w
    g0 += w * data[i][0]
    g1 += w * data[i][1]
  }
  const x0 = [g0 / Z, g1 / Z]
  const sv = Math.sqrt(v)
  const eps = [(x[0] - a * x0[0]) / sv, (x[1] - a * x0[1]) / sv]
  return { x0, eps, score: [-eps[0] / sv, -eps[1] / sv], logq: mx + Math.log(Z / data.length) - Math.log(2 * Math.PI * v) }
}

export type Sampler = 'ddpm' | 'ddim'
/** One reverse step t → t − 1. `z` is fresh standard-normal noise (used by DDPM only). */
export function reverseStep(x: number[], t: number, data: number[][], S: Schedule, sampler: Sampler, z: number[]) {
  const { x0, eps } = denoise(x, data, S.abar[t])
  if (sampler === 'ddim') {
    const ap = S.abar[t - 1]
    return [Math.sqrt(ap) * x0[0] + Math.sqrt(1 - ap) * eps[0], Math.sqrt(ap) * x0[1] + Math.sqrt(1 - ap) * eps[1]]
  }
  const c = S.beta[t] / Math.sqrt(1 - S.abar[t])
  const mean = [(x[0] - c * eps[0]) / Math.sqrt(S.alpha[t]), (x[1] - c * eps[1]) / Math.sqrt(S.alpha[t])]
  if (t === 1) return mean
  const sig = Math.sqrt((S.beta[t] * (1 - S.abar[t - 1])) / (1 - S.abar[t]))
  return [mean[0] + sig * z[0], mean[1] + sig * z[1]]
}

/** Seeded starting noise and per-step noise for the reverse process. */
export const startNoise = (m: number, seed: number) => {
  const r = mulberry32(seed)
  return Array.from({ length: m }, () => [randn(r), randn(r)])
}
export const stepNoise = (m: number, seed: number, t: number) => startNoise(m, seed * 1000 + t)

export function nearest(x: number[], data: number[][]) {
  let best = Infinity
  for (const p of data) best = Math.min(best, Math.hypot(x[0] - p[0], x[1] - p[1]))
  return best
}
