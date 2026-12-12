// A toy variational autoencoder with a fixed, hand-built decoder, so every term of the ELBO is visible.
// Data are "bump" signals sampled at N points. A 2D latent z decodes to a bump whose
// position depends on z₁ and whose width depends on z₂. The decoder is Gaussian with unit
// variance, so log p(x|z) = −½‖x − g(z)‖² + const (the constant is dropped everywhere).
import { mulberry32, randn } from './prob'

export const NPTS = 40
export const TS = Array.from({ length: NPTS }, (_, i) => i / (NPTS - 1))
export const center = (z1: number) => 0.5 + 0.18 * z1
export const width = (z2: number) => 0.08 * Math.exp(0.4 * z2)

/** Decoder g(z): the bump exp(−(t − c)² / 2w²) sampled at TS. */
export function decode(z: number[]): number[] {
  const c = center(z[0])
  const w = width(z[1] ?? 0)
  return TS.map((t) => Math.exp(-((t - c) ** 2) / (2 * w * w)))
}

/** Reconstruction log-likelihood (up to a constant): −½‖x − g(z)‖². */
export function recon(x: number[], z: number[]) {
  const g = decode(z)
  let s = 0
  for (let i = 0; i < NPTS; i++) s += (x[i] - g[i]) ** 2
  return -0.5 * s
}

/** ∂ recon / ∂z, by the chain rule through c(z₁) and w(z₂). */
export function reconGrad(x: number[], z: number[]): number[] {
  const c = center(z[0])
  const w = width(z[1] ?? 0)
  let d1 = 0
  let d2 = 0
  for (let i = 0; i < NPTS; i++) {
    const u = TS[i] - c
    const g = Math.exp(-(u * u) / (2 * w * w))
    const r = x[i] - g // ∂recon/∂g = (x − g)
    d1 += r * g * (u / (w * w)) * 0.18 // ∂g/∂c · dc/dz₁
    d2 += r * g * ((u * u) / (w * w * w)) * 0.4 * w // ∂g/∂w · dw/dz₂
  }
  return [d1, d2]
}

/** KL(N(μ, σ²) ‖ N(0, 1)) for one dimension: ½(σ² + μ² − 1 − ln σ²). */
export const klTerm = (mu: number, sigma: number) => 0.5 * (sigma * sigma + mu * mu - 1 - Math.log(sigma * sigma))
/** Diagonal Gaussian against the standard normal prior: the per-dimension terms add. */
export const klDiag = (mu: number[], sigma: number[]) => mu.reduce((s, m, k) => s + klTerm(m, sigma[k]), 0)
/** ∂KL/∂μ = μ and ∂KL/∂σ = σ − 1/σ. */
export const klGrad = (mu: number, sigma: number) => ({ dmu: mu, dsigma: sigma - 1 / sigma })

/** Reparameterization: z = μ + σ ⊙ ε. */
export const reparam = (mu: number[], sigma: number[], eps: number[]) => mu.map((m, k) => m + sigma[k] * eps[k])

/** A fixed bank of standard-normal noise draws. Averaging over it gives a smooth estimate of E_q[·]. */
export function epsBank(n: number, dim: number, seed = 7) {
  const r = mulberry32(seed)
  return Array.from({ length: n }, () => Array.from({ length: dim }, () => randn(r)))
}
export const BANK = epsBank(64, 2)

export type Elbo = { recon: number; kl: number; elbo: number }
/** ELBO_β = E_q[log p(x|z)] − β·KL(q ‖ p), with the expectation estimated over the noise bank. */
export function elbo(x: number[], mu: number[], sigma: number[], beta = 1, bank = BANK): Elbo {
  let r = 0
  for (const e of bank) r += recon(x, reparam(mu, sigma, e))
  r /= bank.length
  const kl = klDiag(mu, sigma)
  return { recon: r, kl, elbo: r - beta * kl }
}

/** Gradient of the ELBO with respect to μ and σ, via the reparameterization trick. */
export function elboGrad(x: number[], mu: number[], sigma: number[], beta = 1, bank = BANK) {
  const D = mu.length
  const dmu = new Array(D).fill(0)
  const dsigma = new Array(D).fill(0)
  for (const e of bank) {
    const g = reconGrad(x, reparam(mu, sigma, e))
    for (let k = 0; k < D; k++) {
      dmu[k] += g[k] / bank.length // ∂z/∂μ = 1
      dsigma[k] += (g[k] * e[k]) / bank.length // ∂z/∂σ = ε
    }
  }
  for (let k = 0; k < D; k++) {
    const kg = klGrad(mu[k], sigma[k])
    dmu[k] -= beta * kg.dmu
    dsigma[k] -= beta * kg.dsigma
  }
  return { dmu, dsigma }
}

export type Enc = { mu: number[]; sigma: number[] }
/** One gradient-ascent step on the ELBO; σ is updated in log space so it stays positive. */
export function encStep(x: number[], q: Enc, beta: number, lr: number, bank = BANK): Enc {
  const g = elboGrad(x, q.mu, q.sigma, beta, bank)
  return {
    mu: q.mu.map((m, k) => Math.max(-3, Math.min(3, m + lr * g.dmu[k]))),
    sigma: q.sigma.map((s, k) => Math.max(0.05, Math.min(2, s * Math.exp(lr * s * g.dsigma[k])))),
  }
}

/** Six data bumps, each generated from a hidden latent code plus a little seeded noise. */
export const DATA = (() => {
  const codes = [
    [-1.4, 0.6],
    [1.0, -0.9],
    [0.1, 1.2],
    [1.7, 0.7],
    [-0.6, -1.3],
    [-1.9, -0.5],
  ]
  const r = mulberry32(11)
  return codes.map((z, i) => ({ name: 'ABCDEF'[i], z, x: decode(z).map((v) => v + 0.02 * randn(r)) }))
})()

/** Default encoder guesses: close to the hidden codes, with a generous σ. */
export const DEFAULT_ENC: Enc[] = DATA.map((d) => ({ mu: d.z.map((v) => +(0.85 * v).toFixed(2)), sigma: [0.6, 0.6] }))

/** The 1D view used for the reparameterization figure: only z₁ varies (z₂ = 0). Loss L = −ELBO. */
export function loss1D(x: number[], mu: number, sigma: number, bank = BANK) {
  let r = 0
  for (const e of bank) r += recon(x, [mu + sigma * e[0], 0])
  const rec = -r / bank.length
  const kl = klTerm(mu, sigma)
  return { rec, kl, loss: rec + kl }
}
