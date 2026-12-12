// Likelihood, maximum likelihood and MAP for a coin (Bernoulli) and a Gaussian.

/** ln Γ(z) for z > 0 (Lanczos approximation, about 15 significant digits). */
export function logGamma(z: number): number {
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z)
  const g = 7
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]
  z -= 1
  let x = c[0]
  for (let i = 1; i < g + 2; i++) x += c[i] / (z + i)
  const t = z + g + 0.5
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x)
}

/** Beta(a, b) density on [0, 1]: θ^(a−1) (1−θ)^(b−1) / B(a, b). */
export function betaPdf(x: number, a: number, b: number) {
  if (x < 0 || x > 1) return 0
  if ((x === 0 && a < 1) || (x === 1 && b < 1)) return Infinity
  if ((x === 0 && a > 1) || (x === 1 && b > 1)) return 0
  const lb = logGamma(a) + logGamma(b) - logGamma(a + b)
  const la = a === 1 ? 0 : (a - 1) * Math.log(x)
  const lc = b === 1 ? 0 : (b - 1) * Math.log(1 - x)
  return Math.exp(la + lc - lb)
}

/** Most probable value of Beta(a, b); NaN when there is no single peak (a, b ≤ 1 together). */
export function betaMode(a: number, b: number) {
  if (a > 1 && b > 1) return (a - 1) / (a + b - 2)
  if (a <= 1 && b > 1) return 0
  if (a > 1 && b <= 1) return 1
  return NaN
}

/** Log-likelihood of k heads in n flips: k ln θ + (n − k) ln(1 − θ). Uses 0·ln 0 = 0. */
export function bernLogLik(k: number, n: number, theta: number) {
  const h = k === 0 ? 0 : k * Math.log(theta)
  const t = n - k === 0 ? 0 : (n - k) * Math.log(1 - theta)
  return h + t
}
export const bernLik = (k: number, n: number, theta: number) => Math.exp(bernLogLik(k, n, theta))
/** Slope of the log-likelihood: k/θ − (n − k)/(1 − θ). */
export const bernScore = (k: number, n: number, theta: number) => k / theta - (n - k) / (1 - theta)
export const bernMLE = (k: number, n: number) => (n > 0 ? k / n : NaN)

/** MAP estimate with a Beta(a, b) prior: the mode of the posterior Beta(a + k, b + n − k). */
export const bernMAP = (k: number, n: number, a: number, b: number) => betaMode(a + k, b + n - k)
export const posteriorMean = (k: number, n: number, a: number, b: number) => (a + k) / (a + b + n)

/** Sum of squared errors Σ (xᵢ − μ)². */
export const sse = (xs: number[], mu: number) => xs.reduce((s, x) => s + (x - mu) ** 2, 0)

/** Gaussian log-likelihood: −n ln(σ√(2π)) − Σ(xᵢ − μ)² / (2σ²). */
export const gaussLogLik = (xs: number[], mu: number, sigma: number) => -xs.length * Math.log(sigma * Math.sqrt(2 * Math.PI)) - sse(xs, mu) / (2 * sigma * sigma)

/** Maximum-likelihood Gaussian: μ̂ is the sample mean, σ̂² the mean squared deviation (divide by n). */
export function gaussMLE(xs: number[]) {
  const mu = xs.reduce((s, x) => s + x, 0) / xs.length
  return { mu, sigma: Math.sqrt(sse(xs, mu) / xs.length) }
}
