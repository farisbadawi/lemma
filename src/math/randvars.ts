// Six common distributions with their PMF/PDF, CDF, mean, variance and a seeded sampler.
import { randn } from './prob'

export type DistId = 'bernoulli' | 'binomial' | 'poisson' | 'uniform' | 'gaussian' | 'exponential'
export type Params = { p: number; n: number; lam: number; a: number; b: number; mu: number; sigma: number; rate: number }

export type Dist = {
  discrete: boolean
  /** PMF P(X = x) for discrete variables (0 off the integers), PDF f(x) for continuous ones. */
  f: (x: number) => number
  /** CDF F(x) = P(X ≤ x). */
  F: (x: number) => number
  mean: number
  variance: number
  sample: (r: () => number) => number
  /** Largest value with non-negligible probability (discrete only), for plotting and sums. */
  kmax: number
}

const isInt = (x: number) => Math.abs(x - Math.round(x)) < 1e-9

/** Binomial coefficient n choose k, exact for the small n used here. */
export function choose(n: number, k: number) {
  if (k < 0 || k > n || !isInt(k)) return 0
  let c = 1
  for (let i = 1; i <= k; i++) c = (c * (n - k + i)) / i
  return Math.round(c)
}

export function logFactorial(k: number) {
  let s = 0
  for (let i = 2; i <= k; i++) s += Math.log(i)
  return s
}

/** Error function, Abramowitz and Stegun 7.1.26 (absolute error below 1.5e-7). */
export function erf(x: number) {
  const s = x < 0 ? -1 : 1
  const z = Math.abs(x)
  const t = 1 / (1 + 0.3275911 * z)
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z)
  return s * y
}
export const normalCdf = (x: number, mu = 0, sigma = 1) => 0.5 * (1 + erf((x - mu) / (sigma * Math.SQRT2)))

/** CDF of a discrete variable on 0..kmax: sum of the PMF up to floor(x). */
function discreteCdf(pmf: (k: number) => number, kmax: number) {
  return (x: number) => {
    let s = 0
    for (let k = 0; k <= Math.min(Math.floor(x), kmax); k++) s += pmf(k)
    return Math.min(1, s)
  }
}

export function makeDist(id: DistId, P: Params): Dist {
  if (id === 'bernoulli' || id === 'binomial') {
    const n = id === 'bernoulli' ? 1 : Math.round(P.n)
    const p = P.p
    const pmf = (k: number) => (k >= 0 && k <= n && isInt(k) ? choose(n, Math.round(k)) * p ** k * (1 - p) ** (n - k) : 0)
    return {
      discrete: true,
      f: pmf,
      F: discreteCdf(pmf, n),
      mean: n * p,
      variance: n * p * (1 - p),
      sample: (r) => {
        let c = 0
        for (let i = 0; i < n; i++) if (r() < p) c++
        return c
      },
      kmax: n,
    }
  }
  if (id === 'poisson') {
    const L = P.lam
    const kmax = Math.ceil(L + 6 * Math.sqrt(L) + 6)
    const pmf = (k: number) => (k >= 0 && isInt(k) ? Math.exp(k * Math.log(L) - L - logFactorial(Math.round(k))) : 0)
    return {
      discrete: true,
      f: pmf,
      F: discreteCdf(pmf, kmax),
      mean: L,
      variance: L,
      sample: (r) => {
        // Knuth: multiply uniforms until the product drops below e^(−λ).
        const lim = Math.exp(-L)
        let k = 0
        let prod = r()
        while (prod > lim) {
          k++
          prod *= r()
        }
        return k
      },
      kmax,
    }
  }
  if (id === 'uniform') {
    const { a, b } = P
    const w = b - a
    return {
      discrete: false,
      f: (x) => (x >= a && x <= b ? 1 / w : 0),
      F: (x) => (x <= a ? 0 : x >= b ? 1 : (x - a) / w),
      mean: (a + b) / 2,
      variance: (w * w) / 12,
      sample: (r) => a + w * r(),
      kmax: 0,
    }
  }
  if (id === 'gaussian') {
    const { mu, sigma } = P
    return {
      discrete: false,
      f: (x) => Math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI)),
      F: (x) => normalCdf(x, mu, sigma),
      mean: mu,
      variance: sigma * sigma,
      sample: (r) => mu + sigma * randn(r),
      kmax: 0,
    }
  }
  const lam = P.rate
  return {
    discrete: false,
    f: (x) => (x < 0 ? 0 : lam * Math.exp(-lam * x)),
    F: (x) => (x < 0 ? 0 : 1 - Math.exp(-lam * x)),
    mean: 1 / lam,
    variance: 1 / (lam * lam),
    sample: (r) => -Math.log(1 - r()) / lam,
    kmax: 0,
  }
}

/** P(a ≤ X ≤ b): a sum of bar heights (discrete) or an area F(b) − F(a) (continuous). */
export function intervalProb(d: Dist, a: number, b: number) {
  if (b < a) return 0
  if (!d.discrete) return d.F(b) - d.F(a)
  let s = 0
  for (let k = Math.max(0, Math.ceil(a - 1e-9)); k <= Math.min(d.kmax, Math.floor(b + 1e-9)); k++) s += d.f(k)
  return s
}

/** Sample mean and variance (1/N convention: the average squared distance from the sample mean). */
export function sampleStats(xs: number[]) {
  const N = xs.length
  if (!N) return { mean: NaN, variance: NaN }
  const m = xs.reduce((s, x) => s + x, 0) / N
  return { mean: m, variance: xs.reduce((s, x) => s + (x - m) ** 2, 0) / N }
}

/** Relative frequency of each integer 0..kmax: comparable with the PMF. */
export function freq(xs: number[], kmax: number) {
  const c = new Array(kmax + 1).fill(0)
  for (const x of xs) if (x >= 0 && x <= kmax) c[x]++
  return c.map((v) => (xs.length ? v / xs.length : 0))
}

/** Density histogram: count / (N × bin width) per bin, so its total area is 1 and it is comparable with the PDF. */
export function densityHist(xs: number[], lo: number, width: number, bins: number) {
  const c = new Array(bins).fill(0)
  for (const x of xs) {
    const i = Math.floor((x - lo) / width)
    if (i >= 0 && i < bins) c[i]++
  }
  return c.map((v) => (xs.length ? v / (xs.length * width) : 0))
}
