// Sampling distributions and the central limit theorem: populations, sample means and histograms.
import { normalPdf, randn } from './prob'

export type PopId = 'exp' | 'bimodal' | 'die' | 'coin'
export type Population = {
  id: PopId
  label: string
  mean: number
  sd: number
  /** x-range used to draw the population and the histogram of means */
  dom: [number, number]
  sample: (r: () => number) => number
  /** density, for continuous populations */
  pdf?: (x: number) => number
  /** support and probabilities, for discrete populations (values are whole numbers) */
  pmf?: { x: number[]; p: number[] }
}

const BI = { w: 0.6, m1: 1, s1: 0.6, m2: 5, s2: 0.8 }
const biMean = BI.w * BI.m1 + (1 - BI.w) * BI.m2
const biVar = BI.w * (BI.s1 ** 2 + BI.m1 ** 2) + (1 - BI.w) * (BI.s2 ** 2 + BI.m2 ** 2) - biMean ** 2
const COIN_P = 0.3

export const POPS: Record<PopId, Population> = {
  exp: {
    id: 'exp',
    label: 'Exponential',
    mean: 1,
    sd: 1,
    dom: [0, 5],
    sample: (r) => -Math.log(1 - r()),
    pdf: (x) => (x < 0 ? 0 : Math.exp(-x)),
  },
  bimodal: {
    id: 'bimodal',
    label: 'Two bumps',
    mean: biMean,
    sd: Math.sqrt(biVar),
    dom: [-1, 7.5],
    sample: (r) => (r() < BI.w ? BI.m1 + BI.s1 * randn(r) : BI.m2 + BI.s2 * randn(r)),
    pdf: (x) => BI.w * normalPdf(x, BI.m1, BI.s1) + (1 - BI.w) * normalPdf(x, BI.m2, BI.s2),
  },
  die: {
    id: 'die',
    label: 'Die',
    mean: 3.5,
    sd: Math.sqrt(35 / 12),
    dom: [0.5, 6.5],
    sample: (r) => 1 + Math.floor(6 * r()),
    pmf: { x: [1, 2, 3, 4, 5, 6], p: Array(6).fill(1 / 6) },
  },
  coin: {
    id: 'coin',
    label: 'Biased coin',
    mean: COIN_P,
    sd: Math.sqrt(COIN_P * (1 - COIN_P)),
    dom: [-0.25, 1.25],
    sample: (r) => (r() < COIN_P ? 1 : 0),
    pmf: { x: [0, 1], p: [1 - COIN_P, COIN_P] },
  },
}

export const drawSample = (pop: Population, n: number, r: () => number) => Array.from({ length: n }, () => pop.sample(r))
export const meanOf = (xs: number[]) => (xs.length ? xs.reduce((s, v) => s + v, 0) / xs.length : NaN)

/** Sample standard deviation (divides by n − 1). */
export function sdOf(xs: number[]) {
  if (xs.length < 2) return NaN
  const m = meanOf(xs)
  return Math.sqrt(xs.reduce((s, v) => s + (v - m) ** 2, 0) / (xs.length - 1))
}

/** Standard error of the mean: σ/√n. */
export const standardError = (sigma: number, n: number) => sigma / Math.sqrt(n)

export type Bins = { e0: number; bw: number; k: number }
/**
 * Histogram bins for the means of samples of size n. Continuous populations get bins about a third of
 * an SE wide. Discrete ones (whole-number values) can only produce means on a grid of spacing 1/n, so the
 * bin width is a whole multiple of 1/n with edges halfway between grid points; otherwise bars would alias.
 */
export function binsFor(pop: Population, n: number): Bins {
  const [lo, hi] = pop.dom
  const target = Math.min((hi - lo) / 50, standardError(pop.sd, n) / 3)
  if (!pop.pmf) {
    const k = Math.ceil((hi - lo) / target)
    return { e0: lo, bw: (hi - lo) / k, k }
  }
  const m = Math.max(1, Math.round(target * n))
  const bw = m / n
  let e0 = pop.pmf.x[0] - 0.5 / n
  e0 -= Math.ceil((e0 - lo) / bw) * bw
  return { e0, bw, k: Math.ceil((hi - e0) / bw) }
}

/** Counts per bin; values outside the bins are ignored (but still count towards the total used for densities). */
export function histogram(xs: number[], { e0, bw, k }: Bins) {
  const c = Array(k).fill(0)
  for (const x of xs) {
    const j = Math.floor((x - e0) / bw)
    if (j >= 0 && j < k) c[j]++
  }
  return c
}

/** Turn counts into a density (area of all bars = fraction of values inside the bins). */
export const toDensity = (counts: number[], total: number, bw: number) => counts.map((c) => (total ? c / (total * bw) : 0))

/** Fraction of values within k standard errors of μ. */
export const fractionWithin = (xs: number[], mu: number, se: number, k = 2) => (xs.length ? xs.filter((x) => Math.abs(x - mu) <= k * se).length / xs.length : NaN)

/** Simulated spread (sd) of the sample mean or the sample sum for each n, from `reps` samples per n. */
export function spreadBySim(pop: Population, ns: number[], reps: number, r: () => number, what: 'mean' | 'sum' = 'mean') {
  return ns.map((n) => {
    const v = Array.from({ length: reps }, () => {
      let s = 0
      for (let i = 0; i < n; i++) s += pop.sample(r)
      return what === 'mean' ? s / n : s
    })
    return sdOf(v)
  })
}
