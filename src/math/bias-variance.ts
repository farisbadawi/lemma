// Bias–variance decomposition by simulation: many training sets from one true curve, one polynomial fit per set.
import { fitPoly, type Pt } from './ml'
import { mulberry32, randn } from './prob'
import { polyEval } from './regularization'

/** The true function the data come from. */
export const truth = (x: number) => Math.sin(3.5 * x + 0.8)

/** One training set: n points with x spread over [−1, 1] (one per equal-width slot, random within the slot) and Gaussian noise. */
export function sampleSet(r: () => number, n: number, sigma: number): Pt[] {
  return Array.from({ length: n }, (_, i) => {
    const x = -1 + (2 * (i + r())) / n
    return { x, y: truth(x) + sigma * randn(r) }
  })
}

/** Evaluation grid over the input range: test inputs are spread evenly, like the training inputs. */
export const GRID = Array.from({ length: 101 }, (_, i) => -1 + (2 * (i + 0.5)) / 101)

/** A tiny ridge term keeps the normal equations solvable at high degree without visibly changing the fit. */
const JITTER = 1e-8

export type Experiment = {
  sets: Pt[][]
  fits: number[][]
  preds: number[][] // preds[s][g]: fit s evaluated at GRID[g]
  avg: number[] // average prediction at each grid point
  bias2: number // mean over x of (avg − truth)²
  variance: number // mean over x of the spread of predictions around avg
  noise: number // σ²
  train: number // mean training MSE across sets
  test: number // measured: mean squared error on fresh noisy test points, averaged over sets
}

/** Fit a degree-`deg` polynomial to each of `m` seeded training sets and decompose its expected test error. */
export function experiment(deg: number, m: number, n: number, sigma: number, seed = 1): Experiment {
  const r = mulberry32(seed)
  const sets = Array.from({ length: m }, () => sampleSet(r, n, sigma))
  const fits = sets.map((pts) => fitPoly(pts, deg, JITTER) ?? Array(deg + 1).fill(0))
  const preds = fits.map((th) => GRID.map((x) => polyEval(th, x)))
  const { avg, bias2, variance } = decompose(preds)
  const train = sets.reduce((s, pts, k) => s + pts.reduce((a, p) => a + (polyEval(fits[k], p.x) - p.y) ** 2, 0) / pts.length, 0) / m
  // Fresh test data from the same process, drawn with a different seed.
  const rt = mulberry32(seed + 7919)
  const test = fits.reduce((s, th) => s + GRID.reduce((a, x) => a + (polyEval(th, x) - (truth(x) + sigma * randn(rt))) ** 2, 0) / GRID.length, 0) / m
  return { sets, fits, preds, avg, bias2, variance, noise: sigma * sigma, train, test }
}

/** Average prediction, bias² and variance (both averaged over the grid) from a stack of predictions preds[set][gridPoint]. */
export function decompose(preds: number[][]) {
  const m = preds.length
  const avg = GRID.map((_, g) => preds.reduce((s, p) => s + p[g], 0) / m)
  const bias2 = GRID.reduce((s, x, g) => s + (avg[g] - truth(x)) ** 2, 0) / GRID.length
  const variance = GRID.reduce((s, _, g) => s + preds.reduce((a, p) => a + (p[g] - avg[g]) ** 2, 0) / m, 0) / GRID.length
  return { avg, bias2, variance }
}

/** Bias², variance, noise, measured test error and training error for each degree. */
export const sweep = (degrees: number[], m: number, n: number, sigma: number, seed = 1) =>
  degrees.map((d) => {
    const e = experiment(d, m, n, sigma, seed)
    return { deg: d, bias2: e.bias2, variance: e.variance, noise: e.noise, total: e.bias2 + e.variance + e.noise, test: e.test, train: e.train }
  })

/** Predictions of every fit at one input x, with their mean and the true value there. */
export function probe(fits: number[][], x: number) {
  const p = fits.map((th) => polyEval(th, x))
  const mean = p.reduce((a, b) => a + b, 0) / p.length
  const variance = p.reduce((a, b) => a + (b - mean) ** 2, 0) / p.length
  return { p, mean, variance, truth: truth(x), bias: mean - truth(x) }
}
