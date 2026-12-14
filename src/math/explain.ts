// Interpreting predictions: permutation importance, partial dependence and exact Shapley values.
// Everything is a pure function of a small table X (rows = examples, columns = features), targets y and a model f.
import { solve } from './linalg'
import { mulberry32, randn } from './prob'

export type Model = (x: number[]) => number
export type Data = { X: number[][]; y: number[] }
export type Linear = { b: number; w: number[]; wStd: number[] }

export const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length
/** Population variance (divide by n), the convention used throughout this lesson. */
export const variance = (v: number[]) => {
  const m = mean(v)
  return mean(v.map((x) => (x - m) ** 2))
}
export const column = (X: number[][], j: number) => X.map((r) => r[j])
export const colMeans = (X: number[][]) => X[0].map((_, j) => mean(column(X, j)))

/** Pearson correlation of two columns. 0 when either column is constant. */
export function correlation(a: number[], b: number[]) {
  const ma = mean(a)
  const mb = mean(b)
  const cov = mean(a.map((x, i) => (x - ma) * (b[i] - mb)))
  const d = Math.sqrt(variance(a) * variance(b))
  return d < 1e-12 ? 0 : cov / d
}

/**
 * k seeded columns of length n, each with mean exactly 0 and variance exactly 1, and every pair exactly
 * uncorrelated (Gram-Schmidt on random normals). A tiny table then behaves like the textbook case.
 */
export function orthoNormals(n: number, k: number, seed: number): number[][] {
  const r = mulberry32(seed)
  const out: number[][] = []
  for (let c = 0; c < k; c++) {
    let v = Array.from({ length: n }, () => randn(r))
    const m = mean(v)
    v = v.map((x) => x - m)
    for (const u of out) {
      const p = mean(v.map((x, i) => x * u[i]))
      v = v.map((x, i) => x - p * u[i])
    }
    const s = Math.sqrt(mean(v.map((x) => x * x)))
    out.push(v.map((x) => x / s))
  }
  return out
}

const round = (v: number, d = 0) => +v.toFixed(d)

/** True price (k$) in the made-up town: distance and age matter, commute time has no effect of its own. */
export const truePrice = (dist: number, age: number) => 300 - 10 * (dist - 6) - 0.5 * (age - 40)

/**
 * n flats with columns [distance to centre (km), commute (min), age (years)] and a price in k$.
 * `rho` is the correlation between distance and commute: 0 = unrelated, 1 = commute is a copy of distance.
 * Rows are sorted by distance and keep their identity as rho changes (only the commute column moves).
 */
export function makeFlats(seed: number, rho: number, n = 12): Data {
  const [zd, zu, za, ze] = orthoNormals(n, 4, seed)
  const idx = zd.map((_, i) => i).sort((a, b) => zd[a] - zd[b])
  const mix = Math.sqrt(Math.max(0, 1 - rho * rho))
  const X: number[][] = []
  const y: number[] = []
  for (const i of idx) {
    const dist = Math.max(0.5, round(6 + 2.5 * zd[i], 1))
    const commute = Math.max(3, round(25 + 8 * (rho * zd[i] + mix * zu[i])))
    const age = Math.max(1, round(40 + 16 * za[i]))
    X.push([dist, commute, age])
    y.push(round(truePrice(dist, age) + 6 * ze[i]))
  }
  return { X, y }
}

/**
 * Ridge regression: standardise each feature, then minimise mean squared error + lambda * (sum of squared weights).
 * Returns the intercept b and weights w in the features' own units, plus the standardised weights wStd.
 */
export function fitRidge(X: number[][], y: number[], lambda: number): Linear {
  const k = X[0].length
  const mu = colMeans(X)
  const sd = mu.map((_, j) => Math.sqrt(variance(column(X, j))))
  const my = mean(y)
  const Z = X.map((r) => r.map((v, j) => (sd[j] > 1e-12 ? (v - mu[j]) / sd[j] : 0)))
  const A = Array.from({ length: k }, (_, a) => Array.from({ length: k }, (_, c) => mean(Z.map((z) => z[a] * z[c])) + (a === c ? lambda : 0)))
  const rhs = Array.from({ length: k }, (_, a) => mean(Z.map((z, i) => z[a] * (y[i] - my))))
  const wStd = solve(A, rhs) ?? new Array(k).fill(0)
  const w = wStd.map((v, j) => (sd[j] > 1e-12 ? v / sd[j] : 0))
  return { b: my - w.reduce((s, v, j) => s + v * mu[j], 0), w, wStd }
}

export const linear = (m: { b: number; w: number[] }): Model => (x) => m.b + m.w.reduce((s, v, j) => s + v * x[j], 0)

/** Mean squared error of model f on the table. */
export const mse = (f: Model, X: number[][], y: number[]) => mean(X.map((x, i) => (y[i] - f(x)) ** 2))

/** A seeded shuffle of 0..n-1 (Fisher-Yates). perm[i] is the row whose value lands in row i. */
export function shuffleOrder(n: number, seed: number): number[] {
  const r = mulberry32(seed)
  const p = Array.from({ length: n }, (_, i) => i)
  for (let i = n - 1; i > 0; i--) {
    const k = Math.floor(r() * (i + 1))
    ;[p[i], p[k]] = [p[k], p[i]]
  }
  return p
}

/** Copy of X in which column j has been rearranged: row i receives the value that row perm[i] had. */
export const permuteColumn = (X: number[][], j: number, perm: number[]) => X.map((r, i) => r.map((v, c) => (c === j ? X[perm[i]][j] : v)))

/** Loss after one particular shuffle of column j. */
export const permLoss = (f: Model, X: number[][], y: number[], j: number, perm: number[]) => mse(f, permuteColumn(X, j, perm), y)

/**
 * Permutation importance of feature j, exactly: the rise in loss averaged over every possible shuffle.
 * Under a uniformly random shuffle, row i is equally likely to receive any row's value, so the average is a double sum.
 */
export function permImportance(f: Model, X: number[][], y: number[], j: number) {
  const n = X.length
  let s = 0
  for (let i = 0; i < n; i++)
    for (let k = 0; k < n; k++) {
      const x = X[i].slice()
      x[j] = X[k][j]
      s += (y[i] - f(x)) ** 2
    }
  return s / (n * n) - mse(f, X, y)
}

/** Individual curves: curves[i][g] is the prediction for row i with feature j replaced by grid[g]. */
export const iceCurves = (f: Model, X: number[][], j: number, grid: number[]) => X.map((r) => grid.map((t) => f(r.map((v, c) => (c === j ? t : v)))))

/** Partial dependence: the average of the individual curves at each grid value. */
export const partialDependence = (f: Model, X: number[][], j: number, grid: number[]) => {
  const c = iceCurves(f, X, j, grid)
  return grid.map((_, g) => mean(c.map((row) => row[g])))
}

/** Evenly spaced grid from a to b with n points. */
export const linspace = (a: number, b: number, n: number) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1))

/** Contributions of a linear model for one row: weight times (value minus the column average). */
export const linearContribs = (w: number[], x: number[], X: number[][]) => {
  const mu = colMeans(X)
  return w.map((v, j) => v * (x[j] - mu[j]))
}

/**
 * Value of a set of revealed features (bit j of `mask` set = feature j is known to be x[j]):
 * the model's average prediction when the hidden features are filled in from every row of the table in turn.
 */
export function coalitionValue(f: Model, x: number[], X: number[][], mask: number) {
  return mean(X.map((b) => f(b.map((v, j) => ((mask >> j) & 1 ? x[j] : v)))))
}

/** Every ordering of 0..k-1, in dictionary order. */
export function permutations(k: number): number[][] {
  if (k <= 1) return [k === 1 ? [0] : []]
  const out: number[][] = []
  const go = (rest: number[], acc: number[]) => {
    if (!rest.length) return void out.push(acc)
    rest.forEach((v, i) => go([...rest.slice(0, i), ...rest.slice(i + 1)], [...acc, v]))
  }
  go(Array.from({ length: k }, (_, i) => i), [])
  return out
}

export type Shapley = { base: number; fx: number; phi: number[]; orders: { order: number[]; add: number[] }[] }

/**
 * Exact Shapley values for one row x. For each order in which the features could be revealed, record what
 * each feature adds to the coalition value at the moment it is revealed; a feature's Shapley value is its
 * average over all orders. base = average prediction, fx = this row's prediction, and sum(phi) = fx - base.
 */
export function shapley(f: Model, x: number[], X: number[][]): Shapley {
  const k = x.length
  const v = Array.from({ length: 1 << k }, (_, mask) => coalitionValue(f, x, X, mask))
  const orders = permutations(k).map((order) => {
    const add = new Array(k).fill(0)
    let mask = 0
    for (const j of order) {
      add[j] = v[mask | (1 << j)] - v[mask]
      mask |= 1 << j
    }
    return { order, add }
  })
  const phi = Array.from({ length: k }, (_, j) => mean(orders.map((o) => o.add[j])))
  return { base: v[0], fx: v[(1 << k) - 1], phi, orders }
}

/**
 * The second model of the lesson (k$). With gamma = 0 it is a plain weighted sum. The gamma term is an
 * interaction: what one more year of age adds is -0.5 + gamma * (8 - distance), so it depends on distance.
 */
export const FLAT_W = [-10, -0.8, -0.5]
export const flatModel =
  (gamma: number): Model =>
  ([dist, commute, age]) =>
    300 + FLAT_W[0] * (dist - 6) + FLAT_W[1] * (commute - 25) + FLAT_W[2] * (age - 40) + gamma * (age - 40) * (8 - dist)

/** Slope of each straight individual curve (change in prediction per unit of the swept feature). */
export const slopes = (curves: number[][], grid: number[]) => curves.map((c) => (c[c.length - 1] - c[0]) / (grid[grid.length - 1] - grid[0]))

/** The four flats of the worked example: every pairing of 4 or 8 km with 20 or 60 years, commute 25 min for all. */
export const WORKED_X = [
  [4, 25, 20],
  [4, 25, 60],
  [8, 25, 20],
  [8, 25, 60],
]
