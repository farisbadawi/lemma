// Joint, marginal and conditional distributions for small tables, plus the standard bivariate Gaussian.

export type Table = number[][] // rows = values of X, columns = values of Y

/** Scale non-negative weights (for example counts of days) so they sum to 1. */
export function normalizeTable(W: Table): Table {
  const t = W.flat().reduce((s, v) => s + v, 0)
  return W.map((r) => r.map((v) => (t > 0 ? v / t : 1 / (W.length * r.length))))
}

/** Sum rule: row totals give P(X = x), column totals give P(Y = y). */
export function marginals(J: Table) {
  return { row: J.map((r) => r.reduce((s, v) => s + v, 0)), col: J[0].map((_, j) => J.reduce((s, r) => s + r[j], 0)) }
}

/** P(Y | X = row i): the row divided by its total, so it sums to 1. Uniform if the row is empty. */
export function condRow(J: Table, i: number) {
  const t = J[i].reduce((s, v) => s + v, 0)
  return J[i].map((v) => (t > 0 ? v / t : 1 / J[i].length))
}

/** P(X | Y = column j). */
export function condCol(J: Table, j: number) {
  const col = J.map((r) => r[j])
  const t = col.reduce((s, v) => s + v, 0)
  return col.map((v) => (t > 0 ? v / t : 1 / col.length))
}

/** The table X and Y would have if they were independent with the same marginals: P(x)P(y). */
export function productOfMarginals(J: Table): Table {
  const { row, col } = marginals(J)
  return row.map((r) => col.map((c) => r * c))
}

/** Largest gap |P(x,y) − P(x)P(y)| over all cells: 0 exactly when X and Y are independent. */
export function independenceGap(J: Table) {
  const P = productOfMarginals(J)
  return Math.max(...J.flat().map((v, k) => Math.abs(v - P.flat()[k])))
}

/**
 * Mosaic layout in the unit square: row i is a strip of height P(X = i), split left to right
 * by P(Y | X = i). Each cell's area is P(x, y). Returns [x, y, w, h] per cell, row-major.
 */
export function mosaic(J: Table): number[][] {
  const { row } = marginals(J)
  const out: number[][] = []
  let y = 0
  J.forEach((r, i) => {
    const c = condRow(J, i)
    let x = 0
    r.forEach((_, j) => {
      out.push([x, y, c[j], row[i]])
      x += c[j]
    })
    y += row[i]
  })
  return out
}

/** Standard bivariate Gaussian density (means 0, variances 1, correlation rho). */
export function biNormalPdf(x: number, y: number, rho: number) {
  const q = 1 - rho * rho
  return Math.exp(-(x * x - 2 * rho * x * y + y * y) / (2 * q)) / (2 * Math.PI * Math.sqrt(q))
}

/** Y given X = x for the standard bivariate Gaussian: mean rho·x, standard deviation √(1 − rho²). */
export const condGaussian = (x: number, rho: number) => ({ mean: rho * x, sd: Math.sqrt(1 - rho * rho) })

/** Correlated pair from two independent standard normals: x = z1, y = rho·z1 + √(1 − rho²)·z2. */
export const correlate = (z1: number, z2: number, rho: number) => [z1, rho * z1 + Math.sqrt(1 - rho * rho) * z2]

/**
 * Conditional independence demo: a hidden cause S (summer with probability s) drives both A and B.
 * Within a season A and B are independent; mixing seasons makes them dependent.
 * Returns the A × B table for S = summer, S = winter, and both seasons together.
 */
export function seasonTables(s: number, pA: [number, number], pB: [number, number]) {
  const t = (a: number, b: number): Table => [
    [(1 - a) * (1 - b), (1 - a) * b],
    [a * (1 - b), a * b],
  ]
  const summer = t(pA[0], pB[0])
  const winter = t(pA[1], pB[1])
  const all = summer.map((r, i) => r.map((v, j) => s * v + (1 - s) * winter[i][j]))
  return { summer, winter, all }
}
