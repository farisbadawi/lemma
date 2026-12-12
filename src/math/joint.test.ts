import { describe, expect, it } from 'vitest'
import { biNormalPdf, condCol, condGaussian, condRow, correlate, independenceGap, marginals, mosaic, normalizeTable, productOfMarginals, seasonTables } from './joint'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
// Weather (sun, cloud, rain) × umbrella (no, yes), in days out of 100: the lesson's default table.
const J = normalizeTable([
  [40, 5],
  [20, 10],
  [5, 20],
])

describe('joint tables', () => {
  it('marginals are row and column sums', () => {
    const m = marginals(J)
    m.row.forEach((v, i) => close(v, [0.45, 0.3, 0.25][i]))
    m.col.forEach((v, i) => close(v, [0.65, 0.35][i]))
  })
  it('conditionals renormalize a slice: P(yes | rain) = 0.8, P(sun | no) = 40/65', () => {
    close(condRow(J, 2)[1], 0.8)
    close(condRow(J, 0).reduce((s, v) => s + v, 0), 1)
    close(condCol(J, 0)[0], 40 / 65)
    expect(condRow([[0, 0]], 0)).toEqual([0.5, 0.5])
  })
  it('independence: the product of marginals has zero gap, the default table does not', () => {
    close(independenceGap(productOfMarginals(J)), 0, 1e-12)
    close(independenceGap(J), Math.abs(0.2 - 0.25 * 0.35), 1e-12) // largest gap is the rain-umbrella cell
    const P = productOfMarginals(J)
    close(marginals(P).row[2], 0.25)
  })
  it('mosaic cells have area P(x, y) and tile the unit square', () => {
    const R = mosaic(J)
    R.forEach(([, , w, h], k) => close(w * h, J.flat()[k]))
    close(R.reduce((s, r) => s + r[2] * r[3], 0), 1)
    close(R[5][1], 0.75) // rain strip starts after sun and cloud
  })
})

describe('bivariate Gaussian and conditional independence', () => {
  it('density integrates to 1 and the conditional slice has mean rho·x', () => {
    const rho = 0.6
    const h = 0.05
    let tot = 0
    let num = 0
    let den = 0
    for (let x = -6; x < 6; x += h) for (let y = -6; y < 6; y += h) tot += biNormalPdf(x + h / 2, y + h / 2, rho) * h * h
    close(tot, 1, 1e-3)
    for (let y = -6; y < 6; y += 0.01) {
      num += y * biNormalPdf(1.5, y, rho)
      den += biNormalPdf(1.5, y, rho)
    }
    close(num / den, condGaussian(1.5, rho).mean, 1e-6)
    close(condGaussian(0, 0.8).sd, 0.6)
    expect(correlate(1, 0, 0.5)).toEqual([1, 0.5])
  })
  it('independent within each season, dependent once seasons are mixed', () => {
    const T = seasonTables(0.5, [0.7, 0.1], [0.4, 0.02])
    close(independenceGap(T.summer), 0, 1e-12)
    close(independenceGap(T.winter), 0, 1e-12)
    expect(independenceGap(T.all)).toBeGreaterThan(0.02)
    close(condRow(T.all, 1)[1], 0.3525, 1e-12) // P(B | A) overall
    close(condRow(T.all, 0)[1], 0.115, 1e-12) // P(B | not A) overall
    const same = seasonTables(0.5, [0.4, 0.4], [0.2, 0.2])
    close(independenceGap(same.all), 0, 1e-12)
  })
})
