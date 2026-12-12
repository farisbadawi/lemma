import { describe, expect, it } from 'vitest'
import { GRID, decompose, experiment, probe, sweep, truth } from './bias-variance'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('bias-variance decomposition', () => {
  it('worked example by hand: predictions 0.9, 1.1, 0.7, 1.3, 1.0 against truth 1.2', () => {
    const p = [0.9, 1.1, 0.7, 1.3, 1.0]
    const mean = p.reduce((a, b) => a + b, 0) / p.length
    close(mean, 1.0)
    close((mean - 1.2) ** 2, 0.04)
    close(p.reduce((a, b) => a + (b - mean) ** 2, 0) / p.length, 0.04)
  })

  it('identity: average squared distance to the truth = bias² + variance, exactly', () => {
    const e = experiment(5, 30, 15, 0.3)
    const mse = e.preds.reduce((s, p) => s + p.reduce((a, v, g) => a + (v - truth(GRID[g])) ** 2, 0) / GRID.length, 0) / e.preds.length
    close(mse, e.bias2 + e.variance, 1e-9)
  })

  it('measured error on fresh test data matches bias² + variance + noise', () => {
    for (const d of [1, 4, 8]) {
      const e = experiment(d, 200, 15, 0.3)
      const predicted = e.bias2 + e.variance + e.noise
      expect(Math.abs(e.test - predicted) / predicted).toBeLessThan(0.05)
    }
  })

  it('degree 0 has bias² close to the spread of the true curve, and almost no variance', () => {
    const e = experiment(0, 200, 15, 0.3)
    const fbar = GRID.reduce((s, x) => s + truth(x), 0) / GRID.length
    const spread = GRID.reduce((s, x) => s + (truth(x) - fbar) ** 2, 0) / GRID.length
    expect(Math.abs(e.bias2 - spread)).toBeLessThan(0.02)
    expect(e.variance).toBeLessThan(0.02)
  })

  it('more flexible: training error falls; variance rises; test error is U-shaped with an interior minimum', () => {
    const sw = sweep([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 120, 15, 0.3)
    for (let i = 1; i < sw.length; i++) {
      expect(sw[i].train).toBeLessThan(sw[i - 1].train)
      expect(sw[i].variance).toBeGreaterThan(sw[i - 1].variance)
    }
    const best = sw.reduce((b, r) => (r.total < b.total ? r : b))
    expect(best.deg).toBeGreaterThanOrEqual(3)
    expect(best.deg).toBeLessThanOrEqual(6)
    expect(sw[0].total).toBeGreaterThan(2 * best.total)
    expect(sw[10].total).toBeGreaterThan(2 * best.total)
  })

  it('more data shrinks variance', () => {
    const a = experiment(6, 120, 15, 0.3)
    const b = experiment(6, 120, 45, 0.3)
    expect(b.variance).toBeLessThan(a.variance / 2)
  })

  it('probe agrees with the grid decomposition at a grid point; decompose of identical fits has no variance', () => {
    const e = experiment(3, 25, 15, 0.3)
    const g = 70
    const p = probe(e.fits, GRID[g])
    close(p.mean, e.avg[g], 1e-9)
    close(p.variance, e.preds.reduce((s, q) => s + (q[g] - e.avg[g]) ** 2, 0) / e.preds.length, 1e-9)
    close(p.bias, e.avg[g] - truth(GRID[g]), 1e-12)
    expect(decompose([e.preds[0], e.preds[0], e.preds[0]]).variance).toBeLessThan(1e-20)
  })
})
