import { describe, expect, it } from 'vitest'
import { cholesky, kernelMatrix, normals, posterior, rbf, sampleFns, solveSPD, weightsAt } from './gp'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const H = { ell: 1, sf2: 1, sn: 0.1 }

describe('kernel and linear algebra', () => {
  it('RBF is σ_f² at zero distance and e^(−1/2) σ_f² at one length-scale', () => {
    close(rbf(2, 2, { ell: 0.7, sf2: 3 }), 3)
    close(rbf(0, 0.7, { ell: 0.7, sf2: 3 }), 3 * Math.exp(-0.5))
  })
  it('Cholesky reproduces the matrix and solveSPD inverts it', () => {
    const A = kernelMatrix([-1, 0, 2], [-1, 0, 2], H).map((r, i) => r.map((v, j) => v + (i === j ? 0.01 : 0)))
    const L = cholesky(A)
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) close(L[i].reduce((s, v, k) => s + v * L[j][k], 0), A[i][j], 1e-12)
    const x = solveSPD(A, [1, 2, 3])
    A.forEach((r, i) => close(r.reduce((s, v, k) => s + v * x[k], 0), [1, 2, 3][i], 1e-10))
  })
})

describe('posterior', () => {
  it('worked example: points (−1, 1) and (1, −0.5), x* = 0', () => {
    const obs = [{ x: -1, y: 1 }, { x: 1, y: -0.5 }]
    const { w, mean, v } = weightsAt(obs, 0, H)
    const wi = Math.exp(-0.5) / (1.01 + Math.exp(-2))
    close(w[0], wi)
    close(w[1], wi)
    close(mean, wi * 0.5)
    close(v, 1 - 2 * Math.exp(-0.5) * wi)
    const p = posterior(obs, [0], H)
    close(p.mean[0], mean)
    close(p.sd[0], Math.sqrt(v))
  })
  it('single observation has the closed form k/(σ_f²+σ_n²) · y', () => {
    const p = posterior([{ x: 0.5, y: 2 }], [1.3], { ell: 0.8, sf2: 1.5, sn: 0.3 })
    const k = rbf(1.3, 0.5, { ell: 0.8, sf2: 1.5 })
    close(p.mean[0], (k / (1.5 + 0.09)) * 2)
    close(p.sd[0] ** 2, 1.5 - (k * k) / 1.59)
  })
  it('nearly interpolates with tiny noise and reverts to the prior far away', () => {
    const obs = [{ x: -2, y: 1 }, { x: 0, y: -1 }, { x: 1.5, y: 0.5 }]
    const p = posterior(obs, [-2, 0, 1.5, 40], { ell: 1, sf2: 2, sn: 1e-3 })
    close(p.mean[0], 1, 1e-4)
    close(p.mean[1], -1, 1e-4)
    expect(p.sd[1]).toBeLessThan(0.01)
    close(p.mean[3], 0, 1e-9)
    close(p.sd[3], Math.sqrt(2), 1e-9)
  })
  it('full covariance diagonal matches sd², and samples are seeded', () => {
    const xs = [-1, 0, 0.5, 2]
    const p = posterior([{ x: 0, y: 1 }], xs, H, true)
    p.cov!.forEach((r, i) => close(r[i], p.sd[i] ** 2, 1e-12))
    const a = sampleFns(p.mean, p.cov!, normals(3, 2, xs.length))
    const b = sampleFns(p.mean, p.cov!, normals(3, 2, xs.length))
    expect(a).toEqual(b)
  })
  it('prior samples have variance close to σ_f²', () => {
    const xs = [0, 3]
    const C = kernelMatrix(xs, xs, { ell: 1, sf2: 2 })
    const f = sampleFns([0, 0], C, normals(9, 4000, 2))
    const v = f.reduce((s, r) => s + r[0] ** 2, 0) / f.length
    expect(Math.abs(v - 2)).toBeLessThan(0.15)
  })
  it('log marginal likelihood prefers a sensible length-scale over a tiny one', () => {
    const obs = [-3, -2, -1, 0, 1, 2, 3].map((x) => ({ x, y: Math.sin(x) }))
    const good = posterior(obs, [0], { ell: 1.5, sf2: 1, sn: 0.1 }).logml
    const bad = posterior(obs, [0], { ell: 0.05, sf2: 1, sn: 0.1 }).logml
    expect(good).toBeGreaterThan(bad)
  })
})
