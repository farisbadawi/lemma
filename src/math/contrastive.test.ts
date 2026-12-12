import { describe, expect, it } from 'vitest'
import { alignment, anchorLoss, infoNCE, infoNCEGrad, simMatrix, sphereStep, uniformity, unit } from './contrastive'
import { numGrad } from './optim'
import { mulberry32 } from './prob'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const ang = (t: number) => [Math.cos(t), Math.sin(t)]
const randUnit = (r: () => number, n: number) => Array.from({ length: n }, () => ang(r() * 2 * Math.PI))

describe('contrastive learning (InfoNCE)', () => {
  it('one anchor, hand-worked: s = 0.9 against 0.6, 0.1, −0.5 at τ = 0.5', () => {
    const a = anchorLoss(0.9, [0.6, 0.1, -0.5], 0.5)
    const e = [1.8, 1.2, 0.2, -1].map(Math.exp)
    const Z = e.reduce((x, y) => x + y, 0)
    close(a.p[0], e[0] / Z)
    close(a.loss, 0.5942, 1e-4)
    close(a.pull, (1 - e[0] / Z) / 0.5)
    expect(a.push[0] / a.push[2]).toBeGreaterThan(9)
  })

  it('random similarities near zero give a loss near log N; matched pairs on a hexagon give the closed form', () => {
    const N = 6
    const same = Array.from({ length: N }, () => [1, 0])
    close(infoNCE(same, same, 0.3).loss, Math.log(N), 1e-12)
    const hex = Array.from({ length: N }, (_, i) => ang((i * Math.PI) / 3))
    const tau = 0.5
    const cosines = [1, 0.5, -0.5, -1, -0.5, 0.5]
    const want = -Math.log(Math.exp(1 / tau) / cosines.reduce((s, c) => s + Math.exp(c / tau), 0))
    close(infoNCE(hex, hex, tau).loss, want, 1e-12)
    const S = simMatrix(hex, hex)
    close(S[0][1], 0.5, 1e-12)
  })

  it('the analytic gradient matches a numerical gradient', () => {
    const r = mulberry32(4)
    const A = randUnit(r, 5)
    const B = randUnit(r, 5)
    const tau = 0.3
    const g = infoNCEGrad(A, B, tau)
    const flatA = A.flat()
    const fA = (x: number[]) => infoNCE(Array.from({ length: 5 }, (_, i) => x.slice(2 * i, 2 * i + 2)), B, tau).loss
    numGrad(fA, flatA).forEach((v, k) => close(v, g.gA[Math.floor(k / 2)][k % 2], 1e-6))
    const fB = (x: number[]) => infoNCE(A, Array.from({ length: 5 }, (_, i) => x.slice(2 * i, 2 * i + 2)), tau).loss
    numGrad(fB, B.flat()).forEach((v, k) => close(v, g.gB[Math.floor(k / 2)][k % 2], 1e-6))
  })

  it('training on the circle pulls positives together and spreads the pairs out', () => {
    const r = mulberry32(9)
    let A = randUnit(r, 6)
    let B = randUnit(r, 6)
    const L0 = infoNCE(A, B, 0.2).loss
    const U0 = uniformity([...A, ...B])
    for (let t = 0; t < 600; t++) ({ A, B } = sphereStep(A, B, 0.2, 0.1))
    const res = infoNCE(A, B, 0.2)
    expect(res.loss).toBeLessThan(L0)
    expect(alignment(A, B)).toBeLessThan(0.02)
    A.forEach((a) => close(Math.hypot(...a), 1, 1e-12))
    res.S.forEach((row, i) => row.forEach((s, j) => i !== j && expect(s).toBeLessThan(0.75)))
    expect(uniformity(A)).toBeLessThan(U0)
    expect(unit([0, 0])).toEqual([1, 0])
  })
})
