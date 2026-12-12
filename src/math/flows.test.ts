import { describe, expect, it } from 'vitest'
import { couple, df1, dfLam, f1, fLam, flowFwd, flowInv, inv1, logpx2, polyArea, probit, px1, type Map1 } from './flows'
import { normalPdf } from './prob'

const close = (a: number, b: number, tol = 1e-6) => expect(Math.abs(a - b)).toBeLessThan(tol)
const P: Map1 = { a: 1.3, b: 0.4, alpha: 2, c: 0.5, nonlin: true }

describe('1D flow', () => {
  it('worked example: affine a = 2, b = 1 at z = 0.5', () => {
    const p: Map1 = { a: 2, b: 1, alpha: 0, c: 0, nonlin: false }
    close(f1(p, 0.5), 2)
    close(px1(p, 2), normalPdf(0.5) / 2)
    close(px1(p, 2), 0.176, 1e-3)
  })
  it('derivative matches finite differences and the map is monotone', () => {
    for (const z of [-2, -0.3, 0.1, 1.7]) close(df1(P, z), (f1(P, z + 1e-6) - f1(P, z - 1e-6)) / 2e-6, 1e-5)
    const neg = { ...P, alpha: -0.9 }
    for (let z = -4; z < 4; z += 0.05) expect(df1(neg, z)).toBeGreaterThan(0)
  })
  it('inverse undoes the map, at every blend stage', () => {
    for (const lam of [0, 0.4, 1]) for (const z of [-2.5, -0.2, 0.9, 2.2]) close(inv1(P, fLam(P, lam, z), lam), z, 1e-9)
  })
  it('the transformed density integrates to 1', () => {
    for (const lam of [0.5, 1]) {
      let s = 0
      for (let x = -12; x < 12; x += 0.005) s += px1(P, x, lam) * 0.005
      close(s, 1, 1e-4)
    }
    close(dfLam(P, 0, 3), 1)
  })
  it('probit inverts the normal CDF at known points', () => {
    close(probit(0.5), 0, 1e-9)
    close(probit(0.975), 1.959964, 1e-5)
    close(probit(0.01), -2.326348, 1e-5)
    close(probit(0.999), 3.090232, 1e-5)
  })
})

describe('2D affine coupling', () => {
  it('inverse undoes forward and log-dets cancel', () => {
    for (const n of [1, 2, 4]) {
      const z = [0.7, -1.2]
      const f = flowFwd(0.8, 0.6, n, z)
      const b = flowInv(0.8, 0.6, n, f.x)
      close(b.z[0], z[0], 1e-12)
      close(b.z[1], z[1], 1e-12)
      close(b.logdet, -f.logdet, 1e-12)
    }
  })
  it('log|det J| equals s, checked against a numerical Jacobian', () => {
    for (const flip of [false, true]) {
      const p = [0.4, -0.9]
      const e = 1e-6
      const J = [0, 1].map((k) => {
        const a = [...p]
        const b = [...p]
        a[k] += e
        b[k] -= e
        const xa = couple(1.1, 0.7, flip, a).x
        const xb = couple(1.1, 0.7, flip, b).x
        return [(xa[0] - xb[0]) / (2 * e), (xa[1] - xb[1]) / (2 * e)]
      })
      const det = J[0][0] * J[1][1] - J[0][1] * J[1][0]
      close(Math.log(Math.abs(det)), couple(1.1, 0.7, flip, p).logdet, 1e-6)
    }
  })
  it('the composed density integrates to 1', () => {
    let s = 0
    const h = 0.05
    for (let x = -16; x < 16; x += h) for (let y = -16; y < 16; y += h) s += Math.exp(logpx2(0.8, 0.6, 2, [x, y])) * h * h
    close(s, 1, 2e-3)
  })
  it('a small square scales in area by |det J|', () => {
    const c = [0.3, 0.2]
    const d = 0.01
    const sq = [[c[0] - d, c[1] - d], [c[0] + d, c[1] - d], [c[0] + d, c[1] + d], [c[0] - d, c[1] + d]]
    const img = sq.map((p) => flowFwd(0.8, 0.6, 2, p).x)
    close(polyArea(img) / polyArea(sq), Math.exp(flowFwd(0.8, 0.6, 2, c).logdet), 2e-2)
  })
})
