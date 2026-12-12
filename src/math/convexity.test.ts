import { describe, expect, it } from 'vitest'
import { FNS, SURFS, chordAt, chordGap, classify, etaFor, gdSteps, momentumSteps, newtonCritical } from './convexity'
import { mulberry32 } from './prob'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const S = (id: string) => SURFS.find((s) => s.id === id)!

describe('chord test', () => {
  it('worked example: x², a = −1, b = 2, t = 1/3', () => {
    const f = FNS.find((q) => q.id === 'bowl')!.f
    const c = chordAt(f, -1, 2, 1 / 3)
    close(c.x, 0)
    close(c.chord, 2)
  })
  it('no chord of a convex function dips below the graph; non-convex ones have a counterexample', () => {
    const r = mulberry32(5)
    for (const F of FNS) {
      let worst = -Infinity
      for (let k = 0; k < 400; k++) {
        const a = F.dom[0] + r() * (F.dom[1] - F.dom[0])
        const b = F.dom[0] + r() * (F.dom[1] - F.dom[0])
        worst = Math.max(worst, chordGap(F.f, a, b, 100).maxGap)
      }
      if (F.convex) expect(worst).toBeLessThan(1e-9)
      else expect(worst).toBeGreaterThan(0.1)
    }
  })
  it('second derivative signs agree with the convex flags', () => {
    for (const F of FNS) {
      const xs = Array.from({ length: 200 }, (_, i) => F.dom[0] + ((F.dom[1] - F.dom[0]) * i) / 199)
      expect(xs.every((x) => F.d2(x) >= 0)).toBe(F.convex)
    }
  })
  it('default chord on the two wells dips below the hump', () => {
    const F = FNS.find((q) => q.id === 'wells')!
    expect(chordGap(F.f, F.a, F.b).maxGap).toBeGreaterThan(0)
  })
})

describe('Hessians and classification', () => {
  it('analytic gradients and Hessians match finite differences', () => {
    const h = 1e-5
    for (const s of SURFS)
      for (const [x, y] of [[0.3, -0.7], [1.1, 0.4], [-0.5, 1.3]]) {
        const g = s.grad(x, y)
        close(g[0], (s.f(x + h, y) - s.f(x - h, y)) / (2 * h), 1e-5)
        close(g[1], (s.f(x, y + h) - s.f(x, y - h)) / (2 * h), 1e-5)
        const H = s.hess(x, y)
        close(H[0][0], (s.grad(x + h, y)[0] - s.grad(x - h, y)[0]) / (2 * h), 1e-5)
        close(H[0][1], (s.grad(x, y + h)[0] - s.grad(x, y - h)[0]) / (2 * h), 1e-5)
        close(H[1][1], (s.grad(x, y + h)[1] - s.grad(x, y - h)[1]) / (2 * h), 1e-5)
      }
  })
  it('worked example: x² + 3xy + y² is a saddle with eigenvalues 5 and −1', () => {
    const s = S('sneaky')
    const c = classify(s.hess(0, 0), s.grad(0, 0))
    close(c.l1, 5)
    close(c.l2, -1)
    close(Math.abs(c.v1[0]), Math.SQRT1_2)
    close(c.v1[0] * c.v1[1], 0.5)
    expect(c.kind).toBe('saddle')
  })
  it('Newton finds the flat points of the two wells and the egg crate', () => {
    const w = S('wells')
    const m = newtonCritical(w, [0.8, 0.3])
    close(m[0], 1, 1e-8)
    close(m[1], 0, 1e-8)
    expect(classify(w.hess(m[0], m[1]), w.grad(m[0], m[1])).kind).toBe('min')
    const o = newtonCritical(w, [0.15, 0.5])
    close(o[0], 0, 1e-8)
    expect(classify(w.hess(o[0], o[1]), w.grad(o[0], o[1])).kind).toBe('saddle')
    const e = S('egg')
    const top = newtonCritical(e, [1.3, 0.2])
    close(top[0], Math.PI / 2, 1e-8)
    expect(classify(e.hess(top[0], top[1]), e.grad(top[0], top[1])).kind).toBe('max')
    const sad = newtonCritical(e, [0.2, 1.4])
    expect(classify(e.hess(sad[0], sad[1]), e.grad(sad[0], sad[1])).kind).toBe('saddle')
  })
  it('non-flat points get a shape, not a verdict', () => {
    const b = S('bowl')
    expect(classify(b.hess(1, 1), b.grad(1, 1)).kind).toBe('bowl')
  })
})

describe('conditioning', () => {
  const start = [-2.6, 1.2]
  it('a perfectly round bowl takes one step with the best rate', () => {
    expect(gdSteps(1, start, etaFor(1, 'best'))).toBe(1)
  })
  it('steps grow in proportion to κ and match ln(1/ε)/ln((κ+1)/(κ−1))', () => {
    for (const k of [5, 20, 80]) {
      const n = gdSteps(k, start, etaFor(k, 'best'))
      const theory = Math.log(100) / Math.log((k + 1) / (k - 1))
      expect(Math.abs(n - theory)).toBeLessThanOrEqual(1.01)
    }
    const a = gdSteps(10, start, etaFor(10, 'safe'))
    const b = gdSteps(100, start, etaFor(100, 'safe'))
    expect(b / a).toBeGreaterThan(8)
    expect(b / a).toBeLessThan(12)
  })
  it('momentum needs far fewer steps on an ill-conditioned bowl', () => {
    expect(momentumSteps(100, start)).toBeLessThan(gdSteps(100, start, etaFor(100, 'best')) / 3)
  })
})
