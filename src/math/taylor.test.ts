import { describe, expect, it } from 'vitest'
import { NSURFS, TFNS, coeffs, factorial, gdStep, model2, newtonStep, taylor, terms } from './taylor'
import { numDeriv, numGrad } from './optim'

const close = (a: number, b: number, tol = 1e-6) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('Taylor polynomials', () => {
  it('gives sin x exact zeros for its even terms at 0, not rounding noise', () => {
    const sin = TFNS.find((f) => f.id === 'sin')!
    for (const k of [0, 2, 4, 6, 8]) expect(Math.abs(sin.d(k, 0))).toBe(0)
    for (const k of [1, 2, 3, 4, 5]) expect(sin.d(k, 0.7)).toBeCloseTo(Math.sin(0.7 + (k * Math.PI) / 2), 12)
  })

  it('each listed derivative is the derivative of the one before', () => {
    for (const fn of TFNS)
      for (const x of [-0.4, 0.3, 1.2])
        for (let k = 1; k <= 6; k++) {
          const want = numDeriv((t) => fn.d(k - 1, t), x, 1e-4)
          close(fn.d(k, x), want, 1e-4 * Math.max(1, Math.abs(want)))
        }
  })
  it('sigmoid derivatives: σ′ = σ(1 − σ), σ″ = σ(1 − σ)(1 − 2σ)', () => {
    const fn = TFNS[3]
    const s = 1 / (1 + Math.exp(-0.7))
    close(fn.d(1, 0.7), s * (1 - s), 1e-12)
    close(fn.d(2, 0.7), s * (1 - s) * (1 - 2 * s), 1e-12)
    close(coeffs(fn, 0, 3)[3], -1 / 48, 1e-12) // σ(x) = 1/2 + x/4 − x³/48 + …
  })
  it('worked example: eˣ at a = 0, n = 2, x = 0.5 gives 1.625', () => {
    const t = terms(TFNS[1], 0, 2, 0.5)
    expect(t).toEqual([1, 0.5, 0.125])
    close(taylor(TFNS[1], 0, 2)(0.5), 1.625, 1e-12)
  })
  it('error at a fixed point falls as the order rises (sin near a)', () => {
    const errs = [1, 3, 5].map((n) => Math.abs(taylor(TFNS[0], 0, n)(1) - Math.sin(1)))
    expect(errs[1]).toBeLessThan(errs[0])
    expect(errs[2]).toBeLessThan(errs[1])
  })
  it('ln(1 + x) at a = 0 gets worse with more terms beyond x = 1', () => {
    const fn = TFNS[2]
    const e = (n: number) => Math.abs(taylor(fn, 0, n)(2) - Math.log(3))
    expect(e(6)).toBeGreaterThan(e(2))
  })
  it('fractional order blends the next term in linearly', () => {
    const fn = TFNS[0]
    const mid = taylor(fn, 0.3, 2.5)(1.1)
    close(mid, (taylor(fn, 0.3, 2)(1.1) + taylor(fn, 0.3, 3)(1.1)) / 2, 1e-12)
    expect(factorial(5)).toBe(120)
  })
})

describe('Newton versus gradient steps', () => {
  it('analytic gradients match numerical ones', () => {
    for (const S of NSURFS)
      for (const p of [S.start, [0.7, -0.3]]) {
        const g = S.grad(p)
        const n = numGrad(S.f, p)
        close(g[0], n[0], 1e-5)
        close(g[1], n[1], 1e-5)
      }
  })
  it('on a quadratic one Newton step lands on the minimum', () => {
    const p = newtonStep(NSURFS[0], NSURFS[0].start)!
    close(p[0], 0, 1e-12)
    close(p[1], 0, 1e-12)
  })
  it('worked example: one gradient step from (−2.5, 1.2) with η = 0.1', () => {
    const p = gdStep(NSURFS[0], [-2.5, 1.2], 0.1)
    close(p[0], -2.322, 1e-12)
    close(p[1], 0.39, 1e-12)
  })
  it('the quadratic model equals the quadratic surface everywhere', () => {
    const q = model2(NSURFS[0], [1, -0.5])
    close(q([-2, 1.3]), NSURFS[0].f([-2, 1.3]), 1e-12)
  })
  it('Newton converges fast on the quartic; on the saddle it is pulled to the origin', () => {
    let p = NSURFS[1].start
    for (let i = 0; i < 6; i++) p = newtonStep(NSURFS[1], p)!
    close(Math.hypot(p[0], p[1]), 0, 1e-8)
    let q = NSURFS[2].start
    for (let i = 0; i < 8; i++) q = newtonStep(NSURFS[2], q)!
    close(Math.hypot(q[0], q[1]), 0, 1e-6)
    let r = NSURFS[2].start
    for (let i = 0; i < 300; i++) r = gdStep(NSURFS[2], r, 0.05)
    close(Math.abs(r[1]), Math.SQRT2, 1e-3)
  })
  it('the saddle note is true: |y| below √(2/5) falls to the origin, 0.65 to 0.8 overshoots into a valley', () => {
    const end = (y: number) => {
      let q: [number, number] = [0.5, y]
      for (let i = 0; i < 60; i++) q = newtonStep(NSURFS[2], q)! as [number, number]
      return Math.abs(q[1])
    }
    for (const y of [0.1, 0.4, 0.6, 0.63]) close(end(y), 0, 1e-6)
    for (const y of [0.65, 0.7, 0.75, 0.8]) close(end(y), Math.SQRT2, 1e-6)
  })
})
