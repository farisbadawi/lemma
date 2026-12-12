import { describe, expect, it } from 'vitest'
import { analyticGrad, centralDiff, errorModel, forwardDiff, lossFn, relErr, sharedDigits, sweep, verdict } from './gradcheck'

const close = (a: number, b: number, tol: number) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('the neuron and its gradient (hand-worked at w = 0.5)', () => {
  const f = lossFn('f64')
  it('z = 0.5, σ = 0.6225, L = 0.0713, dL/dw = −0.2662', () => {
    close(f(0.5), 0.0712685, 1e-6)
    close(analyticGrad(0.5), -0.266170, 1e-5)
  })
  it('h = 0.1: central is much closer than forward', () => {
    close(centralDiff(f, 0.5, 0.1), -0.266335, 2e-6)
    close(forwardDiff(f, 0.5, 0.1), -0.232110, 2e-5)
    expect(relErr(centralDiff(f, 0.5, 0.1), analyticGrad(0.5))).toBeLessThan(1e-3)
    expect(relErr(forwardDiff(f, 0.5, 0.1), analyticGrad(0.5))).toBeGreaterThan(0.1)
  })
})

describe('the V shape', () => {
  const g = analyticGrad(0.5)
  const s = sweep(0.5, g, 'f64')
  const at = (lh: number) => s.reduce((a, b) => (Math.abs(b.lh - lh) < Math.abs(a.lh - lh) ? b : a))
  it('central difference: error falls like h², then rounding takes over', () => {
    expect(at(-5).ctr).toBeLessThan(1e-9)
    expect(at(-1).ctr).toBeGreaterThan(1e-4)
    expect(at(-12).ctr).toBeGreaterThan(1e-6)
  })
  it('forward difference bottoms out higher and near h ≈ 1e-8', () => {
    const best = s.reduce((a, b) => (b.fwd < a.fwd ? b : a))
    expect(best.lh).toBeGreaterThan(-10)
    expect(best.lh).toBeLessThan(-6)
    const bestC = s.reduce((a, b) => (b.ctr < a.ctr ? b : a))
    expect(bestC.ctr).toBeLessThan(best.fwd)
  })
  it('float32 lifts the floor: no h gets below about 1e-7', () => {
    const s32 = sweep(0.5, g, 'f32')
    const best = Math.min(...s32.map((p) => p.ctr))
    expect(best).toBeGreaterThan(1e-7)
    expect(best).toBeLessThan(1e-2)
  })
  it('error model: forward truncation ∝ h, central ∝ h²', () => {
    const m = errorModel(0.5, 'f64')
    close(m.fwdTrunc(1e-2) / m.fwdTrunc(1e-3), 10, 1e-9)
    close(m.ctrTrunc(1e-2) / m.ctrTrunc(1e-3), 100, 1e-9)
    close(m.fwdTrunc(1e-3), at(-3).fwd, at(-3).fwd * 0.05)
  })
})

describe('bugs', () => {
  it('a buggy gradient has an error floor no h can remove', () => {
    const f = lossFn('f64')
    const num = centralDiff(f, 0.5, 1e-5)
    expect(verdict(relErr(num, analyticGrad(0.5)))).toBe('pass')
    close(relErr(num, analyticGrad(0.5, 'half')), 0.5, 1e-6)
    expect(verdict(relErr(num, analyticGrad(0.5, 'sigma')))).toBe('fail')
    expect(verdict(relErr(num, analyticGrad(0.5, 'chain')))).toBe('fail')
    const e = relErr(num, analyticGrad(0.5, 'approx'))
    expect(e).toBeGreaterThan(1e-3)
    expect(e).toBeLessThan(1e-2)
  })
  it('shared digits', () => {
    expect(sharedDigits(0.071268512, 0.071268598, 9)).toBe(6)
    expect(sharedDigits(1, 2, 5)).toBe(0)
  })
})
