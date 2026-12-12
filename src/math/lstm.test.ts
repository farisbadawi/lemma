import { describe, expect, it } from 'vitest'
import { TOY, cellFrom, cellGrad, lstmForward, lstmStep, withForgetBias } from './lstm'
import { sigmoid } from './ml'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('LSTM cell', () => {
  it('one step matches the gate equations', () => {
    const s = lstmStep(TOY, 1, 0, 0)
    close(s.f, sigmoid(9))
    close(s.i, sigmoid(3))
    close(s.g, Math.tanh(2))
    close(s.o, sigmoid(4))
    close(s.c, s.i * s.g)
    close(s.h, s.o * Math.tanh(s.c))
  })

  it('stores, holds and erases with the toy weights', () => {
    const st = lstmForward([1, 0, 0, -1, 0, 0], TOY)
    expect(st[0].c).toBeGreaterThan(0.85)
    expect(st[2].c).toBeGreaterThan(0.75)
    expect(Math.abs(st[3].c)).toBeLessThan(0.1)
  })

  it('full cell-state gradient equals finite differences', () => {
    const xs = [0.7, -0.2, 0.1, 0.4, -0.6, 0.05, 0.3]
    const p = withForgetBias(TOY, 2)
    const { steps, full } = cellGrad(xs, p)
    for (let t = 0; t < xs.length; t++) {
      const c = t === 0 ? 0 : steps[t - 1].c
      const h = t === 0 ? 0 : steps[t - 1].h
      const e = 1e-6
      const num = (cellFrom(xs, p, t, c + e, h) - cellFrom(xs, p, t, c - e, h)) / (2 * e)
      close(full[t], num, 1e-6)
    }
    expect(full[xs.length]).toBe(1)
  })

  it('the conveyor gradient is the product of forget gates and stays large when f ≈ 1', () => {
    const xs = new Array(30).fill(0)
    const p = withForgetBias(TOY, 5)
    const { steps, conveyor, full } = cellGrad(xs, p)
    close(conveyor[0], steps.reduce((a, s) => a * s.f, 1))
    expect(conveyor[0]).toBeGreaterThan(0.8)
    expect(Math.abs(full[0] - conveyor[0]) / conveyor[0]).toBeLessThan(0.15)
  })
})
