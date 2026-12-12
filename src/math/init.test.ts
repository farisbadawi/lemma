import { describe, expect, it } from 'vitest'
import { HE, XAVIER, deepRun, layerFactor, lossOf, makeBase, neuronDraws, variance } from './init'

const base = makeBase(30, 64, 32, 1)

describe('variance of one neuron', () => {
  it('Var(z) = n·Var(w)·Var(x), checked by simulation', () => {
    for (const [n, sw, sx] of [[1, 1, 1], [16, 0.5, 1], [100, 0.1, 2], [256, 1 / 16, 1]]) {
      const v = variance(neuronDraws(n, sw, sx))
      const want = n * sw * sw * sx * sx
      expect(Math.abs(v - want) / want).toBeLessThan(0.12)
    }
  })
  it('per-layer factors', () => {
    expect(layerFactor('tanh', XAVIER)).toBe(1)
    expect(layerFactor('relu', HE)).toBeCloseTo(1)
    expect(layerFactor('relu', 1)).toBe(0.5)
  })
})

describe('deep network at initialization', () => {
  it('He init keeps ReLU activations at a stable scale over 20 layers', () => {
    const r = deepRun(base, 20, 'relu', HE)
    const ratio = r.rms[19] / r.rms[0]
    expect(ratio).toBeGreaterThan(0.3)
    expect(ratio).toBeLessThan(3)
  })
  it('Xavier with ReLU halves the second moment per layer', () => {
    const r = deepRun(base, 11, 'relu', XAVIER)
    const ratio = r.rms[10] ** 2 / r.rms[0] ** 2
    const want = 0.5 ** 10
    expect(ratio / want).toBeGreaterThan(0.25)
    expect(ratio / want).toBeLessThan(4)
  })
  it('tanh with a small gain vanishes; with a large gain saturates', () => {
    const small = deepRun(base, 20, 'tanh', 0.5)
    expect(small.std[19]).toBeLessThan(1e-3)
    expect(small.backNorm[0]).toBeLessThan(small.backNorm[19] * 1e-3)
    const large = deepRun(base, 20, 'tanh', 2.5)
    expect(large.frac[19]).toBeGreaterThan(0.15)
    expect(large.rms[19]).toBeGreaterThan(0.75)
  })
  it('a too-large ReLU gain makes the backward signal grow towards the input', () => {
    const r = deepRun(base, 20, 'relu', 2)
    expect(r.backNorm[0]).toBeGreaterThan(r.backNorm[19] * 100)
    expect(r.rms[19]).toBeGreaterThan(r.rms[0] * 100)
  })
  it('histograms are fractions that sum to at most 1', () => {
    const r = deepRun(base, 5, 'tanh', 1)
    for (const h of r.hist) expect(h.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6)
    const q = deepRun(base, 5, 'relu', HE)
    q.hist.forEach((h, l) => expect(h.reduce((a, b) => a + b, 0) + q.over[l] + q.frac[l]).toBeCloseTo(1, 6))
  })
  it('backprop gradients match finite differences', () => {
    const small = makeBase(4, 6, 5, 3)
    for (const act of ['tanh', 'relu'] as const) {
      const grads: Float64Array[] = []
      const gain = 1.3
      deepRun(small, 4, act, gain, 10, grads)
      const s = gain / Math.sqrt(6)
      for (const [l, idx] of [[0, 7], [2, 13], [3, 35]]) {
        const old = small.W[l][idx]
        const h = 1e-5
        small.W[l][idx] = old + h
        const up = lossOf(small, 4, act, gain)
        small.W[l][idx] = old - h
        const dn = lossOf(small, 4, act, gain)
        small.W[l][idx] = old
        const fd = (up - dn) / (2 * h * s) // raw entry moved by h, actual weight by s·h
        expect(Math.abs(fd - grads[l][idx])).toBeLessThan(1e-6 + 1e-4 * Math.abs(fd))
      }
    }
  })
})
