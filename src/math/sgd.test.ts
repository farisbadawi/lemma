import { describe, expect, it } from 'vitest'
import { fitLine, lineGrad, lineMSE } from './ml'
import { TINY, allBatches, batchGrad, exGrad, fullGrad, gradSpread, makeData, permutation, sampleBatches, train } from './sgd'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('mini-batch gradients', () => {
  const pts = makeData()
  it('has 60 points and a reasonable least-squares fit', () => {
    expect(pts).toHaveLength(60)
    const f = fitLine(pts)!
    expect(Math.abs(f.w - 0.8)).toBeLessThan(0.25)
    expect(Math.abs(f.b - 1)).toBeLessThan(0.3)
  })
  it('the mean of per-example gradients is the full gradient', () => {
    const g = fullGrad(pts, -1, 2)
    const h = lineGrad(pts, -1, 2)
    close(g[0], h.gw, 1e-9)
    close(g[1], h.gb, 1e-9)
  })
  it('per-example gradient matches a hand computation', () => {
    // r = 0·1 + 0 − 3 = −3, so ∇ℓ = 2·(−3)·(1, 1) = (−6, −6)
    expect(exGrad({ x: 1, y: 3 }, 0, 0)).toEqual([-6, -6])
  })
  it('worked example: the six batches of size 2 average exactly to the full gradient', () => {
    const bs = allBatches(4, 2)
    expect(bs).toHaveLength(6)
    const gs = bs.map((idx) => batchGrad(TINY, idx, 0, 0))
    expect(gs[0]).toEqual([-3, -4])
    expect(gs[5]).toEqual([-19, -7])
    const avg = [gs.reduce((s, g) => s + g[0], 0) / 6, gs.reduce((s, g) => s + g[1], 0) / 6]
    expect(fullGrad(TINY, 0, 0)).toEqual([-11, -5.5])
    close(avg[0], -11)
    close(avg[1], -5.5)
    const f = fitLine(TINY)!
    close(f.w, 1.1)
    close(f.b, 1.1)
  })
  it('sampled batch gradients are unbiased and their spread matches the prediction', () => {
    for (const B of [1, 5, 20]) {
      const bs = sampleBatches(60, B, 6000, 3)
      const gs = bs.map((idx) => batchGrad(pts, idx, -1, 2))
      const g = fullGrad(pts, -1, 2)
      const m = [gs.reduce((s, q) => s + q[0], 0) / gs.length, gs.reduce((s, q) => s + q[1], 0) / gs.length]
      const pred = gradSpread(pts, -1, 2, B)
      expect(Math.hypot(m[0] - g[0], m[1] - g[1])).toBeLessThan(0.08 * pred + 1e-9)
      const rms = Math.sqrt(gs.reduce((s, q) => s + (q[0] - g[0]) ** 2 + (q[1] - g[1]) ** 2, 0) / gs.length)
      expect(Math.abs(rms / pred - 1)).toBeLessThan(0.05)
    }
    close(gradSpread(pts, -1, 2, 60), 0)
  })
  it('permutations are permutations and reproducible', () => {
    const p = permutation(60, 9)
    expect([...p].sort((a, b) => a - b)).toEqual(Array.from({ length: 60 }, (_, i) => i))
    expect(permutation(60, 9)).toEqual(p)
  })
})

describe('training', () => {
  const pts = makeData()
  const start = [-1.5, 3]
  it('full batch equals plain gradient descent', () => {
    const run = train(pts, start, { B: 60, lr: 0.1, epochs: 3, seed: 1 })
    let [w, b] = start
    for (let k = 0; k < 3; k++) {
      const g = lineGrad(pts, w, b)
      w -= 0.1 * g.gw
      b -= 0.1 * g.gb
    }
    expect(run).toHaveLength(4)
    close(run[3].w, w, 1e-9)
    close(run[3].b, b, 1e-9)
  })
  it('counts updates and examples correctly, including a short last batch', () => {
    const run = train(pts, start, { B: 7, lr: 0.05, epochs: 2, seed: 1 })
    expect(run[run.length - 1].n).toBe(120)
    expect(run[run.length - 1].step).toBe(2 * Math.ceil(60 / 7))
  })
  it('after one epoch SGD is far ahead of full batch; per update, full batch is better', () => {
    const sgd = train(pts, start, { B: 1, lr: 0.1, epochs: 1, seed: 2 })
    const full = train(pts, start, { B: 60, lr: 0.1, epochs: 30, seed: 2 })
    expect(sgd[sgd.length - 1].L).toBeLessThan(full[1].L * 0.3)
    // Averaged over shuffles, ten exact steps beat ten single-example steps.
    const seeds = Array.from({ length: 20 }, (_, i) => i + 1)
    const sgd10 = seeds.reduce((s, k) => s + train(pts, start, { B: 1, lr: 0.1, epochs: 1, seed: k })[10].L, 0) / seeds.length
    expect(full[10].L).toBeLessThan(sgd10)
  })
  it('constant-rate SGD hovers above the minimum; decaying the rate gets closer', () => {
    const f = fitLine(pts)!
    const Lstar = lineMSE(pts, f.w, f.b)
    const tail = (r: { L: number }[]) => r.slice(-300).reduce((s, q) => s + q.L, 0) / 300 - Lstar
    const flat = train(pts, start, { B: 1, lr: 0.1, epochs: 30, seed: 4 })
    const dec = train(pts, start, { B: 1, lr: 0.1, epochs: 30, seed: 4, decay: true })
    expect(tail(flat)).toBeGreaterThan(0)
    expect(tail(dec)).toBeLessThan(tail(flat) * 0.5)
  })
})
