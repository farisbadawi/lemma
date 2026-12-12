import { describe, expect, it } from 'vitest'
import { auxLoss, capacity, dispatch, moeCost, route } from './moe'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const W = [[2, 0.3], [1, 1.8], [0, -2], [-1, 0.6]]

describe('mixture of experts', () => {
  it('router: logits are dot products, softmax sums to 1, top-k gates renormalize (hand-worked)', () => {
    const r = route([[1, 0]], W, 2)
    expect(r.logits[0]).toEqual([2, 1, 0, -1])
    const Z = Math.exp(2) + Math.exp(1) + 1 + Math.exp(-1)
    close(r.probs[0][0], Math.exp(2) / Z)
    close(r.probs[0][0], 0.6439, 1e-4)
    close(r.probs[0].reduce((a, b) => a + b, 0), 1)
    expect(r.top[0]).toEqual([0, 1])
    close(r.gates[0][0], Math.exp(2) / (Math.exp(2) + Math.exp(1)))
    close(r.gates[0][0] + r.gates[0][1], 1)
    expect(route([[1, 0]], W, 1).gates[0]).toEqual([1])
  })

  it('capacity is the ceiling of cf · k · n / E', () => {
    expect(capacity(16, 4, 1, 1)).toBe(4)
    expect(capacity(16, 4, 2, 1.25)).toBe(10)
    expect(capacity(1024, 8, 2, 1.25)).toBe(320)
    expect(capacity(16, 4, 1, 1.1)).toBe(5)
  })

  it('dispatch keeps the first C arrivals and first choices beat second choices', () => {
    const all0 = Array.from({ length: 6 }, () => [0])
    const d = dispatch(all0, 3, 4)
    expect(d.slots[0].map((s) => s.t)).toEqual([0, 1, 2, 3])
    expect(d.dropped).toBe(2)
    expect(d.demand).toEqual([6, 0, 0])
    expect(d.kept.map((k) => k[0])).toEqual([true, true, true, true, false, false])
    // token 0 picks expert 1 second; tokens 1 and 2 pick it first. With C = 2 the second choice loses.
    const d2 = dispatch([[0, 1], [1, 0], [1, 2]], 3, 2)
    expect(d2.slots[1].map((s) => s.t)).toEqual([1, 2])
    expect(d2.kept[0]).toEqual([true, false])
  })

  it('balance loss is 1 when uniform and E when collapsed', () => {
    const E = 4
    const uni = Array.from({ length: 8 }, () => [0.25, 0.25, 0.25, 0.25])
    close(auxLoss(uni, [[0], [1], [2], [3], [0], [1], [2], [3]], E).loss, 1)
    const col = Array.from({ length: 8 }, () => [1, 0, 0, 0])
    close(auxLoss(col, col.map(() => [0]), E).loss, E)
    const a = auxLoss([[0.6, 0.4], [0.6, 0.4], [0.6, 0.4], [0.6, 0.4]], [[0], [0], [0], [1]], 2)
    close(a.f[0], 0.75)
    close(a.loss, 2 * (0.75 * 0.6 + 0.25 * 0.4))
  })

  it('stored versus used parameters', () => {
    const c = moeCost(4096, 8, 2)
    expect(c.total - c.active).toBe(6 * c.expert)
    expect(moeCost(512, 1, 1).total).toBe(12 * 512 * 512)
    expect(c.total / c.active).toBeGreaterThan(3)
  })
})
