import { describe, expect, it } from 'vitest'
import { PRESETS, channel, contributions, infoMeasures, marginals, miKL, normalize2, product, randomGrid } from './mutual-info'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const sum = (G: number[][]) => G.flat().reduce((a, b) => a + b, 0)

describe('mutual information', () => {
  it('independent table: I = 0 and the joint equals the product of marginals', () => {
    const P = normalize2(PRESETS.independent.W())
    const m = infoMeasures(P)
    close(m.I, 0, 1e-6)
    close(m.Hxy, m.Hx + m.Hy, 1e-6)
    close(miKL(P), 0, 1e-6)
  })
  it('copy: I = H(X) = H(Y) = H(X,Y)', () => {
    const m = infoMeasures(normalize2(PRESETS.copy.W()))
    close(m.I, m.Hx)
    close(m.Hx, m.Hy)
    close(m.Hxy, m.Hx)
    close(m.HxGy, 0)
  })
  it('worked example: H(X) = H(Y) = 2, H(X,Y) = 2.5, I = 1.5 bits, both routes agree', () => {
    const P = normalize2(PRESETS.worked.W())
    const m = infoMeasures(P)
    close(m.Hx, 2)
    close(m.Hy, 2)
    close(m.Hxy, 2.5)
    close(m.I, 1.5)
    close(miKL(P), 1.5)
    const C = contributions(P)
    close(C[0][0], 0.5)
    close(C[2][3], 0.125)
    close(sum(C), 1.5)
  })
  it('KL route equals entropy route on random tables', () => {
    for (const seed of [1, 2, 3, 4, 5]) {
      const P = normalize2(randomGrid(seed))
      close(miKL(P), infoMeasures(P).I, 1e-9)
      close(sum(contributions(P)), infoMeasures(P).I, 1e-9)
    }
  })
  it('noisy channel: ε = 0 copies (2 bits), ε = 3/4 is pure guessing (0 bits), ε = 1 still informs', () => {
    close(infoMeasures(channel(0)).I, 2)
    close(infoMeasures(channel(0.75)).I, 0, 1e-12)
    close(infoMeasures(channel(1)).I, 2 - Math.log2(3))
    const P = channel(0.3, 0.4)
    close(sum(P), 1)
    close(marginals(P).px[0], 0.4)
  })
  it('product table has the same marginals', () => {
    const P = normalize2(randomGrid(9))
    const Q = product(P)
    const a = marginals(P)
    const b = marginals(Q)
    a.px.forEach((v, i) => close(v, b.px[i]))
    a.py.forEach((v, i) => close(v, b.py[i]))
  })
  it('normalize2 handles all-zero input', () => {
    expect(normalize2([[0, 0], [0, 0]])).toEqual([[0.25, 0.25], [0.25, 0.25]])
  })
})
