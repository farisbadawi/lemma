import { describe, expect, it } from 'vitest'
import { FOUR, aeGrad, aeLoss, curveData, decode, encode, initAE, paramCount, pcaLine, reconstruct, train, type AE, type AEKind } from './autoencoder'

describe('autoencoder gradients', () => {
  it('hand-written backprop matches finite differences, for both models', () => {
    const { X } = curveData('arc', 12, 2)
    for (const kind of ['linear', 'nonlinear'] as AEKind[]) {
      const ae = initAE(kind, 5, 7)
      expect(ae.p.length).toBe(paramCount(kind, 5))
      const g = aeGrad(ae, X)
      ae.p.forEach((_, i) => {
        const e = 1e-6
        const up: AE = { ...ae, p: ae.p.map((v, j) => (j === i ? v + e : v)) }
        const dn: AE = { ...ae, p: ae.p.map((v, j) => (j === i ? v - e : v)) }
        expect(Math.abs((aeLoss(up, X) - aeLoss(dn, X)) / (2 * e) - g[i])).toBeLessThan(1e-6)
      })
    }
  })
  it('linear encode/decode are the formulas', () => {
    const ae: AE = { kind: 'linear', H: 0, p: [1, 2, 0.5, 3, -1, 0.1, 0.2] }
    expect(encode(ae, [1, 1])).toBe(3.5)
    expect(decode(ae, 2)).toEqual([6.1, -1.8])
    expect(reconstruct(ae, [1, 1])).toEqual([10.6, -3.3])
  })
})

describe('linear autoencoder = PCA', () => {
  it('worked example: four points have λ₂ ≈ 0.849 and a trained linear AE reaches it', () => {
    const p = pcaLine(FOUR)
    expect(p.mu).toEqual([0, 0])
    expect(p.l1).toBeCloseTo(2.6514, 3)
    expect(p.l2).toBeCloseTo(0.8486, 3)
    expect(aeLoss(train(initAE('linear', 8, 1), FOUR, 3000), FOUR)).toBeCloseTo(p.err, 3)
  })
  it('on the arc the trained linear AE matches PCA; the nonlinear AE does far better', () => {
    const { X } = curveData('arc')
    const pca = pcaLine(X)
    expect(aeLoss(train(initAE('linear', 8, 1), X, 2000), X)).toBeCloseTo(pca.err, 3)
    expect(aeLoss(train(initAE('nonlinear', 8, 1), X, 2000), X)).toBeLessThan(pca.err / 20)
  })
  it('the PCA projection error equals λ₂', () => {
    const { X } = curveData('wave')
    const p = pcaLine(X)
    const err = X.reduce((s, x) => s + (p.project(x)[0] - x[0]) ** 2 + (p.project(x)[1] - x[1]) ** 2, 0) / X.length
    expect(err).toBeCloseTo(p.l2, 10)
  })
})

describe('anomalies', () => {
  it('a trained nonlinear AE reconstructs on-curve points well and off-curve points badly', () => {
    const { X } = curveData('arc')
    const ae = train(initAE('nonlinear', 8, 1), X, 2000)
    const err = (x: [number, number]) => (reconstruct(ae, x)[0] - x[0]) ** 2 + (reconstruct(ae, x)[1] - x[1]) ** 2
    expect(err([0, 1.0])).toBeLessThan(0.02) // top of the arc
    expect(err([0, -0.6])).toBeGreaterThan(0.5) // the empty middle
  })
})
