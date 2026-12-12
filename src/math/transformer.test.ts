import { describe, expect, it } from 'vitest'
import { attention } from './attention'
import { addM, block, blockParams, initBlock, layerNorm, modelParams, multiHead, rowStats, sinusoid } from './transformer'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const X = [[0.5, -1.2, 2.0, 0.3], [1.1, 0.4, -0.7, 0.9], [-0.2, 0.8, 0.6, -1.5], [0.0, 1.3, -0.4, 0.2]]

describe('transformer block', () => {
  it('layer norm gives each row mean 0 and variance 1', () => {
    for (const r of layerNorm(X)) {
      const s = rowStats(r)
      close(s.mean, 0, 1e-12)
      close(s.sd, 1, 1e-4) // ε = 1e-5 inside the square root shrinks it very slightly
    }
    const [r] = layerNorm([[1, 3, 5, 7]])
    const k = 1 / Math.sqrt(5)
    ;[-3 * k, -k, k, 3 * k].forEach((v, j) => close(r[j], v, 1e-5))
    const [g] = layerNorm([[1, 3, 5, 7]], [2, 2, 2, 2], [1, 1, 1, 1])
    close(g[0], 1 - 6 * k, 1e-5)
  })

  it('sinusoidal positions: position 0 is (0, 1, 0, 1), all entries within [-1, 1]', () => {
    const P = sinusoid(6, 4)
    expect(P[0]).toEqual([0, 1, 0, 1])
    close(P[1][0], Math.sin(1))
    close(P[1][2], Math.sin(1 / 100))
    expect(P.flat().every((v) => Math.abs(v) <= 1)).toBe(true)
  })

  it('one head with W_O = I is plain attention; two heads concatenate', () => {
    const I = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    const p = initBlock(4, 1, 3)
    const m = multiHead(X, p.heads, I)
    const a = attention(X, p.heads[0].Wq, p.heads[0].Wk, p.heads[0].Wv)
    m.out.forEach((r, i) => r.forEach((v, j) => close(v, a.out[i][j])))
    const p2 = initBlock(4, 2, 3)
    const m2 = multiHead(X, p2.heads, p2.Wo)
    expect(m2.concat[0].length).toBe(4)
    expect(m2.per[0].out[0].length).toBe(2)
    expect(m2.concat[2].slice(2)).toEqual(m2.per[1].out[2])
  })

  it('a block keeps the n × d shape; post-norm rows are normalized; pre-norm is X plus two updates', () => {
    const p = initBlock(4, 2, 7)
    const post = block(X, p, { pre: false })
    expect([post.out.length, post.out[0].length]).toEqual([4, 4])
    post.out.forEach((r) => close(rowStats(r).sd, 1, 1e-4))
    const pre = block(X, p, { pre: true })
    const back = addM(addM(X, pre.att.out), pre.ff.out)
    pre.out.forEach((r, i) => r.forEach((v, j) => close(v, back[i][j], 1e-12)))
    expect(post.ff.hidden[0].length).toBe(16)
    expect(post.ff.hidden.flat().every((v) => v >= 0)).toBe(true)
  })

  it('causal mask: changing the last token leaves the first token unchanged', () => {
    const p = initBlock(4, 2, 5)
    const X2 = X.map((r, i) => (i === 3 ? [9, 9, -9, 9] : r))
    const a = block(X, p, { pre: true, causal: true }).out
    const b = block(X2, p, { pre: true, causal: true }).out
    a[0].forEach((v, j) => close(v, b[0][j], 1e-12))
  })

  it('parameter counts match GPT-2 small, medium and XL exactly', () => {
    expect(blockParams(768).total).toBe(12 * 768 * 768 + 13 * 768)
    expect(modelParams(768, 12).total).toBe(124439808)
    expect(modelParams(1024, 24).total).toBe(354823168)
    expect(modelParams(1600, 48).total).toBe(1557611200)
    const b = blockParams(512)
    expect(b.mlp / b.attn).toBeGreaterThan(1.99)
  })
})
