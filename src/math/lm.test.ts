import { describe, expect, it } from 'vitest'
import { CORPUS, VOCAB, clean, filterDist, nextDist, perplexity, sampleIndex, temper, topK, topP, trainBigram } from './lm'
import { mulberry32 } from './prob'

const close = (a: number, b: number, tol = 1e-9) => expect(Math.abs(a - b)).toBeLessThan(tol)
const sum = (p: number[]) => p.reduce((a, b) => a + b, 0)

describe('character bigram language model', () => {
  const m = trainBigram(CORPUS)

  it('the corpus is clean and the counts match a hand count', () => {
    expect(clean(CORPUS)).toBe(CORPUS)
    expect(CORPUS.split('').every((c) => VOCAB.includes(c))).toBe(true)
    const tiny = trainBigram('abab')
    const a = VOCAB.indexOf('a')
    const b = VOCAB.indexOf('b')
    expect(tiny.counts[a][b]).toBe(2)
    expect(tiny.counts[b][a]).toBe(1)
    expect(tiny.totals[b]).toBe(1)
    const th = (CORPUS.match(/th/g) ?? []).length
    expect(m.counts[VOCAB.indexOf('t')][VOCAB.indexOf('h')]).toBe(th)
  })

  it('next-character distributions sum to 1; smoothing gives unseen pairs a little mass', () => {
    for (const c of VOCAB) close(sum(nextDist(m, c)), 1, 1e-12)
    const q = nextDist(m, 'q')
    expect(Math.min(...nextDist(m, 'q', 0.5))).toBeGreaterThan(0)
    expect(q.length).toBe(VOCAB.length)
    const t = nextDist(m, 't')
    close(t[VOCAB.indexOf('h')], m.counts[VOCAB.indexOf('t')][VOCAB.indexOf('h')] / m.totals[VOCAB.indexOf('t')])
  })

  it('temperature: T = 1 is the identity, T = 0.5 squares and renormalizes, small T approaches argmax', () => {
    const p = [0.5, 0.3, 0.2, 0]
    temper(p, 1).forEach((v, i) => close(v, p[i]))
    const h = temper(p, 0.5)
    close(h[0], 0.25 / 0.38)
    close(h[2], 0.04 / 0.38)
    expect(h[3]).toBe(0)
    expect(temper(p, 0.02)[0]).toBeGreaterThan(0.999)
    expect(Math.max(...temper(p, 50)) - Math.min(...temper(p, 50).slice(0, 3))).toBeLessThan(0.02)
  })

  it('top-k and top-p cut and renormalize', () => {
    const p = [0.2, 0.5, 0.3]
    expect(topK(p, 1)).toEqual([0, 1, 0])
    const k2 = topK(p, 2)
    close(k2[1], 0.625)
    close(k2[0], 0)
    const r = topP(p, 0.7)
    expect(r.kept).toBe(2)
    close(r.q[1], 0.625)
    close(r.q[2], 0.375)
    expect(topP(p, 0.5).kept).toBe(1)
    expect(topP(p, 1).kept).toBe(3)
    const f = filterDist(p, 1, 3, 1)
    f.final.forEach((v, i) => close(v, p[i]))
    expect(f.sorted).toEqual([1, 2, 0])
  })

  it('inverse-CDF sampling picks each outcome with its probability', () => {
    const q = [0.2, 0, 0.5, 0.3]
    expect(sampleIndex(q, 0.1)).toBe(0)
    expect(sampleIndex(q, 0.69)).toBe(2)
    expect(sampleIndex(q, 0.71)).toBe(3)
    const r = mulberry32(5)
    const hits = [0, 0, 0, 0]
    for (let i = 0; i < 20000; i++) hits[sampleIndex(q, r())]++
    hits.forEach((h, i) => close(h / 20000, q[i], 0.012))
  })

  it('perplexity: uniform model gives V; text from the corpus scores far lower than scrambled text', () => {
    const u = perplexity(m, 'the dog ran', 1e9)
    close(u.pp, VOCAB.length, 1e-3)
    const good = perplexity(m, 'the keeper lit the lamp.', 0.1)
    const bad = perplexity(m, 'eht repeek til eht pmal.', 0.1)
    expect(good.pp).toBeLessThan(bad.pp)
    close(good.pp, Math.exp(-good.steps.reduce((s, x) => s + Math.log(x.p), 0) / good.n))
    close(good.bits, Math.log2(good.pp))
    expect(perplexity(m, 'qz', 0).pp).toBe(Infinity)
  })
})
