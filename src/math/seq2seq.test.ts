import { describe, expect, it } from 'vitest'
import { accuracy, decodeAttention, decodeBottleneck, encode, makeCodes, pointerDecode, source } from './seq2seq'

describe('sequence-to-sequence capacity model', () => {
  it('position codes unbind exactly: a single stored symbol is read back with score 1', () => {
    const C = makeCodes(32)
    const c = encode(C, [3])
    const { scores, pred } = decodeBottleneck(C, c, 1, 'copy')
    expect(pred[0]).toBe(3)
    expect(Math.abs(scores[0][3] - 1)).toBeLessThan(1e-12)
  })

  it('reverse and copy pick the right source positions', () => {
    expect([0, 1, 2, 3].map((i) => source('reverse', 4, i))).toEqual([3, 2, 1, 0])
    expect([0, 1, 2].map((i) => source('copy', 3, i))).toEqual([0, 1, 2])
  })

  it('attention puts its largest weight on the wanted position, with weights summing to 1', () => {
    const C = makeCodes(32)
    const seq = [0, 5, 2, 7, 1, 1, 4]
    const { weights, pred } = decodeAttention(C, seq, 'reverse')
    weights.forEach((w, i) => {
      expect(Math.abs(w.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-12)
      expect(w.indexOf(Math.max(...w))).toBe(source('reverse', seq.length, i))
    })
    expect(pred).toEqual([...seq].reverse())
  })

  it('the bottleneck degrades with length while attention stays accurate', () => {
    const C = makeCodes(32)
    const short = accuracy(C, 3, 'reverse', 1)
    const long = accuracy(C, 16, 'reverse', 1)
    expect(short.bottleneck).toBeGreaterThan(0.9)
    expect(long.bottleneck).toBeLessThan(short.bottleneck - 0.15)
    expect(long.attention).toBeGreaterThan(0.95)
    const big = accuracy(makeCodes(128), 16, 'reverse', 1)
    expect(big.bottleneck).toBeGreaterThan(long.bottleneck)
  })

  it('teacher forcing confines a mistake to one step; free running lets it cascade', () => {
    const seq = [0, 1, 2, 3, 4, 5]
    const clean = pointerDecode(seq, false, -1)
    expect(clean.out).toEqual(clean.truth)
    const tf = pointerDecode(seq, true, 1)
    const fr = pointerDecode(seq, false, 1)
    const wrong = (o: number[], t: number[]) => o.filter((v, i) => v !== t[i]).length
    expect(wrong(tf.out, tf.truth)).toBe(1)
    expect(wrong(fr.out, fr.truth)).toBeGreaterThan(1)
  })
})
