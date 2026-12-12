import { describe, expect, it } from 'vitest'
import { BF16, F16, F32, add32, allValues, decode, encode, exactDecimal, info, mul32, neighbours, roundTo, sub32, ulp } from './floats'
import { mulberry32 } from './prob'

describe('rounding to a format', () => {
  it('generic rounding to (8, 23) agrees with Math.fround everywhere', () => {
    const r = mulberry32(5)
    for (let i = 0; i < 20000; i++) {
      const x = (r() < 0.5 ? -1 : 1) * r() * 2 ** Math.floor(-160 + 300 * r())
      expect(roundTo(x, F32)).toBe(Math.fround(x))
    }
    for (const x of [1 + 2 ** -24, 1 + 3 * 2 ** -24, 2 ** -149 * 0.5, 2 ** -149 * 1.5, 3.4028235677973366e38, 3.5e38, 16777217]) expect(roundTo(x, F32)).toBe(Math.fround(x))
  })
  it('float16 facts: max 65504, 65520 overflows, smallest subnormal 2^-24', () => {
    const i = info(F16)
    expect(i.max).toBe(65504)
    expect(roundTo(65519, F16)).toBe(65504)
    expect(roundTo(65520, F16)).toBe(Infinity)
    expect(i.minSub).toBe(2 ** -24)
    expect(roundTo(2 ** -26, F16)).toBe(0)
  })
  it('bfloat16 keeps float32 range but only 8 significant bits', () => {
    expect(info(BF16).max).toBeGreaterThan(3e38)
    expect(roundTo(1 / 3, BF16)).toBe(0.333984375)
    expect(roundTo(257, BF16)).toBe(256)
  })
  it('spacing doubles at every power of two', () => {
    expect(ulp(1, F32)).toBe(2 ** -23)
    expect(ulp(1.999, F32)).toBe(2 ** -23)
    expect(ulp(2, F32)).toBe(2 ** -22)
    expect(ulp(2 ** 24, F32)).toBe(2)
    expect(add32(2 ** 24, 1)).toBe(2 ** 24)
  })
})

describe('bits', () => {
  it('encodes 1, 0.1, -2.5 and special values', () => {
    expect(encode(1, F32).bits).toBe('0' + '01111111' + '0'.repeat(23))
    expect(encode(Math.fround(0.1), F32).bits).toBe('0' + '01111011' + '10011001100110011001101')
    expect(encode(-2.5, F32).bits).toBe('1' + '10000000' + '01' + '0'.repeat(21))
    expect(encode(Infinity, F32).kind).toBe('infinity')
    expect(encode(2 ** -149, F32)).toMatchObject({ kind: 'subnormal', E: 0, M: 1 })
  })
  it('decode inverts encode in all three formats', () => {
    const r = mulberry32(2)
    for (const f of [F32, F16, BF16])
      for (let i = 0; i < 3000; i++) {
        const x = roundTo((r() - 0.5) * 2 ** Math.floor(-30 + 60 * r()), f)
        expect(decode(encode(x, f).bits, f)).toBe(x)
      }
  })
  it('toy format (3 exponent, 3 mantissa bits) has 8 numbers per binade', () => {
    const v = allValues({ name: 'toy', e: 3, m: 3 })
    expect(v.length).toBe(56)
    expect(v[v.length - 1]).toBe(15)
    expect(v.filter((x) => x >= 1 && x < 2).length).toBe(8)
  })
})

describe('exact values and classic failures', () => {
  it('exact decimal of float32(0.1) and of the double 0.1 + 0.2', () => {
    expect(exactDecimal(Math.fround(0.1))).toBe('0.100000001490116119384765625')
    expect(0.1 + 0.2).not.toBe(0.3)
    expect(exactDecimal(0.1 + 0.2).startsWith('0.3000000000000000444')).toBe(true)
    expect(exactDecimal(-1.5)).toBe('-1.5')
  })
  it('neighbours bracket the value, with half spacing just below a power of two', () => {
    const { lo, hi } = neighbours(0.1, F32)
    expect(lo).toBeLessThan(0.1)
    expect(hi).toBeGreaterThan(0.1)
    expect(hi - lo).toBe(ulp(0.1, F32))
    const n = neighbours(1 - 1e-9, F32)
    expect(n.hi).toBe(1)
    expect(1 - n.lo).toBe(2 ** -24)
  })
  it('overflow, underflow and cancellation in float32', () => {
    expect(mul32(1e20, 1e20)).toBe(Infinity)
    let p = 1
    let n = 0
    while (p > 0) {
      p = mul32(p, 0.1)
      n++
    }
    expect(n).toBeGreaterThan(40)
    expect(n).toBeLessThan(50)
    const h = 1e-6
    const got = sub32(add32(1, h), 1)
    expect(Math.abs(got - h) / h).toBeGreaterThan(0.01)
  })
})
