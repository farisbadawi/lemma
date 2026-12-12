// Binary floating-point formats (IEEE 754 style): encoding, rounding and spacing. Pure functions, unit tested.

/** A binary float format: e exponent bits, m stored mantissa (fraction) bits, plus one sign bit. */
export type Fmt = { name: string; e: number; m: number }
export const F32: Fmt = { name: 'float32', e: 8, m: 23 }
export const F16: Fmt = { name: 'float16', e: 5, m: 10 }
export const BF16: Fmt = { name: 'bfloat16', e: 8, m: 7 }

/** Range and precision facts of a format. eps is the gap between 1 and the next number up. */
export function info(f: Fmt) {
  const bias = 2 ** (f.e - 1) - 1
  return {
    bias,
    emin: 1 - bias,
    emax: bias,
    max: (2 - 2 ** -f.m) * 2 ** bias,
    minNormal: 2 ** (1 - bias),
    minSub: 2 ** (1 - bias - f.m),
    eps: 2 ** -f.m,
    digits: (f.m + 1) * Math.log10(2),
  }
}

/** floor(log2 a) for a > 0, exact even where Math.log2 rounds the wrong way. */
export function ilog2(a: number) {
  let E = Math.floor(Math.log2(a))
  if (2 ** E > a) E--
  if (2 ** (E + 1) <= a) E++
  return E
}

/** Spacing between consecutive numbers of format f near |x| (the "unit in the last place"). */
export function ulp(x: number, f: Fmt) {
  const { emin } = info(f)
  const a = Math.abs(x)
  const E = a === 0 ? emin : Math.max(ilog2(a), emin)
  return 2 ** (E - f.m)
}

/** Round a double to the nearest number of format f (ties to even), with overflow to ±∞ and gradual underflow. */
export function roundTo(x: number, f: Fmt): number {
  if (!isFinite(x) || x === 0) return x
  const { max } = info(f)
  const sg = x < 0 ? -1 : 1
  const a = Math.abs(x)
  const u = ulp(a, f)
  const q = a / u
  const fl = Math.floor(q)
  const d = q - fl
  const r = d > 0.5 ? fl + 1 : d < 0.5 ? fl : fl % 2 === 0 ? fl : fl + 1
  const v = r * u
  if (v > max) return sg * Infinity
  return sg * v
}

export type Kind = 'zero' | 'subnormal' | 'normal' | 'infinity' | 'nan'
export type Enc = { s: number; E: number; M: number; bits: string; kind: Kind }

/** Bit fields of a value already representable in f (call roundTo first). */
export function encode(x: number, f: Fmt): Enc {
  const { bias, minNormal, minSub } = info(f)
  const s = x < 0 || Object.is(x, -0) ? 1 : 0
  const a = Math.abs(x)
  let E: number
  let M: number
  let kind: Kind
  if (Number.isNaN(x)) [E, M, kind] = [2 ** f.e - 1, 2 ** (f.m - 1), 'nan']
  else if (a === Infinity) [E, M, kind] = [2 ** f.e - 1, 0, 'infinity']
  else if (a === 0) [E, M, kind] = [0, 0, 'zero']
  else if (a < minNormal) [E, M, kind] = [0, Math.round(a / minSub), 'subnormal']
  else {
    const Ex = ilog2(a)
    ;[E, M, kind] = [Ex + bias, Math.round((a / 2 ** Ex - 1) * 2 ** f.m), 'normal']
  }
  const bits = String(s) + E.toString(2).padStart(f.e, '0') + M.toString(2).padStart(f.m, '0')
  return { s, E, M, bits, kind }
}

/** Value of a bit string (sign, exponent, mantissa) in format f. */
export function decode(bits: string, f: Fmt): number {
  const { bias, minSub } = info(f)
  const sg = bits[0] === '1' ? -1 : 1
  const E = parseInt(bits.slice(1, 1 + f.e), 2)
  const M = parseInt(bits.slice(1 + f.e), 2)
  if (E === 2 ** f.e - 1) return M === 0 ? sg * Infinity : NaN
  if (E === 0) return sg * M * minSub
  return sg * (1 + M / 2 ** f.m) * 2 ** (E - bias)
}

/** The representable neighbours of x in f: lo ≤ x ≤ hi (equal when x is representable). Finite, positive or negative x within range. */
export function neighbours(x: number, f: Fmt): { lo: number; hi: number } {
  if (x < 0) {
    const n = neighbours(-x, f)
    return { lo: -n.hi, hi: -n.lo }
  }
  const r = roundTo(x, f)
  if (!isFinite(r)) return { lo: info(f).max, hi: Infinity }
  if (r === x) return { lo: r, hi: r }
  if (r < x) return { lo: r, hi: r + ulp(r, f) }
  const below = r > info(f).minNormal && 2 ** ilog2(r) === r ? ulp(r, f) / 2 : ulp(r, f)
  return { lo: r - below, hi: r }
}

/** Exact decimal expansion of a finite double. Every float is a fraction m / 2^k, so it has a finite decimal expansion. */
export function exactDecimal(x: number): string {
  if (!isFinite(x)) return Number.isNaN(x) ? 'NaN' : x > 0 ? 'Infinity' : '-Infinity'
  if (x === 0) return Object.is(x, -0) ? '-0' : '0'
  const neg = x < 0
  let a = Math.abs(x)
  let k = 0
  while (!Number.isInteger(a)) {
    a *= 2
    k++
  }
  const mant = BigInt(a)
  if (k === 0) return (neg ? '-' : '') + mant.toString()
  const digits = (mant * 5n ** BigInt(k)).toString().padStart(k + 1, '0')
  return (neg ? '-' : '') + digits.slice(0, -k) + '.' + digits.slice(-k)
}

/** All non-negative finite values of a (small) format, ascending. Used to draw a toy number line. */
export function allValues(f: Fmt): number[] {
  const out: number[] = []
  const n = 2 ** (f.e + f.m)
  for (let code = 0; code < n; code++) {
    const v = decode('0' + code.toString(2).padStart(f.e + f.m, '0'), f)
    if (isFinite(v)) out.push(v)
  }
  return out
}

/** Round-trip helpers for float32 arithmetic: every intermediate result is rounded, as on a GPU. */
export const f32 = Math.fround
export const add32 = (a: number, b: number) => f32(f32(a) + f32(b))
export const mul32 = (a: number, b: number) => f32(f32(a) * f32(b))
export const sub32 = (a: number, b: number) => f32(f32(a) - f32(b))
