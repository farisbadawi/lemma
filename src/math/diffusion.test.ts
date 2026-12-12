import { describe, expect, it } from 'vitest'
import { DATA, SCHED, T, denoise, nearest, noised, reverseStep, startNoise, stepNoise } from './diffusion'
import { mulberry32, randn } from './prob'

const close = (a: number, b: number, tol = 1e-6) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('noise schedules', () => {
  it('ᾱ is the running product of 1 − β and ends near 0', () => {
    for (const S of [SCHED.linear, SCHED.cosine]) {
      let p = 1
      for (let t = 1; t <= T; t++) p *= 1 - S.beta[t]
      close(S.abar[T], p, 1e-12)
      expect(S.abar[T]).toBeLessThan(0.01)
      for (let t = 1; t <= T; t++) expect(S.abar[t]).toBeLessThan(S.abar[t - 1])
    }
  })
  it('worked example at t = 30 (linear)', () => {
    const a = SCHED.linear.abar[30]
    close(a, 0.6251, 1e-4)
    const x = noised([1, -0.5], [0.5, 1], a)
    close(x[0], 1.097, 1e-3)
    close(x[1], 0.217, 1e-3)
  })
})

describe('forward process', () => {
  it('the closed form matches iterating single steps (same mean and variance)', () => {
    const S = SCHED.linear
    const r = mulberry32(9)
    const t = 40
    const n = 40000
    let m = 0
    let v = 0
    for (let k = 0; k < n; k++) {
      let x = 1.5
      for (let s = 1; s <= t; s++) x = Math.sqrt(1 - S.beta[s]) * x + Math.sqrt(S.beta[s]) * randn(r)
      m += x
      v += x * x
    }
    m /= n
    v = v / n - m * m
    close(m, Math.sqrt(S.abar[t]) * 1.5, 0.02)
    close(v, 1 - S.abar[t], 0.02)
  })
  it('each path is a quarter-ellipse: (√ᾱ)² + (√(1 − ᾱ))² = 1', () => {
    for (const a of [0.9, 0.5, 0.1]) close(Math.sqrt(a) ** 2 + Math.sqrt(1 - a) ** 2, 1, 1e-12)
  })
})

describe('exact denoiser', () => {
  it('with one training point it recovers the noise exactly', () => {
    const p = [0.7, -1.1]
    const eps = [0.3, 1.4]
    const a = 0.4
    const d = denoise(noised(p, eps, a), [p], a)
    close(d.eps[0], eps[0], 1e-9)
    close(d.eps[1], eps[1], 1e-9)
    close(d.x0[0], p[0], 1e-12)
  })
  it('score is the gradient of log q_t', () => {
    const data = DATA.moons.slice(0, 50)
    const a = 0.5
    const x = [0.3, -0.2]
    const d = denoise(x, data, a)
    const h = 1e-5
    close(d.score[0], (denoise([x[0] + h, x[1]], data, a).logq - denoise([x[0] - h, x[1]], data, a).logq) / (2 * h), 1e-5)
    close(d.score[1], (denoise([x[0], x[1] + h], data, a).logq - denoise([x[0], x[1] - h], data, a).logq) / (2 * h), 1e-5)
  })
  it('the guess of the clean point moves from the data mean (large t) to a single point (small t)', () => {
    const data = DATA.spiral
    const late = denoise([0.5, 0.5], data, SCHED.linear.abar[T]).x0
    expect(Math.hypot(...late)).toBeLessThan(0.15) // data are centred, so the mean is near 0
    const early = denoise(noised(data[3], [0.1, -0.1], SCHED.linear.abar[2]), data, SCHED.linear.abar[2]).x0
    expect(nearest(early, [data[3]])).toBeLessThan(0.06)
  })
})

describe('reverse sampling', () => {
  it('DDPM and DDIM both carry noise onto the training points', () => {
    for (const sampler of ['ddpm', 'ddim'] as const) {
      const d = DATA.spiral
      let xs = startNoise(60, 1)
      for (let t = T; t >= 1; t--) {
        const z = stepNoise(60, 1, t)
        xs = xs.map((x, i) => reverseStep(x, t, d, SCHED.linear, sampler, z[i]))
      }
      const md = xs.reduce((s, x) => s + nearest(x, d), 0) / xs.length
      expect(md).toBeLessThan(0.05)
    }
  })
})
