import { describe, expect, it } from 'vitest'
import { BANK, DATA, DEFAULT_ENC, decode, elbo, elboGrad, encStep, klDiag, klTerm, loss1D, recon, reconGrad, reparam } from './vae'
import { mulberry32, randn } from './prob'

const close = (a: number, b: number, tol = 1e-6) => expect(Math.abs(a - b)).toBeLessThan(tol)

describe('KL between a Gaussian and the standard normal', () => {
  it('matches hand-worked values', () => {
    close(klTerm(0, 1), 0)
    close(klTerm(1, 1), 0.5)
    close(klTerm(0, 0.5), 0.5 * (0.25 - 1 - Math.log(0.25)))
    // Worked example of the lesson: μ = (1, 0.5), σ = (0.5, 1) gives 0.943
    close(klDiag([1, 0.5], [0.5, 1]), 0.5 * (0.25 + 1 - 1 - Math.log(0.25)) + 0.5 * 0.25)
    close(klDiag([1, 0.5], [0.5, 1]), 0.9431, 1e-4)
  })
  it('agrees with a Monte Carlo estimate of E_q[log q − log p]', () => {
    const r = mulberry32(5)
    const mu = 0.7
    const s = 0.6
    let acc = 0
    const n = 200000
    for (let i = 0; i < n; i++) {
      const z = mu + s * randn(r)
      acc += -Math.log(s) - ((z - mu) ** 2) / (2 * s * s) + (z * z) / 2
    }
    close(acc / n, klTerm(mu, s), 0.01)
  })
  it('is never negative', () => {
    for (const m of [-2, -0.3, 0, 1.5]) for (const s of [0.1, 0.5, 1, 1.7]) expect(klTerm(m, s)).toBeGreaterThanOrEqual(0)
  })
})

describe('decoder and reconstruction', () => {
  it('decodes the code that generated a bump almost perfectly', () => {
    const d = DATA[0]
    expect(recon(d.x, d.z)).toBeGreaterThan(-0.05)
    expect(recon(d.x, [2.5, 0])).toBeLessThan(-3)
    expect(decode([0, 0])).toHaveLength(40)
  })
  it('analytic gradient matches finite differences', () => {
    const x = DATA[2].x
    for (const z of [[0.3, -0.4], [-1, 0.8], [0.05, 0.05]]) {
      const g = reconGrad(x, z)
      const h = 1e-5
      for (let k = 0; k < 2; k++) {
        const zp = [...z]
        const zm = [...z]
        zp[k] += h
        zm[k] -= h
        close(g[k], (recon(x, zp) - recon(x, zm)) / (2 * h), 1e-5)
      }
    }
  })
})

describe('reparameterization gradient', () => {
  it('z = μ + σε', () => {
    expect(reparam([1, 0.5], [0.5, 1], [-0.8, 2])).toEqual([0.6, 2.5])
  })
  it('ELBO gradient matches finite differences of the (fixed-noise) ELBO', () => {
    const x = DATA[1].x
    const mu = [0.6, -0.4]
    const sigma = [0.4, 0.7]
    const g = elboGrad(x, mu, sigma, 1.5, BANK)
    const h = 1e-5
    for (let k = 0; k < 2; k++) {
      const mp = [...mu]
      const mm = [...mu]
      mp[k] += h
      mm[k] -= h
      close(g.dmu[k], (elbo(x, mp, sigma, 1.5).elbo - elbo(x, mm, sigma, 1.5).elbo) / (2 * h), 1e-4)
      const sp = [...sigma]
      const sm = [...sigma]
      sp[k] += h
      sm[k] -= h
      close(g.dsigma[k], (elbo(x, mu, sp, 1.5).elbo - elbo(x, mu, sm, 1.5).elbo) / (2 * h), 1e-4)
    }
  })
  it('training the encoder raises the ELBO; β controls σ', () => {
    const d = DATA[0]
    const fit = (beta: number) => {
      let q = DEFAULT_ENC[0]
      for (let s = 0; s < 400; s++) q = encStep(d.x, q, beta, 0.05)
      return q
    }
    const q1 = fit(1)
    expect(elbo(d.x, q1.mu, q1.sigma, 1).elbo).toBeGreaterThan(elbo(d.x, DEFAULT_ENC[0].mu, DEFAULT_ENC[0].sigma, 1).elbo)
    expect(q1.sigma[0]).toBeLessThan(0.5) // the decoder is sensitive to z₁: a narrow posterior
    expect(q1.sigma[1]).toBeGreaterThan(q1.sigma[0])
    const q0 = fit(0)
    expect(q0.sigma[0]).toBeLessThan(0.1) // no KL: collapses to a point (a plain autoencoder)
    const q4 = fit(4)
    expect(Math.hypot(...q4.mu)).toBeLessThan(0.6) // strong KL: posterior collapse toward the prior
    expect(q4.sigma[1]).toBeGreaterThan(0.9)
  })
  it('1D loss is reconstruction plus KL', () => {
    const x = decode([1.2, 0])
    const L = loss1D(x, 1.2, 0.3)
    close(L.loss, L.rec + L.kl)
    expect(L.rec).toBeLessThan(loss1D(x, -0.5, 0.3).rec)
  })
})
