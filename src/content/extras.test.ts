import { expect, it } from 'vitest'
import checks from './extras.checks.json'
import extras from './extras.json'
import { SURFACES, initOpt, optStep, type OptKind } from '../math/optim'
import { gradProfile } from '../math/resnet'
import { gdRun, makeSplit } from '../math/regularization'
import { WORLDS } from '../math/rl'
import { concentration } from '../math/knn'
import { TOPICS } from './curriculum'

const { log, log2, log10, exp, sqrt, tanh, sin, cos, atan, PI: pi, E: e } = Math
const env = { log, log2, log10, exp, sqrt, tanh, sin, cos, atan, pi, e, abs: Math.abs, max: Math.max, min: Math.min, round: Math.round, ln: log }

it('every lesson has an idea, an answer, a worked mistake and at least one source', () => {
  for (const { id } of TOPICS) {
    const x = (extras as Record<string, { idea: string; answer: string; points: string[]; mistake: { lines: string[]; wrong: number }; sources: { url: string }[] }>)[id]
    expect(x, id).toBeTruthy()
    expect(x.idea && x.answer, id).toBeTruthy()
    expect(x.points.length, id).toBeGreaterThan(1)
    expect(x.mistake.lines[x.mistake.wrong], id).toBeTruthy()
    expect(x.sources.every((s) => s.url.startsWith('http')) && x.sources.length, id).toBeTruthy()
  }
})

it('every number in the worked mistakes recomputes', () => {
  let n = 0
  for (const [id, rows] of Object.entries(checks as unknown as Record<string, [string, number][]>))
    for (const [src, want] of rows) {
      const got = new Function(...Object.keys(env), `return ${src}`)(...Object.values(env)) as number
      expect(Math.abs(got - want), `${id}: ${src} = ${got}, text says ${want}`).toBeLessThanOrEqual(2e-3 * Math.max(1, Math.abs(want)))
      n++
    }
  expect(n).toBeGreaterThan(200)
})

// Figures quoted in the text, recomputed with the same code and default settings that draw the figure.
const near = (got: number, said: number, share = 0.1) => expect(Math.abs(got - said) / said, `${got} against ${said} in the text`).toBeLessThanOrEqual(share)

it('gradient descent: step counts in the narrow valley', () => {
  const s = SURFACES.find((x) => x.id === 'ravine')!
  const steps = (kind: OptKind, lr: number) => {
    let st = initOpt(s.start), k = 0
    while (s.f(st.x) > 0.01 && k++ < 5000) st = optStep(st, s.grad(st.x), { kind, lr })
    return k
  }
  near(steps('gd', 0.01), 290, 0.05)
  near(steps('momentum', 0.01), 50)
  expect(steps('momentum', 0.18)).toBeGreaterThan(steps('gd', 0.18))
})

it('resnet: gradient growth through 30 layers', () => {
  near(gradProfile(30, 'relu', 1, 'residual').rel[0], 1.8, 0.05)
  near(gradProfile(30, 'relu', 1, 'plain').rel[0], 2.6e-5, 0.05)
  near(gradProfile(30, 'relu', 4, 'residual').rel[0], 180)
  near(Math.log10(gradProfile(30, 'relu', 4, 'plain').rel[0]), 14, 0.05)
})

it('regularization: the default early-stopping run', () => {
  const { train, val } = makeSplit(10)
  const r = gdRun(train, val, 9, 0.1, 6000)
  near(r.val.indexOf(Math.min(...r.val)), 2000, 0.15)
})

it('gridworld: the classic world has 18 tiles with a choice, so about 69 billion policies', () => {
  const tiles = WORLDS.classic.rows.join('').replace(/[#GP]/g, '').length
  expect(tiles).toBe(18)
  near(4 ** tiles, 69e9, 0.01)
})

it('nearest neighbours: one fixed query gives a spread near sqrt(1.2 / d)', () => {
  const runs = [1, 2, 3, 4, 5, 6].map((seed) => concentration(400, 2000, seed).spread)
  near(runs.reduce((t, v) => t + v, 0) / 6, Math.sqrt(1.2 / 400), 0.04)
})
