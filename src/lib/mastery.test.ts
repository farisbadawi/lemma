import { describe, expect, it } from 'vitest'
import { TOPICS } from '../content/curriculum'
import { nextStep, stepsOf, tasksFor } from './mastery'
import { upgrade, type Progress } from './store'

const [a, b] = [TOPICS[0].id, TOPICS[1].id]
const route = [a, b]
const all = { explain: 1, derive: 1, mistake: 1, code: 1 }
const now = 1e12
const review = (level: number, due = now + 1e8) => ({ level, due, misses: 0, seed: 1 })
const p = (x: Partial<Progress>) => upgrade(x)

describe('the road to mastery', () => {
  it('counts the questions, each task and three reviews', () => {
    expect(stepsOf(p({}), a)).toMatchObject({ n: 0, of: 4 + tasksFor(a).length, mastered: false })
    const full = stepsOf(p({ done: { [a]: 1 }, mastery: { [a]: all }, reviews: { [a]: review(5) } }), a)
    expect(full.n).toBe(full.of)
    expect(full.mastered).toBe(true)
    expect(stepsOf(p({ done: { [a]: 1 }, mastery: { [a]: all }, reviews: { [a]: review(2) } }), a).mastered).toBe(false)
  })
  it('always names one next step, in the right order', () => {
    expect(nextStep(p({}), route, [], now)).toMatchObject({ kind: 'learn', to: `/learn/${a}`, go: 'Start the first lesson' })
    expect(nextStep(p({ done: { [a]: 1 } }), route, [a], now)).toMatchObject({ kind: 'review', ids: [a] })
    expect(nextStep(p({ done: { [a]: 1 }, reviews: { [a]: review(1) } }), route, [], now)).toMatchObject({ kind: 'task', to: `/learn/${a}?do=explain` })
    expect(nextStep(p({ done: { [a]: 1 }, mastery: { [a]: all } }), route, [], now)).toMatchObject({ kind: 'learn', to: `/learn/${b}` })
    const done = { done: { [a]: 1, [b]: 1 }, mastery: { [a]: all, [b]: all }, reviews: { [a]: review(3), [b]: review(2) } }
    expect(nextStep(p(done), route, [], now).kind).toBe('test')
    const passed = { ...done, exams: { start: { score: 11, of: 12, at: 1 } } }
    expect(nextStep(p(passed), route, [], now).kind).toBe('wait')
    expect(nextStep(p({ ...passed, reviews: { [a]: review(3), [b]: review(3) } }), route, [], now).kind).toBe('done')
  })
  it('leaves out lessons you skipped', () => expect(nextStep(p({ known: { [a]: true } }), route, [], now).to).toBe(`/learn/${b}`))
})
