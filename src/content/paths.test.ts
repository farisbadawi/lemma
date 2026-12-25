import { describe, expect, it } from 'vitest'
import { TOPICS, byId } from './curriculum'
import { BOOK, PATHS, hours, nextAfter, routeFor, routeTo } from './paths'

describe('learning paths', () => {
  it('puts every prerequisite before the lesson that needs it, once', () => {
    for (const p of PATHS) {
      const r = routeFor(p.id)
      expect(new Set(r).size, p.id).toBe(r.length)
      for (const g of p.goals) expect(r, p.id).toContain(g)
      if (p.exact) continue
      r.forEach((id, i) => byId[id].prereqs.forEach((q) => expect(r.indexOf(q), `${p.id}: ${q} before ${id}`).toBeLessThan(i)))
      expect(r.every((id) => r.includes(id))).toBe(true)
    }
  })
  it('covers the whole book exactly', () => expect([...BOOK].sort()).toEqual(TOPICS.map((t) => t.id).sort()))
  it('leads somewhere sensible', () => {
    expect(nextAfter('attention', BOOK, () => false)).toBe('transformer')
    expect(nextAfter('attention', routeFor('start'), () => false)).toBe('transformer')
    expect(nextAfter('vectors', routeFor('quick'), () => false)).toBe('derivatives')
    expect(nextAfter(undefined, routeFor('start'), () => false)).toBe('notation')
    expect(nextAfter('lm', routeFor('lm'), () => true)).toBeUndefined()
  })
  it('builds a custom path from chosen goals', () => expect(routeTo(['eigen'])).toEqual(expect.arrayContaining(['notation', 'vectors', 'matrices', 'systems', 'eigen'])))
  it('prints route sizes', () => console.log(PATHS.map((p) => `${p.id} ${routeFor(p.id).length} ${hours(routeFor(p.id))}`).join(' | ')))
})
