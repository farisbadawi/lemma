import { describe, expect, it } from 'vitest'
import { TRACKS } from './curriculum'
import { GAMES, KINDS, gameById, gameOfDay, plainWord } from './games'
import { GLOSSARY } from './glossary'

describe('quizzes', () => {
  it('have unique ids, a real subject and every kind of game', () => {
    expect(new Set(GAMES.map((g) => g.id)).size).toBe(GAMES.length)
    for (const g of GAMES) expect(TRACKS.some((t) => t.id === g.track), g.id).toBe(true)
    expect(new Set(GAMES.map((g) => g.kind)).size).toBe(Object.keys(KINDS).length)
  })
  it('are written without dashes or doubled spaces', () => {
    for (const g of GAMES) expect(JSON.stringify(g), g.id).not.toMatch(/[–—]| {2}/)
  })
  it('are well formed', () => {
    for (const g of GAMES) {
      if (g.kind === 'name') {
        const said = g.items.flatMap((i) => [...new Set(i.slice(1).map(plainWord))])
        expect(new Set(said).size, `${g.id}: two clues accept the same answer`).toBe(said.length)
        for (const [clue, answer] of g.items) expect(plainWord(clue).split(' '), `${g.id}: “${clue}” gives itself away`).not.toContain(plainWord(answer))
      }
      if (g.kind === 'groups') {
        expect(g.groups.map((x) => x[1].length), g.id).toEqual([4, 4, 4, 4])
        expect(new Set(g.groups.flatMap((x) => x[1])).size, g.id).toBe(16)
      }
      if (g.kind === 'order') expect(new Set(g.items.map((x) => x[0])).size, g.id).toBe(g.items.length)
      if (g.kind === 'truth') expect(new Set(g.items.map((x) => x[1])).size, `${g.id}: needs both true and false`).toBe(2)
      if (g.kind === 'guess') for (const [q, a, , min, max] of g.items) expect(a > min && a < max && min > 0, q).toBe(true)
      if (g.kind === 'decode') {
        expect(g.text.match(/\[[^\]]+\]/g), g.id).toHaveLength(g.items.length)
        for (const o of g.items) expect(new Set(o).size, g.id).toBeGreaterThan(2)
      }
      if (g.kind === 'fix') for (const s of g.steps) expect(s.options.filter((o) => o[1]), s.see).toHaveLength(1)
      if (g.kind === 'match') for (const id of g.ids) expect(GLOSSARY.some((x) => x.id === id), id).toBe(true)
    }
  })
  it('exist wherever a lesson asks for one', () => {
    const files = import.meta.glob<string>('../lessons/*.tsx', { query: '?raw', import: 'default', eager: true })
    const used = Object.entries(files).flatMap(([f, src]) => [...src.matchAll(/\n {4}game: '([^']+)'/g)].map((m) => [f, m[1]]))
    expect(used.length).toBe(22)
    for (const [f, id] of used) expect(gameById[id], `${f} asks for ${id}`).toBeTruthy()
  })
  it('offer one a day', () => {
    expect(GAMES).toContain(gameOfDay('2026-01-01'))
  })
})
