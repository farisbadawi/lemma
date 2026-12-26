import katex from 'katex'
import { describe, expect, it } from 'vitest'
import checks from './plain.checks.json'
import raw from './plain.json'
import type { Plain } from './plain'

const plain = raw as unknown as Record<string, Plain>
const ids = Object.keys(import.meta.glob('../lessons/*.meta.ts')).map((f) => f.split('/').pop()!.replace('.meta.ts', ''))
const macros = { '\\R': '\\mathbb{R}', '\\E': '\\mathbb{E}', '\\vx': '\\mathbf{x}' }

describe('the plain-words opening of every lesson', () => {
  it('exists for all lessons and nothing else', () => expect(Object.keys(plain).sort()).toEqual([...ids].sort()))

  it.each(ids)('%s is complete, readable and typesets', (id) => {
    const p = plain[id]
    expect(p.say.length).toBe(2)
    expect(p.key.length).toBeGreaterThanOrEqual(4)
    expect(new Set(p.key.map((k) => k[0])).size).toBe(p.key.length)
    const prose = [...p.say, p.eg, p.eq[1], ...p.key.flatMap((k) => k.slice(1)), ...p.words.flat()]
    for (const s of prose) {
      expect(s).not.toMatch(/[\u2013\u2014]| -- /)
      expect(s.split('$').length % 2, s).toBe(1)
    }
    // Short sentences: at most 32 words each, with every formula counted as one word.
    for (const s of p.say) for (const line of s.replace(/\$[^$]+\$/g, 'x').split(/(?<=[.?!:])["”]?\s+/)) expect(line.split(/\s+/).length, line).toBeLessThanOrEqual(32)
    const maths = [p.eq[0], ...p.key.map((k) => k[0]), ...prose.flatMap((s) => s.split('$').filter((_, i) => i % 2))]
    for (const m of maths) expect(() => katex.renderToString(m, { throwOnError: true, strict: false, macros: { ...macros } }), m).not.toThrow()
  })

  it('has arithmetic that comes out right', () => {
    for (const [id, list] of Object.entries(checks as Record<string, string[]>)) for (const c of list) expect(new Function(`return ${c}`)(), `${id}: ${c}`).toBe(true)
  })
})
