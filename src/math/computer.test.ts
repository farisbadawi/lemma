// The numbers quoted in the computer, software and AI literacy lessons. If one of these changes, the prose must change too.
import { describe, expect, it } from 'vitest'
import * as C from './computer'

describe('inside the computer', () => {
  it('adds and reads binary', () => {
    for (let n = 0; n < 256; n++) expect(C.fromBits(C.bitsOf(n))).toBe(n)
    for (let a = 0; a < 16; a++)
      for (let b = 0; b < 16; b++) {
        const r = C.addBits(C.bitsOf(a, 4), C.bitsOf(b, 4))
        expect(C.fromBits([r.out, ...r.sum])).toBe(a + b)
      }
  })
  it('can build every table in the circuit quiz, and none is solved at the start', () => {
    const all = C.KIT.flatMap((a) => C.KIT.flatMap((b) => C.KIT.map((c) => C.circuit([a, b, c]).join(''))))
    for (const [name, want] of C.TABLES) {
      expect(all, name).toContain(want.join(''))
      expect(C.circuit(C.FRESH), name).not.toEqual(want)
    }
  })
  it('multiplies by repeated adding', () => {
    const run = (a: number, b: number) => {
      let s = C.boot([a, b, 0])
      while (!s.done && s.ticks < 1000) s = C.tick(s, C.PROGRAMS.mul)
      return s
    }
    expect([run(6, 7).mem[2], run(6, 7).ran, run(6, 7).ticks]).toEqual([42, 26, 104])
    expect([run(5, 3).mem[2], run(5, 3).ran]).toEqual([15, 14])
  })
  it('reads a table faster by rows than by columns', () => {
    const t = (by: 'row' | 'col', lines: number) => C.walkTime(C.walk(8, lines, by))
    expect([t('row', 4), t('col', 4), t('col', 8)]).toEqual([1080, 6400, 1080])
  })
  it('gives the GPU the win until about 4% of the work must be in order', () => {
    const t = (k: 'cpu' | 'gpu', s: number) => C.jobTime(1024, s, C.CHIPS[k].workers, C.CHIPS[k].speed)
    expect([t('cpu', 0), t('gpu', 0)]).toEqual([32, 2])
    expect(t('gpu', 0.03)).toBeLessThan(t('cpu', 0.03))
    expect(t('gpu', 0.05)).toBeCloseTo(53.1, 1)
    expect(t('cpu', 0.05)).toBeCloseTo(43.2, 1)
  })
  it('sizes and times a large model', () => {
    expect([C.modelGB(70, 16), C.modelGB(70, 4)]).toEqual([140, 35])
    expect(C.trainOps(70e9, 1.4e12) / 1e23).toBeCloseTo(5.88, 2)
  })
})

describe('software', () => {
  it('compiles with the usual order of operations', () => {
    const run = (s: string) => C.runCode(C.compile(s)).at(-1)
    expect(C.compile('2+3*4')).toHaveLength(5)
    expect([run('2+3*4'), run('(2+3)*4'), run('10-4-3'), run('100/(7-2)+1')]).toEqual([[14], [20], [3], [21]])
    expect(() => C.compile('2+*3')).toThrow()
  })
  it('shares one core between three programs', () => {
    const of = (slice: number) => {
      const t = C.schedule([12, 6, 40], slice)
      return [t.at(-1)!.to, t.filter((x) => x.who < 0).reduce((s, x) => s + x.to - x.from, 0), t.find((x) => x.who === 2)!.from]
    }
    expect([of(1).slice(0, 2), of(4), of(40)]).toEqual([[87, 29], [65, 7, 10], [60, 2, 20]])
  })
  it('halves', () => {
    expect([C.worstHalving(64), C.worstHalving(1e9)]).toEqual([7, 30])
    expect(C.roundTrip(5600)).toBe(56)
  })
})

describe('AI literacy', () => {
  it('learns a better spam rule than any cut-off on links', () => {
    const best = Math.min(...Array.from({ length: 101 }, (_, i) => C.slips((m) => m.links > i / 10)))
    expect([C.MAIL.length, best]).toEqual([44, 14])
    expect([0, 5, 20, 40].map((k) => C.slips((m) => C.says(C.learnRule(k), m)))).toEqual([29, 1, 0, 0])
  })
  it('glues t and h first and keeps every letter', () => {
    const m = C.learnMerges(C.CORPUS, 72)
    expect(m[0]).toEqual(['t', 'h'])
    expect(m).toHaveLength(72)
    for (const text of ['the unhappy reader', ' the cat is reading', 'zebra!']) expect(C.tokenize(text, m).join('')).toBe(text)
    expect(C.tokenize(' the cat is reading', m)).toEqual([' the', ' cat', ' is', ' rea', 'd', 'ing'])
  })
  it('makes the model bluff less as wrong answers cost more', () => {
    const of = (fine: number) => {
      const e = C.exam(fine)
      return [e.filter((x) => x.said && x.right).length, e.filter((x) => x.said && !x.right).length]
    }
    expect([of(0), of(1), of(3)]).toEqual([[41, 59], [32, 18], [20, 5]])
  })
  it('can be trained to prefer the confident wrong reply', () => {
    const odds = C.replyOdds(2, [-1, 0, 0, 1, -1], 2)
    expect(odds.reduce((a, b) => a + b)).toBeCloseTo(1)
    expect(odds[3]).toBeCloseTo(0.66, 2)
  })
  it('narrows 96 replies to one', () => {
    const left = (told: boolean[]) => C.allReplies().filter((r) => C.fits(r, told)).length
    expect([left([false, false, false, false]), left([true, true, false, false]), left([true, true, true, true])]).toEqual([96, 6, 1])
  })
  it('finds the page about late books by meaning and not by words', () => {
    const q = 'What is the fine for an overdue novel?'
    expect(C.search(q, false)[0].score).toBe(0)
    expect(C.DOCS[C.search(q, true)[0].i].t).toBe('Late returns')
    expect(C.search('Where can I park?', true)[0].score).toBe(0)
  })
  it('multiplies small errors over a long job', () => {
    expect(C.chain(0.95, 20, false)).toBeCloseTo(0.358, 3)
    expect(C.chain(0.95, 20, true)).toBeCloseTo(0.951, 3)
    expect(C.agentRuns(0.95, 20, false).filter((x) => !x)).toHaveLength(37)
  })
  it('lets the weaker model win a short test more than one time in three', () => {
    expect(C.margin(0.8, 100)).toBeCloseTo(0.078, 3)
    expect(C.upsets(0.82, 0.8, 100)).toBeGreaterThan(1 / 3)
    expect(C.upsets(0.82, 0.8, 5000)).toBeLessThan(0.02)
  })
  it('spends most of a reply on writing it', () => {
    const r = C.reply({ km: 5600, prompt: 1000, answer: 300, billions: 70, chips: 2 })
    expect([r.net, Math.round(r.read), +(r.write / 1000).toFixed(1)]).toEqual([56, 175, 3.1])
  })
})
