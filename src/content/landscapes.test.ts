import { describe, expect, it } from 'vitest'
import { CODE } from './code'
import { LOWEST, SCAPES, hills, race } from './landscapes'
import { PATHS } from './paths'
import { CODED } from '../lib/mastery'

const grid = Array.from({ length: 81 }, (_, i) => -1 + i / 40)
const at = (id: string) => grid.flatMap((y) => grid.map((x) => ({ x, y, z: SCAPES[id].f(x, y) })))

describe('landscapes', () => {
  it('has one for every path, finite everywhere and never flat', () => {
    for (const id of [...PATHS.map((p) => p.id), 'custom']) {
      const z = at(id).map((q) => q.z)
      expect(z.every(Number.isFinite), id).toBe(true)
      expect(Math.max(...z) - Math.min(...z), id).toBeGreaterThan(0.1)
    }
  })
  it('keeps each caption true', () => {
    // A trained network: sure of yes somewhere, sure of no somewhere.
    const net = at('start').map((q) => q.z)
    expect(Math.max(...net)).toBeGreaterThan(0.9)
    expect(Math.min(...net)).toBeLessThan(0.1)
    // The best line is inside the block, not on its edge.
    const best = at('quick').reduce((a, b) => (b.z < a.z ? b : a))
    expect(Math.max(Math.abs(best.x), Math.abs(best.y))).toBeLessThan(0.95)
    // Waves get longer from front to back: count how often each edge crosses its middle.
    const turns = (y: number) => Array.from({ length: 2000 }, (_, i) => SCAPES.lm.f(-1 + i / 1000, y) > 0.5).filter((v, i, a) => i && v !== a[i - 1]).length
    expect(turns(-1)).toBeGreaterThan(turns(-0.4))
    expect(turns(-0.4)).toBeGreaterThan(turns(0.5))
    // The two measurements rise together.
    const d = at('data')
    const sum = (f: (q: (typeof d)[0]) => number) => d.reduce((s, q) => s + q.z * f(q), 0)
    const n = sum(() => 1)
    expect(sum((q) => q.x * q.y) / n - (sum((q) => q.x) / n) * (sum((q) => q.y) / n)).toBeGreaterThan(0.02)
    // A saddle: flat at the centre, up one way and down the other.
    expect(SCAPES.maths.f(0.3, 0)).toBeGreaterThan(SCAPES.maths.f(0, 0))
    expect(SCAPES.maths.f(0, 0.3)).toBeLessThan(SCAPES.maths.f(0, 0))
  })
  it('lets all three methods find the deepest valley at the settings the page opens with', () => {
    const { runs, end } = race([4.55, 0.62], 0.05, ['gd', 'momentum', 'adam'])
    for (const { path, out } of runs) {
      expect(out).toBe(false)
      const [x, y] = path[Math.min(end, path.length - 1)]
      expect(hills(x, y) - LOWEST).toBeLessThan(0.03)
    }
  })
})
describe('code tasks', () => it('are counted for exactly the lessons that have one', () => expect([...CODED].sort()).toEqual(Object.keys(CODE).sort())))
