// Choosing a path: the list on one side, and a block of land that reshapes into the maths of whichever path you point at.
import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { SCAPES } from '../content/landscapes'
import { PATHS, hours, routeFor } from '../content/paths'
import { progress, useProgress } from '../lib/store'
import { Icon } from './controls'
import { REDUCED } from './motion'
import { Block, type Shape } from './Block'

const CUSTOM = { id: 'custom', title: 'Build your own', goal: 'Tick the topics you care about. Everything they depend on is added for you.' }

/** Heights scaled to run from 0 to 1, so every block is the same size. */
const shapes = new Map<string, Shape>()
function shapeOf(id: string): Shape {
  if (!shapes.has(id)) {
    const { f, ...rest } = SCAPES[id]
    let [lo, hi] = [Infinity, -Infinity]
    for (let i = 0; i <= 60; i++) for (let j = 0; j <= 60; j++) {
      const v = f(-1 + i / 30, -1 + j / 30)
      ;[lo, hi] = [Math.min(lo, v), Math.max(hi, v)]
    }
    shapes.set(id, { key: id, ...rest, f: (x, y) => Math.max(0, Math.min(1.08, (f(x, y) - lo) / (hi - lo))) })
  }
  return shapes.get(id)!
}

export function Destinations() {
  const p = useProgress((x) => x)
  const nav = useNavigate()
  const list = useRef<HTMLUListElement>(null)
  const [id, setId] = useState(p.set ? p.path : 'start')
  const touched = useRef(false)
  const all = [...PATHS, CUSTOM]
  const path = all.find((x) => x.id === id) ?? all[0]
  const pick = (x: string) => {
    touched.current = true
    setId(x)
  }
  // Until someone points at a path, show a few of them. On a phone, whichever row is under the block is the one shown.
  useEffect(() => {
    const small = matchMedia('(max-width: 899px)').matches
    if (small) {
      const io = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && setId((e.target as HTMLElement).dataset.id!)), { rootMargin: '-54% 0px -38% 0px' })
      list.current!.querySelectorAll('li').forEach((li) => io.observe(li))
      return () => io.disconnect()
    }
    if (REDUCED) return
    let seen = false
    const io = new IntersectionObserver(([e]) => (seen = e.isIntersecting), { threshold: 0.35 })
    io.observe(list.current!)
    const t = setInterval(() => seen && !touched.current && !document.hidden && setId((v) => PATHS[(PATHS.findIndex((x) => x.id === v) + 1) % PATHS.length].id), 4200)
    return () => (io.disconnect(), clearInterval(t))
  }, [])
  const choose = (x: string) => {
    if (x === 'custom') return nav('/start?own=1', { viewTransition: true })
    progress.update({ path: x, set: true, last: undefined })
    nav('/start', { viewTransition: true })
  }
  const route = path.id === 'custom' ? [] : routeFor(path.id)
  return (
    <section className="dest">
      <header>
        <h2>Where do you want to end up?</h2>
        <p>Pick a destination. Lemma puts every lesson you need on the way in order, and leaves out the rest. You can switch at any time and keep your progress.</p>
      </header>
      <div className="dest-stage">
        <Block shape={shapeOf(path.id)} />
        <p className="dest-what">{SCAPES[path.id].what}</p>
      </div>
      <ul ref={list}>
        {all.map((x) => {
          const r = x.id === 'custom' ? [] : routeFor(x.id)
          const n = r.filter((l) => p.done[l]).length
          return (
            <li key={x.id} data-id={x.id}>
              <button aria-current={x.id === path.id ? 'true' : undefined} onPointerEnter={(e) => e.pointerType === 'mouse' && pick(x.id)} onFocus={() => pick(x.id)} onClick={() => choose(x.id)}>
                <b>{x.title}</b>
                <span>{p.set && p.path === x.id ? 'Your path' : n ? `${n} of ${r.length} done` : r.length ? `${r.length} lessons` : 'Any length'}</span>
              </button>
            </li>
          )
        })}
      </ul>
      <div className="dest-go">
        <p>{path.goal}</p>
        <button className="btn primary lg" onClick={() => choose(path.id)}>
          {path.id === 'custom' ? 'Choose topics' : 'Take this path'}
          <span className="ico"><Icon name="arrow" size={14} /></span>
        </button>
        {route.length > 0 && <span>{route.length} lessons, about {hours(route)}</span>}
      </div>
    </section>
  )
}
