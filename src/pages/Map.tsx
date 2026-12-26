// The prerequisite map: every lesson by subject. Choose one to see what it needs and what it opens up.
import { useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { TOPICS, TRACKS, byId, unlocks } from '../content/curriculum'
import { hours, routeTo } from '../content/paths'
import { usePlan } from '../lib/plan'
import { Icon } from '../ui/controls'
import { Glyph, StatusGlyph } from '../ui/Status'

export default function MapPage() {
  const { p, route } = usePlan()
  const [sel, setSel] = useState<string>(p.last ?? 'attention')
  const box = useRef<HTMLDivElement>(null)
  const need = useMemo(() => new Set(routeTo([sel]).filter((x) => x !== sel)), [sel])
  const opens = useMemo(() => new Set(unlocks(sel).map((t) => t.id)), [sel])
  const [links, setLinks] = useState<{ d: string; to: 'in' | 'out' }[]>([])
  const t = byId[sel]
  const todo = [...need].filter((id) => !p.done[id] && !p.known[id])

  useLayoutEffect(() => {
    const el = box.current!
    const drawLinks = () => {
      const o = el.getBoundingClientRect()
      const at = (id: string) => {
        const r = el.querySelector(`[data-id="${id}"]`)!.getBoundingClientRect()
        return { l: r.left - o.left, r: r.right - o.left, y: r.top - o.top + r.height / 2 }
      }
      const join = (a: string, b: string) => {
        const A = at(a)
        const B = at(b)
        // Leave from the side that faces the other lesson, and bow a little so a line never lies flat along a row of text.
        const side = B.l >= A.r ? 1 : B.r <= A.l ? -1 : 0
        const x1 = side < 0 ? A.l : A.r
        const x2 = side > 0 ? B.l : B.r
        const k = side ? Math.min(150, Math.abs(x2 - x1) / 2 + 14) : 30
        const bow = side && Math.abs(B.y - A.y) < 30 ? -34 : 0
        return `M${x1.toFixed(1)} ${A.y.toFixed(1)}C${(x1 + (side || 1) * k).toFixed(1)} ${(A.y + bow).toFixed(1)} ${(x2 - (side || -1) * k).toFixed(1)} ${(B.y + bow).toFixed(1)} ${x2.toFixed(1)} ${B.y.toFixed(1)}`
      }
      setLinks([...t.prereqs.map((q) => ({ d: join(q, sel), to: 'in' as const })), ...[...opens].map((q) => ({ d: join(sel, q), to: 'out' as const }))])
    }
    drawLinks()
    const ro = new ResizeObserver(drawLinks)
    ro.observe(el)
    document.fonts?.ready.then(drawLinks)
    return () => ro.disconnect()
  }, [sel, opens, t.prereqs])

  return (
    <main className="page mappage">
      <h1>How it all connects</h1>
      <p className="lead">Choose a lesson. <span className="k-need">Blue</span> lessons are what it needs first. <span className="k-opens">Red</span> ones are what it opens up.</p>
      <ul className="legend" aria-label="What the marks mean">
        <li><Glyph s="ready" /> Not started</li>
        <li><Glyph s="started" /> Started</li>
        <li><Glyph s="done" /> Finished</li>
        <li><Glyph s="known" /> Skipped, already known</li>
      </ul>
      <aside className="mapnote" aria-live="polite">
        <div>
          <b>{t.title}</b>
          <span>{t.summary}</span>
        </div>
        <span>
          {need.size ? `Rests on ${need.size} earlier ${need.size === 1 ? 'lesson' : 'lessons'}` : 'Needs nothing first'}
          {todo.length > 0 && todo.length < need.size ? `, ${todo.length} still to do` : ''}
          {todo.length > 0 ? ` (${hours(todo)})` : ''}. Opens {opens.size || 'no'} more.
        </span>
        <Link viewTransition className="btn primary" to={`/learn/${sel}`}>Open <Icon name="arrow" size={14} /></Link>
      </aside>
      <div className="mapgrid" ref={box}>
        <svg aria-hidden="true">{links.map((l) => <path key={l.d} d={l.d} className={l.to} pathLength={1} />)}</svg>
        <div className="mapcols">
        {TRACKS.map((tr) => (
          <section key={tr.id}>
            <h2>{tr.title}</h2>
            <ul>
              {TOPICS.filter((x) => x.track === tr.id).map((x) => (
                <li key={x.id}>
                  <button
                    data-id={x.id}
                    aria-pressed={x.id === sel}
                    className={x.id === sel ? 'sel' : byId[sel].prereqs.includes(x.id) ? 'need' : need.has(x.id) ? 'deep' : opens.has(x.id) ? 'opens' : route.includes(x.id) ? 'mine' : ''}
                    onClick={() => setSel(x.id)}
                  >
                    <StatusGlyph id={x.id} />
                    {x.title}
                  </button>
                </li>
              ))}
            </ul>
          </section>
        ))}
        </div>
      </div>
    </main>
  )
}
