import { Journal } from "./Study"
import { Suspense, lazy, type ComponentType } from 'react'
import { Link, useParams } from 'react-router-dom'
import { LESSONS } from '../lessons'
import { LABS } from '../content/curriculum'
import { Icon } from '../ui/controls'
import { LessonCtx } from '../ui/lesson'
import { Thumb } from '../ui/thumbs'

const cache: Record<string, ComponentType> = {}
export const labComp = (id: string) => (cache[id] ??= lazy(() => LESSONS[id]().then((m) => ({ default: m.Lab }))))

export function LabIndex() {
  return (
    <main className="page">
      <div className="section-head" style={{ marginTop: 56 }}>
        <h2 style={{ fontSize: 40 }}>Lab</h2>
        <p>Every instrument from the lessons, full width, with no text in the way. Settings persist between visits.</p>
      </div>
      <div className="lab-grid">
        {LABS.map((l) => (
          <Link viewTransition key={l.id} to={`/lab/${l.id}`} className="spot">
            <span className="thumb">
              <Thumb id={l.id} />
            </span>
            <span className="t">{l.title}</span>
            <span className="d">{l.desc}</span>
          </Link>
        ))}
      </div>
    </main>
  )
}

export function Lab() {
  const { id = '' } = useParams()
  const meta = LABS.find((l) => l.id === id)
  if (!meta) return <main className="page"><div className="empty-state" style={{ marginTop: 56 }}>Unknown instrument. <Link viewTransition to="/lab">Back to the Lab</Link>.</div></main>
  const C = labComp(id)
  return (
    <main className="page" style={{ maxWidth: 1320 }}>
      <div className="section-head" style={{ marginTop: 36, flexWrap: 'wrap' }}>
        <Link viewTransition to="/lab" className="btn ghost">
          <Icon name="back" size={14} /> Lab
        </Link>
        <h2>{meta.title}</h2>
        <p>{meta.desc}</p>
        <Link viewTransition to={`/learn/${id}`} className="btn right">
          Read the lesson <Icon name="arrow" size={14} />
        </Link>
      </div>
      <LessonCtx.Provider value={{ id: 'lab' }}>
        <Suspense fallback={<div className="empty-state">Loading instrument…</div>}>
          <C />
        </Suspense>
      </LessonCtx.Provider>
      <Journal id={id} lab/>
    </main>
  )
}
