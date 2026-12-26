// Choose a destination, a level, and skip what you already know.
import { isAnswer } from '../lib/grade'
import { useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { TOPICS, TRACKS, byId } from '../content/curriculum'
import { investigate } from '../content/depth'
import { PATHS, hours, routeTo } from '../content/paths'
import { usePlan } from '../lib/plan'
import { progress } from '../lib/store'
import { Icon } from '../ui/controls'
import { LevelPicker } from '../ui/Settings'
import { StatusGlyph } from '../ui/Status'

export default function Start() {
  const { p, route, title, next, left } = usePlan()
  const [q] = useSearchParams()
  const [own, setOwn] = useState(q.get('own') === '1' || p.path === 'custom')
  const choose = (path: string) => (setOwn(path === 'custom'), progress.update({ path, set: true, last: undefined }))
  return (
    <main className="page start">
      <h1>Choose your path</h1>
      <p className="lead">You can change any of this later in Settings, the sliders icon at the top of every page. Your progress always stays.</p>

      <section>
        <h2>Where do you want to end up?</h2>
        <div className="pick" role="radiogroup" aria-label="Path">
          {PATHS.map((x) => (
            <button key={x.id} role="radio" aria-checked={!own && p.path === x.id} onClick={() => choose(x.id)}>
              <b>{x.title}</b>
              <span>{x.goal}</span>
            </button>
          ))}
          <button role="radio" aria-checked={own} onClick={() => (setOwn(true), p.custom.length && choose('custom'))}>
            <b>Build your own</b>
            <span>Tick the topics you care about. Prerequisites are added for you.</span>
          </button>
        </div>
        {own && <Builder />}
      </section>

      <section>
        <h2>How deep do you want to go?</h2>
        <LevelPicker />
      </section>

      <section>
        <h2>Skip what you already know <small>optional</small></h2>
        <Check key={p.path + p.custom.join()} route={route} />
      </section>

      <section>
        <h2>How you get to mastery</h2>
        <ol className="how">
          <li><b>Read and move things.</b> Every lesson explains one idea with figures you can drag. Guess what will happen before you try it.</li>
          <li><b>Answer its questions.</b> They sit between the paragraphs. When all are right, the lesson is finished.</li>
          <li><b>Do its tasks.</b> Explain the idea in your own words, rebuild the derivation, and find the mistake in a worked argument. Some lessons also have you write the code.</li>
          <li><b>Review it three times.</b> Right after the lesson, a day later, and three days after that. Get all three right and the lesson is mastered.</li>
        </ol>
        <p>You never have to keep track. The <Link viewTransition to="/study">Practise page</Link> always shows the one thing to do next.</p>
      </section>

      <section>
        <h2>Your route: {title}</h2>
        <p>
          {route.length} lessons, about {hours(route)}. {left.length < route.length && `${left.length} left. `}Untick a lesson to skip it. A skipped lesson is never counted as finished.
        </p>
        <ol className="routelist">
          {route.map((id) => (
            <li key={id} className={p.known[id] ? 'off' : ''}>
              <label>
                <input type="checkbox" checked={!p.known[id]} onChange={() => progress.know([id], !p.known[id])} aria-label={`Include ${byId[id].title}`} />
              </label>
              <Link viewTransition to={`/learn/${id}`}>{byId[id].title}</Link>
              <StatusGlyph id={id} />
            </li>
          ))}
        </ol>
        <div className="studyrow">
          {next && (
            <Link viewTransition className="btn primary lg" to={`/learn/${next}`} onClick={() => progress.update({ set: true })}>
              Start: {byId[next].title}
              <span className="ico"><Icon name="arrow" size={14} /></span>
            </Link>
          )}
          <Link viewTransition className="btn lg" to={`/test/${p.path}`}>Take the final test</Link>
        </div>
      </section>
    </main>
  )
}

function Builder() {
  const { p } = usePlan()
  const need = useMemo(() => routeTo(p.custom), [p.custom])
  const toggle = (id: string) => {
    const custom = p.custom.includes(id) ? p.custom.filter((x) => x !== id) : [...p.custom, id]
    progress.update({ custom, path: custom.length ? 'custom' : 'start', set: true, last: undefined })
  }
  return (
    <div className="builder">
      <p role="status">{p.custom.length ? `${p.custom.length} chosen, ${need.length - p.custom.length} prerequisites added: ${need.length} lessons, ${hours(need)}.` : 'Tick at least one topic.'}</p>
      {TRACKS.map((tr) => (
        <fieldset key={tr.id}>
          <legend>{tr.title}</legend>
          {TOPICS.filter((t) => t.track === tr.id).map((t) => {
            const on = p.custom.includes(t.id)
            const auto = !on && need.includes(t.id)
            return (
              <label key={t.id} className={on ? 'on' : auto ? 'auto' : ''}>
                <input type="checkbox" checked={on} onChange={() => toggle(t.id)} />
                {t.title}
                {auto && <small>added</small>}
              </label>
            )
          })}
        </fieldset>
      ))}
    </div>
  )
}

const MAX = 10
/** Finds your starting point: each answer settles a lesson and everything beneath or above it on the path. */
function Check({ route }: { route: string[] }) {
  const { p } = usePlan()
  const pre = useMemo(() => Object.fromEntries(route.map((id) => [id, new Set(routeTo([id]).filter((x) => x !== id && route.includes(x)))])), [route])
  const [on, setOn] = useState(false)
  const [knows, setKnows] = useState<Record<string, boolean>>({})
  const [asked, setAsked] = useState<string[]>([])
  const [v, setV] = useState('')
  const [seed] = useState(() => Math.floor(Math.random() * 56))
  const open = route.filter((id) => knows[id] === undefined && !p.done[id] && !p.known[id])
  // Ask about the lesson that splits what is still unknown most evenly.
  const below = (id: string) => open.filter((x) => pre[id].has(x)).length + 1
  const above = (id: string) => open.filter((x) => pre[x].has(id)).length + 1
  const ask = asked.length < MAX ? [...open].sort((a, b) => Math.min(below(b), above(b)) - Math.min(below(a), above(a)))[0] : undefined
  const settle = (right: boolean) => {
    if (!ask) return
    const n = { ...knows }
    for (const id of route) if (n[id] === undefined && (id === ask || (right ? pre[ask].has(id) : pre[id].has(ask)))) n[id] = right
    setKnows(n)
    setAsked([...asked, ask])
    setV('')
  }
  const known = route.filter((id) => knows[id] && !p.known[id])
  if (!on)
    return (
      <>
        <p>Up to {MAX} questions, about five minutes. Each one is chosen from your last answer, so you will not be asked about everything.</p>
        <button className="btn" onClick={() => (setOn(true), setKnows({}), setAsked([]))}>Find my starting point</button>
      </>
    )
  if (ask) {
    const [question, answer] = investigate(ask, seed)[2]
    return (
      <form
        className="quiz"
        onSubmit={(e) => {
          e.preventDefault()
          if (v.trim() && Number.isFinite(Number(v))) settle(isAnswer(Number(v), answer))
        }}
      >
        <span className="fineprint">Question {asked.length + 1} of at most {MAX} · {byId[ask].title}</span>
        <h3 className="quiz-q">{question}</h3>
        <div className="numrow">
          <input key={ask} autoFocus={asked.length > 0} type="number" step="any" aria-label="Your answer" placeholder="To 3 decimals" value={v} onChange={(e) => setV(e.target.value)} />
          <button className="btn primary">Next</button>
          <button type="button" className="btn ghost" onClick={() => settle(false)}>I don’t know this</button>
        </div>
      </form>
    )
  }
  return (
    <div role="status">
      <p>
        {known.length
          ? `From ${asked.length} answers, you probably know ${known.length} of these lessons already. This is an estimate, so put back anything you are unsure about.`
          : `From ${asked.length} answers, starting at the beginning looks right.`}
      </p>
      <div className="studyrow">
        {known.length > 0 && <button className="btn primary" onClick={() => progress.know(known)}>Skip {known.length === 1 ? 'that lesson' : `those ${known.length} lessons`}</button>}
        <button className="btn ghost" onClick={() => setOn(false)}>Close</button>
      </div>
    </div>
  )
}
