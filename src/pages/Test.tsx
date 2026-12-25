// The final test of a path: twelve questions across its lessons, half calculation, half finding the mistake. No hints.
import { isAnswer } from '../lib/grade'
import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { byId } from '../content/curriculum'
import { investigate } from '../content/depth'
import { EXTRAS, loadExtras } from '../content/extras'
import { hours, pathById, routeFor } from '../content/paths'
import { progress, useProgress } from '../lib/store'
import { Icon } from '../ui/controls'
import { Mistake } from '../ui/Mastery'
import { celebrate, chime } from '../ui/motion'

const N = 12
const PASS = 10
type Item = { id: string; kind: 'number' | 'mistake'; seed: number }

function draw(route: string[]): Item[] {
  const n = Math.min(N, route.length * 2)
  // Spread evenly along the path, starting at a random offset, so every part of it is examined.
  const shift = Math.random()
  return Array.from({ length: n }, (_, i) => ({ id: route[Math.floor(((i + shift) / n) * route.length) % route.length], kind: i % 2 ? 'mistake' : 'number', seed: Math.floor(Math.random() * 56) }))
}

export default function Test() {
  const { path = 'start' } = useParams()
  const p = useProgress((x) => x)
  const route = routeFor(path, p.custom)
  const title = path === 'custom' ? 'Your own path' : (pathById[path] ?? pathById.start).title
  const [ready, setReady] = useState(false)
  const [items, setItems] = useState<Item[]>([])
  const [marks, setMarks] = useState<boolean[]>([])
  const [answered, setAnswered] = useState<boolean | null>(null)
  const [v, setV] = useState('')
  useEffect(() => void loadExtras().then(() => setReady(true)), [])
  const i = marks.length
  const item = items[i]
  const best = p.exams[path]
  const need = Math.ceil((items.length * PASS) / N)
  const finish = () => {
    const all = [...marks, !!answered]
    setMarks(all)
    setAnswered(null)
    setV('')
    if (all.length === items.length) {
      const score = all.filter(Boolean).length
      progress.exam(path, score, all.length)
      if (score >= need) (celebrate(), chime('done'))
    }
  }
  const begin = () => (setItems(draw(route)), setMarks([]), setAnswered(null), setV(''))
  if (!items.length)
    return (
      <main className="page test">
        <h1>Final test</h1>
        <p className="lead">{title}: {route.length} lessons, {hours(route)}.</p>
        <p>Twelve questions drawn from the whole path. Half ask you to work something out. Half show a short argument with one wrong line, and you get one try at finding it. There are no hints. You pass with 10.</p>
        {best && <p>Your best so far: <b>{best.score} of {best.of}</b>, on {new Date(best.at).toLocaleDateString(undefined, { day: 'numeric', month: 'long' })}.</p>}
        <div className="studyrow">
          <button className="btn primary lg" disabled={!ready} onClick={begin}>Begin</button>
          <Link viewTransition className="btn lg" to="/start">Back to the path</Link>
        </div>
      </main>
    )
  if (!item) {
    const score = marks.filter(Boolean).length
    const missed = [...new Set(items.filter((_, k) => !marks[k]).map((x) => x.id))]
    return (
      <main className="page test">
        <h1>{score} of {items.length}</h1>
        <p className="lead">{score >= need ? `Passed. You can use what is in “${title}”, not just recognize it.` : `Not yet. You need ${need}. The lessons below are where the marks went.`}</p>
        {missed.length > 0 && (
          <ul className="lessons">
            {missed.map((id) => (
              <li key={id}><Link viewTransition to={`/learn/${id}`}><Icon name="arrow" size={13} />{byId[id].title}</Link></li>
            ))}
          </ul>
        )}
        <div className="studyrow">
          <button className="btn primary lg" onClick={begin}>Take a fresh test</button>
          <Link viewTransition className="btn lg" to="/start">Back to the path</Link>
        </div>
      </main>
    )
  }
  const extra = EXTRAS[item.id]
  const [question, answer, why] = investigate(item.id, item.seed)[2]
  return (
    <main className="page test">
      <div className="quiz-top">
        <div className="quiz-dots" aria-hidden="true">{items.map((_, k) => <i key={k} className={k < i ? 'past' : k === i ? 'now' : ''} />)}</div>
        <span>{i + 1} of {items.length}</span>
      </div>
      <p className="fineprint">{byId[item.id].title}</p>
      {item.kind === 'number' || !extra ? (
        <form
          className="quiz"
          key={i}
          onSubmit={(e) => {
            e.preventDefault()
            if (answered === null && v.trim() && Number.isFinite(Number(v))) setAnswered(isAnswer(Number(v), answer))
          }}
        >
          <h2 className="quiz-q">{question}</h2>
          <div className="numrow">
            <input type="number" step="any" aria-label="Your answer" placeholder="To 3 decimals" value={v} disabled={answered !== null} onChange={(e) => setV(e.target.value)} />
            {answered === null && <button className="btn primary">Answer</button>}
            {answered === null && <button type="button" className="btn ghost" onClick={() => setAnswered(false)}>I don’t know</button>}
          </div>
          {answered !== null && (
            <div className={'feedback ' + (answered ? 'ok' : 'no')} role="status"><b>{answered ? 'Correct. ' : 'Not quite. '}</b>The answer is {+answer.toFixed(3)}. {why}</div>
          )}
        </form>
      ) : (
        <div key={i}>
          <h2 className="quiz-q">One line is wrong. Which one?</h2>
          <Mistake data={extra.mistake} tries={1} onPass={() => setAnswered(true)} onFail={() => setAnswered(false)} />
        </div>
      )}
      {answered !== null && <button className="btn primary lg" onClick={finish} autoFocus>{i + 1 === items.length ? 'See your result' : 'Next question'}</button>}
    </main>
  )
}
