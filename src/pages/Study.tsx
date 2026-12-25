import { isAnswer } from '../lib/grade'
import { useState } from 'react'
import { Link } from 'react-router-dom'
import { investigate } from '../content/depth'
import { byId, TRACKS } from '../content/curriculum'
import { BOOK, pathById } from '../content/paths'
import { usePlan } from '../lib/plan'
import { dayKey, progress, streakOf, upgrade, type Progress } from '../lib/store'
import { challenge } from '../content/practice'
import Projects from './Projects'
import { Icon } from '../ui/controls'

const labels = ['Recall', 'Reasoning', 'Application']
function stageFor(r: Progress['reviews'][string] | undefined) {
  if (r?.retry !== undefined) return r.retry
  const missing = labels.findIndex((_, i) => !((r?.skills ?? 0) & (1 << i)))
  return missing < 0 ? 2 : missing
}
function Practice({ ids, exam = false }: { ids: string[]; exam?: boolean }) {
  const { p } = usePlan()
  const [stages] = useState(() => ids.map((id, i) => (exam ? 1 + (i % 2) : stageFor(p.reviews[id]))))

  const [i, index] = useState(0),
    [value, input] = useState(''),
    [result, show] = useState<boolean>(),
    [miss, setMiss] = useState<string[]>([])
  const [start] = useState(() => Math.floor(Math.random() * 56))
  const id = ids[i]
  const [seed, setSeed] = useState(() => ((p.reviews[id]?.seed ?? start) + 9) % 56)
  if (!id)
    return (
      <div className="quiz-done" role="status">
        <b>
          {ids.length - miss.length} of {ids.length} correct
        </b>
        {miss.length > 0 && (
          <div className="chips">
            <span className="field-label">Worth another look</span>
            {miss.map((x) => (
              <Link key={x} className="chip" to={'/learn/' + x}>
                {byId[x].title}
              </Link>
            ))}
          </div>
        )}
      </div>
    )
  const stage = stages[i]
  const [question, answer, why] = stage === 0 ? challenge(id, seed) : investigate(id, seed)[stage === 1 ? 1 : 2]
  return (
    <form
      className="quiz"
      onSubmit={(e) => {
        e.preventDefault()
        if (result !== undefined) {
          index(i + 1)
          input('')
          show(undefined)
          setSeed(((p.reviews[ids[i + 1]]?.seed ?? start + i) + 9) % 56)
          return
        }
        if (!value.trim() || !Number.isFinite(Number(value))) return
        const ok = isAnswer(Number(value), answer)
        progress.review(id, ok, seed, stage)
        if (!ok) setMiss([...miss, id])
        show(ok)
      }}
    >
      {ids.length > 1 && (
        <div className="quiz-top">
          <div className="quiz-dots" aria-hidden="true">
            {ids.map((_, k) => (
              <i key={k} className={k < i ? 'past' : k === i ? 'now' : ''} />
            ))}
          </div>
          <span>
            {i + 1} of {ids.length}
          </span>
        </div>
      )}
      <span className="eyebrow">
        {labels[stage]} · {byId[id].title}
      </span>
      <h3 className="quiz-q">{question}</h3>
      <div className="numrow">
        <input
          required
          type="number"
          step="any"
          aria-label="Practice answer"
          placeholder="Round to 3 decimals"
          value={value}
          disabled={result !== undefined}
          onChange={(e) => input(e.target.value)}
        />
        <button className="btn primary">{result === undefined ? 'Check' : i === ids.length - 1 ? 'Finish' : 'Next'}</button>
      </div>
      {result !== undefined && (
        <div className={'feedback ' + (result ? 'ok' : 'no')} role="status">
          <b>{result ? 'Correct.' : 'Not quite.'}</b> The answer is {+answer.toFixed(3)}. {why} <Link to={'/learn/' + id}>Open the lesson</Link>
        </div>
      )}
    </form>
  )
}

function settings(all = true) {
  return JSON.stringify(
    Object.fromEntries(
      Object.keys(localStorage)
        .filter((k) => k.startsWith('lemma:x:') && (all || !k.startsWith('lemma:x:project-')))
        .map((k) => [k, localStorage.getItem(k)]),
    ),
  )
}
export function Journal({ id, lab = false }: { id: string; lab?: boolean }) {
  const { p } = usePlan(),
    r = p.reviews[id]
  const status: [string, string] = r?.level
    ? ['ok', 'Reviewed. Next review ' + new Date(r.due).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })]
    : r
      ? ['due', 'Due for review']
      : p.assisted[id]
        ? ['', 'Practised with feedback']
        : p.done[id]
          ? ['due', 'Complete. First review is ready']
          : ['', 'Not reviewed yet']
  return (
    <div className="studybox journal">
      <div className="box-head">
        <h3>Your notes</h3>
        <span className={'status ' + status[0]}>
          {status[1]}
          {r ? `, ${r.misses} missed` : ''}
        </span>
      </div>
      <textarea
        aria-label="Lesson notes"
        placeholder="What changed when you tried it? Explain why."
        value={p.notes[id] ?? ''}
        onChange={(e) => progress.update({ notes: { ...p.notes, [id]: e.target.value } })}
      />
      {lab && (
        <div className="studyrow">
          <button className="btn" onClick={() => progress.update({ snapshots: { ...p.snapshots, [id]: settings(false) } })}>
            Save lab settings
          </button>
          {p.snapshots[id] && (
            <button
              className="btn ghost"
              onClick={() => {
                if (confirm('Restore all saved instrument settings from this snapshot?')) {
                  restore(p.snapshots[id], false)
                  location.reload()
                }
              }}
            >
              Restore snapshot
            </button>
          )}
          <span className="muted">Saves the slider settings of every lab. Live runs restart.</span>
        </div>
      )}
      <details className="fold">
        <summary>
          Try a fresh problem
          <span className="skills">
            {labels.map((name, i) => (
              <i key={name} className={(r?.skills ?? 0) & (1 << i) ? 'on' : ''}>
                {name}
              </i>
            ))}
          </span>
          <span className="chev">
            <Icon name="chev" size={14} />
          </span>
        </summary>
        <Repeat id={id} />
      </details>
    </div>
  )
}
function parseSettings(raw: string) {
  const entries = Object.entries(JSON.parse(raw))
  for (const [k, v] of entries) if (!k.startsWith('lemma:x:') || typeof v !== 'string' || !JSON.parse(v) || typeof JSON.parse(v) !== 'object') throw Error()
  return entries as [string, string][]
}
function restore(raw: string, all = true) {
  const entries = parseSettings(raw)
  Object.keys(localStorage)
    .filter((k) => k.startsWith('lemma:x:') && (all || !k.startsWith('lemma:x:project-')))
    .forEach((k) => localStorage.removeItem(k))
  for (const [k, v] of entries) if (all || !k.startsWith('lemma:x:project-')) localStorage.setItem(k, v)
}
function Backup({ p }: { p: Progress }) {
  const [message, set] = useState('')
  return (
    <div className="backup">
      <div>
        <b>Backup</b>
        <span>Progress lives in this browser only. Export a file to keep it safe or move it to another device.</span>
      </div>
        <button
          className="btn"
          onClick={() => {
            const a = document.createElement('a')
            a.href = URL.createObjectURL(new Blob([JSON.stringify({ version: 1, p, settings: settings() })], { type: 'application/json' }))
            a.download = 'lemma.json'
            a.click()
            setTimeout(() => URL.revokeObjectURL(a.href), 1000)
          }}
        >
          Export
        </button>
        <label className="btn">
          Import
          <input
            type="file"
            accept=".json"
            onChange={async (e) => {
              const file = e.target.files?.[0]
              e.target.value = ''
              if (!file) return
              try {
                const data = JSON.parse(await file.text()),
                  q: Progress = data.p
                if (
                  data.version !== 1 ||
                  !(q.path === 'custom' || pathById[upgrade(q).path]) ||
                  !Array.isArray(q.bookmarks) ||
                  q.bookmarks.some((id) => !BOOK.includes(id)) ||
                  (q.last && !BOOK.includes(q.last))
                )
                  throw Error()
                for (const obj of [q.notes, q.days, q.reviews, q.snapshots, q.scroll, q.done, q.assisted, q.passed])
                  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) throw Error()
                if (
                  Object.values(q.notes).some((v) => typeof v !== 'string') ||
                  Object.values(q.passed).some((v) => !Array.isArray(v)) ||
                  Object.values(q.reviews).some(
                    (v) =>
                      (v?.retry !== undefined && ![0, 1, 2].includes(v.retry)) ||
                      !Number.isInteger(v?.seed) ||
                      !Number.isFinite(v?.due) ||
                      !Number.isInteger(v?.level),
                  )
                )
                  throw Error()
                for (const obj of [q.days, q.scroll, q.done]) if (Object.values(obj).some((v) => !Number.isFinite(v))) throw Error()
                Object.values(q.snapshots).forEach(parseSettings)
                parseSettings(data.settings)
                if (!confirm('Replace progress, notes and lab settings with this backup?')) return
                const old = settings()
                try {
                  restore(data.settings)
                  localStorage.setItem('lemma:progress:v1', JSON.stringify(upgrade(q)))
                } catch {
                  restore(old)
                  throw Error()
                }
                location.reload()
              } catch {
                set('Could not load this backup. Check the file and available storage.')
              }
            }}
          />
        </label>
      {message && (
        <div className="feedback no" role="alert">
          {message}
        </div>
      )}
    </div>
  )
}
export default function Study() {
  const { p, due, route, title } = usePlan()
  const [session, start] = useState<{ ids: string[]; exam?: boolean }>()
  const [track, select] = useState('path')
  const pool = track === 'path' ? route : BOOK.filter((id) => track === 'all' || byId[id].track === track)
  const covered = (id: string) => p.reviews[id]?.skills === 7
  const records = BOOK.filter((id) => p.notes[id] || p.reviews[id] || p.snapshots[id] || p.done[id])
  const nCovered = pool.filter(covered).length
  const week = [6, 5, 4, 3, 2, 1, 0].map((back) => {
    const d = new Date()
    d.setDate(d.getDate() - back)
    return { k: dayKey(d), n: p.days[dayKey(d)] ?? 0, l: d.toLocaleDateString(undefined, { weekday: 'narrow' }) }
  })
  const day = (t: number) => new Date(t).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })
  return (
    <main className="page study">
      <header className="study-head">
        <h1>Practise</h1>
        <p>Short reviews, spaced out, so what you learn stays learned.</p>
      </header>
      <div className="study-stats">
        <div className={due.length ? 'hot' : ''}>
          <b>{due.length}</b>
          <span>due today</span>
        </div>
        <div>
          <b>{Object.keys(p.done).length}</b>
          <span>lessons complete</span>
        </div>
        <div>
          <b>{BOOK.filter(covered).length}</b>
          <span>fully reviewed</span>
        </div>
      </div>
      <section className="review hero-dark" id="practice-session">
        {session ? (
          <>
            <div className="box-head">
              <span className="eyebrow">{session.exam ? 'Mixed practice' : 'Review'}</span>
              <button className="btn ghost" onClick={() => start(undefined)}>
                End session
              </button>
            </div>
            <Practice exam={session.exam} ids={session.ids} />
          </>
        ) : (
          <div className="review-grid">
            <div>
            <span className="eyebrow">Review today</span>
            <h2>{due.length ? `${due.length} ${due.length === 1 ? 'lesson is' : 'lessons are'} ready to review` : 'Nothing is due. Practise ahead.'}</h2>
            <p>A finished lesson comes back after 1, 3, 7, 14 and then 30 days. Miss a question and it stays due until you get it right.</p>
            <div className="studyrow">
              <button className="btn primary lg" onClick={() => start({ ids: (due.length ? due : route).slice(0, 5) })}>
                {due.length ? 'Review ' + Math.min(5, due.length) + ' now' : 'Practise five'}
              </button>
              <Link viewTransition className="btn ghost" to={`/test/${p.path}`}>
                Take the final test
              </Link>
            </div>
            <div className="ladder" aria-hidden="true">
              {[0, 1, 3, 7, 14, 30].map((d) => (
                <span key={d} style={{ left: Math.sqrt(d / 30) * 100 + '%' }}>
                  <i />
                  {d === 0 ? 'today' : d === 1 ? '1 day' : d === 30 ? '30 days' : d}
                </span>
              ))}
            </div>
            </div>
            <div className="week">
              <span>Last 7 days</span>
              <div className="week-bars" aria-hidden="true">
                {week.map((d) => (
                  <span key={d.k} className={d.n ? 'on' : ''}>
                    <i style={{ height: 8 + 46 * Math.min(1, d.n / p.goal) }} />
                    {d.l}
                  </span>
                ))}
              </div>
              <b>
                {streakOf(p.days)} day streak
              </b>
              <span>
                {p.days[dayKey()] ?? 0} of {p.goal} solved today
              </span>
            </div>
          </div>
        )}
      </section>
      {!session && (
        <section className="studybox">
          <div className="box-head">
            <h2>Mixed practice</h2>
            <span className="muted">
              {nCovered} of {pool.length} lessons fully covered
            </span>
          </div>
          <p>Ten questions with no hints, drawn from the lessons you pick. A lesson is covered once you pass its recall, reasoning and application questions.</p>
          <div className="chips" role="group" aria-label="What to practise">
            <button className="chip" aria-pressed={track === 'path'} onClick={() => select('path')}>
              {title}
            </button>
            <button className="chip" aria-pressed={track === 'all'} onClick={() => select('all')}>
              Everything
            </button>
            {TRACKS.map((t) => (
              <button key={t.id} className="chip" aria-pressed={track === t.id} onClick={() => select(t.id)}>
                {t.title}
              </button>
            ))}
          </div>
          <div className="meter">
            <i style={{ width: (pool.length ? (100 * nCovered) / pool.length : 0) + '%' }} />
          </div>
          <button
            className="btn primary"
            disabled={!pool.length}
            onClick={() => {
              const ids = [...pool]
              for (let i = ids.length - 1; i > 0; i--) {
                const j = Math.floor(Math.random() * (i + 1))
                ;[ids[i], ids[j]] = [ids[j], ids[i]]
              }
              start({ ids: ids.slice(0, 10), exam: true })
              document.getElementById('practice-session')?.scrollIntoView({ block: 'center' })
            }}
          >
            Start {Math.min(10, pool.length)} questions
          </button>
        </section>
      )}
      <Projects />
      <h2 className="study-sec">My record</h2>
      <p className="study-sub">Every lesson you have finished, reviewed or written notes on.</p>
      {records.length ? (
        <div className="studybox records">
          {records.map((id) => (
            <div key={id} className="record">
              <Link className="t" to={'/learn/' + id}>
                {byId[id].title}
              </Link>
              {p.notes[id] && <span className="n">{p.notes[id]}</span>}
              <span className="m">
                {p.snapshots[id] && (
                  <Link className="chip" to={'/lab/' + id}>
                    Saved experiment
                  </Link>
                )}
                {due.includes(id) ? <span className="badge warn">Due today</span> : p.reviews[id] ? 'Next review ' + day(p.reviews[id].due) : 'Notes'}
                {(p.reviews[id]?.misses ?? 0) > 0 && <span>{p.reviews[id].misses} missed</span>}
              </span>
            </div>
          ))}
        </div>
      ) : (
        <div className="empty">Nothing here yet. Finish a lesson and it appears here with its next review date.</div>
      )}
      <Backup p={p} />
    </main>
  )
}

function Repeat({ id }: { id: string }) {
  const [round, next] = useState(0)
  return (
    <>
      <Practice key={round} ids={[id]} />
      <button className="btn ghost" onClick={() => next(round + 1)}>
        New attempt
      </button>
    </>
  )
}
