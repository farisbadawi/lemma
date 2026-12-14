import { useState } from 'react'
import { Link } from 'react-router-dom'
import { investigate } from '../content/depth'
import { byId, TRACKS, CORE_PATH, READY_ORDER } from '../content/curriculum'
import { DAILY_GOAL, dayKey, progress, streakOf, useProgress, type Progress } from '../lib/store'
import { challenge } from '../content/practice'
import Projects from './Projects'
import { Icon, Seg } from '../ui/controls'

const short: Record<string, string> = { found: 'Foundations first', core: 'Core ML maths', lm: 'Transformers' }
const paths: Record<string, string> = { found: 'Rebuild foundations', core: 'Refresh ML maths', lm: 'Understand transformers' }
export function usePlan() {
  const p = useProgress((p) => p)
  const order: string[] = []
  function visit(id: string) {
    if (order.includes(id)) return
    byId[id].prereqs.forEach(visit)
    order.push(id)
  }
  if (p.path === 'core') order.push(...CORE_PATH)
  if (p.path === 'lm') visit('lm')
  if (p.path === 'found') ['notation', 'functions', 'graphs', 'explog'].forEach(visit)
  READY_ORDER.forEach(visit)
  const due = order
    .filter((id) => (p.done[id] || p.reviews[id]) && (p.reviews[id]?.due ?? 0) <= Date.now())
    .sort((a, b) => (p.reviews[b]?.misses ?? 0) - (p.reviews[a]?.misses ?? 0))
  return { order, due, next: order.find((id) => !p.done[id]), p }
}
export function Plan({ home = false }: { home?: boolean }) {
  const { due, p, next } = usePlan()
  return (
    <div className={'plan' + (home ? ' home' : '')}>
      <div className="plan-path">
        <span className="plan-label">Your path</span>
        <Seg bare value={p.path} label="Learning path" options={Object.entries(short).map(([v, l]) => ({ v, l }))} onChange={(path) => progress.update({ path, last: undefined })} />
      </div>
      {next && (
        <Link viewTransition className="plan-next" to={'/learn/' + next}>
          <span>Next on your path</span>
          <b>{byId[next].title}</b>
          <Icon name="arrow" size={16} />
        </Link>
      )}
      {home && (
        <Link viewTransition className={'btn' + (due.length ? ' primary' : '')} to="/study">
          {due.length ? `Review ${due.length} due` : 'Open study'}
        </Link>
      )}
    </div>
  )
}

const labels = ['Recall', 'Reasoning', 'Application']
function stageFor(r: Progress['reviews'][string] | undefined) {
  if (r?.retry !== undefined) return r.retry
  const missing = labels.findIndex((_, i) => !((r?.skills ?? 0) & (1 << i)))
  return missing < 0 ? 2 : missing
}
function Practice({ ids, placement = false, exam = false }: { ids: string[]; placement?: boolean; exam?: boolean }) {
  const { p } = usePlan()
  const [stages] = useState(() => ids.map((id, i) => (placement ? 0 : exam ? 1 + (i % 2) : stageFor(p.reviews[id]))))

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
        {placement && (
          <div className="studyrow">
            <span className="muted">Suggested path: {paths[miss.length ? 'found' : 'core']}</span>
            <button className="btn" onClick={() => progress.update({ path: miss.length ? 'found' : 'core', last: undefined })}>
              Use this path
            </button>
          </div>
        )}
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
        const ok = Math.abs(Number(value) - answer) < 0.00051
        if (!placement) progress.review(id, ok, seed, stage)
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

const books: Record<string, string[]> = {
  found: ['Dive into Deep Learning · Preliminaries', 'https://d2l.ai/chapter_preliminaries/index.html'],
  prob: ['OpenIntro Statistics · Probability and inference', 'https://www.openintro.org/book/os/'],
  ml: ['An Introduction to Statistical Learning · Models and resampling', 'https://www.statlearning.com/'],
  fairness: ['Fairness and Machine Learning', 'https://fairmlbook.org/'],
  explain: ['Interpretable Machine Learning', 'https://christophm.github.io/interpretable-ml-book/'],
  rl: ['Dive into Deep Learning · Reinforcement learning', 'https://d2l.ai/chapter_reinforcement-learning/index.html'],
  arch: ['Dive into Deep Learning · Network architectures', 'https://d2l.ai/'],
  gen: ['Dive into Deep Learning · Generative models', 'https://d2l.ai/'],
}
const chapters: Record<string, string> = { linalg: '2', calc: '4', opt: '8', info: '3', dl: '6', num: '4' }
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
  const track = byId[id].track
  const [title, url] = books[id] ?? books[track] ?? ['Deep Learning · Chapter ' + chapters[track], 'https://www.deeplearningbook.org/']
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
      <a className="readmore" href={url} target="_blank" rel="noreferrer">
        <div>
          <span>Further reading</span>
          <b>{title}</b>
        </div>
        <Icon name="arrow" size={16} />
      </a>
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
                  !Object.hasOwn(paths, q.path) ||
                  !Array.isArray(q.bookmarks) ||
                  q.bookmarks.some((id) => !READY_ORDER.includes(id)) ||
                  (q.last && !READY_ORDER.includes(q.last))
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
                  localStorage.setItem('lemma:progress:v1', JSON.stringify(q))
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
  const { p, due, order } = usePlan()
  const [session, start] = useState<{ ids: string[]; placement?: boolean; exam?: boolean }>()
  const [track, select] = useState('all')
  const pool = order.filter((id) => track === 'all' || byId[id].track === track)
  const covered = (id: string) => p.reviews[id]?.skills === 7
  const records = order.filter((id) => p.notes[id] || p.reviews[id] || p.snapshots[id] || p.done[id])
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
        <h1>Study</h1>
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
          <b>{order.filter(covered).length}</b>
          <span>fully reviewed</span>
        </div>
      </div>
      <Plan />
      <section className="review hero-dark" id="practice-session">
        {session ? (
          <>
            <div className="box-head">
              <span className="eyebrow">{session.placement ? 'Starting point' : session.exam ? 'Mixed practice' : 'Review'}</span>
              <button className="btn ghost" onClick={() => start(undefined)}>
                End session
              </button>
            </div>
            <Practice exam={session.exam} ids={session.ids} placement={session.placement} />
          </>
        ) : (
          <div className="review-grid">
            <div>
            <span className="eyebrow">Review today</span>
            <h2>{due.length ? `${due.length} ${due.length === 1 ? 'lesson is' : 'lessons are'} ready to review` : 'Nothing is due. Practise ahead.'}</h2>
            <p>A finished lesson comes back after 1, 3, 7, 14 and then 30 days. Miss a question and it stays due until you get it right.</p>
            <div className="studyrow">
              <button className="btn primary lg" onClick={() => start({ ids: (due.length ? due : order).slice(0, 5) })}>
                {due.length ? 'Review ' + Math.min(5, due.length) + ' now' : 'Practise five'}
              </button>
              <button className="btn ghost" onClick={() => start({ ids: ['functions', 'graphs', 'notation', 'explog'], placement: true })}>
                Check my starting point
              </button>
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
                    <i style={{ height: 8 + 46 * Math.min(1, d.n / DAILY_GOAL) }} />
                    {d.l}
                  </span>
                ))}
              </div>
              <b>
                {streakOf(p.days)} day streak
              </b>
              <span>
                {p.days[dayKey()] ?? 0} of {DAILY_GOAL} solved today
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
          <p>Ten questions with no hints, drawn from the track you pick. A lesson is covered once you pass its recall, reasoning and application questions.</p>
          <div className="chips" role="group" aria-label="Practice track">
            <button className="chip" aria-pressed={track === 'all'} onClick={() => select('all')}>
              All tracks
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
