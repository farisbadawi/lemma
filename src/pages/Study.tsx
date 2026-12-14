import { useState } from 'react'
import { Link } from 'react-router-dom'
import { investigate } from '../content/depth'
import { byId, TRACKS, CORE_PATH, READY_ORDER } from '../content/curriculum'
import { progress, useProgress, type Progress } from '../lib/store'
import { challenge } from '../content/practice'
import Projects from './Projects'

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
export function Plan() {
  const { due, p, next } = usePlan()
  return (
    <div className="studybox">
      <div className="studyrow">
        <span className="eyebrow">Learning path</span>
        <select aria-label="Learning path" value={p.path} onChange={(e) => progress.update({ path: e.target.value, last: undefined })}>
          {Object.entries(paths).map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
        <Link className="btn" to="/study">
          Study · {due.length} due
        </Link>
      </div>
      {next && <Link to={'/learn/' + next}>Next on your path · {byId[next].title}</Link>}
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
      <div role="status">
        <b>
          Session complete · {ids.length - miss.length}/{ids.length} correct
        </b>
        {placement && (
          <p>
            Suggested path · {paths[miss.length ? 'found' : 'core']}{' '}
            <button className="btn" onClick={() => progress.update({ path: miss.length ? 'found' : 'core', last: undefined })}>
              Use path
            </button>
          </p>
        )}
        {miss.length > 0 && (
          <p>
            Revisit{' '}
            {miss.map((x) => (
              <Link key={x} to={'/learn/' + x}>
                {byId[x].title} ·{' '}
              </Link>
            ))}
          </p>
        )}
      </div>
    )
  const stage = stages[i]
  const [question, answer, why] = stage === 0 ? challenge(id, seed) : investigate(id, seed)[stage === 1 ? 1 : 2]
  return (
    <form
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
      <span className="eyebrow">
        {i + 1} / {ids.length} · {labels[stage]} · {byId[id].title}
      </span>
      <h3>{question}</h3>
      <div className="studyrow">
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
        <p role="status">
          <b>
            {result ? 'Correct' : 'Try this approach'} · {+answer.toFixed(3)}
          </b>{' '}
          {why} <Link to={'/learn/' + id}>Read lesson</Link>
        </p>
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
  return (
    <div className="studybox">
      <span className="eyebrow">Learning record</span>
      <div>
        {r?.level
          ? 'Independent review passed · next ' + new Date(r.due).toLocaleDateString()
          : r
            ? 'Review again'
            : p.assisted[id]
              ? 'Practiced with feedback'
              : p.done[id]
                ? 'Complete · independent review pending'
                : 'Independent practice'}
        {r && ' · ' + r.misses + ' missed'}
      </div>
      <textarea
        aria-label="Lesson notes"
        placeholder="What changed when you tried it? Explain why…"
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
              className="btn"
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
          <small>Captures persistent settings across labs. Live runs restart.</small>
        </div>
      )}
      <details>
        <summary>Try a fresh problem</summary>
        <p>{labels.map((name, i) => ((r?.skills ?? 0) & (1 << i) ? '✓ ' : '○ ') + name).join(' · ')}</p>
        <Repeat id={id} />
      </details>
      <a href={url} target="_blank" rel="noreferrer">
        Further reading · {title} ↗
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
    <div className="studybox">
      <span className="eyebrow">Local backup</span>
      <div className="studyrow">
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
          Export progress
        </button>
        <label>
          Import backup{' '}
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
      </div>
      {message}
    </div>
  )
}
export default function Study() {
  const { p, due, order } = usePlan()
  const [session, start] = useState<{ ids: string[]; placement?: boolean; exam?: boolean }>()
  const [track, select] = useState('all')
  const pool = order.filter((id) => track === 'all' || byId[id].track === track)
  const covered = (id: string) => p.reviews[id]?.skills === 7
  return (
    <main className="page study">
      <h1>Study</h1>
      <Plan />
      <div className="studybox">
        <h2 id="practice-session">{session?.exam ? 'Mixed practice' : 'Review today'}</h2>
        <p>
          Completed lessons enter review immediately. Correct answers return after 1, 3, 7, 14 and then 30 days. Missed questions stay due. Each due problem
          solved counts toward your daily goal.
        </p>
        {session ? (
          <>
            <Practice exam={session.exam} ids={session.ids} placement={session.placement} />
            <button className="btn ghost" onClick={() => start(undefined)}>
              Close session
            </button>
          </>
        ) : (
          <div className="studyrow">
            <button className="btn primary" onClick={() => start({ ids: (due.length ? due : order).slice(0, 5) })}>
              {due.length ? 'Review ' + Math.min(5, due.length) : 'Practice five'}
            </button>
            <button className="btn" onClick={() => start({ ids: ['functions', 'graphs', 'notation', 'explog'], placement: true })}>
              Check my starting point
            </button>
          </div>
        )}
      </div>
      {!session && (
        <div className="studybox">
          <h2>Mixed practice</h2>
          <p>
            Try reasoning and application questions without hints. Each result updates your review schedule. Finish all three question types to cover a
            lesson.
          </p>
          <div className="studyrow">
            <select aria-label="Practice track" value={track} onChange={(e) => select(e.target.value)}>
              <option value="all">All tracks</option>
              {TRACKS.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.title}
                </option>
              ))}
            </select>
            <button
              className="btn primary"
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
              Start mixed set · {Math.min(10, pool.length)}
            </button>
          </div>
          <p>
            {pool.filter(covered).length} / {pool.length} lessons with all three types passed
          </p>
          <div className="meter">
            <i style={{ width: (100 * pool.filter(covered).length) / pool.length + '%' }} />
          </div>
        </div>
      )}
      <Projects />
      <h2>My record</h2>
      {order
        .filter((id) => p.notes[id] || p.reviews[id] || p.snapshots[id] || p.done[id])
        .map((id) => (
          <div key={id} className="studybox">
            <Link to={'/learn/' + id}>{byId[id].title}</Link>
            {p.notes[id]}
            {p.snapshots[id] && <Link to={'/lab/' + id}>Saved experiment</Link>}
            <small>
              {due.includes(id) ? 'Due today' : p.reviews[id] ? 'Review ' + new Date(p.reviews[id].due).toLocaleDateString() : 'Notes'} ·{' '}
              {p.reviews[id]?.misses ?? 0} review misses
            </small>
          </div>
        ))}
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
