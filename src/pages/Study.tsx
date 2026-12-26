import { isAnswer } from '../lib/grade'
import { useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { investigate } from '../content/depth'
import { byId, TRACKS } from '../content/curriculum'
import { BOOK, pathById } from '../content/paths'
import { usePlan } from '../lib/plan'
import { dayKey, progress, streakOf, upgrade, type Progress } from '../lib/store'
import { challenge } from '../content/practice'
import Projects from './Projects'
import { TASKS, nextStep, stepsOf } from '../lib/mastery'
import { Block, type Shape } from '../ui/Block'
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
          placeholder="Your answer, to 3 decimals"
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
        ? ['', 'Practised with help']
        : p.done[id]
          ? ['due', 'Finished. The first review is ready']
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
/** The lessons of a path laid out as squares of land. Each rises with every step you finish. */
function Ground({ ids, p }: { ids: string[]; p: Progress }) {
  const nav = useNavigate()
  const [on, setOn] = useState<string>()
  const cols = Math.ceil(Math.sqrt(ids.length))
  const rows = Math.ceil(ids.length / cols)
  const shares = ids.map((id) => ((s) => s.n / s.of)(stepsOf(p, id)))
  // Lessons run left to right, starting at the back. The gaps between them are drawn as paths.
  const cell = (x: number, y: number): [number, number, number] => {
    const [u, v] = [((x + 1) / 2) * cols, ((1 - y) / 2) * rows]
    const [c, w] = [Math.min(cols - 1, Math.floor(u)), Math.min(rows - 1, Math.floor(v))]
    return [w * cols + c, Math.abs(u - c - 0.5), Math.abs(v - w - 0.5)]
  }
  const shape = useMemo<Shape>(
    () => ({
      key: ids.join() + shares.join(),
      what: 'Your path as land. Each square is a lesson, and its height is how close you are to mastering it.',
      yaw: 0.5,
      tilt: 0.78,
      f: (x, y) => {
        const [k, dx, dy] = cell(x, y)
        return k < ids.length && dx < 0.44 && dy < 0.44 ? 0.07 + 0.93 * shares[k] : 0
      },
    }),
    [ids.join(), shares.join()], // eslint-disable-line react-hooks/exhaustive-deps
  )
  const s = on ? stepsOf(p, on) : undefined
  return (
    <div className="ground">
      <Block shape={shape} onPoint={(at) => setOn(at ? ids[cell(...at)[0]] : undefined)} onChoose={(at) => ((id) => id && nav(`/learn/${id}`, { viewTransition: true }))(ids[cell(...at)[0]])} />
      <p>{on && s ? <><b>{byId[on].title}.</b> {s.mastered ? 'Mastered.' : `${s.n} of ${s.of} steps to mastery.`} Click to open it.</> : 'Each square is a lesson on your path. It rises with every step you finish, and the pale peaks are mastered.'}</p>
    </div>
  )
}

/** Every lesson on the path against every step it takes to master it. */
function Road({ ids, p }: { ids: string[]; p: Progress }) {
  const [all, setAll] = useState(false)
  const first = Math.max(0, ids.findIndex((id) => !stepsOf(p, id).mastered) - 2)
  const shown = all || ids.length <= 12 ? ids : ids.slice(first, first + 10)
  const day = (t: number) => new Date(t).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })
  const Mark = ({ ok, to, name }: { ok: boolean; to: string; name: string }) => (
    <Link viewTransition to={to} className={'mark-ok' + (ok ? ' ok' : '')} aria-label={`${name}: ${ok ? 'done' : 'not done'}`} title={`${name}: ${ok ? 'done' : 'not done'}`}>
      {ok && <Icon name="check" size={12} />}
    </Link>
  )
  return (
    <div className="road">
      <table>
        <thead>
          <tr>
            <th scope="col">Lesson</th>
            <th scope="col">Answer its questions</th>
            {(['explain', 'derive', 'mistake', 'code'] as const).map((t) => <th scope="col" key={t}>{TASKS[t].name}</th>)}
            <th scope="col">Three reviews</th>
          </tr>
        </thead>
        <tbody>
          {shown.map((id) => {
            const s = stepsOf(p, id)
            const r = p.reviews[id]
            return (
              <tr key={id} className={s.mastered ? 'all' : ''}>
                <th scope="row"><Link viewTransition to={`/learn/${id}`}>{byId[id].title}</Link></th>
                <td data-l="Questions"><Mark ok={s.learned} to={`/learn/${id}`} name="Its questions" /></td>
                {(['explain', 'derive', 'mistake', 'code'] as const).map((t) => (
                  <td key={t} data-l={TASKS[t].name}>{s.tasks.includes(t) ? <Mark ok={s.passed.includes(t)} to={`/learn/${id}?do=${t}`} name={TASKS[t].name} /> : <span className="none" title="This lesson has no code task">none</span>}</td>
                ))}
                <td data-l="Reviews">
                  <span className="pips" aria-label={`${s.reviews} of 3 reviews`}>{[0, 1, 2].map((k) => <i key={k} className={k < s.reviews ? 'ok' : ''} />)}</span>
                  <small>{r && r.due > Date.now() ? (s.reviews >= 3 ? 'kept fresh' : day(r.due)) : s.learned || r ? 'ready now' : ''}</small>
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
      {ids.length > shown.length && <button className="btn" onClick={() => setAll(true)}>Show all {ids.length} lessons</button>}
    </div>
  )
}

export default function Study() {
  const { p, due, route, title } = usePlan()
  const [session, start] = useState<{ ids: string[]; exam?: boolean }>()
  const [track, select] = useState('path')
  const pool = track === 'path' ? route : BOOK.filter((id) => track === 'all' || byId[id].track === track)
  const covered = (id: string) => p.reviews[id]?.skills === 7
  const records = BOOK.filter((id) => p.notes[id] || p.snapshots[id])
  const nCovered = pool.filter(covered).length
  const mine = route.filter((id) => !p.known[id])
  const step = nextStep(p, route, due)
  const other = step.kind === 'review' || step.kind === 'task' ? nextStep({ ...p, mastery: Object.fromEntries(BOOK.map((id) => [id, { explain: 1, derive: 1, mistake: 1, code: 1 }])) }, route, []) : undefined
  const mastered = mine.filter((id) => stepsOf(p, id).mastered).length
  const streak = streakOf(p.days)
  return (
    <main className="page study">
      <section className="study-top" id="practice-session">
        {session ? (
          <div className="session">
            <div className="box-head">
              <h1>{session.exam ? 'Mixed practice' : 'Review'}</h1>
              <button className="btn" onClick={() => start(undefined)}>
                Leave
              </button>
            </div>
            <Practice exam={session.exam} ids={session.ids} />
          </div>
        ) : (
          <div className="todo">
            <h1>Practise</h1>
            <p className="todo-k">Do this next</p>
            <h2>{step.title}</h2>
            <p>{step.why}</p>
            <div className="studyrow">
              {step.ids ? (
                <button className="btn primary lg" onClick={() => start({ ids: step.ids! })}>{step.go}</button>
              ) : (
                <Link viewTransition className="btn primary lg" to={step.to!}>{step.go}</Link>
              )}
              {step.kind === 'learn' && !Object.keys(p.done).length && <Link viewTransition className="btn lg" to="/start">Change my path</Link>}
              {other?.to && other.kind === 'learn' && <Link viewTransition className="btn lg" to={other.to}>{step.kind === 'review' ? 'Read a new lesson instead' : 'Skip to the next lesson'}</Link>}
            </div>
          </div>
        )}
        <Ground ids={mine.length ? mine : route} p={p} />
      </section>
      <dl className="tally">
        <div><dt>Finished</dt><dd>{mine.filter((id) => p.done[id]).length} of {mine.length} lessons</dd></div>
        <div><dt>Mastered</dt><dd>{mastered} of {mine.length} lessons</dd></div>
        <div><dt>Reviews ready</dt><dd>{due.length || 'None'}</dd></div>
        <div><dt>Answered today</dt><dd>{p.days[dayKey()] ?? 0} of {p.goal} questions</dd></div>
        <div><dt>In a row</dt><dd>{streak} {streak === 1 ? 'day' : 'days'}</dd></div>
      </dl>

      <section>
        <h2 className="study-sec">Your road to mastery</h2>
        <p className="study-sub">
          A lesson is mastered when its whole row is filled in. The first review is ready as soon as you finish the lesson, the second a day later, and the third three days after that. A wrong answer in a review starts the count again, because it means the lesson has begun to fade. Your path is <Link viewTransition to="/start">{title}</Link>; when every row is full, take the <Link viewTransition to={`/test/${p.path}`}>final test</Link>.
        </p>
        <Road ids={mine.length ? mine : route} p={p} />
      </section>
      {!session && (
        <section className="studybox">
          <div className="box-head">
            <h2>Mixed practice</h2>
            <span className="muted">
              {nCovered} of {pool.length} lessons covered
            </span>
          </div>
          <p>Ten questions with no hints, in random order, from the lessons you pick. Mixing subjects is harder than one at a time, and you remember more. A lesson counts as covered once you have answered all three kinds of question on it: recall, reasoning and application.</p>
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
      {records.length > 0 && (
        <>
          <h2 className="study-sec">Your notes</h2>
          <p className="study-sub">What you wrote in the notes box at the end of a lesson, and experiments you saved.</p>
          <div className="records">
            {records.map((id) => (
              <div key={id} className="record">
                <Link className="t" to={'/learn/' + id}>
                  {byId[id].title}
                </Link>
                {p.notes[id] && <span className="n">{p.notes[id]}</span>}
                {p.snapshots[id] && (
                  <Link className="chip m" to={'/lab/' + id}>
                    Open the saved experiment
                  </Link>
                )}
              </div>
            ))}
          </div>
        </>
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
