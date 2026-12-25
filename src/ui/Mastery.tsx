// The mastery tasks at the end of every lesson: explain it, rebuild the derivation, find the mistake, write the code.
import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { CODE } from '../content/code'
import { byId } from '../content/curriculum'
import { EXTRAS, loadExtras, type Extra } from '../content/extras'
import { MASTERY_REVIEWS, derivations, masteryOf, progress, useProgress, type Task } from '../lib/store'
import { CodeLab } from './CodeLab'
import { Icon } from './controls'
import { chime } from './motion'
import { proofRows } from './Proof'
import { Rich, tex } from './Tex'

export const tasksFor = (id: string): Task[] => (CODE[id] ? ['explain', 'derive', 'mistake', 'code'] : ['explain', 'derive', 'mistake'])

export function useExtra(id: string): Extra | undefined {
  const [, force] = useState(0)
  useEffect(() => void loadExtras().then(() => force(1)), [])
  return EXTRAS[id]
}

const mix = <T,>(a: T[]) => a.map((v) => [Math.random(), v] as const).sort((x, y) => x[0] - y[0]).map((x) => x[1])

/* ---------- 1. Explain it ---------- */
function Explain({ extra, onPass }: { extra: Extra; onPass: () => void }) {
  const [text, setText] = useState('')
  const [open, setOpen] = useState(false)
  const [ticks, setTicks] = useState<boolean[]>([false, false, false])
  const words = text.trim().split(/\s+/).filter(Boolean).length
  return (
    <div>
      <p>Answer the question this lesson opened with, from memory, as if to a friend. Then compare.</p>
      <textarea aria-label="Your explanation" placeholder="In my own words…" value={text} disabled={open} onChange={(e) => setText(e.target.value)} />
      {!open ? (
        <div className="studyrow">
          <button className="btn primary" disabled={words < 15} onClick={() => setOpen(true)}>
            Compare with a model answer
          </button>
          <span className="fineprint">{words < 15 ? `${words} of 15 words` : 'Ready'}</span>
        </div>
      ) : (
        <>
          <blockquote className="model"><Rich>{extra.answer}</Rich></blockquote>
          <fieldset className="ticks">
            <legend>Tick what your answer covered. You are the judge here, so be strict.</legend>
            {extra.points.map((pt, i) => (
              <label key={pt}>
                <input
                  type="checkbox"
                  checked={ticks[i]}
                  onChange={() => {
                    const next = ticks.map((t, k) => (k === i ? !t : t))
                    setTicks(next)
                    if (next.every(Boolean)) onPass()
                  }}
                />
                <span><Rich>{pt}</Rich></span>
              </label>
            ))}
          </fieldset>
          <button className="btn ghost" onClick={() => (setOpen(false), setTicks([false, false, false]), setText(''))}>
            <Icon name="reset" size={13} /> Try again from a blank page
          </button>
        </>
      )}
    </div>
  )
}

/* ---------- 2. Rebuild the derivation ---------- */
function Derive({ id, onPass }: { id: string; onPass: () => void }) {
  const { rows, own } = useMemo(() => {
    const all = (derivations[id] ?? []).filter((r) => r.length >= 3).sort((a, b) => b.length - a.length)
    return all.length ? { rows: all[0] as [string, ReactNode][], own: true } : { rows: proofRows(id) as [string, ReactNode][], own: false }
  }, [id])
  const [n, setN] = useState(1)
  const [misses, setMisses] = useState(0)
  const [wrong, setWrong] = useState<number[]>([])
  const [round, setRound] = useState(0)
  const options = useMemo(() => {
    if (n >= rows.length) return []
    const others = mix(rows.map((_, i) => i).filter((i) => i > n)).concat(mix(rows.map((_, i) => i).filter((i) => i > 0 && i < n)))
    return mix([n, ...others.slice(0, 2)])
  }, [n, rows, round])
  const finished = n >= rows.length
  const pick = (i: number) => {
    if (i !== n) return setMisses(misses + 1), setWrong([...wrong, i])
    setWrong([])
    setN(n + 1)
    if (n + 1 === rows.length && misses <= 1) onPass()
  }
  return (
    <div>
      <p>{own ? 'The first line is given. Choose the line that comes next, until the result falls out.' : 'This lesson has no long derivation of its own, so here is the key one from its subject. Choose the line that comes next.'} One slip is allowed.</p>
      <ol className="rebuild">
        {rows.slice(0, n).map(([eq, why], i) => (
          <li key={i}>
            <div className="eq" dangerouslySetInnerHTML={{ __html: tex(eq) }} />
            {i > 0 && <div className="why">{why}</div>}
          </li>
        ))}
      </ol>
      {!finished ? (
        <div className="nextline" role="group" aria-label="Which line comes next?">
          <b>Which line comes next?</b>
          {options.map((i) => (
            <button key={i} className={'line' + (wrong.includes(i) ? ' wrong' : '')} disabled={wrong.includes(i)} onClick={() => pick(i)}>
              <span dangerouslySetInnerHTML={{ __html: tex(rows[i][0]) }} />
            </button>
          ))}
          {wrong.length > 0 && <p className="fineprint" role="status">Not yet. That line needs something you have not shown so far, or repeats what you already have.</p>}
        </div>
      ) : (
        <div className={'feedback ' + (misses <= 1 ? 'ok' : 'no')} role="status">
          <b>{misses === 0 ? 'Rebuilt without a slip. ' : misses === 1 ? 'Rebuilt, with one slip. ' : `Rebuilt, with ${misses} slips. `}</b>
          {misses <= 1 ? 'Now try writing it on paper with nothing in front of you.' : 'Read the reasons once more, then try again. One slip is allowed.'}{' '}
          <button className="btn ghost" onClick={() => (setN(1), setMisses(0), setWrong([]), setRound(round + 1))}>
            <Icon name="reset" size={13} /> Go again
          </button>
        </div>
      )}
    </div>
  )
}

/* ---------- 3. Find the mistake ---------- */
export function Mistake({ data, onPass, onFail, tries = 2 }: { data: Extra['mistake']; onPass: () => void; onFail?: () => void; tries?: number }) {
  const [picked, setPicked] = useState<number[]>([])
  const found = picked.includes(data.wrong)
  const over = found || picked.length >= tries
  const pick = (i: number) => {
    if (over || picked.includes(i)) return
    const next = [...picked, i]
    setPicked(next)
    if (i === data.wrong) onPass()
    else if (next.length >= tries) onFail?.()
  }
  return (
    <div>
      <p><Rich>{data.setup}</Rich></p>
      <ol className="argument">
        {data.lines.map((l, i) => {
          const s = over && i === data.wrong ? 'bad' : picked.includes(i) ? 'fine' : ''
          return (
            <li key={i}>
              <button className={'line ' + s} disabled={over || picked.includes(i)} onClick={() => pick(i)}>
                <Rich>{l}</Rich>
                {s === 'fine' && <small>This line is right, given the lines before it.</small>}
              </button>
            </li>
          )
        })}
      </ol>
      {!over && <p className="fineprint">{picked.length ? 'One more try.' : `Exactly one line is wrong. Choose it. You have ${tries === 1 ? 'one try' : 'two tries'}.`}</p>}
      {over && (
        <div className={'feedback ' + (found ? 'ok' : 'no')} role="status">
          <b>{found ? 'Found it. ' : `It was line ${data.wrong + 1}. `}</b>
          <Rich>{data.why}</Rich>
          <div className="fixed"><b>Corrected</b><p><Rich>{data.fix}</Rich></p></div>
        </div>
      )}
    </div>
  )
}

/* ---------- The section ---------- */
const NAMES: Record<Task, [string, string]> = {
  explain: ['Explain it', 'Answer the opening question in your own words'],
  derive: ['Rebuild the derivation', 'Put the argument back together, line by line'],
  mistake: ['Find the mistake', 'One line of a worked argument is wrong'],
  code: ['Write the code', 'Real Python, checked by tests'],
}
export function Mastery({ id }: { id: string }) {
  const p = useProgress((x) => x)
  const extra = useExtra(id)
  const tasks = tasksFor(id)
  const { passed, reviews, mastered } = masteryOf(p, id, tasks)
  const [open, setOpen] = useState<Task | null>(p.level === 2 ? 'explain' : null)
  const pass = (t: Task) => (!p.mastery[id]?.[t] && chime('ok'), progress.master(id, t))
  return (
    <section id="mastery" data-toc="Master it" className="mastery">
      <h2>{mastered ? 'You have mastered this' : 'Master it'}</h2>
      <p>
        Solving the checks shows you followed along. Mastery asks for more: every task below, and the right answer again in {MASTERY_REVIEWS} reviews spread over at least four days.
      </p>
      <ul className="tasklist">
        {tasks.map((t) => {
          const ok = passed.includes(t)
          const on = open === t
          return (
            <li key={t} className={on ? 'on' : ''}>
              <button className="taskhead" aria-expanded={on} onClick={() => setOpen(on ? null : t)}>
                <i className={'tick' + (ok ? ' ok' : '')}>{ok && <Icon name="check" size={13} />}</i>
                <span>
                  <b>{t === 'code' ? CODE[id].title : NAMES[t][0]}</b>
                  <small>{NAMES[t][1]}</small>
                </span>
                <Icon name="chev" size={15} />
              </button>
              {on && (
                <div className="taskbody">
                  {t === 'derive' ? (
                    <Derive id={id} onPass={() => pass(t)} />
                  ) : t === 'code' ? (
                    <CodeLab id={id} onPass={() => pass(t)} />
                  ) : !extra ? (
                    <p className="fineprint">Loading…</p>
                  ) : t === 'explain' ? (
                    <Explain extra={extra} onPass={() => pass(t)} />
                  ) : (
                    <Mistake data={extra.mistake} onPass={() => pass(t)} />
                  )}
                </div>
              )}
            </li>
          )
        })}
        <li>
          <div className="taskhead still">
            <i className={'tick' + (reviews >= MASTERY_REVIEWS ? ' ok' : '')}>{reviews >= MASTERY_REVIEWS && <Icon name="check" size={13} />}</i>
            <span>
              <b>Remember it later</b>
              <small>{reviews} of {MASTERY_REVIEWS} spaced reviews right. They come up on the Study page after 1, 3 and 7 days.</small>
            </span>
          </div>
        </li>
      </ul>
    </section>
  )
}

/** Verified sources for a lesson. */
export function Sources({ id }: { id: string }) {
  const extra = useExtra(id)
  if (!extra?.sources.length) return null
  return (
    <section className="sources" aria-label={`Sources for ${byId[id].title}`}>
      <h3>Where this comes from</h3>
      <ul>
        {extra.sources.map((s) => (
          <li key={s.url}>
            <a href={s.url} target="_blank" rel="noreferrer">{s.title}</a>
            <span>{s.by}{s.year ? `, ${s.year}` : ''}</span>
          </li>
        ))}
      </ul>
    </section>
  )
}
