import { createContext, useContext, useEffect, useId, useState, type ReactNode } from 'react'
import { progress, registerCheck, useProgress } from '../lib/store'
import { GLOSSARY } from '../content/glossary'
import { Icon } from './controls'
import { M, tex } from './Tex'
import { chime } from './motion'

export const LessonCtx = createContext<{ id: string }>({ id: 'lab' })

/** Numbered section. `id` becomes the anchor used by the on-page table of contents. */
export function Section({ id, no, title, children }: { id: string; no: string; title: string; children: ReactNode }) {
  return (
    <section id={id} data-toc={title}>
      <h2>
        <span className="secno">{no}</span>
        {title}
      </h2>
      {children}
    </section>
  )
}

export const Question = ({ children }: { children: ReactNode }) => (
  <div className="question">
    <span className="eyebrow">The question</span>
    {children}
  </div>
)

export function Figure({ no, title, children, side, foot, actions }: { no?: string; title: string; children: ReactNode; side?: ReactNode; foot?: ReactNode; actions?: ReactNode }) {
  return (
    <figure className="figure" aria-label={title}>
      <div className="fig-core">
      <div className="fig-head">
        {no && <span className="eyebrow">Fig. {no}</span>}
        <span className="title">{title}</span>
        {actions && <div className="actions">{actions}</div>}
      </div>
      <div className={side ? 'fig-body' : 'fig-body single'}>
        <div className="fig-stage">{children}</div>
        {side && <div className="fig-side">{side}</div>}
      </div>
      {foot && <div className="fig-foot">{foot}</div>}
      </div>
    </figure>
  )
}

export function Deeper({ title, tag = 'Optional depth', children, open }: { title: string; tag?: string; children: ReactNode; open?: boolean }) {
  return (
    <details className="deeper" open={open}>
      <summary>
        <span className="chev">
          <Icon name="chev" size={14} />
        </span>
        {title}
        <span className="badge tag">{tag}</span>
      </summary>
      <div className="body">{children}</div>
    </details>
  )
}

/** A glossary term with an accessible definition popover. */
export function Term({ t, children }: { t: string; children?: ReactNode }) {
  const g = GLOSSARY.find((x) => x.id === t)
  const id = useId()
  if (!g) return <>{children}</>
  return (
    <button type="button" className="term" aria-describedby={id}>
      {children ?? g.term}
      <span className="pop" role="tooltip" id={id}>
        <b>
          {g.term}
          {g.tex && <span style={{ fontWeight: 400, marginLeft: 8 }} dangerouslySetInnerHTML={{ __html: tex(g.tex) }} />}
        </b>
        {g.def}
      </span>
    </button>
  )
}

export const Callout = ({ label, children }: { label: string; children: ReactNode }) => (
  <div className="callout">
    <span className="eyebrow">{label}</span>
    {children}
  </div>
)

export const Mistakes = ({ items }: { items: ReactNode[] }) => (
  <ul className="mistakes">
    {items.map((m, i) => (
      <li key={i}>{m}</li>
    ))}
  </ul>
)

export const Worked = ({ title = 'Worked example', children }: { title?: string; children: ReactNode }) => (
  <div className="worked">
    <span className="eyebrow">{title}</span>
    {children}
  </div>
)

/** A derivation: each row is an equation plus the reason it follows from the previous row. */
export const Steps = ({ rows }: { rows: [string, ReactNode][] }) => (
  <div className="deriv">
    {rows.map(([eq, why], i) => (
      <div className="deriv-step" key={i}>
        <div className="eq" dangerouslySetInnerHTML={{ __html: tex(eq) }} />
        <div className="why">{why}</div>
      </div>
    ))}
  </div>
)

export const InML = ({ children }: { children: ReactNode }) => (
  <div className="inml">
    <div>{children}</div>
  </div>
)

/* ---------- Understanding checks ---------- */

function useCheck(id: string) {
  const { id: lesson } = useContext(LessonCtx)
  registerCheck(lesson, id)
  const passed = useProgress((p) => (p.passed[lesson] ?? []).includes(id))
  return { passed, assist:()=>progress.assist(lesson), pass: () => (!passed && chime('ok'), progress.pass(lesson, id)) }
}

type Choice = { t: ReactNode; ok?: boolean; why: ReactNode }
export function MCQ({ id, prompt, choices }: { id: string; prompt: ReactNode; choices: Choice[] }) {
  const { passed, pass, assist } = useCheck(id)
  const [picked, setPicked] = useState<number | null>(null)
  const right = choices.findIndex((c) => c.ok)
  const solved = picked === right || (passed && picked === null)
  return (
    <div
      className={'check' + (solved ? ' correct' : '')}
      onKeyDown={(e) => {
        // Answer with the keyboard: A, B, C, D (or 1 to 4) while focus is inside the check.
        const k = e.key.toLowerCase()
        const i = 'abcdefgh'.includes(k) && k.length === 1 ? 'abcdefgh'.indexOf(k) : '12345678'.indexOf(k)
        if (i >= 0 && i < choices.length && picked !== right) {
          e.preventDefault()
          setPicked(i)
          if (choices[i].ok) pass(); else assist()
        }
      }}
    >
      <div className="check-head">
        <span className="eyebrow">Check</span>
        {passed && (
          <span className="badge ok">
            <Icon name="check" size={12} /> Solved
          </span>
        )}
      </div>
      <div className="prompt">{prompt}</div>
      <div className="choices" role="radiogroup">
        {choices.map((c, i) => {
          const state = picked === null ? (passed && i === right ? 'right' : '') : i === picked ? (c.ok ? 'right' : 'wrong') : ''
          return (
            <button
              key={i}
              role="radio"
              aria-checked={picked === i}
              className={'choice spot ' + state}
              disabled={picked === right}
              onClick={() => {
                setPicked(i)
                if (c.ok) pass(); else assist()
              }}
            >
              <span className="key">{String.fromCharCode(65 + i)}</span>
              <span>{c.t}</span>
            </button>
          )
        })}
      </div>
      {picked === null && !passed && <div className="check-keys">Keyboard: Tab into the answers, then press a letter.</div>}
      {picked !== null && (
        <div className={'feedback ' + (choices[picked].ok ? 'ok' : 'no')} role="status">
          <b>{choices[picked].ok ? 'Correct. ' : 'Not quite. '}</b>
          {choices[picked].why}
          {!choices[picked].ok && <span className="muted"> Try another option.</span>}
        </div>
      )}
    </div>
  )
}

/** Numeric answer with tolerance, a hint after the first miss, and a worked solution once solved or revealed. */
export function NumQ({ id, prompt, answer, tol = 0.01, hint, solution, unit }: { id: string; prompt: ReactNode; answer: number; tol?: number; hint: ReactNode; solution: ReactNode; unit?: string }) {
  const { passed, pass, assist } = useCheck(id)
  const [v, setV] = useState('')
  const [tries, setTries] = useState(0)
  const [res, setRes] = useState<'ok' | 'no' | null>(null)
  const [shown, setShown] = useState(false)
  const check = () => {
    const x = Number(v.replace('−', '-'))
    if (!v.trim() || !isFinite(x)) return
    const ok = Math.abs(x - answer) <= tol * Math.max(1, Math.abs(answer))
    setRes(ok ? 'ok' : 'no')
    setTries((t) => t + 1)
    if (ok) pass(); else assist()
  }
  return (
    <div className={'check' + (res === 'ok' || passed ? ' correct' : '')}>
      <div className="check-head">
        <span className="eyebrow">Calculate</span>
        {passed && (
          <span className="badge ok">
            <Icon name="check" size={12} /> Solved
          </span>
        )}
      </div>
      <div className="prompt">{prompt}</div>
      <div className="numrow">
        <input value={v} onChange={(e) => setV(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && check()} inputMode="decimal" placeholder="Your answer" aria-label="Your answer" />
        {unit && <span className="muted">{unit}</span>}
        <button className="btn" onClick={check}>
          Check
        </button>
        {tries > 0 && res !== 'ok' && !shown && (
          <button className="btn ghost" onClick={() => setShown(true)}>
            Show solution
          </button>
        )}
      </div>
      {res === 'no' && !shown && (
        <div className="feedback no" role="status">
          <b>Not yet. </b>
          {hint}
        </div>
      )}
      {(res === 'ok' || shown) && (
        <div className="feedback ok" role="status">
          <b>{res === 'ok' ? 'Correct. ' : 'Solution. '}</b>
          {solution}
          {shown && res !== 'ok' && <span className="muted"> Enter the answer to mark this check solved.</span>}
        </div>
      )}
    </div>
  )
}

/** Ask for a prediction before the learner touches the figure below it. Not graded; it primes attention. */
export function Predict({ prompt, options, reveal }: { prompt: ReactNode; options: string[]; reveal: ReactNode }) {
  const [p, setP] = useState<number | null>(null)
  return (
    <div className="predict">
      <span className="eyebrow">Predict first</span>
      <div style={{ marginTop: 6 }}>{prompt}</div>
      <div className="opts">
        {options.map((o, i) => (
          <button key={i} className="btn" aria-pressed={p === i} style={p === i ? { borderColor: 'var(--ce)', color: 'var(--ce)' } : undefined} onClick={() => setP(i)}>
            {o}
          </button>
        ))}
      </div>
      {p !== null && (
        <div className="feedback" style={{ background: 'color-mix(in oklab, var(--ce) 8%, transparent)' }}>
          You said <b>{options[p]}</b>. Now test it in the figure below. {reveal}
        </div>
      )}
    </div>
  )
}

/** Small legend chip mapping a colour to a symbol, so diagrams and equations share one vocabulary. */
export const Key = ({ c, children, name }: { c: string; children: string; name?: ReactNode }) => (
  <span style={name ? undefined : { whiteSpace: 'nowrap' }}>
    <i className="swatch" style={{ background: `var(--${c})` }} />
    {name}
    {name ? ' ' : null}
    <M>{children}</M>
  </span>
)

/** Mark the active lesson as visited (for "continue where you left off"). */
export function useVisit(id: string) {
  useEffect(() => progress.visit(id), [id])
}
