import { Children, createContext, isValidElement, useContext, useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { isClose } from '../lib/grade'
import { progress, registerCheck, registerRows, useProgress } from '../lib/store'
import { GLOSSARY } from '../content/glossary'
import { Icon } from './controls'
import { M, tex } from './Tex'
import { chime } from './motion'

export const LessonCtx = createContext<{ id: string }>({ id: 'lab' })
const useLevel = () => useProgress((p) => p.level)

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

/** "Try it first": the first prediction and its figure move above the explanation, in the page itself, so reading order matches. */
export function withOrder(Lesson: () => ReactNode) {
  return function Ordered() {
    const tryFirst = useProgress((p) => p.prefs.first === 'try')
    const page = Lesson()
    if (!tryFirst || !isValidElement<{ children: ReactNode }>(page)) return page
    const kids = Children.toArray(page.props.children)
    const to = kids.findIndex((k) => isValidElement(k) && k.type === Section)
    const at = kids.findIndex((k) => isValidElement(k) && k.type === Predict)
    if (to < 0 || at < to || !kids[at + 1]) return page
    return <>{[...kids.slice(0, to), kids[at], kids[at + 1], ...kids.slice(to, at), ...kids.slice(at + 2)]}</>
  }
}

export const Question = ({ children }: { children: ReactNode }) => (
  <div className="question">
    <span className="eyebrow">The question</span>
    {children}
  </div>
)

/** A wide, short diagram beside a tall control panel ends up tiny in an empty box. Then the controls move underneath and the diagram gets the full width. */
function useWide(on: boolean) {
  const body = useRef<HTMLDivElement>(null)
  const [wide, setWide] = useState(false)
  useLayoutEffect(() => {
    const el = body.current
    if (!on || !el || wide) return
    const ro = new ResizeObserver(() => {
      const [stage, side] = [el.children[0], el.children[1]]
      if (innerWidth < 1000 || !stage.lastElementChild || !side?.lastElementChild) return
      const tops = [...stage.querySelectorAll('.plot')].map((x) => x.getBoundingClientRect().top)
      if (tops.length && !tops.some((t, i) => i && Math.abs(t - tops[0]) < 8)) return // a plot on its own grows taller instead
      const tall = stage.lastElementChild.getBoundingClientRect().bottom - stage.firstElementChild!.getBoundingClientRect().top
      const panel = side.lastElementChild.getBoundingClientRect().bottom - side.getBoundingClientRect().top
      if (tall > 0 && panel > tall * 1.6 && panel - tall > 120) {
        stage.querySelectorAll<SVGSVGElement>(':scope > svg[viewBox]').forEach((x) => (x.style.maxWidth = `${Math.round(x.viewBox.baseVal.width * 1.3)}px`))
        setWide(true)
      }
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [on, wide])
  return { body, wide }
}

export function Figure({ no, title, children, side, foot, actions }: { no?: string; title: string; children: ReactNode; side?: ReactNode; foot?: ReactNode; actions?: ReactNode }) {
  const { body, wide } = useWide(!!side)
  return (
    <figure className="figure" aria-label={title}>
      <div className="fig-core">
      <div className="fig-head">
        {no && <span className="eyebrow">Fig. {no}</span>}
        <span className="title">{title}</span>
        {actions && <div className="actions">{actions}</div>}
      </div>
      <div ref={body} className={'fig-body' + (side ? '' : ' single') + (wide ? ' wide' : '')}>
        <div className="fig-stage">{children}</div>
        {side && <div className="fig-side">{side}</div>}
      </div>
      {foot && <div className="fig-foot">{foot}</div>}
      </div>
    </figure>
  )
}

export function Deeper({ title, tag = 'Optional depth', children, open }: { title: string; tag?: string; children: ReactNode; open?: boolean }) {
  const level = useLevel()
  return (
    <details className="deeper" open={open || level === 2}>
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

/** A glossary term. The definition opens on hover, focus or tap, and always stays on the screen. */
export function Term({ t, children }: { t: string; children?: ReactNode }) {
  const g = GLOSSARY.find((x) => x.id === t)
  const id = useId()
  const [open, setOpen] = useState(false)
  const pop = useRef<HTMLSpanElement>(null)
  useLayoutEffect(() => {
    const el = pop.current
    if (!open || !el) return
    const r = el.getBoundingClientRect()
    const edge = 12
    const dx = r.left < edge ? edge - r.left : r.right > document.documentElement.clientWidth - edge ? document.documentElement.clientWidth - edge - r.right : 0
    el.style.setProperty('--dx', `${dx}px`)
    if (r.top < 80) el.classList.add('below')
  }, [open])
  if (!g) return <>{children}</>
  return (
    <button
      type="button"
      className="term"
      aria-describedby={open ? id : undefined}
      onPointerEnter={(e) => e.pointerType === 'mouse' && setOpen(true)}
      onPointerLeave={(e) => e.pointerType === 'mouse' && setOpen(false)}
      onFocus={() => setOpen(true)}
      onBlur={() => setOpen(false)}
      onKeyDown={(e) => e.key === 'Escape' && setOpen(false)}
    >
      {children ?? g.term}
      {open && (
        <span className="pop" role="tooltip" id={id} ref={pop}>
          <b>
            {g.term}
            {g.tex && <span style={{ fontWeight: 400, marginLeft: 8 }} dangerouslySetInnerHTML={{ __html: tex(g.tex) }} />}
          </b>
          {g.def}
        </span>
      )}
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

/** A derivation: each row is an equation plus the reason it follows from the previous row. Folded at the Intuition level. */
export function Steps({ rows, game = true }: { rows: [string, ReactNode][]; game?: boolean }) {
  const { id } = useContext(LessonCtx)
  const level = useLevel()
  if (game) registerRows(id, rows)
  const list = (
    <div className="deriv">
      {rows.map(([eq, why], i) => (
        <div className="deriv-step" key={i}>
          <div className="eq" dangerouslySetInnerHTML={{ __html: tex(eq) }} />
          <div className="why">{why}</div>
        </div>
      ))}
    </div>
  )
  if (level > 0 || !game) return list
  return (
    <details className="deeper">
      <summary>
        <span className="chev">
          <Icon name="chev" size={14} />
        </span>
        Show the derivation
        <span className="badge tag">{rows.length} steps</span>
      </summary>
      <div className="body">{list}</div>
    </details>
  )
}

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

const shuffled = <T,>(a: T[]) => {
  const b = [...a]
  for (let i = b.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1))
    ;[b[i], b[j]] = [b[j], b[i]]
  }
  return b
}
type Choice = { t: ReactNode; ok?: boolean; why: ReactNode }
export function MCQ({ id, prompt, choices }: { id: string; prompt: ReactNode; choices: Choice[] }) {
  const { passed, pass, assist } = useCheck(id)
  const [picked, setPicked] = useState<number | null>(null)
  // Answers appear in a new random order on every visit, so position never gives one away.
  const [order] = useState(() => shuffled(choices.map((_, i) => i)))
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
          setPicked(order[i])
          if (choices[order[i]].ok) pass(); else assist()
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
        {order.map((i, at) => {
          const c = choices[i]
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
              <span className="key">{String.fromCharCode(65 + at)}</span>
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
type NumProps = { id: string; prompt: ReactNode; answer: number; tol?: number; hint: ReactNode; solution: ReactNode; unit?: string }
export const NumQ = (q: NumProps) => (useLevel() === 0 ? null : <Calculate {...q} />)
function Calculate({ id, prompt, answer, tol = 0.01, hint, solution, unit }: NumProps) {
  const { passed, pass, assist } = useCheck(id)
  const [v, setV] = useState('')
  const [tries, setTries] = useState(0)
  const [res, setRes] = useState<'ok' | 'no' | null>(null)
  const [shown, setShown] = useState(false)
  const check = () => {
    const x = Number(v.replace('−', '-'))
    if (!v.trim() || !isFinite(x)) return
    const ok = isClose(x, answer, tol)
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
/** A question to guess at before the figure shows it. Any choice gets the answer and the reason, then what to try. */
export function Predict({ prompt, options, answer, why, reveal }: { prompt: ReactNode; options: string[]; answer: number; why?: ReactNode; reveal: ReactNode }) {
  const [p, setP] = useState<number | null>(null)
  const said = p !== null
  return (
    <div className="predict">
      <span className="eyebrow">Predict first</span>
      <div style={{ marginTop: 6 }}>{prompt}</div>
      <div className="opts">
        {options.map((o, i) => (
          <button key={i} className={'btn' + (said && i === answer ? ' right' : said && i === p ? ' wrong' : '')} aria-pressed={p === i} disabled={said} onClick={() => (setP(i), i === answer && chime('ok'))}>
            {said && i === answer && <Icon name="check" size={14} />}
            {o}
          </button>
        ))}
      </div>
      {said && (
        <div className={'feedback ' + (p === answer ? 'ok' : 'no')} role="status">
          <p>
            <b>{p === answer ? 'Right.' : <>Not this time. The answer is: {options[answer]}.</>}</b> {why ?? reveal}
          </p>
          {why && (
            <p>
              <b>See it in the figure.</b> {reveal}
            </p>
          )}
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
