// The layout shared by the computer, software and AI literacy lessons, and the small diagrams they reuse.
import type { ComponentProps, ReactNode } from 'react'
import { Callout, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Worked } from './lesson'
import { Quiz } from './Quiz'

type Props = {
  q: ReactNode
  idea: ReactNode
  predict: ComponentProps<typeof Predict>
  fig: ReactNode
  how: [title: string, body: ReactNode]
  worked?: ReactNode
  more?: [title: string, body: ReactNode]
  ai: ReactNode
  aiTitle?: string
  mistakes: ReactNode[]
  mcq: Omit<ComponentProps<typeof MCQ>, 'id'>
  num: Omit<ComponentProps<typeof NumQ>, 'id'>
  game: string
  leads: ReactNode
}
/** A plain function, not a component, so that “try the figure first” can still reorder the page. */
export const guide = (p: Props) => (
  <>
    <Question>{p.q}</Question>
    <Section id="idea" no="§1" title="The idea">{p.idea}</Section>
    <Predict {...p.predict} />
    {p.fig}
    <Section id="how" no="§2" title={p.how[0]}>{p.how[1]}</Section>
    {p.worked && <Worked>{p.worked}</Worked>}
    {p.more && <Section id="more" no="§3" title={p.more[0]}>{p.more[1]}</Section>}
    <Section id="ai" no={p.more ? '§4' : '§3'} title={p.aiTitle ?? 'Why this matters for AI'}><InML>{p.ai}</InML></Section>
    <Section id="mistakes" no={p.more ? '§5' : '§4'} title="Common mistakes"><Mistakes items={p.mistakes} /></Section>
    <Section id="check" no={p.more ? '§6' : '§5'} title="Check your understanding">
      <MCQ id="mcq" {...p.mcq} />
      <NumQ id="num" {...p.num} />
      <Quiz id={p.game} />
    </Section>
    <Callout label="Where this leads">{p.leads}</Callout>
  </>
)

/** Boxes joined by arrows, with one lit. Clickable when `onPick` is given. */
export const Flow = ({ steps, at = -1, onPick, label }: { steps: { t: string; s?: ReactNode; bad?: boolean; off?: boolean }[]; at?: number; onPick?: (i: number) => void; label: string }) => (
  <ol className="flow" aria-label={label}>
    {steps.map((s, i) => {
      const c = (i === at ? 'on' : i < at ? 'past' : '') + (s.bad ? ' bad' : '') + (s.off ? ' off' : '')
      const body = <><b>{s.t}</b>{s.s !== undefined && <small>{s.s}</small>}</>
      return <li key={i} className={c}>{onPick ? <button aria-pressed={i === at} onClick={() => onPick(i)}>{body}</button> : <div aria-current={i === at || undefined}>{body}</div>}</li>
    })}
  </ol>
)

/** Labelled bars. With `log`, each step to the right is ten times more. */
export function HBars({ rows, max, log, label }: { rows: { l: string; v: number; t: string; c?: string }[]; max?: number; log?: [number, number]; label: string }) {
  const top = max ?? Math.max(...rows.map((r) => r.v))
  const w = (v: number) => (log ? (Math.log10(Math.max(v, log[0])) - Math.log10(log[0])) / (Math.log10(log[1]) - Math.log10(log[0])) : top ? v / top : 0)
  return (
    <ul className="hbars" aria-label={label}>
      {rows.map((r) => (
        <li key={r.l}><span>{r.l}</span><i><em style={{ width: `${Math.max(1, Math.min(100, 100 * w(r.v)))}%`, background: r.c ?? 'var(--cb)' }} /></i><b>{r.t}</b></li>
      ))}
    </ul>
  )
}

/** A block of small squares. `of` gives each one a class: ok, no, dim, now, or nothing. */
export const Cells = ({ n, cols, of, text, label }: { n: number; cols: number; of: (i: number) => string; text?: (i: number) => ReactNode; label: string }) => (
  <div className="cells" role="img" aria-label={label} style={{ ['--n' as string]: cols }}>
    {Array.from({ length: n }, (_, i) => <i key={i} className={of(i)}>{text?.(i)}</i>)}
  </div>
)

export const big = (x: number, d = 3) => {
  const units: [number, string][] = [[1e12, ' trillion'], [1e9, ' billion'], [1e6, ' million']]
  for (const [k, n] of units) if (x >= k && x < k * 1e4) return `${+(x / k).toPrecision(d)}${n}`
  if (x >= 1e6) { const e = Math.floor(Math.log10(x)); return `${(x / 10 ** e).toFixed(1)} × 10${[...String(e)].map((c) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join('')}` }
  return x >= 1000 ? Math.round(x).toLocaleString('en') : String(+x.toPrecision(d))
}
export const span = (ms: number) => (ms < 1 ? `${+(ms * 1000).toPrecision(2)} µs` : ms < 1000 ? `${+ms.toPrecision(3)} ms` : ms < 6e4 ? `${+(ms / 1000).toPrecision(3)} s` : ms < 3.6e6 ? `${+(ms / 6e4).toPrecision(3)} min` : ms < 8.64e7 ? `${+(ms / 3.6e6).toPrecision(3)} hours` : ms < 3.156e10 ? `${+(ms / 8.64e7).toPrecision(3)} days` : `${big(ms / 3.156e10)} years`)
