import { useState, type CSSProperties } from 'react'
import { DATA, argmax, doubleSum, range, running, term, type TermKey } from '../math/notation'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { M, MB, fmt, tex } from '../ui/Tex'

/* ---------- number formatting: exact integers, short decimals, powers of ten for extremes ---------- */
const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' }
function parts(x: number): [string, number] | null {
  const a = Math.abs(x)
  if (Number.isInteger(x) && a < 1e9) return null
  if (a >= 1e6 || (a < 1e-3 && a > 0)) {
    const e = Math.floor(Math.log10(a))
    return [(x / 10 ** e).toFixed(2), e]
  }
  return null
}
const nf = (x: number) => (!isFinite(x) ? '\\text{undefined}' : parts(x) ? `${parts(x)![0]}\\times10^{${parts(x)![1]}}` : String(+x.toFixed(3)))
const np = (x: number) => (!isFinite(x) ? '?' : parts(x) ? `${parts(x)![0]}×10${String(parts(x)![1]).split('').map((c) => SUP[c]).join('')}` : String(+x.toFixed(3)))

const TERMS: Record<TermKey, { tex: string; sub: (i: number) => string; code: string }> = {
  i: { tex: 'i', sub: (i) => `${i}`, code: 'i' },
  sq: { tex: 'i^2', sub: (i) => `${i}^2`, code: 'i²' },
  pow2: { tex: '2^i', sub: (i) => `2^{${i}}`, code: '2^i' },
  recip: { tex: '\\frac{1}{i}', sub: (i) => `\\tfrac{1}{${i}}`, code: '1/i' },
  data: { tex: 'x_i', sub: (i) => `x_{${i}}`, code: 'x[i]' },
}
const lowMin = (k: TermKey) => (k === 'recip' || k === 'data' ? 1 : 0)
const highMax = (k: TermKey) => (k === 'data' ? 8 : 10)

/* ---------- Figure 1: the Σ / Π explorer ---------- */
export function SumFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('notation-fig1', { op: 'sum' as 'sum' | 'prod', k: 'sq' as TermKey, m: 1, n: 4 })
  const [pick, setPick] = useState<number | null>(null)
  const [shown, setShown] = useState(Infinity)
  const [playing, setPlaying] = useState(false)
  const { op, k, m, n } = st
  const T = TERMS[k]
  const idx = range(m, n)
  const vals = idx.map((i) => term(k, i))
  const tot = running(op, (i) => term(k, i), m, n)
  const start = op === 'sum' ? 0 : 1
  const vis = Math.min(shown, idx.length)
  const more = vis < idx.length ? `${op === 'sum' ? ' + ' : ' \\times '}\\cdots` : ''
  const result = tot[vis - 1] ?? start
  const sym = op === 'sum' ? '\\sum' : '\\prod'
  const join = op === 'sum' ? ' + ' : ' \\times '
  const head = `${sym}_{i=\\ca{${m}}}^{\\ca{${n}}} \\cb{${T.tex}}`
  const l1 = idx.slice(0, vis).map((i) => `\\cb{${T.sub(i)}}`).join(join) + more
  const l2 = vals.slice(0, vis).map(nf).join(join) + more
  const src = !idx.length
    ? `${head} = \\cd{${start}} \\quad \\text{(no terms)}`
    : !vis
      ? `${head}: \\quad \\text{the total starts at } \\cd{${start}}`
      : `\\begin{aligned} ${head} &= ${l1} \\\\ ${k !== 'i' ? `&= ${l2} \\\\` : ''} &= \\cd{${nf(result)}}${more ? '\\;\\text{ so far}' : ''} \\end{aligned}`
  useLoop(() => (vis >= idx.length ? setPlaying(false) : setShown(vis + 1)), playing, 1.3)
  const upd = (p: Partial<typeof st>) => {
    setPick(null)
    setShown(Infinity)
    setPlaying(false)
    set((s) => {
      const q = { ...s, ...p }
      q.m = Math.max(lowMin(q.k), q.m)
      q.n = Math.min(highMax(q.k), q.n)
      return q
    })
  }
  const pk = pick !== null && pick >= 0 && pick < vis ? pick : vis - 1
  const hint = !idx.length
    ? 'The upper bound is below the lower bound, so there are no terms. The loop body never runs and the answer is the starting value: 0 for Σ, 1 for Π.'
    : {
        i: op === 'sum' ? 'Start at 1 and this is 1 + 2 + 3 + … up to the stop value. §4 finds a shortcut for it.' : 'Start at 1 and the product 1 × 2 × 3 × … is called a factorial, written with an exclamation mark: 4! = 24. It grows faster than any power.',
        sq: 'Squares grow quickly, so the last few terms dominate the total.',
        pow2: op === 'sum' ? 'Each term beats all earlier terms combined. Start at 0 and the sum is always one less than the next power of 2.' : 'Multiplying powers of 2 adds their exponents: 2¹ × 2² × 2³ = 2⁶.',
        recip: op === 'sum' ? 'The terms shrink toward 0, yet the total keeps creeping up and never levels off.' : 'Multiplying numbers below 1 drives the result toward 0 very fast. This is why ML adds logs instead of multiplying probabilities.',
        data: op === 'sum' ? 'With bounds 1 to 8 this totals all the data: 31. Divide by the 8 terms for the mean, 3.875.' : 'A product of data values. Change one entry to 0 and the whole product would be 0.',
      }[k]
  return (
    <Figure
      no={no}
      title="Sigma and Pi: a sum or product written out term by term"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setPick(null), setShown(Infinity), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label={<><M>i</M> starts at</>} hint="The small number under the Σ." value={m} min={lowMin(k)} max={8} step={1} digits={0} color="var(--ca)" onChange={(v) => upd({ m: v })} />
          <Slider label={<><M>i</M> stops at</>} hint="The small number on top of the Σ." value={n} min={0} max={highMax(k)} step={1} digits={0} color="var(--ca)" onChange={(v) => upd({ n: v })} />
          <div className="live" style={{ fontFamily: 'var(--mono)', fontSize: 12.5, lineHeight: 1.6, whiteSpace: 'pre' }}>
            {`total = ${start}\nfor i = `}
            <span className="c-a">{m}</span>
            {' to '}
            <span className="c-a">{n}</span>
            {`:\n    total = total ${op === 'sum' ? '+' : '×'} `}
            <span className="c-b">{T.code}</span>
            {'\n→ total = '}
            <span className="c-d">{np(result)}</span>
          </div>
          <Readout
            rows={[
              ['Number of terms (stop − start + 1)', String(idx.length)],
              ...(vis ? ([[`After i = ${idx[pk]}`, `${np(tot[pk])}`]] as [string, string][]) : []),
            ]}
          />
          <div className="hint">{hint}</div>
        </>
      }
      foot={
        <>
          <PlayBar
            playing={playing}
            onPlay={(v) => (v && vis >= idx.length && setShown(0), setPick(null), setPlaying(v))}
            onStep={() => (setPick(null), setShown(vis >= idx.length ? 1 : vis + 1))}
            onReset={() => (setPick(null), setShown(0), setPlaying(false))}
            stepLabel="Next term"
            counter={`${vis}/${idx.length}`}
            disabled={!idx.length}
          />
          <Seg value={op} label="Operation" options={[{ v: 'sum', l: 'Σ sum' }, { v: 'prod', l: 'Π product' }]} onChange={(v) => upd({ op: v })} />
          <Seg value={k} label={op === 'sum' ? 'Add up' : 'Multiply'} options={(Object.keys(TERMS) as TermKey[]).map((v) => ({ v, l: <M>{TERMS[v].tex}</M> }))} onChange={(v) => upd({ k: v })} />
        </>
      }
    >
      <div className="live" style={{ marginBottom: 10 }} dangerouslySetInnerHTML={{ __html: tex(src, true) }} />
      {k === 'data' && (
        <div style={{ display: 'flex', gap: 3, justifyContent: 'center', margin: '0 0 8px', font: '500 12.5px var(--mono)' }} aria-label="Data vector x">
          {DATA.map((v, i) => {
            const on = i + 1 >= m && i + 1 <= n
            return (
              <div key={i} style={{ textAlign: 'center' }}>
                <div style={{ fontSize: 10.5, color: on ? 'var(--ca)' : 'var(--ink-4)' }}>i={i + 1}</div>
                <div style={{ width: 38, padding: '6px 0', borderRadius: 3, background: `color-mix(in oklab, var(--cb) ${on ? 26 : 6}%, var(--sheet))`, color: on ? 'var(--ink)' : 'var(--ink-4)' }}>{v}</div>
              </div>
            )
          })}
        </div>
      )}
      <RunChart op={op} idx={idx.slice(0, vis)} vals={vals} tot={tot} top={Math.max(1e-12, ...tot.filter(isFinite).map(Math.abs))} pick={pk} onPick={setPick} empty={idx.length ? 'Press Next term: the loop has not run yet.' : `No terms: the result is the starting value, ${start}.`} />
    </Figure>
  )
}

const GROW = `@media (prefers-reduced-motion: no-preference) {
  .lm-drop { animation: lm-drop 460ms cubic-bezier(.2,.7,.2,1) both }
  .lm-grow { transform-box: fill-box; transform-origin: 50% 100%; animation: lm-grow 460ms cubic-bezier(.2,.7,.2,1) both }
}
@keyframes lm-drop { from { transform: translateY(-26px); opacity: 0 } to { transform: none; opacity: 1 } }
@keyframes lm-grow { from { transform: scaleY(0) } to { transform: none } }`

/** Running totals as bars. For a sum, each bar is the previous total (pale green) with the new term (blue) dropped on top. */
function RunChart({ op, idx, vals, tot, top, pick, onPick, empty }: { op: 'sum' | 'prod'; idx: number[]; vals: number[]; tot: number[]; top: number; pick: number; onPick: (k: number) => void; empty: string }) {
  const W = 520
  const H = 210
  const [L, R, Tp, B] = [8, 8, 22, 44]
  const mx = top
  const bw = (W - L - R) / Math.max(tot.length, 1)
  const y = (v: number) => Tp + (1 - Math.max(0, v) / mx) * (H - Tp - B)
  const lab = { font: '500 11px var(--mono)', fill: 'var(--ink)' }
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`Running ${op === 'sum' ? 'total' : 'product'} after each term`} style={{ display: 'block' }}>
      <style>{GROW}</style>
      <line x1={L} x2={W - R} y1={H - B} y2={H - B} stroke="var(--rule)" />
      {!idx.length && (
        <text x={W / 2} y={H / 2} textAnchor="middle" style={{ font: '13px var(--sans)', fill: 'var(--ink-3)' }}>
          {empty}
        </text>
      )}
      {idx.map((i, q) => {
        const x = L + q * bw + bw * 0.14
        const w = bw * 0.72
        const prev = q ? tot[q - 1] : op === 'sum' ? 0 : 1
        const sel = q === pick
        return (
          <g key={i} tabIndex={0} role="button" aria-label={`After i = ${i}: ${np(tot[q])}`} style={{ cursor: 'pointer', outline: 'none' }} onClick={() => onPick(q)} onKeyDown={(e) => e.key === 'Enter' && onPick(q)}>
            <rect x={L + q * bw} y={Tp} width={bw} height={H - Tp - B} fill="transparent" />
            {op === 'sum' ? (
              <>
                <rect x={x} y={y(prev)} width={w} height={Math.max(0, H - B - y(prev))} fill="color-mix(in oklab, var(--cd) 30%, var(--sheet))" />
                <rect className="lm-drop" x={x} y={y(tot[q])} width={w} height={Math.max(0, y(prev) - y(tot[q]))} fill="var(--cb)" />
              </>
            ) : (
              <rect className="lm-grow" x={x} y={y(tot[q])} width={w} height={Math.max(1, H - B - y(tot[q]))} fill="var(--cd)" />
            )}
            {sel && <rect x={x - 3} y={y(tot[q]) - 3} width={w + 6} height={Math.max(4, H - B - y(tot[q])) + 3} fill="none" stroke="var(--ca)" strokeWidth={2} rx={2} />}
            {(tot.length <= 9 || sel) && (
              <text className="lm-drop" x={x + w / 2} y={y(tot[q]) - 6} textAnchor="middle" style={{ ...lab, fontSize: tot.length > 7 ? 9.5 : 11 }}>
                {np(tot[q])}
              </text>
            )}
            <text x={x + w / 2} y={H - B + 16} textAnchor="middle" style={{ ...lab, fill: sel ? 'var(--ca)' : 'var(--ink-2)' }}>
              i={i}
            </text>
            <text x={x + w / 2} y={H - B + 32} textAnchor="middle" style={{ ...lab, fontSize: 10, fill: 'var(--cb)' }}>
              {op === 'sum' ? '+' : '×'}
              {np(vals[q])}
            </text>
          </g>
        )
      })}
    </svg>
  )
}

export const Lab = () => (
  <>
    <SumFigure />
    <DoubleFigure />
  </>
)

/* ---------- Figure 2: reading x_i and A_ij ---------- */
const XV = [4, 7, 1, 5, 2]
const XA = [
  [2, 7, 1, 8],
  [5, 3, 9, 4],
  [6, 0, 2, 5],
]
type Cell = { v: 'x' | 'A'; i: number; j: number }
const TARGETS: Cell[] = [
  { v: 'A', i: 3, j: 2 },
  { v: 'x', i: 4, j: 0 },
  { v: 'A', i: 1, j: 4 },
  { v: 'A', i: 2, j: 1 },
  { v: 'x', i: 2, j: 0 },
  { v: 'A', i: 2, j: 3 },
]
const name = (c: Cell) => (c.v === 'x' ? `\\cb{x}_{\\ca{${c.i}}}` : `\\cb{A}_{\\ca{${c.i}}\\ca{${c.j}}}`)
const valOf = (c: Cell) => (c.v === 'x' ? XV[c.i - 1] : XA[c.i - 1][c.j - 1])
const cellCss = (on: boolean, cross: boolean): CSSProperties => ({
  width: 44,
  height: 34,
  border: 0,
  borderRadius: 3,
  font: '500 13px var(--mono)',
  color: 'var(--ink)',
  cursor: 'pointer',
  background: `color-mix(in oklab, ${on ? 'var(--ca)' : 'var(--cb)'} ${on ? 22 : cross ? 18 : 6}%, var(--sheet))`,
  boxShadow: on ? 'inset 0 0 0 2px var(--ca)' : undefined,
})
const idxCss = (on: boolean): CSSProperties => ({ font: `${on ? 600 : 400} 11px var(--mono)`, color: on ? 'var(--ca)' : 'var(--ink-3)', display: 'grid', placeItems: 'center' })

function IndexFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('notation-fig2', { find: false, sel: { v: 'A', i: 2, j: 3 } as Cell, t: 0, answered: false })
  const target = TARGETS[st.t % TARGETS.length]
  const s = st.sel
  const ok = s.v === target.v && s.i === target.i && (s.v === 'x' || s.j === target.j)
  const click = (c: Cell) => set((q) => ({ ...q, sel: c, answered: q.find }))
  const wrongWhy =
    s.v !== target.v ? (
      <>
        You clicked <M>{name(s)}</M>, an entry of {s.v === 'x' ? 'the vector x' : 'the matrix A'}. The target is in {target.v === 'x' ? 'the vector x' : 'the matrix A'}.
      </>
    ) : s.v === 'A' && s.i === target.j && s.j === target.i ? (
      <>
        You swapped the order: that is <M>{name(s)}</M>, row {s.i}, column {s.j}. Row comes first, then column.
      </>
    ) : (
      <>
        That is <M>{name(s)}</M>: {s.v === 'A' ? `row ${s.i}, column ${s.j}` : `entry ${s.i}`}.
      </>
    )
  return (
    <Figure
      no={no}
      title="Subscripts are addresses: click an entry"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        st.find ? (
          <>
            <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\text{Click } ${name(target)}`, true) }} />
            {st.answered && (
              <div className={'badge ' + (ok ? 'ok' : 'warn')} style={{ whiteSpace: 'normal', lineHeight: 1.45, padding: '6px 9px' }}>
                {ok ? (
                  <span>
                    Correct: <M>{`${name(target)} = ${valOf(target)}`}</M>
                  </span>
                ) : (
                  <span>{wrongWhy}</span>
                )}
              </div>
            )}
            <button className="btn" onClick={() => set((q) => ({ ...q, t: q.t + 1, answered: false }))}>
              <Icon name="arrow" size={13} /> Next target
            </button>
            <div className="hint">Target {(st.t % TARGETS.length) + 1} of {TARGETS.length}. For a matrix, go down to the row first, then across to the column.</div>
          </>
        ) : (
          <>
            <div className="live" dangerouslySetInnerHTML={{ __html: tex(`${name(s)} = ${valOf(s)}`, true) }} />
            <div className="hint" style={{ color: 'var(--ink-2)', fontSize: 13 }}>
              {s.v === 'x' ? `Entry number ${s.i} of x, counting from 1. Read it "x ${s.i}" or "x sub ${s.i}".` : `Row ${s.i}, column ${s.j}: go down to row ${s.i}, then across to column ${s.j}. Read it "A ${s.i} ${s.j}".`}
            </div>
            <Readout
              rows={[
                [<>A list of 5 numbers <M>{'\\vx\\in\\R^5'}</M></>, '5 entries'],
                [<>A grid, 3 rows by 4 columns <M>{'A\\in\\R^{3\\times 4}'}</M></>, '3 rows × 4 columns'],
                ['In Python (counts from 0)', s.v === 'x' ? `x[${s.i - 1}]` : `A[${s.i - 1}][${s.j - 1}]`],
              ]}
            />
          </>
        )
      }
      foot={
        <Seg value={st.find ? 'find' : 'explore'} label="Mode" options={[{ v: 'explore', l: 'Explore' }, { v: 'find', l: 'Find the entry' }]} onChange={(v) => set((q) => ({ ...q, find: v === 'find', answered: false }))} />
      }
    >
      <div style={{ display: 'flex', gap: 44, justifyContent: 'center', alignItems: 'flex-start', flexWrap: 'wrap', padding: '10px 0' }}>
        <div>
          <div style={{ textAlign: 'center', marginBottom: 6 }}>
            <M>{'\\cb{\\vx}'}</M>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '26px 44px', gap: 3 }}>
            <span />
            <span style={idxCss(false)}>&nbsp;</span>
            {XV.map((v, i) => {
              const on = s.v === 'x' && s.i === i + 1 && (!st.find || st.answered)
              return (
                <div key={i} style={{ display: 'contents' }}>
                  <span style={idxCss(on)}>{i + 1}</span>
                  <button style={cellCss(on, false)} aria-label={`x ${i + 1}`} onClick={() => click({ v: 'x', i: i + 1, j: 0 })}>
                    {v}
                  </button>
                </div>
              )
            })}
          </div>
        </div>
        <div>
          <div style={{ textAlign: 'center', marginBottom: 6 }}>
            <M>{'\\cb{A}'}</M>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '26px repeat(4, 44px)', gap: 3 }}>
            <span style={idxCss(false)}>i\j</span>
            {[1, 2, 3, 4].map((j) => (
              <span key={j} style={idxCss(s.v === 'A' && s.j === j && (!st.find || st.answered))}>
                {j}
              </span>
            ))}
            {XA.map((r, i) => (
              <div key={i} style={{ display: 'contents' }}>
                <span style={idxCss(s.v === 'A' && s.i === i + 1 && (!st.find || st.answered))}>{i + 1}</span>
                {r.map((v, j) => {
                  const show = s.v === 'A' && (!st.find || st.answered)
                  const on = show && s.i === i + 1 && s.j === j + 1
                  const cross = show && (s.i === i + 1 || s.j === j + 1)
                  return (
                    <button key={j} style={cellCss(on, cross)} aria-label={`A row ${i + 1} column ${j + 1}`} onClick={() => click({ v: 'A', i: i + 1, j: j + 1 })}>
                      {v}
                    </button>
                  )
                })}
              </div>
            ))}
          </div>
        </div>
      </div>
    </Figure>
  )
}

/* ---------- Figure 3: a double sum as a nested loop ---------- */
const BM = [
  [1, 2, 0, 3],
  [2, 1, 4, 1],
  [0, 3, 2, 2],
  [1, 0, 1, 5],
]
export function DoubleFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('notation-fig3', { m: 3, n: 4, rowsFirst: true, lower: false })
  const [t, setT] = useState(Infinity)
  const [playing, setPlaying] = useState(false)
  const nn = st.lower ? st.m : st.n
  const D = doubleSum(BM, st.m, nn, st.lower)
  const order: [number, number][] = []
  if (st.rowsFirst) for (let i = 0; i < st.m; i++) for (let j = 0; j < nn; j++) D.on(i, j) && order.push([i, j])
  else for (let j = 0; j < nn; j++) for (let i = 0; i < st.m; i++) D.on(i, j) && order.push([i, j])
  const tt = Math.min(t, order.length)
  const rank = new Map(order.map(([i, j], k) => [i * 4 + j, k]))
  const seen = (i: number, j: number) => (rank.get(i * 4 + j) ?? 1e9) < tt
  const runTot = order.slice(0, tt).reduce((a, [i, j]) => a + BM[i][j], 0)
  useLoop(() => (tt >= order.length ? setPlaying(false) : setT(tt + 1)), playing, 2.5)
  const upd = (p: Partial<typeof st>) => (set((s) => ({ ...s, ...p })), setT(Infinity), setPlaying(false))
  const groups = (st.rowsFirst ? range(0, st.m - 1) : range(0, nn - 1)).map((g) => order.filter(([i, j]) => (st.rowsFirst ? i : j) === g).map(([i, j]) => BM[i][j]))
  const head = st.lower ? (st.rowsFirst ? `\\sum_{i=1}^{\\ca{${st.m}}}\\sum_{j=1}^{i}` : `\\sum_{j=1}^{\\ca{${st.m}}}\\sum_{i=j}^{\\ca{${st.m}}}`) : st.rowsFirst ? `\\sum_{i=1}^{\\ca{${st.m}}}\\sum_{j=1}^{\\ca{${nn}}}` : `\\sum_{j=1}^{\\ca{${nn}}}\\sum_{i=1}^{\\ca{${st.m}}}`
  const src = `\\begin{aligned} ${head} \\cb{B_{ij}} &= ${groups.map((g) => `(${g.join('+')})`).join(' + ')} \\\\ &= ${groups.map((g) => g.reduce((a, b) => a + b, 0)).join(' + ')} = \\cd{${D.total}} \\end{aligned}`
  const C = 50
  const [X0, Y0] = [44, 30]
  const part = (i: number, j: number, byRow: boolean) => order.filter(([a, b], k) => k < tt && (byRow ? a === i : b === j)).reduce((s, [a, b]) => s + BM[a][b], 0)
  return (
    <Figure
      no={no}
      title="A double sum is a loop inside a loop"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setT(Infinity), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label={'\\ca{m}\\text{ (rows used)}'} value={st.m} min={1} max={4} step={1} digits={0} color="var(--ca)" onChange={(v) => upd({ m: v })} />
          {!st.lower && <Slider label={'\\ca{n}\\text{ (columns used)}'} value={st.n} min={1} max={4} step={1} digits={0} color="var(--ca)" onChange={(v) => upd({ n: v })} />}
          <Readout
            rows={[
              ['Cells visited', `${tt} of ${order.length}`],
              [<Key c="cd">{'\\text{running total}'}</Key>, String(runTot)],
            ]}
          />
          <div className="hint">
            {st.lower
              ? 'Only cells with j ≤ i count. Swapping the loop order changes the bounds: the inner index now starts at the outer one.'
              : 'Press Step and watch the visiting order. Switch the order: different path, same cells, same total.'}
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(v) => (v && tt >= order.length && setT(0), setPlaying(v))} onStep={() => setT(tt >= order.length ? 1 : tt + 1)} onReset={() => (setT(0), setPlaying(false))} />
          <Seg value={st.rowsFirst ? 'r' : 'c'} label="Loop order" options={[{ v: 'r', l: 'Rows first (inner j)' }, { v: 'c', l: 'Columns first (inner i)' }]} onChange={(v) => upd({ rowsFirst: v === 'r' })} />
          <Toggle checked={st.lower} onChange={(b) => upd({ lower: b })}>
            Only j ≤ i
          </Toggle>
        </>
      }
    >
      <div className="live" style={{ marginBottom: 8 }} dangerouslySetInnerHTML={{ __html: tex(src, true) }} />
      <svg viewBox={`0 0 ${X0 + 4 * C + 70} ${Y0 + 4 * C + 36}`} width="100%" role="img" aria-label={`Grid of B with ${order.length} cells in the sum, total ${D.total}`} style={{ display: 'block', maxWidth: 400, margin: '0 auto' }}>
        {[0, 1, 2, 3].map((j) => (
          <text key={'c' + j} x={X0 + j * C + C / 2} y={Y0 - 10} textAnchor="middle" style={{ font: '11px var(--mono)', fill: 'var(--ink-3)' }}>
            j={j + 1}
          </text>
        ))}
        {BM.map((r, i) => (
          <g key={i}>
            <text x={X0 - 8} y={Y0 + i * C + C / 2 + 4} textAnchor="end" style={{ font: '11px var(--mono)', fill: 'var(--ink-3)' }}>
              i={i + 1}
            </text>
            {r.map((v, j) => {
              const inS = D.on(i, j)
              const vis = inS && seen(i, j)
              const cur = inS && rank.get(i * 4 + j) === tt - 1 && tt < order.length
              return (
                <g key={j}>
                  <rect x={X0 + j * C + 2} y={Y0 + i * C + 2} width={C - 4} height={C - 4} rx={3} fill={!inS ? 'var(--paper-2)' : `color-mix(in oklab, var(--cb) ${vis ? 30 : 8}%, var(--sheet))`} stroke={cur ? 'var(--ca)' : 'none'} strokeWidth={2.5} />
                  <text x={X0 + j * C + C / 2} y={Y0 + i * C + C / 2 + 5} textAnchor="middle" style={{ font: '500 14px var(--mono)', fill: inS ? 'var(--ink)' : 'var(--ink-4)' }}>
                    {v}
                  </text>
                  {inS && (
                    <text x={X0 + j * C + 7} y={Y0 + i * C + 13} style={{ font: '9px var(--mono)', fill: 'var(--ink-3)' }}>
                      {(rank.get(i * 4 + j) ?? 0) + 1}
                    </text>
                  )}
                </g>
              )
            })}
            {st.rowsFirst && i < st.m && (
              <text x={X0 + 4 * C + 10} y={Y0 + i * C + C / 2 + 5} style={{ font: '600 13px var(--mono)', fill: 'var(--cd)' }}>
                → {part(i, 0, true)}
              </text>
            )}
          </g>
        ))}
        {!st.rowsFirst &&
          range(0, nn - 1).map((j) => (
            <text key={j} x={X0 + j * C + C / 2} y={Y0 + 4 * C + 22} textAnchor="middle" style={{ font: '600 13px var(--mono)', fill: 'var(--cd)' }}>
              ↓{part(0, j, false)}
            </text>
          ))}
      </svg>
    </Figure>
  )
}

/* ---------- Figure 4: the symbol table, evaluated on your own vector ---------- */
function SymbolFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('notation-fig4', { x: [2, -3, 5, 1] })
  const x = st.x
  const mx = Math.max(...x)
  const am = argmax(x)
  const nrm = Math.sqrt(x.reduce((a, v) => a + v * v, 0))
  const mean = x.reduce((a, b) => a + b, 0) / x.length
  const bad = x.findIndex((v) => v <= 0)
  const wit = x.findIndex((v) => v > 3)
  const p = (v: number) => (v < 0 ? `(${v})` : `${v}`)
  const rows: [string, string, string][] = [
    ['\\vx\\in\\R^4', 'x belongs to ("is in") the set of all lists of 4 real numbers', `\\cb{\\vx} = (${x.join(', ')})`],
    ['\\forall i', '"for all i": true only if it holds for every index', `\\forall i:\\ x_i > 0 \\;\\text{is}\\; ${bad < 0 ? '\\text{true}' : `\\text{false } (x_{${bad + 1}} = ${x[bad]})`}`],
    ['\\exists i', '"there exists an i": true if at least one index works', `\\exists i:\\ x_i > 3 \\;\\text{is}\\; ${wit >= 0 ? `\\text{true } (x_{${wit + 1}} = ${x[wit]})` : '\\text{false}'}`],
    ['\\max_i x_i', 'the largest value', `\\cd{${mx}}`],
    ['\\arg\\max_i x_i', 'the index (position) of the largest value', `\\ca{${am}}`],
    ['|x_2|', 'absolute value: distance from 0, sign dropped', `|${x[1]}| = ${Math.abs(x[1])}`],
    ['\\|\\vx\\|', 'norm: the length of the whole vector', `\\sqrt{${x.map((v) => `${p(v)}^2`).join('+')}} = ${fmt(nrm)}`],
    ['\\bar x', '"x bar": the mean of the entries', `\\tfrac14(${x.map(p).join('+')}) = ${fmt(mean)}`],
    ['\\hat y', '"y hat": an estimate or prediction of y', `\\text{guess the mean: }\\hat y = \\bar x = ${fmt(mean)}`],
    ['f:\\R^4\\to\\R', 'f takes 4 numbers in and gives 1 number out', `\\|\\cdot\\|\\text{ sends } \\vx \\mapsto ${fmt(nrm)}`],
    [':=', '"is defined as": introduces a new name', `\\bar x := \\tfrac1n\\textstyle\\sum_i x_i`],
  ]
  const td: CSSProperties = { padding: '6px 8px', borderBottom: '1px dashed var(--rule-2)', verticalAlign: 'middle' }
  return (
    <Figure
      no={no}
      title="Reading table, evaluated on your vector"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      foot={<span>Make every entry positive and watch the ∀ row flip to true. Move the largest entry and watch max and argmax disagree.</span>}
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: '4px 18px', marginBottom: 10 }}>
        {x.map((v, i) => (
          <Slider key={i} label={`\\cb{x_${i + 1}}`} value={v} min={-5} max={5} step={1} digits={0} color="var(--cb)" onChange={(nv) => set((s) => ({ x: s.x.map((w, k) => (k === i ? nv : w)) }))} />
        ))}
      </div>
      <div style={{ overflowX: 'auto' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13.5, background: 'var(--sheet)', borderRadius: 6 }}>
        <thead>
          <tr style={{ font: '600 11px var(--sans)', color: 'var(--ink-3)', textTransform: 'uppercase', letterSpacing: '0.06em', textAlign: 'left' }}>
            <th style={td}>Symbol</th>
            <th style={td}>Read it as</th>
            <th style={td}>On your vector</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([s, r, v]) => (
            <tr key={s}>
              <td style={{ ...td, whiteSpace: 'nowrap' }} dangerouslySetInnerHTML={{ __html: tex(s) }} />
              <td style={{ ...td, fontFamily: 'var(--sans)', color: 'var(--ink-2)', fontSize: 12.5 }}>{r}</td>
              <td style={{ ...td, whiteSpace: 'nowrap' }} dangerouslySetInnerHTML={{ __html: tex(v) }} />
            </tr>
          ))}
        </tbody>
      </table>
      </div>
    </Figure>
  )
}

export default function Notation() {
  return (
    <>
      <Question>
        A paper defines its loss as <M>{'L = \\frac{1}{n}\\sum_{i=1}^{n} (y_i - \\hat y_i)^2'}</M>. Can you read that line out loud, and could you compute it by hand?
      </Question>

      <Section id="intuition" no="§1" title="Intuition: notation is compressed instructions">
        <p>
          Maths notation is shorthand for instructions. A subscript is an <em>address</em>: <M>{'x_3'}</M> means “the third entry of the list <M>x</M>”. The big Greek letter{' '}
          <M>{'\\Sigma'}</M> (sigma, for Sum) is a loop that adds things up. <M>{'\\Pi'}</M> (pi, for Product) is the same loop, but it multiplies.
        </p>
        <MB>{'\\sum_{i=\\ca{1}}^{\\ca{4}} \\cb{i^2} = \\cb{1^2} + \\cb{2^2} + \\cb{3^2} + \\cb{4^2} = 1 + 4 + 9 + 16 = \\cd{30}'}</MB>
        <p>
          Read it as “the sum, for <M>i</M> from 1 to 4, of <M>i</M> squared”. There are three parts. The <span className="c-a">red numbers</span> under and over the sigma are where
          the counter <M>i</M> starts and stops. The <span className="c-b">blue term</span> says what to add, written in terms of <M>i</M>. The <span className="c-d">green result</span> is
          a single number.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Before touching the figure: what is <M>{'\\sum_{i=1}^{4} 2^i'}</M>?
          </>
        }
        answer={1}
        options={['16', '30', '31']}
        reveal="Pick the term 2^i with bounds 1 to 4 and read the expansion: 2 + 4 + 8 + 16 = 30. Then move the start to 0 and it becomes 31, because 2⁰ = 1 joins the sum."
      />
      <SumFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          To state the rule for any bounds, give them names: call the start <M>{'\\ca{m}'}</M> and the stop <M>{'\\ca{n}'}</M>. For any list of numbers{' '}
          <M>{'a_m, a_{m+1}, \\dots, a_n'}</M>, the sum and product are defined as:
        </p>
        <MB>{'\\sum_{i=\\ca{m}}^{\\ca{n}} \\cb{a_i} = \\cb{a_m} + \\cb{a_{m+1}} + \\dots + \\cb{a_n} \\qquad \\prod_{i=\\ca{m}}^{\\ca{n}} \\cb{a_i} = \\cb{a_m} \\times \\cb{a_{m+1}} \\times \\dots \\times \\cb{a_n}'}</MB>
        <p>
          In words: start the counter <M>i</M> at <M>{'\\ca{m}'}</M>, add (or multiply) the term, raise <M>i</M> by one, and stop after <M>{'i = \\ca{n}'}</M>. That makes{' '}
          <M>{'n - m + 1'}</M> terms, not <M>{'n - m'}</M>: from 3 to 5 there are three terms (3, 4, 5). The letter <M>i</M> is a placeholder, so{' '}
          <M>{'\\sum_{i=1}^{n} a_i'}</M> and <M>{'\\sum_{k=1}^{n} a_k'}</M> mean exactly the same thing.
        </p>
        <p>
          If the stop is below the start there are no terms. By convention the <em>empty sum</em> is 0 and the <em>empty product</em> is 1, the values that change nothing when you add or
          multiply by them. They are exactly the loop’s starting values in the figure. A few rules let you rearrange sums without expanding them:
        </p>
        <MB>{'\\sum_i c\\,a_i = c\\sum_i a_i \\qquad \\sum_i (a_i + b_i) = \\sum_i a_i + \\sum_i b_i \\qquad \\sum_{i=1}^{n} c = n\\,c'}</MB>
        <p>
          Read them as: a constant factor can move outside the sum; a sum of two things splits into two sums; adding the same <M>c</M> <M>n</M> times gives <M>{'nc'}</M>. One thing does{' '}
          <em>not</em> work in general: <M>{'\\sum_i a_i b_i'}</M> is usually different from <M>{'\\left(\\sum_i a_i\\right)\\left(\\sum_i b_i\\right)'}</M>. Try <M>{'a = b = (1, 1)'}</M>: the left side is 2, the right side is 4.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            The data vector in Figure 1 is <M>{'\\vx = (3, 1, 4, 1, 5, 9, 2, 6)'}</M>, so <M>{'n = 8'}</M>. Compute its mean <M>{'\\bar x = \\frac{1}{n}\\sum_{i=1}^{n} x_i'}</M>.
          </p>
          <ol>
            <li>
              Expand the sum: <M>{'x_1 + x_2 + \\dots + x_8 = 3 + 1 + 4 + 1 + 5 + 9 + 2 + 6'}</M>.
            </li>
            <li>
              Running totals: 3, 4, 8, 9, 14, 23, 25, <M>{'\\cd{31}'}</M>. These are the bar heights in the figure.
            </li>
            <li>
              Divide by the number of terms: <M>{'\\bar x = 31 / 8 = 3.875'}</M>.
            </li>
            <li>
              Product check: <M>{'\\prod_{i=1}^{4} i = 1\\times2\\times3\\times4 = 24'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>In Figure 1 pick the term x_i with bounds 1 to 8 for the 31, then switch to Π with term i and bounds 1 to 4 for the 24.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="A shortcut: adding 1 to n in one step">
        <p>
          Sums often have a closed form, a formula that skips the loop. The classic one is <M>{'\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}'}</M>. Here is why, writing the sum{' '}
          <M>S</M> forwards and backwards:
        </p>
        <Steps
          rows={[
            ['S = 1 + 2 + \\dots + (n-1) + n', 'The sum written forwards.'],
            ['S = n + (n-1) + \\dots + 2 + 1', 'The same sum written backwards. Order does not change a sum.'],
            ['2S = (n+1) + (n+1) + \\dots + (n+1)', 'Add the two lines column by column. Every column adds to n + 1.'],
            ['2S = n\\,(n+1)', 'There are n columns, so this is n copies of (n + 1).'],
            ['S = \\dfrac{n(n+1)}{2}', 'Divide both sides by 2. For n = 10 this gives 55; check it in Figure 1.'],
          ]}
        />
        <Deeper title="Why the empty product has to be 1">
          <p>
            Splitting a product at some point <M>k</M> should always work: <M>{'\\prod_{i=1}^{n} a_i = \\left(\\prod_{i=1}^{k} a_i\\right)\\left(\\prod_{i=k+1}^{n} a_i\\right)'}</M>. Take{' '}
            <M>{'k = n'}</M>. The second bracket has no terms, and the equation only stays true if that empty product equals 1. The same argument with sums forces the empty sum to be 0.
            This is also why <M>{'0! = 1'}</M> and <M>{'2^0 = 1'}</M>.
          </p>
        </Deeper>
      </Section>

      <Section id="indices" no="§5" title="Indices on vectors and matrices">
        <p>
          A vector <M>{'\\vx'}</M> with <M>n</M> entries is written <M>{'\\vx \\in \\R^n'}</M>, and <M>{'x_i'}</M> is entry number <M>i</M>. A matrix is a grid of numbers. If{' '}
          <M>{'A \\in \\R^{m\\times n}'}</M> it has <M>m</M> rows and <M>n</M> columns, and <M>{'A_{ij}'}</M> is the entry in row <M>i</M>, column <M>j</M>. Row always comes first.
        </p>
        <p>
          ML adds one more convention. A superscript in brackets, <M>{'\\vx^{(i)}'}</M>, means the <M>i</M>-th training example, not a power. So <M>{'x^{(i)}_j'}</M> is feature{' '}
          <M>j</M> of example <M>i</M>, which is <M>{'X_{ij}'}</M> when examples are stacked as rows of a data matrix <M>X</M>.
        </p>
      </Section>
      <IndexFigure no="2" />

      <Section id="double" no="§6" title="Double sums">
        <p>
          A double sum like <M>{'\\sum_{i=1}^{m}\\sum_{j=1}^{n} B_{ij}'}</M> is a loop inside a loop. For each value of the outer index <M>i</M>, the inner sum runs over every <M>j</M>{' '}
          and adds up row <M>i</M>. Then the outer sum adds the row totals.
        </p>
        <p>
          For finite sums the order can be swapped: add each column first, then the column totals. Same cells, same total. When the region is a triangle (only <M>{'j \\le i'}</M>), the
          swap changes the bounds, which is where most errors happen. Step through both orders below.
        </p>
      </Section>
      <DoubleFigure no="3" />

      <Section id="table" no="§7" title="The rest of the shorthand">
        <p>
          A handful of other symbols appear in almost every ML paper. The table below reads each one aloud and evaluates it on a vector you control, so every symbol is tied to a number.
          Pay attention to <M>{'\\max'}</M> versus <M>{'\\arg\\max'}</M>: one is a value, the other a position.
        </p>
      </Section>
      <SymbolFigure no="4" />

      <Section id="ml" no="§8" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Losses are averages.</strong> Mean squared error, <M>{'\\frac1n\\sum_{i=1}^{n}(y_i - \\hat y_i)^2'}</M>, is the mean of the squared gaps between each true value{' '}
            <M>{'y_i'}</M> and prediction <M>{'\\hat y_i'}</M>. You can now read the opening question.
          </p>
          <p>
            <strong>Models are sums.</strong> A linear model computes <M>{'\\hat y = \\sum_j w_j x_j + b'}</M>, a <Term t="dot">dot product</Term> of weights and features, plus a constant <M>b</M> called the bias.
          </p>
          <p>
            <strong>Likelihoods are products.</strong> If the examples are independent, the probability a model gives to all the labels in a dataset is <M>{'\\prod_i p(y_i \\mid x_i)'}</M>, the product of the probabilities of each label <M>{'y_i'}</M> given its input <M>{'x_i'}</M>. Products of many small numbers vanish, so ML takes logs and
            gets a sum instead (the exponents and logarithms lesson).
          </p>
          <p style={{ margin: 0 }}>
            <strong>Predictions use argmax.</strong> A classifier outputs a probability per class and predicts <M>{'\\arg\\max_k p_k'}</M>, the class with the highest probability.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§9" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Off-by-one counts.</strong> <M>{'\\sum_{i=3}^{7}'}</M> has <M>{'7 - 3 + 1 = 5'}</M> terms, not 4.
            </>,
            <>
              <strong>Swapping row and column.</strong> <M>{'A_{32}'}</M> is row 3, column 2. In Python, which counts from 0, it is also shifted by one: <code>A[2][1]</code>.
            </>,
            <>
              <strong>Squaring the sum instead of summing squares.</strong> <M>{'\\sum_i x_i^2'}</M> squares each entry, then adds. <M>{'(\\sum_i x_i)^2'}</M> adds first, then squares. For{' '}
              <M>{'(1, 2)'}</M> these are 5 and 9.
            </>,
            <>
              <strong>Reading argmax as a value.</strong> <M>{'\\arg\\max_i x_i'}</M> is an index. For <M>{'(0.1, 0.7, 0.2)'}</M> it is 2, not 0.7.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§10" title="Check your understanding">
        <NumQ
          id="sum-odd"
          prompt={
            <>
              Compute <M>{'\\sum_{i=2}^{5} (2i - 1)'}</M>.
            </>
          }
          answer={24}
          tol={0}
          hint="Substitute i = 2, 3, 4, 5 into 2i − 1 to get four terms, then add them."
          solution={<M>{'3 + 5 + 7 + 9 = 24'}</M>}
        />
        <NumQ
          id="double"
          prompt={
            <>
              Compute <M>{'\\sum_{i=1}^{2}\\sum_{j=1}^{3} (i + j)'}</M>.
            </>
          }
          answer={21}
          tol={0}
          hint="Fix i = 1 and add over j = 1, 2, 3. Then do the same for i = 2. Add the two results."
          solution={<M>{'i=1: (2+3+4) = 9,\\quad i=2: (3+4+5) = 12,\\quad 9 + 12 = 21'}</M>}
        />
        <MCQ
          id="aij"
          prompt={
            <>
              <M>{'A \\in \\R^{3\\times 4}'}</M>. Which entry is <M>{'A_{23}'}</M>?
            </>
          }
          choices={[
            { t: 'Row 2, column 3', ok: true, why: 'The first index is the row, the second the column. A 3 × 4 matrix has 3 rows and 4 columns, so row 2, column 3 exists.' },
            { t: 'Row 3, column 2', why: 'That is A₃₂. The first subscript always names the row.' },
            { t: 'The 23rd entry, counting along rows', why: 'The two digits are two separate indices, row 2 and column 3. A 3 × 4 matrix has only 12 entries.' },
          ]}
        />
        <MCQ
          id="argmax"
          prompt={
            <>
              A classifier outputs <M>{'p = (0.1, 0.7, 0.2)'}</M> for classes 1, 2, 3. What is <M>{'\\arg\\max_k p_k'}</M>?
            </>
          }
          choices={[
            { t: '0.7', why: 'That is max_k p_k, the largest value. argmax asks where it is.' },
            { t: '2', ok: true, why: 'The largest probability, 0.7, sits at index 2, so the predicted class is 2.' },
            { t: '1.0', why: 'That is the sum of the probabilities, which is always 1 for a probability vector.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        You can now read the symbols. The functions lesson looks at what they describe: variables, equations, and functions as machines that turn an input into an output.
      </Callout>
    </>
  )
}
