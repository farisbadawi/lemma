import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { broadcastShape, fmtShape, mseTrap, parseShape, size, type Shape } from '../math/broadcasting'
import { mulberry32, randn } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { REDUCED, easeOut } from '../ui/motion'
import { MatrixView } from '../ui/viz'
import { M, MB, fmt, tex } from '../ui/Tex'

const LBL = { font: '11.5px var(--sans)', fill: 'var(--ink-3)' }
const tint = (c: string, p: number) => `color-mix(in oklab, ${c} ${p}%, var(--sheet))`
const CODE = { font: '12.5px/1.6 var(--mono)', background: 'var(--sheet)', border: '1px solid var(--rule-2)', borderRadius: 6, padding: '10px 12px', margin: 0, overflowX: 'auto' as const, whiteSpace: 'pre' as const }

/* ---------- Figure 1 (signature): the broadcast machine ---------- */

const PRESETS: Record<string, [string, string]> = {
  '(3, 1) + (1, 4)': ['(3, 1)', '(1, 4)'],
  'Bias: (6, 4) + (4,)': ['(6, 4)', '(4,)'],
  '(5, 4) + (5,)': ['(5, 4)', '(5,)'],
  '(6, 1) + (6,)': ['(6, 1)', '(6,)'],
  '(8, 1, 6, 1) + (7, 1, 5)': ['(8, 1, 6, 1)', '(7, 1, 5)'],
  '(2, 3) + (3, 2)': ['(2, 3)', '(3, 2)'],
}
const CAP = 8
/** The last two axes of a shape as (rows, cols); missing axes count as 1. Leading axes multiply into `lead`. */
const view = (s: Shape) => ({ r: s.length >= 2 ? s[s.length - 2] : 1, c: s.length >= 1 ? s[s.length - 1] : 1, lead: s.slice(0, -2).reduce((p, d) => p * d, 1) })
const valA = (i: number, j: number) => 10 * i + j
const valB = (i: number, j: number) => 10 * i + j + 1

function ShapeInput({ label, value, onChange, color, bad }: { label: string; value: string; onChange: (v: string) => void; color: string; bad: boolean }) {
  return (
    <label style={{ display: 'grid', gap: 4, fontSize: 12.5, color: 'var(--ink-2)' }}>
      <span>
        <i className="swatch" style={{ background: color }} />
        {label}
      </span>
      <input
        value={value}
        onChange={(e) => onChange(e.target.value)}
        spellCheck={false}
        aria-label={`${label} shape`}
        style={{ height: 34, padding: '0 10px', border: `1px solid ${bad ? 'var(--neg)' : 'var(--rule)'}`, borderRadius: 6, background: 'var(--paper)', font: '500 14px var(--mono)', color: 'var(--ink)' }}
      />
      {bad && <span style={{ color: 'var(--neg)', fontSize: 12 }}>Write positive whole numbers, like (3, 1) or (4,).</span>}
    </label>
  )
}

export function BroadcastFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('broadcasting-fig1', { a: '(3, 1)', b: '(1, 4)' })
  const pa = parseShape(st.a)
  const pb = parseShape(st.b)
  const [k, setK] = useState(1)
  useLoop(() => setK((v) => Math.min(1, v + 1 / 45)), k < 1, 60)
  const key = `${pa?.join(',')}|${pb?.join(',')}`
  const first = useRef(true)
  useEffect(() => {
    if (first.current) {
      first.current = false
      return
    }
    if (!REDUCED) setK(0)
  }, [key])
  const r = pa && pb ? broadcastShape(pa, pb) : null
  const e = easeOut(k)
  const va = view(pa ?? [])
  const vb = view(pb ?? [])
  const out = r && r.ok ? view(r.shape) : null
  const R = Math.min(CAP, out ? out.r : Math.max(va.r, vb.r))
  const C = Math.min(CAP, out ? out.c : Math.max(va.c, vb.c))
  const cs = Math.min(30, Math.floor(150 / C), Math.floor(200 / R))
  const gap = 56
  const X0 = 20
  const xs = [X0, X0 + C * cs + gap, X0 + 2 * (C * cs + gap)]
  const Y0 = 70
  const errAxis = r && !r.ok ? r.axis : 0

  const operand = (v: { r: number; c: number; lead: number }, x0: number, color: string, val: (i: number, j: number) => number, name: string) => {
    const rows = Math.min(CAP, v.r)
    const cols = Math.min(CAP, v.c)
    const stretch = !!out
    const RR = stretch ? R : rows
    const CC = stretch ? C : cols
    const copies: ReactNode[] = []
    const originals: ReactNode[] = []
    for (let i = 0; i < RR; i++)
      for (let j = 0; j < CC; j++) {
        const si = v.r === 1 ? 0 : i
        const sj = v.c === 1 ? 0 : j
        const copy = si !== i || sj !== j
        const x = x0 + (sj + (j - sj) * e) * cs
        const y = Y0 + (si + (i - si) * e) * cs
        ;(copy ? copies : originals).push(
          <g key={`${name}${i}-${j}`} opacity={copy ? 0.25 + 0.5 * e : 1}>
            <rect x={x + 1} y={y + 1} width={cs - 2} height={cs - 2} rx={3} fill={copy ? tint('var(--ce)', 14) : tint(color, 22)} stroke={copy ? 'var(--ce)' : color} strokeWidth={copy ? 0.8 : 1} strokeDasharray={copy ? '3 2' : undefined} />
            {cs >= 18 && (
              <text x={x + cs / 2} y={y + cs / 2 + 4} textAnchor="middle" style={{ font: `500 ${cs >= 26 ? 11.5 : 10}px var(--mono)`, fill: copy ? 'var(--ce)' : 'var(--ink)' }}>
                {val(si, sj)}
              </text>
            )}
          </g>,
        )
      }
    const ghosts = Math.min(2, v.lead - 1)
    return (
      <g>
        {Array.from({ length: ghosts }, (_, g) => ghosts - g).map((g) => (
          <rect key={g} x={x0 + g * 6} y={Y0 - g * 6} width={CC * cs} height={RR * cs} rx={4} fill="var(--sheet)" stroke="var(--ink-4)" />
        ))}
        {copies}
        {originals}
        {stretch && v.c === 1 && C > 1 && (
          <text x={x0 + cs + 4} y={Y0 - 8} style={{ ...LBL, fill: 'var(--ce)' }}>
            → copied across {out!.c}
          </text>
        )}
        {stretch && v.r === 1 && R > 1 && (
          <text x={x0 - 6} y={Y0 + cs * 1.5} textAnchor="end" style={{ ...LBL, fill: 'var(--ce)' }} transform={`rotate(-90 ${x0 - 6} ${Y0 + cs * 1.5})`}>
            copied down {out!.r}
          </text>
        )}
        {!stretch && r && !r.ok && errAxis === -1 && <line x1={x0} x2={x0 + cols * cs} y1={Y0 + rows * cs + 4} y2={Y0 + rows * cs + 4} stroke="var(--neg)" strokeWidth={3} strokeLinecap="round" />}
        {!stretch && r && !r.ok && errAxis === -2 && <line x1={x0 - 4} x2={x0 - 4} y1={Y0} y2={Y0 + rows * cs} stroke="var(--neg)" strokeWidth={3} strokeLinecap="round" />}
      </g>
    )
  }

  const n = r ? r.axes.length : 0
  const axisRows = r
    ? [
        { name: 'A', color: 'var(--ca)', dims: r.axes.map((x) => x.a) },
        { name: 'B', color: 'var(--cb)', dims: r.axes.map((x) => x.b) },
      ]
    : []
  return (
    <Figure
      no={no}
      title="Broadcasting: right-align, then stretch the 1s"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <ShapeInput label="A" value={st.a} color="var(--ca)" bad={!pa} onChange={(a) => set((q) => ({ ...q, a }))} />
          <ShapeInput label="B" value={st.b} color="var(--cb)" bad={!pb} onChange={(b) => set((q) => ({ ...q, b }))} />
          {r && (
            <div className="live" style={{ display: 'grid', gap: 2 }}>
              {r.axes.map((x, i) => (
                <div
                  key={i}
                  dangerouslySetInnerHTML={{
                    __html: tex(`\\text{axis } ${i - n}:\\ \\ca{${x.a ?? '\\cdot'}}\\ \\&\\ \\cb{${x.b ?? '\\cdot'}} \\;\\to\\; ${x.kind === 'error' ? '\\textsf{error}' : `\\cd{${x.out}}`}`),
                  }}
                />
              ))}
              {r.axes.length === 0 && <div dangerouslySetInnerHTML={{ __html: tex('\\text{two scalars: result } ()') }} />}
            </div>
          )}
          {r && !r.ok && <div style={{ font: '500 11.5px/1.45 var(--mono)', color: 'var(--neg)', background: 'color-mix(in oklab, var(--neg) 7%, transparent)', borderRadius: 6, padding: '7px 9px' }}>{r.error}</div>}
          {r && (
            <Readout
              rows={[
                [<Key c="cd">{'\\text{result shape}'}</Key>, r.ok ? fmtShape(r.shape) : 'none'],
                ['Numbers in the result', r.ok ? size(r.shape).toLocaleString('en-US') : 'none'],
                ['Numbers actually stored in A and B', (size(pa!) + size(pb!)).toLocaleString('en-US')],
              ]}
            />
          )}
          <div className="hint">Violet dashed cells are stretched copies. They are never stored: the library reads the same number again.</div>
        </>
      }
      foot={
        <>
          <Seg value="" label="Presets" options={Object.keys(PRESETS).map((v) => ({ v, l: v }))} onChange={(p) => set({ a: PRESETS[p][0], b: PRESETS[p][1] })} />
          {!REDUCED && (
            <button className="btn" onClick={() => setK(0)} disabled={!r || !r.ok || k < 1}>
              <Icon name="play" size={13} /> Replay stretch
            </button>
          )}
        </>
      }
    >
      {r && (
        <div style={{ display: 'grid', gridTemplateColumns: `56px repeat(${Math.max(1, n)}, minmax(38px, 60px))`, justifyContent: 'end', gap: 3, font: '500 13px var(--mono)', margin: '4px 8px 10px auto', width: 'fit-content' }} role="table" aria-label="Shapes aligned on the right">
          <span style={{ color: 'var(--ink-4)', fontSize: 11, alignSelf: 'end' }}>axis</span>
          {r.axes.map((_, i) => (
            <span key={i} style={{ color: 'var(--ink-4)', fontSize: 11, textAlign: 'center' }}>
              {String(i - n).replace('-', '−')}
            </span>
          ))}
          {axisRows.map((row) => (
            <div key={row.name} style={{ display: 'contents' }}>
              <span style={{ color: row.color }}>{row.name}</span>
              {row.dims.map((d, i) => {
                const kind = r.axes[i].kind
                const stretched = d === 1 && (r.axes[i].out ?? 1) > 1
                return (
                  <span
                    key={i}
                    title={d === null ? 'missing: treated as 1' : stretched ? 'size 1: stretched' : ''}
                    style={{
                      textAlign: 'center',
                      padding: '4px 0',
                      borderRadius: 4,
                      color: d === null ? 'var(--ink-4)' : stretched ? 'var(--ce)' : 'var(--ink)',
                      border: d === null ? '1px dashed var(--ink-4)' : `1px solid ${kind === 'error' ? 'var(--neg)' : 'var(--rule-2)'}`,
                      background: kind === 'error' ? 'color-mix(in oklab, var(--neg) 10%, transparent)' : stretched ? tint('var(--ce)', 10) : 'var(--sheet)',
                      transition: 'background 250ms, color 250ms',
                    }}
                  >
                    {d ?? '1'}
                  </span>
                )
              })}
            </div>
          ))}
          <span style={{ color: 'var(--cd)' }}>A+B</span>
          {r.axes.map((x, i) => (
            <span key={i} style={{ textAlign: 'center', padding: '4px 0', borderRadius: 4, borderTop: '2px solid var(--ink-3)', color: x.kind === 'error' ? 'var(--neg)' : 'var(--cd)', fontWeight: 600 }}>
              {x.out ?? '✕'}
            </span>
          ))}
        </div>
      )}
      <svg viewBox={`0 0 ${xs[2] + C * cs + 30} ${Y0 + R * cs + 46}`} width="100%" role="img" aria-label="The two operands, stretched to the result shape, and the result" style={{ display: 'block', maxHeight: 360 }}>
        {pa && operand(va, xs[0], 'var(--ca)', valA, 'a')}
        {pb && operand(vb, xs[1], 'var(--cb)', valB, 'b')}
        <text x={xs[1] - gap / 2} y={Y0 + (R * cs) / 2 + 6} textAnchor="middle" style={{ font: '400 22px var(--serif)', fill: 'var(--ink-3)' }}>
          +
        </text>
        <text x={xs[2] - gap / 2} y={Y0 + (R * cs) / 2 + 6} textAnchor="middle" style={{ font: '400 22px var(--serif)', fill: 'var(--ink-3)' }}>
          =
        </text>
        {out ? (
          <g opacity={0.15 + 0.85 * e}>
            {Array.from({ length: Math.min(2, out.lead - 1) }, (_, g) => Math.min(2, out.lead - 1) - g).map((g) => (
                <rect key={g} x={xs[2] + g * 6} y={Y0 - g * 6} width={C * cs} height={R * cs} rx={4} fill="var(--sheet)" stroke="var(--ink-4)" />
              ))}
            {Array.from({ length: R }, (_, i) =>
              Array.from({ length: C }, (_, j) => {
                const v = valA(va.r === 1 ? 0 : i, va.c === 1 ? 0 : j) + valB(vb.r === 1 ? 0 : i, vb.c === 1 ? 0 : j)
                return (
                  <g key={`${i}-${j}`}>
                    <rect x={xs[2] + j * cs + 1} y={Y0 + i * cs + 1} width={cs - 2} height={cs - 2} rx={3} fill={tint('var(--cd)', 22)} stroke="var(--cd)" />
                    {cs >= 18 && (
                      <text x={xs[2] + j * cs + cs / 2} y={Y0 + i * cs + cs / 2 + 4} textAnchor="middle" style={{ font: `500 ${cs >= 26 ? 11.5 : 10}px var(--mono)`, fill: 'var(--ink)' }}>
                        {v}
                      </text>
                    )}
                  </g>
                )
              }),
            )}
          </g>
        ) : (
          r && (
            <g>
              <rect x={xs[2]} y={Y0} width={Math.max(2, C) * cs} height={Math.max(2, R) * cs} rx={5} fill="none" stroke="var(--neg)" strokeDasharray="5 4" />
              <text x={xs[2] + (Math.max(2, C) * cs) / 2} y={Y0 + (Math.max(2, R) * cs) / 2 + 5} textAnchor="middle" style={{ font: '600 15px var(--sans)', fill: 'var(--neg)' }}>
                ?
              </text>
            </g>
          )
        )}
        {pa && (
          <text x={xs[0]} y={Y0 + R * cs + 26} style={{ ...LBL, fill: 'var(--ca)' }}>
            A {fmtShape(pa)}
          </text>
        )}
        {pb && (
          <text x={xs[1]} y={Y0 + R * cs + 26} style={{ ...LBL, fill: 'var(--cb)' }}>
            B {fmtShape(pb)}
          </text>
        )}
        <text x={xs[2]} y={Y0 + R * cs + 26} style={{ ...LBL, fill: r && r.ok ? 'var(--cd)' : 'var(--neg)' }}>
          {r ? (r.ok ? `A + B ${fmtShape(r.shape)}` : 'no result') : ''}
        </text>
        {(out ? out.r > CAP || out.c > CAP : false) && (
          <text x={xs[2]} y={Y0 + R * cs + 40} style={LBL}>
            showing the first {CAP} rows and columns
          </text>
        )}
        {out && out.lead > 1 && (
          <text x={xs[0]} y={Y0 - 40} style={LBL}>
            leading axes: each grid is one of {out.lead.toLocaleString('en-US')} stacked {R} × {C} slices
          </text>
        )}
      </svg>
    </Figure>
  )
}

/* ---------- Figure 2: the (N,) vs (N,1) trap ---------- */

function trapData(N: number, seed: number) {
  const r = mulberry32(seed)
  const y = Array.from({ length: N }, () => +(2 + 3 * r()).toFixed(1))
  const noise = Array.from({ length: N }, () => +(0.3 * randn(r)).toFixed(1))
  return { y, noise }
}

export function TrapFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('broadcasting-fig2', { N: 5, perfect: false, fixed: false })
  const N = Math.max(2, Math.min(8, Math.round(st.N)))
  const { y, noise } = useMemo(() => trapData(N, 3), [N])
  const pred = y.map((v, i) => +(v + (st.perfect ? 0 : noise[i])).toFixed(1))
  const t = mseTrap(pred, y)
  const D = st.fixed ? [pred.map((p, i) => +(p - y[i]).toFixed(2))] : pred.map((p) => y.map((v) => +(p - v).toFixed(2)))
  return (
    <Figure
      no={no}
      title="One missing axis turns a loss into the wrong number"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="N\ \text{(examples)}" value={N} min={2} max={8} step={1} digits={0} color="var(--cb)" onChange={(v) => set((q) => ({ ...q, N: v }))} />
          <Toggle checked={st.perfect} onChange={(perfect) => set((q) => ({ ...q, perfect }))}>
            Perfect predictions
          </Toggle>
          <Toggle checked={st.fixed} onChange={(fixed) => set((q) => ({ ...q, fixed }))}>
            Fix: <code>pred.squeeze(-1)</code>
          </Toggle>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(st.fixed ? `(${N},) - (${N},) \\to \\cd{(${N},)}` : `\\ca{(${N}, 1)} - \\cb{(${N},)} \\to \\ca{(${N}, ${N})}`, true) }} />
          <Readout
            rows={[
              [<Key c="cd">{'\\text{intended MSE (diagonal)}'}</Key>, fmt(t.right, 3)],
              [<Key c="ca">{'\\text{computed MSE}'}</Key>, fmt(st.fixed ? t.right : t.wrong, 3)],
            ]}
          />
          <div className="hint">
            {st.fixed
              ? 'With matching shapes each prediction meets only its own target.'
              : st.perfect
                ? 'Every prediction is exact, yet the computed loss is far from 0: it compares every prediction with every target.'
                : 'Only the outlined diagonal compares a prediction with its own target. The rest are meaningless pairs.'}
          </div>
        </>
      }
    >
      <pre style={CODE}>
        {`pred = model(x)                  # shape (${N}, 1): one output column\ny    = targets                   # shape (${N},)\nloss = ((pred - y) ** 2).mean()  # ${st.fixed ? `fixed: (${N},) - (${N},)` : `broadcasts to (${N}, ${N})!`}`}
      </pre>
      <div style={{ display: 'flex', justifyContent: 'center', padding: '14px 0 4px' }}>
        <MatrixView
          A={D}
          color="var(--ca)"
          rows={st.fixed ? ['diff'] : pred.map((p) => `p=${p.toFixed(1)}`)}
          cols={y.map((v) => `y=${v.toFixed(1)}`)}
          cell={58}
          highlight={(i, j) => (st.fixed ? true : i === j)}
          label={<span style={{ color: 'var(--ink-3)' }}>{st.fixed ? 'pred − y, one entry per example' : 'pred − y: entry (i, j) is prediction i minus target j'}</span>}
        />
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <BroadcastFigure />
    <TrapFigure />
  </>
)

const SNIPPET = `function broadcastShape(a: number[], b: number[]): number[] {
  const n = Math.max(a.length, b.length)
  const A = [...Array(n - a.length).fill(1), ...a] // pad on the left with 1s
  const B = [...Array(n - b.length).fill(1), ...b]
  return A.map((da, k) => {
    const db = B[k]
    if (da === db || db === 1) return da  // equal, or B is stretched
    if (da === 1) return db               // A is stretched
    throw new Error(\`axis \${k - n}: sizes \${da} and \${db}\`)
  })
}`

export default function Broadcasting() {
  return (
    <>
      <Question>You add a bias of shape (m,) to a batch of shape (B, m) and it just works. What rule lets tensors of different shapes combine, and when does that rule quietly compute the wrong thing?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Elementwise operations such as <M>+</M>, <M>-</M> and <M>\times</M> pair numbers position by position, so the shapes ought to match. Yet one operand is often “the same for every
          row”: a bias added to every example, or a mean subtracted from every column. Broadcasting lets you write <code>X + b</code> without copying <code>b</code> once per row.
        </p>
        <p>
          The idea is one convention. An axis of size 1 means “this value applies all along the axis”, so the library stretches it to match the other tensor, as if it had been copied. No copy
          is made in memory. Axes missing on the left count as size 1.
        </p>
      </Section>

      <Predict prompt={<>What is the shape of a <M>{'(3, 1)'}</M> tensor plus a <M>{'(1, 4)'}</M> tensor?</>} answer={0} options={['(3, 4)', '(3, 1)', '(1, 4)', 'An error']} reveal="Each operand has a size-1 axis, and each is stretched along it. Press Replay stretch to watch the copies fan out." />
      <BroadcastFigure no="1" />

      <Section id="rule" no="§2" title="The rule">
        <p>Write the two shapes right-aligned. Then, on every axis, compare the two sizes <M>{'\\ca{d_A}'}</M> and <M>{'\\cb{d_B}'}</M>:</p>
        <MB>{'\\cd{d_{\\text{out}}} = \\begin{cases} d_A & \\text{if } d_A = d_B \\\\ d_B & \\text{if } d_A = 1 \\\\ d_A & \\text{if } d_B = 1 \\\\ \\text{error} & \\text{otherwise} \\end{cases}'}</MB>
        <p>
          In words: on each axis the sizes must agree, or one of them must be 1, and that 1 is stretched to the other size. A missing axis on the left is treated as a 1. The values follow the
          same idea: a stretched axis always reads its only entry.
        </p>
        <MB>{'\\cd{C_{ij}} = \\ca{A_{\\hat\\imath\\,\\hat\\jmath}} + \\cb{B_{\\tilde\\imath\\,\\tilde\\jmath}},\\qquad \\hat\\imath = \\begin{cases} 1 & \\text{if A has one row} \\\\ i & \\text{otherwise}\\end{cases}'}</MB>
        <p>
          In words: entry <M>{'(i, j)'}</M> of the result adds the entry of <M>A</M> and the entry of <M>B</M> at that position, where a size-1 axis always uses position 1. The hatted and
          tilded indices are defined the same way for columns and for <M>B</M>.
        </p>
        <p>Here is the rule applied to NumPy’s own documentation example, which you can enter in Figure 1:</p>
        <Steps
          rows={[
            ['(8, 1, 6, 1) \\text{ and } (\\mathbf{1}, 7, 1, 5)', 'Right-align. B has one axis fewer, so pad it on the left with a 1 (bold).'],
            ['\\text{axis } -1:\\ 1 \\;\\&\\; 5 \\to 5', 'A has size 1 here, so A is stretched to 5.'],
            ['\\text{axis } -2:\\ 6 \\;\\&\\; 1 \\to 6', 'Now B has size 1, so B is stretched to 6.'],
            ['\\text{axis } -3:\\ 1 \\;\\&\\; 7 \\to 7', 'A is stretched to 7.'],
            ['\\text{axis } -4:\\ 8 \\;\\&\\; \\mathbf{1} \\to 8', 'B gains this axis and is stretched to 8.'],
            ['(8, 7, 6, 5): 1680 \\text{ numbers}', 'Multiply the sizes. A holds only 48 numbers and B 35; the rest are reads of the same values.'],
          ]}
        />
        <Deeper title="The rule as code (the version this lesson’s figures run is tested)">
          <pre style={CODE}>{SNIPPET}</pre>
        </Deeper>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Take the column <M>{'A = (0, 10, 20)^\\top'}</M> of shape <M>{'(3, 1)'}</M> and the row <M>{'B = (1, 2, 3, 4)'}</M> of shape <M>{'(1, 4)'}</M>, the first preset of Figure 1.
          </p>
          <ol>
            <li>Shapes: axis −1 is 1 and 4, giving 4; axis −2 is 3 and 1, giving 3. The result has shape (3, 4).</li>
            <li>
              Values: entry <M>{'(i, j)'}</M> is row <M>i</M> of the column plus column <M>j</M> of the row:
              <MB>{'\\begin{pmatrix}0\\\\10\\\\20\\end{pmatrix} + \\begin{pmatrix}1 & 2 & 3 & 4\\end{pmatrix} = \\begin{pmatrix}1 & 2 & 3 & 4\\\\ 11 & 12 & 13 & 14\\\\ 21 & 22 & 23 & 24\\end{pmatrix}'}</MB>
              The tens digit comes from <M>A</M>, the units from <M>B</M>.
            </li>
            <li>
              Now try <M>{'(5, 4) + (5,)'}</M>. Right-aligned, axis −1 compares 4 with 5. Neither is 1, so it is an error, even though both shapes contain a 5.
            </li>
          </ol>
        </Worked>
      </Section>

      <Section id="trap" no="§4" title="The (N,) versus (N, 1) trap">
        <p>
          A regression network’s last layer, <code>Linear(d, 1)</code>, outputs shape <M>{'\\ca{(N, 1)}'}</M>: one column. The targets are usually stored as <M>{'\\cb{(N,)}'}</M>. Subtract them and
          broadcasting pads the targets to <M>{'(1, N)'}</M>, then stretches both: the result is <M>{'(N, N)'}</M>, every prediction minus every target. No error is raised.
        </p>
      </Section>
      <TrapFigure no="2" />
      <p>Turn on Perfect predictions. The intended loss drops to 0, but the computed one does not. It has a clean formula:</p>
      <Steps
        rows={[
          ['\\tfrac{1}{N^2}\\textstyle\\sum_{i,j}(y_i - y_j)^2', 'With perfect predictions p_i = y_i, the broadcast loss averages every pair (i, j).'],
          ['= \\tfrac{1}{N^2}\\textstyle\\sum_{i,j}\\bigl(y_i^2 - 2y_iy_j + y_j^2\\bigr)', 'Expand the square.'],
          ['= \\overline{y^2} - 2\\,\\bar y^{\\,2} + \\overline{y^2}', 'Average each term over all pairs. The middle term factors into (mean of y) times (mean of y).'],
          ['= 2\\bigl(\\overline{y^2} - \\bar y^{\\,2}\\bigr) = 2\\,\\text{Var}(y)', 'Mean of the square minus square of the mean is the variance.'],
        ]}
      />
      <p>So perfect predictions score twice the variance of the targets, not 0. Predicting the mean of all targets every time scores only <M>{'\\text{Var}(y)'}</M>, which is the lowest value the buggy loss can reach. Gradient descent on it therefore pushes every prediction towards that mean, and the model learns nothing useful.</p>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Biases.</strong> A dense layer computes <M>{'XW + \\mathbf b'}</M> with <M>{'XW'}</M> of shape <M>{'(B, m)'}</M> and <M>{'\\mathbf b'}</M> of shape <M>{'(m,)'}</M>.
          </p>
          <p>
            <strong>Normalization.</strong> <code>x - x.mean(dim=-1, keepdim=True)</code> subtracts a <M>{'(B, 1)'}</M> column of means from a <M>{'(B, d)'}</M> batch. <code>keepdim</code> keeps
            the size-1 axis so the alignment is right.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Attention masks and pairwise distances.</strong> A mask of shape <M>{'(B, 1, 1, T)'}</M> is added to scores of shape <M>{'(B, h, T, T)'}</M>, and{' '}
            <M>{'(N, 1, d) - (1, M, d)'}</M> gives all <M>{'N\\times M'}</M> pairwise differences in one line.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Mixing (N,) and (N, 1).</strong> The result is silently <M>{'(N, N)'}</M>. Check shapes before a loss, or <code>squeeze</code> the output column.
            </>,
            <>
              <strong>Reducing without keepdim.</strong> <code>x.mean(dim=1)</code> on a <M>{'(B, d)'}</M> batch gives <M>{'(B,)'}</M>, which aligns with the <M>d</M> axis. It errors, unless{' '}
              <M>{'B = d'}</M>, in which case it silently subtracts the wrong means.
            </>,
            <>
              <strong>Aligning on the left.</strong> <M>{'(3,) + (3, 4)'}</M> fails: right-aligned, the 3 meets the 4. Write <M>{'(3, 1)'}</M> to mean “one value per row”.
            </>,
            <>
              <strong>Assuming the result is cheap.</strong> The inputs are not copied, but the output is full size. <M>{'(N, 1) + (1, N)'}</M> with <M>{'N = 10^5'}</M> allocates{' '}
              <M>{'10^{10}'}</M> numbers.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="count"
          prompt={
            <>
              How many numbers are in the result of <M>{'(4, 1, 3) + (5, 1)'}</M>?
            </>
          }
          answer={60}
          tol={0}
          hint="Right-align: (4, 1, 3) and (1, 5, 1). Find each axis size, then multiply."
          solution={<M>{'(4, 5, 3) \\Rightarrow 4\\cdot5\\cdot3 = 60'}</M>}
        />
        <NumQ
          id="trap"
          prompt={
            <>
              Targets <M>{'y = (1, 3)'}</M> have shape <M>{'(2,)'}</M>. A model predicts them perfectly but outputs shape <M>{'(2, 1)'}</M>. What does <code>((pred - y)**2).mean()</code> return?
            </>
          }
          answer={2}
          tol={0}
          hint="Write the 2 × 2 matrix of p_i − y_j, square every entry, and average all four."
          solution={
            <>
              Entries <M>{'0, -2, 2, 0'}</M>; squares <M>{'0, 4, 4, 0'}</M>; mean <M>{'8/4 = 2'}</M>, which is <M>{'2\\,\\text{Var}(y) = 2\\times1'}</M>.
            </>
          }
        />
        <MCQ
          id="bias"
          prompt={
            <>
              Which of these adds one bias per column to a <M>{'(32, 10)'}</M> batch?
            </>
          }
          choices={[
            { t: <M>{'(10,)'}</M>, ok: true, why: 'Right-aligned, 10 meets 10, and the missing axis is stretched to 32: one value per column, shared by all rows.' },
            { t: <M>{'(32,)'}</M>, why: 'Right-aligned, 32 meets 10 and neither is 1: an error. To add one value per row you would need (32, 1).' },
            { t: <M>{'(10, 1)'}</M>, why: 'Right-aligned, 1 meets 10 (fine) but 10 meets 32 (error).' },
            { t: <M>{'(1, 32)'}</M>, why: 'The last axis compares 32 with 10: an error.' },
          ]}
        />
        <MCQ
          id="mask"
          prompt={
            <>
              Scores have shape <M>{'(B, h, T, T)'}</M> and a padding mask has shape <M>{'(B, 1, 1, T)'}</M>. What is the shape of scores + mask?
            </>
          }
          choices={[
            { t: <M>{'(B, h, T, T)'}</M>, ok: true, why: 'The mask’s two 1s are stretched over the h heads and the T query positions. Each key position gets the same mask value for every head and query.' },
            { t: <M>{'(B, 1, 1, T)'}</M>, why: 'Broadcasting takes the larger size on every axis, never the 1.' },
            { t: 'An error', why: 'Every axis either matches or has a 1, so the shapes are compatible.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Broadcasting has a mirror image in backpropagation. If a bias was stretched across the batch axis in the forward pass, its gradient is <em>summed</em> over that axis in the backward pass.
        Every <code>.sum(dim=0)</code> in a bias gradient is a broadcast run in reverse.
      </Callout>
    </>
  )
}
