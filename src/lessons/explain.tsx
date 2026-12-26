import { useMemo, useState, type CSSProperties, type ReactNode } from 'react'
import { WORKED_X, colMeans, fitRidge, flatModel, iceCurves, linear, linspace, makeFlats, mse, partialDependence, permImportance, permuteColumn, shapley, shuffleOrder, slopes } from '../math/explain'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, Toggle } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Plot, pathOf } from '../ui/Plot'
import { M, MB, fmt, fmtPlain, tex } from '../ui/Tex'

/** The three features of a flat. Each keeps one colour in the prose, the equations and all three figures. */
const FEAT = [
  { name: 'distance', unit: 'km', per: 'per km', col: 'var(--cb)', cls: 'c-b', mac: 'cb', d: 1 },
  { name: 'commute', unit: 'min', per: 'per min', col: 'var(--ca)', cls: 'c-a', mac: 'ca', d: 0 },
  { name: 'age', unit: 'years', per: 'per year', col: 'var(--cc)', cls: 'c-c', mac: 'cc', d: 0 },
]
const PICK = FEAT.map((ft, k) => ({ v: k, l: ft.name }))
const LAMBDA = 0.1 // ridge penalty of the fitted model in Figure 1
const SEED = 7
const FLATS = makeFlats(SEED, 0.6).X // the twelve flats of Figures 2 and 3
const sans = (px: number, w = 400) => `${w} ${px}px var(--sans)`
const mono: CSSProperties = { font: '500 11.5px var(--mono)' }
/** A number with an explicit sign, for contributions: +25.0 or −5.0. */
const sgn = (v: number, d = 1) => {
  const r = +v.toFixed(d)
  return (r < 0 ? '−' : r > 0 ? '+' : '') + Math.abs(r).toFixed(d)
}
const tsgn = (v: number, d = 1) => {
  const r = +v.toFixed(d)
  return `${r < 0 ? '-' : '+'}\\,${Math.abs(r).toFixed(d)}`
}

/* ---------- Figure 1: shuffle a column ---------- */

const CL = [0, 48, 100, 136, 180] // left edge of each table column: distance, commute, age, price, model
const CW = [48, 52, 36, 44, 46]
const NUMX = [38, 82, 126, 169, 214] // right edge of the numbers in each column
const TW = 226
const TOP = 32
const RH = 21

/** The data as a table. The shuffled column's values glide to the rows they land in. */
function FlatTable({ X, y, pred, perm, j, hover, onHover }: { X: number[][]; y: number[]; pred: number[]; perm: number[] | null; j: number; hover: number | null; onHover: (i: number | null) => void }) {
  const n = X.length
  const H = TOP + n * RH + 4
  const head = [...FEAT.map((ft) => ({ t: ft.name, u: ft.unit, c: ft.col })), { t: 'price', u: 'k$', c: 'var(--ink-2)' }, { t: 'model', u: 'k$', c: 'var(--cd)' }]
  return (
    <svg viewBox={`0 0 ${TW} ${H}`} width="100%" role="img" aria-label={`Table of ${n} flats with the ${FEAT[j].name} column ${perm ? 'shuffled' : 'in its original order'}`} style={{ display: 'block' }}>
      <rect x={CL[j] + 1} y={1} width={CW[j] - 2} height={H - 2} rx={7} fill={`color-mix(in oklab, ${FEAT[j].col} 14%, transparent)`} />
      {head.map((h, c) => (
        <g key={c}>
          <text x={CL[c] + CW[c] / 2} y={13} textAnchor="middle" style={{ font: sans(9.5, 600), fill: h.c }}>
            {h.t}
          </text>
          <text x={CL[c] + CW[c] / 2} y={25} textAnchor="middle" style={{ font: sans(9), fill: 'var(--ink-3)' }}>
            {h.u}
          </text>
        </g>
      ))}
      {X.map((_, i) => (
        <rect key={'b' + i} x={0} y={TOP + i * RH} width={TW} height={RH} rx={4} fill={hover === i ? 'color-mix(in oklab, var(--ink) 9%, transparent)' : 'transparent'} />
      ))}
      {FEAT.map((ft, c) =>
        X.map((row, src) => {
          // Row where this value sits now: perm[i] names the row whose value landed in row i.
          const at = c === j && perm ? perm.indexOf(src) : src
          const moved = at !== src
          return (
            <text key={`${c}-${src}`} x={NUMX[c]} y={0} textAnchor="end" style={{ ...mono, fill: moved ? ft.col : c === j ? 'var(--ink)' : 'var(--ink-2)', transform: `translate(0px, ${TOP + at * RH + 14.5}px)` }}>
              {row[c].toFixed(ft.d)}
            </text>
          )
        }),
      )}
      {X.map((_, i) => (
        <g key={'r' + i}>
          <text x={NUMX[3]} y={TOP + i * RH + 14.5} textAnchor="end" style={{ ...mono, fill: 'var(--ink-2)' }}>
            {y[i]}
          </text>
          <text x={NUMX[4]} y={TOP + i * RH + 14.5} textAnchor="end" style={{ ...mono, fill: 'var(--cd)' }}>
            {pred[i].toFixed(0)}
          </text>
          <rect x={0} y={TOP + i * RH} width={TW} height={RH} fill="transparent" onPointerEnter={() => onHover(i)} onPointerLeave={() => onHover(null)} />
        </g>
      ))}
    </svg>
  )
}

/** One bar per feature: the rise in loss averaged over every possible shuffle of that column. */
function ImportanceBars({ imp, imp0, j, rise, rho }: { imp: number[]; imp0: number[]; j: number; rise: number | null; rho: number }) {
  const max = Math.max(1.1 * Math.max(...imp, ...imp0), rise ?? 0, 1)
  const pct = (v: number) => `${Math.max(0, Math.min(1, v / max)) * 100}%`
  return (
    <div role="img" aria-label={`Permutation importance: ${FEAT.map((ft, k) => `${ft.name} ${imp[k].toFixed(0)}`).join(', ')}`} style={{ display: 'grid', gap: 8 }}>
      {FEAT.map((ft, k) => (
        <div key={k} style={{ display: 'grid', gridTemplateColumns: '62px minmax(0, 1fr) 40px', alignItems: 'center', gap: 10, fontSize: 12.5 }}>
          <span style={{ color: ft.col, fontWeight: k === j ? 600 : 400 }}>{ft.name}</span>
          <div style={{ position: 'relative', height: 16 }}>
            <div style={{ position: 'absolute', inset: 0, borderRadius: 4, background: 'color-mix(in oklab, var(--ink) 5%, transparent)' }} />
            <div style={{ position: 'absolute', left: 0, top: 0, bottom: 0, width: pct(imp[k]), borderRadius: 4, background: ft.col }} />
            {rho > 0 && <div style={{ position: 'absolute', left: 0, top: 0, bottom: 0, width: pct(imp0[k]), boxSizing: 'border-box', borderRadius: 4, border: '1px dashed var(--ink-2)' }} />}
            {k === j && rise !== null && <div style={{ position: 'absolute', left: pct(rise), top: -4, bottom: -4, width: 2, marginLeft: -1, borderRadius: 1, background: 'var(--ink)' }} />}
          </div>
          <span style={{ textAlign: 'right', font: sans(12.5, 600), color: 'var(--ink)', fontVariantNumeric: 'tabular-nums' }}>{fmtPlain(imp[k], 0)}</span>
        </div>
      ))}
    </div>
  )
}

const LO = 225
const HI = 375
type S1 = { rho: number; j: number; seed: number }

export function ShuffleFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<S1>('explain-shuffle', { rho: 0, j: 0, seed: SEED })
  const [perm, setPerm] = useState<number[] | null>(null)
  const [count, setCount] = useState(0)
  const [hover, setHover] = useState<number | null>(null)
  const j = Math.max(0, Math.min(2, st.j))
  const { X, y } = useMemo(() => makeFlats(st.seed, st.rho), [st.seed, st.rho])
  // The model: a ridge fit, redone whenever the table changes.
  const fit = useMemo(() => fitRidge(X, y, LAMBDA), [X, y])
  const imp = useMemo(() => FEAT.map((_, k) => permImportance(linear(fit), X, y, k)), [fit, X, y])
  const imp0 = useMemo(() => {
    const d = makeFlats(st.seed, 0)
    const g = linear(fitRidge(d.X, d.y, LAMBDA))
    return FEAT.map((_, k) => permImportance(g, d.X, d.y, k))
  }, [st.seed])
  const f = linear(fit)
  const Xs = perm ? permuteColumn(X, j, perm) : X
  const pred0 = X.map(f)
  const pred = Xs.map(f)
  const base = mse(f, X, y)
  const now = mse(f, Xs, y)
  const ft = FEAT[j]
  const shuffle = () => (setPerm(shuffleOrder(X.length, st.seed * 1000 + count + 1)), setCount((c) => c + 1))
  return (
    <Figure
      no={no}
      title="Permutation importance: shuffle one column, watch the loss"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setPerm(null), setCount(0))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div>
            <div className="hint" style={{ marginBottom: 8 }}>
              Rise in loss from the shuffle on screen:
            </div>
            <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\underbrace{${fmt(now, 0)}}_{\\text{loss after}} - \\underbrace{${fmt(base, 0)}}_{\\text{loss before}} = \\${ft.mac}{${fmt(now - base, 0)}}`, true) }} />
          </div>
          <Seg value={j} label="Column to shuffle" options={PICK} onChange={(v) => (setPerm(null), set((s) => ({ ...s, j: v })))} />
          <Slider
            label="\rho\ \text{(feature correlation)}"
            value={st.rho}
            min={0}
            max={1}
            step={0.01}
            color="var(--ca)"
            onChange={(v) => set((s) => ({ ...s, rho: v }))}
            hint="How closely commute time follows distance: 0 is unrelated, 1 is a copy. The model is refit at every setting."
          />
          <Readout
            rows={[
              ['Loss before shuffling', fmtPlain(base, 0)],
              ['Loss after this shuffle', perm ? fmtPlain(now, 0) : 'press Shuffle'],
              [<span key="d" className="c-b">Weight on distance</span>, `${fmtPlain(fit.w[0], 2)} k$ per km`],
              [<span key="c" className="c-a">Weight on commute</span>, `${fmtPlain(fit.w[1], 2)} k$ per min`],
            ]}
          />
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={shuffle}>
            <Icon name="shuffle" size={13} /> Shuffle {ft.name}
          </button>
          <button className="btn ghost" disabled={!perm} onClick={() => setPerm(null)}>
            <Icon name="reset" size={13} /> Put back
          </button>
          <button className="btn ghost" onClick={() => (setPerm(null), set((s) => ({ ...s, seed: s.seed + 1 })))}>
            <Icon name="plus" size={13} /> New flats
          </button>
          <span>{perm ? `shuffle ${count} of the ${ft.name} column` : 'nothing shuffled yet'}</span>
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '14px 10px', alignItems: 'center', justifyContent: 'center' }}>
        <div style={{ flex: '0 1 226px', minWidth: 0 }}>
          <FlatTable X={X} y={y} pred={pred} perm={perm} j={j} hover={hover} onHover={setHover} />
        </div>
        <div style={{ flex: '1 1 210px', minWidth: 0 }}>
          <Plot dom={[LO, HI, LO, HI]} aspect={0.84} maxH={282} label="Model's price against real price for each flat" xlabel="real price (k$)" ylabel="model's price (k$)">
            {(s) => (
              <>
                <path d={pathOf(s, [[LO, LO], [HI, HI]])} stroke="var(--ink-3)" strokeWidth={1.2} strokeDasharray="4 4" fill="none" />
                {y.map((v, i) => (
                  <path key={'e' + i} d={pathOf(s, [[v, v], [v, pred[i]]])} stroke="var(--ink-2)" strokeWidth={1.3} fill="none" />
                ))}
                {perm && y.map((v, i) => <circle key={'g' + i} cx={s.x(v)} cy={s.y(pred0[i])} r={4.5} fill="none" stroke="var(--ink-3)" strokeWidth={1.2} />)}
                {y.map((v, i) => (
                  <circle key={'p' + i} cx={s.x(v)} cy={s.y(pred[i])} r={hover === i ? 7 : 4.5} fill="var(--cd)" stroke={hover === i ? 'var(--ink)' : 'var(--paper)'} strokeWidth={hover === i ? 2 : 1} onPointerEnter={() => setHover(i)} onPointerLeave={() => setHover(null)} />
                ))}
              </>
            )}
          </Plot>
        </div>
      </div>
      <div style={{ marginTop: 12, fontSize: 12.5, lineHeight: 1.5, color: 'var(--ink-3)' }}>
        Each green dot is one flat: point at a row to find its dot. On the dashed line the model's price equals the real price, and the grey stick is the miss. Loss is the average squared miss. After a
        shuffle, coloured numbers are values that came from another row and hollow rings show where the dots sat before.
      </div>
      <div style={{ marginTop: 18, display: 'grid', gap: 10 }}>
        <div style={{ fontSize: 13, color: 'var(--ink-2)' }}>Importance of each column: the rise in loss, averaged over every possible shuffle.</div>
        <ImportanceBars imp={imp} imp0={imp0} j={j} rise={perm ? now - base : null} rho={st.rho} />
        <div style={{ fontSize: 12.5, color: 'var(--ink-3)' }}>
          White tick: the shuffle on screen. Dashed outline: the same bar at <M>{'\\rho = 0'}</M>.
        </div>
      </div>
    </Figure>
  )
}

/* ---------- Figure 2: one curve per flat, and their average ---------- */

const RANGE = [[0, 12], [5, 45], [0, 80]]
const AXIS = ['distance to the centre (km)', 'commute (min)', 'age (years)']
const YDOM = [150, 430]
type S2 = { gamma: number; j: number; thin: boolean }

const Leg = ({ c, thick, children }: { c: string; thick?: boolean; children: ReactNode }) => (
  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
    <i style={{ display: 'inline-block', width: 18, height: thick ? 4 : 2, borderRadius: 2, background: c }} />
    {children}
  </span>
)

export function CurvesFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<S2>('explain-curves', { gamma: 0.25, j: 2, thin: true })
  const j = Math.max(0, Math.min(2, st.j))
  const X = FLATS
  const grid = useMemo(() => linspace(RANGE[j][0], RANGE[j][1], 25), [j])
  const f = flatModel(st.gamma)
  const curves = iceCurves(f, X, j, grid)
  const pd = partialDependence(f, X, j, grid)
  const sl = slopes(curves, grid)
  const avg = slopes([pd], grid)[0]
  const mu = colMeans(X)
  const up = sl.filter((v) => v > 1e-9).length
  const down = sl.filter((v) => v < -1e-9).length
  const last = grid.length - 1
  // The feature the swept one interacts with: label the two flats at its extremes.
  const partner = j === 2 ? 0 : j === 0 ? 2 : -1
  const tips = curves.map((c) => c[last])
  const ends = (partner < 0 ? [] : [X.reduce((a, r, i) => (r[partner] < X[a][partner] ? i : a), 0), X.reduce((a, r, i) => (r[partner] > X[a][partner] ? i : a), 0)]).filter(
    (i) => tips[i] === Math.max(...tips) || tips[i] === Math.min(...tips),
  )
  const g = fmt(st.gamma, 2)
  const live =
    j === 2
      ? `\\begin{aligned}&-0.5 + \\gamma\\,(8 - \\cb{\\text{distance}})\\\\ &= -0.5 + ${g}\\,(8 - \\cb{\\text{distance}})\\end{aligned}`
      : j === 0
        ? `\\begin{aligned}&-10 - \\gamma\\,(\\cc{\\text{age}} - 40)\\\\ &= -10 - ${g}\\,(\\cc{\\text{age}} - 40)\\end{aligned}`
        : `-0.8 \\quad \\text{(the same for every flat)}`
  return (
    <Figure
      no={no}
      title="Partial dependence: the average curve and the curves behind it"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div>
            <div className="hint" style={{ marginBottom: 8 }}>
              What one more {FEAT[j].unit === 'years' ? 'year of age' : FEAT[j].unit === 'km' ? 'km of distance' : 'minute of commute'} adds to a flat's price, in k$:
            </div>
            <div className="live" dangerouslySetInnerHTML={{ __html: tex(live, true) }} />
          </div>
          <Seg value={j} label="Feature to sweep" options={PICK} onChange={(v) => set((s) => ({ ...s, j: v }))} />
          <Slider
            label="\gamma\ \text{(interaction)}"
            value={st.gamma}
            min={0}
            max={0.4}
            step={0.05}
            color="var(--ce)"
            onChange={(v) => set((s) => ({ ...s, gamma: v }))}
            hint="How strongly the effect of age depends on distance. At 0 the model is a plain weighted sum."
          />
          <Toggle checked={st.thin} onChange={(b) => set((s) => ({ ...s, thin: b }))}>
            Show one curve per flat
          </Toggle>
          <Readout
            rows={[
              [<span key="a" className="c-d">Slope of the average curve</span>, `${sgn(avg, 2)} k$ ${FEAT[j].per}`],
              ['Flats whose price rises', `${up} of ${X.length}`],
              ['Flats whose price falls', `${down} of ${X.length}`],
              ['Steepest rise and fall', `${sgn(Math.max(...sl), 2)} and ${sgn(Math.min(...sl), 2)}`],
            ]}
          />
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 16px', marginBottom: 12, fontSize: 12.5, color: 'var(--ink-2)' }}>
        <Leg c="var(--cb)">flat nearer the centre than average</Leg>
        <Leg c="var(--ce)">flat farther out</Leg>
        <Leg c="var(--cd)" thick>
          average of all twelve
        </Leg>
        <span>● the flat as it really is</span>
      </div>
      <Plot dom={[RANGE[j][0], RANGE[j][1], YDOM[0], YDOM[1]]} aspect={1.08} maxH={440} label={`Model's price as ${FEAT[j].name} is swept, one curve per flat and their average`} xlabel={AXIS[j]} ylabel="model's price (k$)">
        {(s) => (
          <>
            {st.thin &&
              X.map((r, i) => {
                const c = r[0] < mu[0] ? 'var(--cb)' : 'var(--ce)'
                return (
                  <g key={i}>
                    <path d={pathOf(s, grid.map((t, k) => [t, curves[i][k]]))} fill="none" stroke={c} strokeWidth={1.4} strokeOpacity={0.85} />
                    <circle cx={s.x(r[j])} cy={s.y(f(r))} r={3.6} fill={c} stroke="var(--paper)" strokeWidth={1} />
                  </g>
                )
              })}
            <path d={pathOf(s, grid.map((t, k) => [t, pd[k]]))} fill="none" stroke="var(--paper)" strokeWidth={7} strokeLinecap="round" />
            <path d={pathOf(s, grid.map((t, k) => [t, pd[k]]))} fill="none" stroke="var(--cd)" strokeWidth={3.4} strokeLinecap="round" />
            {st.thin &&
              ends.map((i) => {
                const above = tips[i] >= pd[last]
                return (
                  <text key={'l' + i} x={s.x(grid[last]) - 6} y={s.y(tips[i]) + (above ? -8 : 16)} textAnchor="end" style={{ font: sans(11.5), fill: X[i][0] < mu[0] ? 'var(--cb)' : 'var(--ce)', paintOrder: 'stroke', stroke: 'var(--paper)', strokeWidth: 3 }}>
                    {partner === 0 ? `${X[i][0].toFixed(1)} km from the centre` : `${X[i][2]} years old`}
                  </text>
                )
              })}
          </>
        )}
      </Plot>
      <div style={{ marginTop: 12, fontSize: 12.5, lineHeight: 1.5, color: 'var(--ink-3)' }}>
        Each thin curve takes one flat, keeps its other two features as they are, and slides this one feature along the axis. The bold curve is the average of the thin ones at every point.
      </div>
    </Figure>
  )
}

/* ---------- Figure 3: split one prediction among the features ---------- */

/** Staircase from the average prediction to this flat's prediction, one bar per feature in the order given. */
function Waterfall({ base, fx, seq, add, x }: { base: number; fx: number; seq: number[]; add: number[]; x: number[] }) {
  const W = 460
  const L = 148
  const R = 30
  const cum = [base]
  for (const k of seq) cum.push(cum[cum.length - 1] + add[k])
  const lo = Math.min(...cum)
  const hi = Math.max(...cum)
  const span = Math.max(hi - lo, 12)
  const px = (v: number) => L + 50 + ((v - (lo + hi) / 2 + span / 2) / span) * (W - L - 100)
  const rowOf = (k: number) => seq.indexOf(k) + 1
  const label = { font: sans(12), fill: 'var(--ink-2)' }
  return (
    <svg viewBox={`0 0 ${W} ${5 * R + 6}`} width="100%" role="img" aria-label={`From the average prediction ${base.toFixed(1)} to this flat's prediction ${fx.toFixed(1)}: ${FEAT.map((ft, k) => `${ft.name} ${sgn(add[k])}`).join(', ')}`} style={{ display: 'block' }}>
      <path d={`M${px(base)} ${R - 4}V${5 * R - 8}`} stroke="var(--ink-4)" strokeDasharray="2 4" fill="none" />
      <text x={0} y={19} style={label}>
        average prediction
      </text>
      <circle cx={px(base)} cy={15} r={4.5} fill="var(--ink)" />
      <text x={px(base) + 10} y={19} style={{ font: sans(12, 600), fill: 'var(--ink)' }}>
        {base.toFixed(1)}
      </text>
      {FEAT.map((ft, k) => {
        const r = rowOf(k)
        const a = cum[r - 1]
        const b = cum[r]
        const y0 = r * R
        const right = b >= a
        return (
          <g key={k}>
            <text x={0} y={y0 + 19} style={{ font: sans(12), fill: ft.col }}>
              {ft.name} {x[k].toFixed(ft.d)} {ft.unit}
            </text>
            <rect x={Math.min(px(a), px(b))} y={y0 + 7} width={Math.max(2, Math.abs(px(b) - px(a)))} height={16} rx={3} fill={ft.col} />
            <path d={`M${px(b)} ${y0 + 23}V${y0 + R + 7}`} stroke="var(--ink-3)" strokeDasharray="2 3" fill="none" />
            <text x={px(b) + (right ? 7 : -7)} y={y0 + 19} textAnchor={right ? 'start' : 'end'} style={{ font: sans(12, 600), fill: 'var(--ink)' }}>
              {sgn(add[k])}
            </text>
          </g>
        )
      })}
      <text x={0} y={4 * R + 19} style={{ ...label, fill: 'var(--cd)' }}>
        this flat's prediction
      </text>
      <circle cx={px(fx)} cy={4 * R + 15} r={4.5} fill="var(--cd)" />
      <text x={px(fx) + 10} y={4 * R + 19} style={{ font: sans(12, 600), fill: 'var(--cd)' }}>
        {fx.toFixed(1)}
      </text>
    </svg>
  )
}

const ROW: CSSProperties = { display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) 56px 56px 56px', alignItems: 'center', gap: 4, width: '100%', padding: '6px 10px', border: 0, borderRadius: 8, font: sans(12.5), textAlign: 'left', color: 'var(--ink-2)' }
const CELL: CSSProperties = { textAlign: 'right', fontVariantNumeric: 'tabular-nums' }
const OrderName = ({ order }: { order: number[] }) => (
  <span>
    {order.map((k, i) => (
      <span key={k}>
        {i > 0 && <span style={{ color: 'var(--ink-3)' }}> › </span>}
        <span style={{ color: FEAT[k].col }}>{FEAT[k].name}</span>
      </span>
    ))}
  </span>
)

type S3 = { row: number; gamma: number; worked: boolean }

export function AttributionFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<S3>('explain-one', { row: 10, gamma: 0.25, worked: false })
  const [pick, setPick] = useState<number | null>(null)
  const X = st.worked ? WORKED_X : FLATS
  const row = Math.max(0, Math.min(X.length - 1, st.row))
  const x = X[row]
  const mu = colMeans(X)
  const sh = useMemo(() => shapley(flatModel(st.gamma), X[row], X), [st.gamma, X, row])
  const one = pick !== null ? sh.orders[pick] : null
  const add = one ? one.add : sh.phi
  const seq = one ? one.order : [0, 1, 2]
  const agree = sh.orders.every((o) => o.add.every((a, k) => Math.abs(a - sh.phi[k]) < 1e-6))
  const gap = sh.fx - sh.base
  return (
    <Figure
      no={no}
      title="Explaining one prediction: from the average to this flat"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setPick(null))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div>
            <div className="hint" style={{ marginBottom: 8 }}>
              The three contributions always add up to this flat's prediction minus the average prediction:
            </div>
            <div
              className="live"
              dangerouslySetInnerHTML={{
                __html: tex(`\\begin{aligned}\\cd{${fmt(sh.fx, 1)}} - ${fmt(sh.base, 1)} &= ${fmt(gap, 1)}\\\\ \\cb{${fmt(add[0], 1)}}\\;\\ca{${tsgn(add[1])}}\\;\\cc{${tsgn(add[2])}} &= ${fmt(add[0] + add[1] + add[2], 1)}\\end{aligned}`, true),
              }}
            />
          </div>
          <Slider
            label="\gamma\ \text{(interaction)}"
            value={st.gamma}
            min={0}
            max={0.4}
            step={0.05}
            color="var(--ce)"
            onChange={(v) => set((s) => ({ ...s, gamma: v }))}
            hint="Strength of the term γ × (age − 40) × (8 − distance) added to a plain weighted sum."
          />
          <Readout
            rows={FEAT.map((ft, k): [ReactNode, ReactNode] => [
              <span key={k} className={ft.cls}>
                Its {ft.name}
              </span>,
              `${x[k].toFixed(ft.d)} ${ft.unit} (average ${mu[k].toFixed(ft.d)})`,
            ])}
          />
          <div className="hint">
            A bar pointing right adds to the price, a bar pointing left takes away. Click an order in the table to see its staircase. The bottom row averages the six orders: those are the Shapley values.
          </div>
        </>
      }
      foot={
        <>
          <Seg
            value={st.worked ? 1 : 0}
            label="Data"
            options={[
              { v: 0, l: 'Twelve flats' },
              { v: 1, l: 'Worked example' },
            ]}
            onChange={(v) => (setPick(null), set((s) => (v ? { row: 1, gamma: 0.25, worked: true } : { ...s, row: 10, worked: false })))}
          />
          <Seg key={X.length} value={row} label="Flat to explain" options={X.map((_, i) => ({ v: i, l: String(i + 1) }))} onChange={(v) => set((s) => ({ ...s, row: v }))} />
        </>
      }
    >
      <div style={{ fontSize: 13, color: 'var(--ink-2)', marginBottom: 8 }}>
        {one ? (
          <>
            One order of reveal: <OrderName order={one.order} />
          </>
        ) : (
          'Average over all six orders of reveal (Shapley values)'
        )}
      </div>
      <Waterfall base={sh.base} fx={sh.fx} seq={seq} add={add} x={x} />
      <div style={{ marginTop: 14, display: 'grid', gap: 2 }}>
        <div style={{ ...ROW, color: 'var(--ink-3)', fontSize: 12 }}>
          <span>order the features are revealed in</span>
          {FEAT.map((ft) => (
            <span key={ft.name} style={{ ...CELL, color: ft.col, fontWeight: 600 }}>
              {ft.name}
            </span>
          ))}
        </div>
        {sh.orders.map((o, i) => (
          <button key={i} type="button" aria-pressed={pick === i} onClick={() => setPick(pick === i ? null : i)} style={{ ...ROW, cursor: 'pointer', background: `color-mix(in oklab, var(--ink) ${pick === i ? 12 : 3}%, transparent)` }}>
            <OrderName order={o.order} />
            {o.add.map((a, k) => (
              <span key={k} style={{ ...CELL, color: 'var(--ink)' }}>
                {sgn(a)}
              </span>
            ))}
          </button>
        ))}
        <button type="button" aria-pressed={pick === null} onClick={() => setPick(null)} style={{ ...ROW, cursor: 'pointer', marginTop: 4, background: `color-mix(in oklab, var(--ink) ${pick === null ? 12 : 3}%, transparent)`, color: 'var(--ink)', fontWeight: 600 }}>
          <span>average of the six rows: Shapley value</span>
          {sh.phi.map((a, k) => (
            <span key={k} style={{ ...CELL, color: FEAT[k].col }}>
              {sgn(a)}
            </span>
          ))}
        </button>
      </div>
      <div style={{ marginTop: 12, fontSize: 12.5, lineHeight: 1.5, color: 'var(--ink-2)' }}>
        {agree
          ? 'Every order gives the same numbers, so the order of reveal does not matter. Each one is simply weight × (value − average).'
          : 'The orders disagree about distance and age, because in this model what age adds depends on distance. Averaging the six rows settles it. Each number is what that feature added, in k$, at the moment it was revealed.'}
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <ShuffleFigure />
    <CurvesFigure />
    <AttributionFigure />
  </>
)

export default function Explain() {
  return (
    <>
      <Question>A model says this flat is worth 330 thousand dollars. Which inputs is it leaning on, and how far can you trust the reasons it gives?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A trained model is a function: features go in, a prediction comes out. You cannot ask it what it was thinking. You can run experiments on it. This lesson covers three, and each answers a
          different question.
        </p>
        <ul>
          <li>
            <strong>Which features does the model rely on?</strong> Scramble one column of the data and see how much worse the predictions get. That is <em>permutation importance</em>.
          </li>
          <li>
            <strong>How does the prediction move when one feature changes?</strong> Slide that feature across its range and draw the curve. Averaged over all rows, that is <em>partial dependence</em>.
          </li>
          <li>
            <strong>Why did this one row get this prediction?</strong> Split the gap between its prediction and the average prediction among the features. Done fairly, the shares are{' '}
            <em>Shapley values</em>.
          </li>
        </ul>
        <p>
          The running example is twelve flats in one town. Each has three features: <span className="c-b">distance to the centre</span> in km, <span className="c-a">commute time</span> in minutes and{' '}
          <span className="c-c">age</span> in years. The target is the price in thousands of dollars, written k$.
        </p>
        <p>
          We invented this town, so we know the truth. A flat costs 300 k$, minus 10 for every km beyond 6, minus 0.5 for every year beyond 40, plus a little noise.{' '}
          <strong>Commute time has no effect of its own.</strong> Keep that in mind: it lets you catch each tool when it misleads.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            A model is fitted to a table where commute time is almost a copy of distance. You shuffle the <span className="c-b">distance</span> column. Compared with a table where commute had nothing to
            do with distance, the loss now rises:
          </>
        }
        answer={1}
        why="Commute holds almost the same information as distance, so the model can lean on either. Scramble one and the other still carries much of the signal. The bar looks small even though distance really matters."
        options={['Just as much: distance sets the price', 'Much less: commute covers for it', 'More: two columns break at once']}
        reveal={
          <>
            Press Shuffle with <M>{'\\rho = 0'}</M> and read the blue bar. Then drag <M>{'\\rho'}</M> up to 1 and watch that bar against its dashed outline.
          </>
        }
      />
      <ShuffleFigure no="1" />

      <Section id="math" no="§2" title="The mathematics of shuffling">
        <p>
          Write <M>f</M> for the trained model, <M>{'\\vx_i'}</M> for the three features of flat <M>i</M>, <M>{'y_i'}</M> for its real price and <M>n</M> for the number of flats. The{' '}
          <Term t="loss">loss</Term> is the <Term t="mse">mean squared error</Term>:
        </p>
        <MB>{'L = \\frac{1}{n}\\sum_{i=1}^{n}\\bigl(y_i - f(\\vx_i)\\bigr)^2'}</MB>
        <p>
          In words: take each flat's miss (real price minus the model's price), square it, and average over the flats. The grey sticks in Figure 1 are the misses.
        </p>
        <p>
          Now shuffle column <M>j</M>. Every flat keeps its price and its other features but receives some other flat's value of feature <M>j</M>. Call the loss on that scrambled table{' '}
          <M>{'L_j^{\\text{shuf}}'}</M>. The permutation importance of feature <M>j</M> is the rise:
        </p>
        <MB>{'I_j = L_j^{\\text{shuf}} - L'}</MB>
        <p>
          Read it as: how much worse does the model get when feature <M>j</M> stops carrying information? The model is never retrained. Only the table changes, so <M>{'I_j'}</M> measures how much
          the model <em>leans on</em> that column.
        </p>
        <p>
          One shuffle is one roll of the dice, so press Shuffle a few times and the rise jumps around. The bars in Figure 1 remove the luck: they average the rise over every possible shuffle, computed
          exactly.
        </p>
        <p>
          <strong>The trap.</strong> At <M>{'\\rho = 0'}</M> the bars read about 1,100 for <span className="c-b">distance</span> and 0 for <span className="c-a">commute</span>. That matches the town.
          Drag <M>{'\\rho'}</M> to 1, so that commute is distance in other units. Distance falls to about 300 and commute climbs to about 300.
        </p>
        <p>
          Nothing in the town changed. Distance still sets the price and commute still does nothing. What changed is the model: with two columns carrying the same information it spreads its weight
          over both (watch the two weights in the readout). Shuffle one and the other still holds most of the signal, so the loss barely moves.
        </p>
        <Deeper title="Why two copies end up with a quarter each">
          <p>
            Take a model that is a weighted sum, with weight <M>{'w_j'}</M> on feature <M>j</M>. Write <M>{'r_i = y_i - f(\\vx_i)'}</M> for the miss on flat <M>i</M> (its{' '}
            <Term t="residual">residual</Term>) and <M>{"x'_{ij}"}</M> for the value flat <M>i</M> receives in the shuffle.
          </p>
          <Steps
            rows={[
              ["\\text{new miss}_i = r_i - w_j\\,(x'_{ij} - x_{ij})", 'Changing one input of a weighted sum by some amount changes the output by the weight times that amount.'],
              ["L_j^{\\text{shuf}} = L + w_j^2\\cdot\\text{mean}\\bigl[(x'_{ij} - x_{ij})^2\\bigr]", 'Square and average over flats and over shuffles. The cross term averages to zero for a least-squares fit, whose misses are unrelated to every feature.'],
              ["\\text{mean}\\bigl[(x'_{ij} - x_{ij})^2\\bigr] = 2\\,\\text{Var}(x_j)", 'Old and new value are two draws from the same column. The mean squared gap between two draws is twice the variance (the spread) of the column.'],
              ['I_j = 2\\,w_j^2\\,\\text{Var}(x_j)', 'Subtract L. Importance is the squared weight times the spread of the feature, doubled.'],
            ]}
          />
          <p>
            The weight enters <em>squared</em>. Split one weight <M>w</M> across two identical columns and each gets <M>{'w/2'}</M>, so each importance is <M>{'(w/2)^2'}</M>: a quarter of the
            original. The pair adds up to half. Importance was not only shared, part of it disappeared.
          </p>
          <p>
            Check it by hand with <M>{'f(x) = 2x'}</M> on two rows, <M>{'x = 1'}</M> and <M>{'x = 4'}</M>. The variance is 2.25, so <M>{'I = 2\\cdot 2^2\\cdot 2.25 = 18'}</M>. There are only two
            shuffles: leave the rows alone (rise 0) or swap them (rise 36). Their average is 18. The model in Figure 1 carries a small penalty on its weights, which leaves a small cross term, so its
            bars sit about a tenth above this formula.
          </p>
        </Deeper>
      </Section>

      <Section id="curves" no="§3" title="Sweeping one feature">
        <p>
          Importance says <em>how much</em> a feature matters, not <em>how</em>. For that, take one flat and slide its age from 0 to 80 while its distance and commute stay exactly as they are. The
          model's price traces a curve: that flat's <strong>individual curve</strong>.
        </p>
        <p>
          Do the same for every flat and average the curves point by point. The average is the <strong>partial dependence</strong> of the prediction on feature <M>j</M>:
        </p>
        <MB>{'\\text{PD}_j(t) = \\frac{1}{n}\\sum_{i=1}^{n} f\\bigl(\\vx_i \\text{ with feature } j \\text{ set to } t\\bigr)'}</MB>
        <p>
          In words: set feature <M>j</M> to the value <M>t</M> in every row, predict, and average. Repeat for each <M>t</M> along the axis.
        </p>
        <p>
          Figure 2 uses a second model, one that has learned that age works differently depending on location. With <M>{'\\cb{d}'}</M> for distance, <M>{'\\ca{c}'}</M> for commute and{' '}
          <M>{'\\cc{a}'}</M> for age:
        </p>
        <MB>{'f = 300 - 10(\\cb{d} - 6) - 0.8(\\ca{c} - 25) - 0.5(\\cc{a} - 40) + \\gamma\\,(\\cc{a} - 40)(8 - \\cb{d})'}</MB>
        <p>
          The last term is an <strong>interaction</strong>: it multiplies two features, so the effect of one depends on the other. Collect everything that multiplies age and one more year adds{' '}
          <M>{'-0.5 + \\gamma\\,(8 - \\cb{d})'}</M> k$. Inside the 8 km ring an old flat has charm. Far out it is just worn. The number <M>{'\\gamma'}</M> sets how strong that is.
        </p>
        <CurvesFigure no="2" />
        <p>
          At <M>{'\\gamma = 0'}</M> the twelve curves are parallel, and the average speaks for all of them. Raise <M>{'\\gamma'}</M> to 0.25: the bold curve goes flat while the thin ones fan out. Seven
          flats gain value with age and five lose it. Switch off the thin curves and you would conclude that age does not matter to this model.
        </p>
        <p>
          <strong>A flat average does not mean no effect.</strong> It can mean opposite effects that cancel. Sweep <span className="c-a">commute</span> instead and the curves stay parallel at every{' '}
          <M>{'\\gamma'}</M>: there the average hides nothing.
        </p>
      </Section>

      <Section id="one" no="§4" title="Explaining one prediction">
        <p>
          The third question is about a single flat. The model says 330 for this one and 300 on average. Where do the extra 30 come from? When the model is a plain weighted sum, the answer drops out
          in three lines. Write <M>b</M> for the model's constant term, <M>{'w_j'}</M> for the weight on feature <M>j</M>, <M>{'x_j'}</M> for this flat's value and <M>{'\\bar x_j'}</M> for the average
          of that column.
        </p>
        <Steps
          rows={[
            ['f(\\vx) = b + w_1x_1 + w_2x_2 + w_3x_3', 'The model: a constant plus weight times value for each feature.'],
            ['\\bar f = b + w_1\\bar x_1 + w_2\\bar x_2 + w_3\\bar x_3', 'Average the predictions over all flats. Averaging a weighted sum averages each column separately.'],
            ['f(\\vx) - \\bar f = w_1(x_1 - \\bar x_1) + w_2(x_2 - \\bar x_2) + w_3(x_3 - \\bar x_3)', 'Subtract the second line from the first. The constant b cancels.'],
          ]}
        />
        <p>
          Each term on the right is one feature's <strong>contribution</strong>: weight times (value minus average). A flat 2 km closer than average with weight −10 gets +20 from distance. The
          contributions add up to the gap because the algebra forces them to.
        </p>
        <p>
          An interaction breaks this. What age adds now depends on distance, so age has no single weight to multiply. The fix comes from game theory and is named after Lloyd Shapley. Reveal the flat's
          features to the model one at a time and credit each feature with the change it causes.
        </p>
        <p>
          To make that precise, let <M>{'v(S)'}</M> be the model's average prediction when the features in the set <M>S</M> are fixed to this flat's values and the others are filled in from every row
          of the table in turn. With nothing revealed, <M>{'v(\\varnothing)'}</M> is the average prediction <M>{'\\bar f'}</M>. With everything revealed it is this flat's prediction{' '}
          <M>{'f(\\vx)'}</M>.
        </p>
        <AttributionFigure no="3" />
        <p>
          The catch is in the table of Figure 3: the credit depends on the order of reveal. So do every order and average. Here is the whole calculation for two features, called 1 and 2, with{' '}
          <M>{'\\phi_1'}</M> and <M>{'\\phi_2'}</M> for their Shapley values.
        </p>
        <Steps
          rows={[
            ['\\text{order } 1, 2:\\quad v(\\{1\\}) - v(\\varnothing), \\quad v(\\{1,2\\}) - v(\\{1\\})', 'Reveal feature 1 first. It gets the first change, feature 2 gets the second.'],
            ['\\text{order } 2, 1:\\quad v(\\{2\\}) - v(\\varnothing), \\quad v(\\{1,2\\}) - v(\\{2\\})', 'Reveal feature 2 first. Now feature 2 gets the first change and feature 1 the second.'],
            ['\\phi_1 = \\tfrac12\\bigl[v(\\{1\\}) - v(\\varnothing)\\bigr] + \\tfrac12\\bigl[v(\\{1,2\\}) - v(\\{2\\})\\bigr]', "Average feature 1's credit over the two orders."],
            ['\\phi_2 = \\tfrac12\\bigl[v(\\{2\\}) - v(\\varnothing)\\bigr] + \\tfrac12\\bigl[v(\\{1,2\\}) - v(\\{1\\})\\bigr]', 'The same for feature 2.'],
            ['\\phi_1 + \\phi_2 = v(\\{1,2\\}) - v(\\varnothing) = f(\\vx) - \\bar f', 'Add the two lines. v({1}) and v({2}) each appear once with a plus and once with a minus, so they cancel.'],
          ]}
        />
        <p>
          The last line is why the contributions always add up to prediction minus average. It holds for any number of features. Inside one order the changes form a chain from{' '}
          <M>{'v(\\varnothing)'}</M> to <M>{'f(\\vx)'}</M>, so every row of the table sums to the same gap, and so does their average.
        </p>
        <p>
          Set <M>{'\\gamma = 0'}</M> in Figure 3 and all six rows agree: for a weighted sum the order never matters, and the Shapley value is exactly weight times (value minus average). Shapley
          values extend that simple rule to models where it has no meaning.
        </p>
      </Section>

      <Section id="worked" no="§5" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Choose <b>Worked example</b> under Figure 3. It has four flats: each pairing of 4 or 8 km with 20 or 60 years, all with a 25 minute commute, so commute contributes nothing. With{' '}
            <M>{'\\gamma = 0.25'}</M> the model's prices are below, where <M>{'\\cb{d}'}</M> is distance in km and <M>{'\\cc{a}'}</M> is age in years.
          </p>
          <MB>{'\\begin{array}{cccl} \\text{flat} & \\cb{d} & \\cc{a} & \\text{prediction} \\\\ \\hline 1 & 4 & 20 & 300 + 20 + 10 - 20 = 310 \\\\ 2 & 4 & 60 & 300 + 20 - 10 + 20 = 330 \\\\ 3 & 8 & 20 & 300 - 20 + 10 + 0 = 290 \\\\ 4 & 8 & 60 & 300 - 20 - 10 + 0 = 270 \\end{array}'}</MB>
          <p>The four terms in each sum are the constant, distance, age and the interaction. We explain flat 2, predicted at 330.</p>
          <ol>
            <li>
              Nothing revealed: the average prediction is <M>{'(310 + 330 + 290 + 270)/4 = 300'}</M>. The gap to split is <M>{'330 - 300 = 30'}</M>.
            </li>
            <li>
              Only <span className="c-b">distance</span> revealed (4 km): try every flat's age in turn, 20, 60, 20, 60. The predictions are 310, 330, 310, 330, average 320.
            </li>
            <li>
              Only <span className="c-c">age</span> revealed (60 years): try every flat's distance, 4, 4, 8, 8. The predictions are 330, 330, 270, 270, average 300.
            </li>
            <li>
              Order distance, age: distance adds <M>{'320 - 300 = 20'}</M>, then age adds <M>{'330 - 320 = 10'}</M>.
            </li>
            <li>
              Order age, distance: age adds <M>{'300 - 300 = 0'}</M>, then distance adds <M>{'330 - 300 = 30'}</M>.
            </li>
            <li>
              Average the two orders: <M>{'\\cb{\\phi_{d}} = (20 + 30)/2 = 25'}</M> and <M>{'\\cc{\\phi_{a}} = (10 + 0)/2 = 5'}</M>. Check: <M>{'25 + 5 = 30'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            The plain rule would give <M>{'-10\\,(4 - 6) = 20'}</M> for distance and <M>{'-0.5\\,(60 - 40) = -10'}</M> for age. That totals 10 and misses the gap by 20: it knows nothing about the
            interaction. In the figure the commute column reads 0 in every order, so the six orders collapse to the two above.
          </p>
        </Worked>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Debugging a model that is too good.</strong> If the top-ranked feature is a record ID, a timestamp or something written down after the outcome, the model has probably found a leak, not a
            pattern. Permutation importance on held-out data is the standard first check, and it finds proxies the same way: a postcode standing in for income, a hospital name standing in for how
            sick the patients are.
          </p>
          <p>
            <strong>Attributions for trees and neural networks.</strong> Exact Shapley values need the model's output for every subset of features: 8 subsets for 3 features, over a million for 20.
            Tree ensembles have a fast exact algorithm (TreeSHAP). Neural networks use sampling or gradient-based stand-ins such as integrated gradients, which share the add-up property: the
            attributions sum to the output minus a baseline output.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Their limits.</strong> Every method here fills in or shuffles features independently, which builds rows that never occur: a flat 1 km out with a 40 minute commute. The model is then
            judged on inputs it never saw. Attributions also depend on what you call average, and two equally accurate models can give the same flat different explanations.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading reliance as causation.</strong> At <M>{'\\rho = 1'}</M> the model leans on commute time nearly as much as on distance. Building a faster road would still not raise a single
              price in this town. Importance tells you what the model uses, not what moves the outcome.
            </>,
            <>
              <strong>Trusting importance when features are correlated.</strong> Correlated columns share credit, and under a squared loss part of it vanishes. A small bar can belong to the feature
              that matters most. Shuffle correlated columns together, or drop one and refit.
            </>,
            <>
              <strong>Reading a flat average curve as “no effect”.</strong> Partial dependence averages over rows, so opposite effects cancel. Always look at the individual curves behind it.
            </>,
            <>
              <strong>Treating an explanation as a fact about the world.</strong> Every number in this lesson describes the model. If the model is wrong, the explanation is a faithful account of a
              wrong model.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="swap"
          prompt={
            <>
              A model predicts <M>{'f(x) = 2x'}</M>. The table has two rows, <M>{'x = 1'}</M> with <M>{'y = 2'}</M> and <M>{'x = 4'}</M> with <M>{'y = 8'}</M>, so the loss is 0. You swap the two{' '}
              <M>x</M> values. What is the mean squared error now?
            </>
          }
          answer={36}
          tol={0}
          hint="After the swap the predictions are 8 and 2. Find each miss, square it, and average the two."
          solution={
            <>
              The misses are <M>{'2 - 8 = -6'}</M> and <M>{'8 - 2 = 6'}</M>. Both squares are 36, so the average is 36. The importance of <M>x</M> from this shuffle is <M>{'36 - 0 = 36'}</M>.
            </>
          }
        />
        <NumQ
          id="linear"
          prompt={
            <>
              A weighted-sum model has weight <M>{'-10'}</M> k$ per km on distance. The average distance in the data is 6 km. What does distance contribute to the prediction for a flat 3.5 km from the
              centre?
            </>
          }
          answer={25}
          tol={0}
          unit="k$"
          hint="Contribution = weight × (value − average)."
          solution={
            <>
              <M>{'-10 \\times (3.5 - 6) = -10 \\times (-2.5) = 25'}</M>. Being closer than average adds 25 k$.
            </>
          }
        />
        <NumQ
          id="shap2"
          prompt={
            <>
              Two features, A and B. The values are <M>{'v(\\varnothing) = 100'}</M>, <M>{'v(\\{A\\}) = 130'}</M>, <M>{'v(\\{B\\}) = 110'}</M> and <M>{'v(\\{A, B\\}) = 160'}</M>. What is the Shapley value
              of A?
            </>
          }
          answer={40}
          tol={0}
          hint="Find what A adds when revealed first, and what A adds when revealed second. Average the two."
          solution={
            <>
              Revealed first, A adds <M>{'130 - 100 = 30'}</M>. Revealed second, A adds <M>{'160 - 110 = 50'}</M>. The average is 40. B gets <M>{'(10 + 30)/2 = 20'}</M>, and{' '}
              <M>{'40 + 20 = 160 - 100'}</M>.
            </>
          }
        />
        <MCQ
          id="copies"
          prompt="Two columns in your data are near copies of each other. Permutation importance gives each of them a small score. What can you conclude?"
          choices={[
            { t: 'Neither column matters and both can be dropped', why: 'Shuffling one leaves the model the other to read, so each looks unimportant alone. Drop both and the loss may jump.' },
            { t: 'Very little: the model may rely heavily on the information they share', ok: true, why: 'Each column covers for the other, so the individual scores are low. Shuffle the two together, or remove one and refit, to see what the shared information is worth.' },
            { t: 'The model is overfitting to those columns', why: 'Low importance says nothing about overfitting. It only says the loss barely moved when one column was scrambled.' },
          ]}
        />
        <MCQ
          id="flatpd"
          prompt="The partial dependence curve for age is a flat line. Which statement is safe?"
          choices={[
            { t: 'Changing a flat’s age never changes its prediction', why: 'That would need every individual curve to be flat. The average can be flat while single curves rise and fall.' },
            { t: 'Averaged over the flats, changing age leaves the prediction unchanged', ok: true, why: 'That is exactly what the curve is: an average over rows. Individual flats may still gain or lose, as they do in Figure 2.' },
            { t: 'Age has zero permutation importance', why: 'Shuffling age changes individual predictions whenever the individual curves are not flat, so the loss can still rise.' },
          ]}
        />
        <MCQ
          id="cause"
          prompt="A price model gives commute time a large negative contribution for one flat. The city then builds a faster road past it. What does the explanation tell you about the flat’s real price?"
          choices={[
            { t: 'It will rise by about the size of the contribution', why: 'Only if commute time itself drives prices. The model may be using commute as a stand-in for distance.' },
            { t: 'Nothing by itself: it describes what the model uses, not what moves prices', ok: true, why: 'The contribution is a statement about the model’s arithmetic. Whether prices follow commute time is a causal question that needs an experiment or causal reasoning.' },
            { t: 'It will fall, because the contribution is negative', why: 'The sign says a long commute lowers the model’s prediction. It does not say what a change in the world would do.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        So far every model made one prediction and stopped. Reinforcement learning is about decisions that unfold over time, where each action changes what happens later: Markov decision processes.
      </Callout>
    </>
  )
}
