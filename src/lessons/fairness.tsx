import { useMemo, type ReactNode } from 'react'
import { auc, counts, criteria, fprForPrecision, operate, ratesAt, ratesOfCounts, rocCurve, scoreDensity, thresholdFor, type CM, type Goal, type Group, type Plan, type Rates, type Verdict } from '../math/fairness'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { Handle, Plot, pathOf, type Scale } from '../ui/Plot'
import { useGlide } from '../ui/motion'
import { M, MB, tex } from '../ui/Tex'

/* The two groups of Figures 1 and 3. Half of group A would repay and the model separates them well.
   A fifth of group B would repay and the model, trained mostly on group A, separates them less well. */
const GA: Group = { pi: 0.5, d: 2.5 }
const GB: Group = { pi: 0.2, d: 1.5 }
const N = 1000
const TOL = 0.02
const CA = 'var(--cc)' // group A
const CB = 'var(--cd)' // group B
const POS = 'var(--ce)' // applicants who would repay
const NEG = 'var(--cb)' // applicants who would not
const clampT = (t: number) => Math.max(0.02, Math.min(0.98, +t.toFixed(2)))
/** Fixed decimals for rates and shares: never scientific notation, never a minus zero. */
const num = (v: number, d = 2) => (Math.abs(v) < 0.5 / 10 ** d ? (0).toFixed(d) : v.toFixed(d))
const f2 = (v: number) => (isNaN(v) ? 'n/a' : num(v))
const t3 = (v: number) => (isNaN(v) ? '\\text{undefined}' : num(v, 3))
const pct = (v: number) => `${num(v * 100, 1)}%`
const LBL = (fill: string, weight = 400, size = 12) => ({ font: `${weight} ${size}px var(--sans)`, fill })
const HALO = { paintOrder: 'stroke', stroke: 'var(--paper)', strokeWidth: 4, strokeLinejoin: 'round' } as const
const tint = (c: string, p: number) => `color-mix(in oklab, ${c} ${p}%, transparent)`
const card = (on: boolean) => ({ padding: '10px 12px', borderRadius: 12, background: tint('var(--ink)', on ? 12 : 4), boxShadow: `inset 0 0 0 ${on ? 1.5 : 1}px ${on ? 'var(--ink)' : 'var(--rule)'}`, transition: 'background 200ms var(--ease), box-shadow 200ms var(--ease)' })
const GRID4 = { display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 8 }

type RK = 'sel' | 'tpr' | 'fpr' | 'prec'
const RKS: RK[] = ['sel', 'tpr', 'fpr', 'prec']
const RATE: Record<RK, { name: string; short: string; of: string; frac: string; nums: (c: CM) => [string, string] }> = {
  sel: { name: 'selection rate', short: 'selection', of: 'approved, out of everyone', frac: '\\frac{TP + FP}{\\text{all applicants}}', nums: (c) => [`${c.tp} + ${c.fp}`, `${c.tp + c.fp + c.fn + c.tn}`] },
  tpr: { name: 'true positive rate', short: 'TPR', of: 'approved, out of those who would repay', frac: '\\frac{TP}{TP + FN}', nums: (c) => [`${c.tp}`, `${c.tp} + ${c.fn}`] },
  fpr: { name: 'false positive rate', short: 'FPR', of: 'approved, out of those who would not repay', frac: '\\frac{FP}{FP + TN}', nums: (c) => [`${c.fp}`, `${c.fp} + ${c.tn}`] },
  prec: { name: 'precision', short: 'precision', of: 'who repay, out of those approved', frac: '\\frac{TP}{TP + FP}', nums: (c) => [`${c.tp}`, `${c.tp} + ${c.fp}`] },
}

const GroupName = ({ name, color, children }: { name: string; color: string; children?: ReactNode }) => (
  <div style={{ font: '600 13.5px var(--sans)', color: 'var(--ink)', margin: '0 0 6px 6px' }}>
    <span className="swatch" style={{ background: color }} />
    group {name}
    <span style={{ fontWeight: 400, color: 'var(--ink-3)' }}>{children}</span>
  </div>
)

/** Area under y = f(x) between a and b, as an SVG path closed along y = 0. */
function areaPath(s: Scale, f: (x: number) => number, a: number, b: number, n = 100) {
  if (b <= a) return ''
  const pts: number[][] = [[a, 0]]
  for (let i = 0; i <= n; i++) {
    const x = a + ((b - a) * i) / n
    pts.push([x, f(x)])
  }
  pts.push([b, 0])
  return pathOf(s, pts) + 'Z'
}

/** A group's confusion matrix as a compact table: bright cells are approved, faint cells rejected. */
function Matrix({ c }: { c: CM }) {
  const cell = (v: number, name: string, col: string, p: number) => (
    <div style={{ background: tint(col, p), borderRadius: 8, padding: '6px 9px', color: 'var(--ink)', font: '600 14px var(--sans)', fontVariantNumeric: 'tabular-nums' }}>
      {v} <span style={{ font: '11.5px var(--sans)', color: 'var(--ink-2)' }}>{name}</span>
    </div>
  )
  const head = { font: '11.5px var(--sans)', color: 'var(--ink-3)', paddingLeft: 9 }
  const row = (t: string, col: string) => <div style={{ gridColumn: '1 / -1', font: '600 11.5px var(--sans)', color: col, margin: '4px 0 0 9px' }}>{t}</div>
  return (
    <div role="img" aria-label={`Confusion matrix: TP ${c.tp}, FN ${c.fn}, FP ${c.fp}, TN ${c.tn}`} style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4 }}>
      <span style={head}>approved</span>
      <span style={head}>rejected</span>
      {row('would repay', POS)}
      {cell(c.tp, 'TP', POS, 50)}
      {cell(c.fn, 'FN', POS, 15)}
      {row('would not repay', NEG)}
      {cell(c.fp, 'FP', NEG, 50)}
      {cell(c.tn, 'TN', NEG, 15)}
    </div>
  )
}

// One vertical scale for both panels, so a hump's area means the same number of applicants in each.
const H1 = (() => {
  let m = 0
  for (let i = 1; i < 400; i++) for (const g of [GA, GB]) m = Math.max(m, g.pi * scoreDensity(i / 400, g.d / 2), (1 - g.pi) * scoreDensity(i / 400, -g.d / 2))
  return 1.3 * m
})()

function ScorePanel({ name, color, g, t, c, onMove }: { name: string; color: string; g: Group; t: number; c: CM; onMove: (t: number) => void }) {
  const up = (s: number) => g.pi * scoreDensity(s, g.d / 2)
  const dn = (s: number) => -(1 - g.pi) * scoreDensity(s, -g.d / 2)
  const H = H1
  return (
    <div style={{ minWidth: 0 }}>
      <GroupName name={name} color={color}>
        {' '}
        · {N} applicants
      </GroupName>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px 14px', alignItems: 'center' }}>
        <div style={{ flex: '1.5 1 240px', minWidth: 0 }}>
          <Plot dom={[0, 1, -H, H]} aspect={1.5} maxH={200} axes={false} grid={false} label={`Group ${name}: scores of applicants who would repay, above the line, and who would not, below it, with the threshold at ${num(t, 2)}`}>
            {(s) => (
              <>
                <path d={areaPath(s, up, 0, t)} fill={POS} fillOpacity={0.2} />
                <path d={areaPath(s, up, t, 1)} fill={POS} fillOpacity={0.78} />
                <path d={areaPath(s, dn, 0, t)} fill={NEG} fillOpacity={0.2} />
                <path d={areaPath(s, dn, t, 1)} fill={NEG} fillOpacity={0.78} />
                <path d={areaPath(s, up, 0, 1, 200)} fill="none" stroke={POS} strokeWidth={1.2} />
                <path d={areaPath(s, dn, 0, 1, 200)} fill="none" stroke={NEG} strokeWidth={1.2} />
                <line x1={s.x(0)} x2={s.x(1)} y1={s.y(0)} y2={s.y(0)} stroke="var(--ink-3)" />
                <text x={s.x(0) + 4} y={s.y(0) + 14} style={LBL('var(--ink-2)', 400, 10.5)}>
                  score 0
                </text>
                <text x={s.x(1) - 4} y={s.y(0) + 14} textAnchor="end" style={LBL('var(--ink-2)', 400, 10.5)}>
                  score 1
                </text>
                <line x1={s.x(t)} x2={s.x(t)} y1={s.y(H)} y2={s.y(-H)} stroke="var(--ca)" strokeWidth={1.6} />
                <text x={s.x(t) + (t > 0.84 ? -6 : 6)} y={t > 0.4 ? s.y(H) + 14 : s.y(-H) - 7} textAnchor={t > 0.84 ? 'end' : 'start'} style={LBL('var(--ca)', 600)}>
                  {num(t, 2)}
                </text>
                <text x={s.x(0) + 6} y={s.y(H) + 14} style={{ ...LBL(POS, 600), ...HALO }}>
                  would repay: {c.tp + c.fn}
                </text>
                <text x={s.x(1) - 6} y={s.y(-H) - 7} textAnchor="end" style={{ ...LBL(NEG, 600), ...HALO }}>
                  would not: {c.fp + c.tn}
                </text>
                <Handle s={s} x={t} y={0} color="var(--ca)" shape="diamond" label={`Threshold, group ${name}`} onMove={(x) => onMove(clampT(x))} />
              </>
            )}
          </Plot>
        </div>
        <div style={{ flex: '1 1 170px', minWidth: 0 }}>
          <Matrix c={c} />
        </div>
      </div>
    </div>
  )
}

/** The four rates as paired bars, one pair per rate. The gap under each pair is the thing to read. */
function PairBars({ a, b, pick }: { a: Rates; b: Rates; pick: RK }) {
  return (
    <div style={{ ...GRID4, marginTop: 14 }}>
      {RKS.map((k) => (
        <div key={k} style={card(pick === k)}>
          <div style={{ font: '600 12.5px/1.2 var(--sans)', color: 'var(--ink)' }}>{RATE[k].name}</div>
          <div style={{ font: '11.5px/1.3 var(--sans)', color: 'var(--ink-3)', margin: '3px 0 8px', minHeight: 30 }}>{RATE[k].of}</div>
          {(
            [
              ['A', a[k], CA],
              ['B', b[k], CB],
            ] as const
          ).map(([g, v, col]) => (
            <div key={g} style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
              <span style={{ font: '600 11.5px var(--sans)', color: col, width: 10 }}>{g}</span>
              <span style={{ flex: 1, height: 8, borderRadius: 3, background: 'var(--rule)' }}>
                <span style={{ display: 'block', height: '100%', borderRadius: 3, background: col, width: `${(isNaN(v) ? 0 : v) * 100}%`, transition: 'width 160ms var(--ease)' }} />
              </span>
              <span style={{ font: '500 12px var(--sans)', fontVariantNumeric: 'tabular-nums', color: 'var(--ink)', width: 28, textAlign: 'right' }}>{f2(v)}</span>
            </div>
          ))}
          <div style={{ font: '600 12px var(--sans)', color: 'var(--ink-2)', marginTop: 6 }}>gap {f2(Math.abs(a[k] - b[k]))}</div>
        </div>
      ))}
    </div>
  )
}

/* ---------- Figure 1: one model, two groups ---------- */
type S1 = { tA: number; tB: number; shared: boolean; show: RK }
export function GroupsFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<S1>('fairness-fig1', { tA: 0.5, tB: 0.5, shared: true, show: 'tpr' })
  const cA = counts(st.tA, GA, N)
  const cB = counts(st.tB, GB, N)
  const rA = ratesOfCounts(cA)
  const rB = ratesOfCounts(cB)
  const move = (g: 'A' | 'B') => (t: number) => set((o) => (o.shared ? { ...o, tA: t, tB: t } : g === 'A' ? { ...o, tA: t } : { ...o, tB: t }))
  const R = RATE[st.show]
  const [na, da] = R.nums(cA)
  const [nb, db] = R.nums(cB)
  return (
    <Figure
      no={no}
      title="One model, two groups: the same rule, four different gaps"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}\\text{${R.name}} &= ${R.frac}\\\\ \\cc{\\text{A:}}\\ \\frac{${na}}{${da}} &= \\cc{${t3(rA[st.show])}}\\\\ \\cd{\\text{B:}}\\ \\frac{${nb}}{${db}} &= \\cd{${t3(rB[st.show])}}\\\\ \\text{gap} &= ${t3(Math.abs(rA[st.show] - rB[st.show]))}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Seg label="show the working for" value={st.show} options={RKS.map((k) => ({ v: k, l: RATE[k].short }))} onChange={(show) => set((o) => ({ ...o, show }))} />
          <Seg
            label="thresholds"
            value={st.shared ? 'one' : 'two'}
            options={[
              { v: 'one', l: 'one shared' },
              { v: 'two', l: 'one per group' },
            ]}
            onChange={(v) => set((o) => ({ ...o, shared: v === 'one', tB: v === 'one' ? o.tA : o.tB }))}
          />
          {st.shared ? (
            <Slider label="\text{threshold, both groups}" value={st.tA} min={0.02} max={0.98} step={0.01} color="var(--ca)" onChange={move('A')} hint="Applicants scoring at or above it are approved." />
          ) : (
            <>
              <Slider label="\text{threshold, group A}" value={st.tA} min={0.02} max={0.98} step={0.01} color="var(--ca)" onChange={move('A')} />
              <Slider label="\text{threshold, group B}" value={st.tB} min={0.02} max={0.98} step={0.01} color="var(--ca)" onChange={move('B')} />
            </>
          )}
          <Readout
            rows={[
              ['Accuracy, group A', pct(rA.acc)],
              ['Accuracy, group B', pct(rB.acc)],
              ['Accuracy, everyone', pct((rA.acc + rB.acc) / 2)],
            ]}
          />
          <div className="hint">
            In each panel the <span className="c-e">violet</span> hump is applicants who would repay and the <span className="c-b">blue</span> hump is those who would not. A hump's area is its
            number of applicants. The bright part, right of the <span className="c-a">red</span> threshold, is approved. Bars: <span className="c-c">gold</span> is group A,{' '}
            <span className="c-d">green</span> is group B.
          </div>
        </>
      }
    >
      <div style={{ display: 'grid', gap: 16 }}>
        <ScorePanel name="A" color={CA} g={GA} t={st.tA} c={cA} onMove={move('A')} />
        <ScorePanel name="B" color={CB} g={GB} t={st.tB} c={cB} onMove={move('B')} />
      </div>
      <PairBars a={rA} b={rB} pick={st.show} />
    </Figure>
  )
}

/* ---------- Figure 2: why you cannot have everything ---------- */

/** One group as a rectangle: column widths are the base rate and its complement, bright heights are TPR and FPR. */
function Mosaic({ name, color, tk, pi, r }: { name: string; color: string; tk: 'cc' | 'cd'; pi: number; r: Rates }) {
  const Hh = 124
  const prod = (p: number, q: number) => `${num(p, 2)}\\cdot ${num(q, 2)}`
  const txt = { font: '12px/1.4 var(--sans)', color: 'var(--ink-2)' }
  // A rate's name and value, level with the top of its bright block, in the gutter beside the rectangle.
  const level = (label: string, v: number, col: string, left: boolean) => (
    <div style={{ position: 'relative', height: Hh }}>
      <div style={{ position: 'absolute', [left ? 'right' : 'left']: -6, width: 5, height: 1.5, top: (1 - v) * Hh, background: col, transition: 'top 160ms var(--ease)' }} />
      <div style={{ position: 'absolute', [left ? 'right' : 'left']: 0, top: Math.max(0, Math.min(Hh - 30, (1 - v) * Hh - 15)), textAlign: left ? 'right' : 'left', font: '11.5px/1.3 var(--sans)', color: 'var(--ink)', transition: 'top 160ms var(--ease)' }}>
        <b style={{ color: col }}>{label}</b>
        <br />
        {num(v, 2)}
      </div>
    </div>
  )
  const column = (w: number, v: number, col: string) => (
    <div style={{ width: `${w * 100}%`, position: 'relative', background: tint(col, 16), transition: 'width 160ms var(--ease)' }}>
      <div style={{ position: 'absolute', left: 0, right: 0, bottom: 0, height: `${v * 100}%`, background: tint(col, 88), transition: 'height 160ms var(--ease)' }} />
    </div>
  )
  return (
    <div style={{ minWidth: 0 }}>
      <GroupName name={name} color={color} />
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '12px 18px', alignItems: 'center' }}>
        <div
          role="img"
          aria-label={`Group ${name}: base rate ${num(pi, 2)}, true positive rate ${num(r.tpr, 2)}, false positive rate ${num(r.fpr, 2)}`}
          style={{ flex: '1 1 200px', minWidth: 0, display: 'grid', gridTemplateColumns: '30px minmax(0, 1fr) 30px', gap: '5px 7px' }}
        >
          {level('TPR', r.tpr, POS, true)}
          <div style={{ display: 'flex', height: Hh, borderRadius: 5, overflow: 'hidden', border: '1px solid var(--ink-4)' }}>
            {column(pi, r.tpr, POS)}
            {column(1 - pi, r.fpr, NEG)}
          </div>
          {level('FPR', r.fpr, NEG, false)}
          <span />
          <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6, font: '11.5px/1.3 var(--sans)', color: 'var(--ink)' }}>
            <div>
              <b style={{ color: POS }}>would repay</b>
              <br />π = {num(pi, 2)}
            </div>
            <div style={{ textAlign: 'right' }}>
              <b style={{ color: NEG }}>would not</b>
              <br />1 − π = {num(1 - pi, 2)}
            </div>
          </div>
          <span />
        </div>
        <div style={{ flex: '1.1 1 200px', minWidth: 0 }}>
          <div style={txt}>
            approved: <b style={{ color: 'var(--ink)' }}>{pct(r.sel)}</b> of the group
          </div>
          <div style={{ margin: '6px 0', display: 'flex', height: 12, borderRadius: 4, overflow: 'hidden', background: 'var(--rule)' }}>
            <div style={{ width: `${pi * r.tpr * 100}%`, background: POS, transition: 'width 160ms var(--ease)' }} />
            <div style={{ width: `${(1 - pi) * r.fpr * 100}%`, background: NEG, transition: 'width 160ms var(--ease)' }} />
          </div>
          <div style={txt}>
            <span style={{ color: POS }}>{pct(pi * r.tpr)} repay</span> · <span style={{ color: NEG }}>{pct((1 - pi) * r.fpr)} do not</span>
          </div>
          <div style={{ ...txt, marginTop: 9 }}>precision, the violet fraction of the strip:</div>
          <div
            className="live"
            style={{ marginTop: 5, padding: '9px 12px', fontSize: 13 }}
            dangerouslySetInnerHTML={{
              __html: tex(`\\frac{\\ce{${prod(pi, r.tpr)}}}{\\ce{${prod(pi, r.tpr)}} + \\cb{${prod(1 - pi, r.fpr)}}} = \\${tk}{${isNaN(r.prec) ? '\\text{undefined}' : num(r.prec, 2)}}`, true),
            }}
          />
        </div>
      </div>
    </div>
  )
}

const CRIT: { k: 'parity' | 'opportunity' | 'odds' | 'predictive'; name: string; need: string; rows: RK[] }[] = [
  { k: 'parity', name: 'demographic parity', need: 'equal selection rates', rows: ['sel'] },
  { k: 'opportunity', name: 'equal opportunity', need: 'equal true positive rates', rows: ['tpr'] },
  { k: 'odds', name: 'equalized odds', need: 'equal true and false positive rates', rows: ['tpr', 'fpr'] },
  { k: 'predictive', name: 'predictive parity', need: 'equal precision', rows: ['prec'] },
]

/** Four criteria as lamps: a card lights up when the two groups are within the tolerance on every rate it needs. */
function CriteriaPanel({ a, b, v }: { a: Rates; b: Rates; v: Verdict }) {
  return (
    <div style={{ ...GRID4, marginTop: 14 }}>
      {CRIT.map((c) => {
        const on = v[c.k]
        const gap = Math.max(...c.rows.map((k) => v.gap[k]))
        return (
          <div key={c.k} style={card(on)}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 7, font: '600 12.5px/1.2 var(--sans)', color: on ? 'var(--ink)' : 'var(--ink-2)' }}>
              <span style={{ flex: 'none', width: 8, height: 8, borderRadius: 4, background: on ? 'var(--ink)' : 'transparent', boxShadow: on ? '0 0 10px var(--ink)' : 'inset 0 0 0 1.5px var(--ink-3)' }} />
              {c.name}
            </div>
            <div style={{ font: '11.5px/1.3 var(--sans)', color: 'var(--ink-3)', margin: '4px 0 8px', minHeight: 30 }}>{c.need}</div>
            {c.rows.map((k) => (
              <div key={k} style={{ font: '12px/1.55 var(--sans)', color: 'var(--ink-3)', fontVariantNumeric: 'tabular-nums' }}>
                {c.rows.length > 1 && `${RATE[k].short} `}
                <span style={{ color: CA }}>A {f2(a[k])}</span> · <span style={{ color: CB }}>B {f2(b[k])}</span>
              </div>
            ))}
            <div style={{ font: '600 12px var(--sans)', color: on ? 'var(--ink)' : 'var(--ink-3)', marginTop: 6 }}>{on ? 'holds' : `gap ${f2(gap)}`}</div>
          </div>
        )
      })}
    </div>
  )
}

type Match = 'errors' | 'precision' | 'selection'
type S2 = { piA: number; piB: number; d: number; tA: number; match: Match }
export function ConflictFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<S2>('fairness-fig2', { piA: 0.5, piB: 0.2, d: 1.68, tA: 0.5, match: 'errors' })
  const gB = { pi: st.piB, d: st.d }
  const a = ratesAt(st.tA, { pi: st.piA, d: st.d })
  // Group B's threshold is whatever makes it match group A on the chosen rate. Same model quality, so equal TPR means the same threshold.
  const tB = st.match === 'errors' ? st.tA : st.match === 'precision' ? thresholdFor('prec', a.prec, gB) : thresholdFor('sel', a.sel, gB)
  const b = ratesAt(tB, gB)
  const v = criteria(a, b, TOL)
  const all = v.parity && v.odds && v.predictive
  const need = fprForPrecision(a.prec, b.tpr, st.piB)
  return (
    <Figure
      no={no}
      title="Equal error rates or equal precision: with different base rates, not both"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\pi\text{ base rate, group A}" value={st.piA} min={0.05} max={0.95} step={0.01} onChange={(piA) => set((o) => ({ ...o, piA }))} hint="The share of each group who would repay." />
          <Slider label="\pi\text{ base rate, group B}" value={st.piB} min={0.05} max={0.95} step={0.01} onChange={(piB) => set((o) => ({ ...o, piB }))} />
          <Slider
            label="\text{model quality}"
            value={st.d}
            min={0.8}
            max={4}
            step={0.02}
            onChange={(d) => set((o) => ({ ...o, d }))}
            hint={`How far apart the model pushes the scores of the two kinds of applicant. It is the same for both groups here. Now: AUC ${num(auc(st.d), 2)}.`}
          />
          <Slider label="\text{threshold, group A}" value={st.tA} min={0.05} max={0.95} step={0.01} color="var(--ca)" onChange={(tA) => set((o) => ({ ...o, tA }))} />
          <Seg
            label="set group B's threshold to match A on"
            value={st.match}
            options={[
              { v: 'errors', l: 'error rates' },
              { v: 'precision', l: 'precision' },
              { v: 'selection', l: 'selection' },
            ]}
            onChange={(match) => set((o) => ({ ...o, match }))}
          />
          <Readout
            rows={[
              ['Threshold, group B', tB < 0.005 ? 'approve all' : f2(tB)],
              ['False positive rate, group B', num(b.fpr, 3)],
              [<>False positive rate group B would need for group A's precision</>, need > 1 ? 'above 1' : num(need, 3)],
            ]}
          />
          {all && <div className="hint">All four hold. With base rates this close, nothing in the identity pulls the two groups apart.</div>}
          {st.match === 'precision' && !v.predictive && <div className="hint">No threshold gets group B's precision down to group A's: approving everyone already gives its base rate.</div>}
          <div className="hint">
            Each rectangle is a whole group. Its <span className="c-e">violet</span> column is as wide as the share who would repay, the <span className="c-b">blue</span> column holds the
            rest. The bright block in each column is the share the model approves. The strip lays the two bright blocks end to end: precision is its violet fraction. A criterion lights up
            when the groups are within {TOL} of each other.
          </div>
        </>
      }
    >
      <div className="live" style={{ marginBottom: 16 }} dangerouslySetInnerHTML={{ __html: tex('\\text{precision} = \\frac{\\ce{\\pi\\cdot\\text{TPR}}}{\\ce{\\pi\\cdot\\text{TPR}} + \\cb{(1-\\pi)\\cdot\\text{FPR}}}', true) }} />
      <div style={{ display: 'grid', gap: 16 }}>
        <Mosaic name="A" color={CA} tk="cc" pi={st.piA} r={a} />
        <Mosaic name="B" color={CB} tk="cd" pi={st.piB} r={b} />
      </div>
      <CriteriaPanel a={a} b={b} v={v} />
    </Figure>
  )
}

/* ---------- Figure 3: choosing where to operate ---------- */
const GOALS: { v: Goal; l: string }[] = [
  { v: 'accuracy', l: 'best accuracy' },
  { v: 'opportunity', l: 'equal opportunity' },
  { v: 'odds', l: 'equalized odds' },
  { v: 'parity', l: 'demographic parity' },
]
type S3 = { goal: Goal; piB: number; dB: number }
export function OperateFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<S3>('fairness-fig3', { goal: 'accuracy', piB: GB.pi, dB: GB.d })
  const plans = useMemo(() => {
    const gB = { pi: st.piB, d: st.dB }
    return Object.fromEntries(GOALS.map((g) => [g.v, operate(g.v, GA, gB)])) as Record<Goal, Plan>
  }, [st.piB, st.dB])
  const rocA = useMemo(() => rocCurve(GA.d), [])
  const rocB = useMemo(() => rocCurve(st.dB), [st.dB])
  const plan = plans[st.goal]
  const best = plans.accuracy
  const { a, b } = plan
  const v = criteria(a, b, TOL)
  const mixed = a.mix > 0 ? { name: 'A', op: a, col: CA } : b.mix > 0 ? { name: 'B', op: b, col: CB } : null
  const [ax, ay, bx, by] = useGlide([a.fpr, a.tpr, b.fpr, b.tpr], 0.03, 520)
  const same = st.goal === 'odds' // both dots on one spot
  const worst = Math.max(0.02, ...GOALS.map((g) => best.acc - plans[g.v].acc))
  const lost = (x: number) => `${num(Math.max(0, x) * 100, 1)} points`
  const note: Record<Goal, string> = {
    accuracy: `Each group sits at its own most accurate threshold. Nothing is forced equal: the true positive rate is ${f2(a.tpr)} for group A and ${f2(b.tpr)} for group B.`,
    opportunity: `The dots are at the same height: a true positive rate of ${f2(a.tpr)} in both groups.`,
    odds: `The dots share one spot: true positive rate ${f2(a.tpr)} and false positive rate ${f2(a.fpr)} in both groups.${mixed ? ` Group ${mixed.name}'s curve is higher, so it slides down the dashed line from its square toward chance: ${num(mixed.op.mix * 100, 0)}% of its decisions become a coin flip.` : ''}`,
    parity: `Both groups are approved at the same rate, ${f2(a.sel)}.`,
  }
  const rows: [ReactNode, ReactNode][] = [
    ['Threshold, group A', f2(a.t)],
    ['Threshold, group B', f2(b.t)],
    ['Accuracy group A gives up', lost(best.a.acc - a.acc)],
    ['Accuracy group B gives up', lost(best.b.acc - b.acc)],
    ['Selection rate gap', f2(v.gap.sel)],
    ['True positive rate gap', f2(v.gap.tpr)],
    ['False positive rate gap', f2(v.gap.fpr)],
  ]
  if (mixed) rows.push([`Group ${mixed.name} decided by coin flip`, `${num(mixed.op.mix * 100, 0)}%`])
  return (
    <Figure
      no={no}
      title="Choosing where to operate: each goal has a price"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(`\\begin{aligned}&\\text{overall accuracy} = \\tfrac12\\,(\\cc{\\text{A}} + \\cd{\\text{B}})\\\\ &= \\tfrac12\\,(\\cc{${num(a.acc * 100, 1)}\\%} + \\cd{${num(b.acc * 100, 1)}\\%}) = ${num(plan.acc * 100, 1)}\\%\\end{aligned}`, true),
            }}
          />
          <Slider label="\text{base rate, group B}" value={st.piB} min={0.1} max={0.9} step={0.01} onChange={(piB) => set((o) => ({ ...o, piB }))} hint="The share of group B who would repay. Group A stays at 0.50." />
          <Slider
            label="\text{model quality, group B}"
            value={st.dB}
            min={0.6}
            max={3.5}
            step={0.05}
            digits={2}
            onChange={(dB) => set((o) => ({ ...o, dB }))}
            hint={`How well the model separates group B. Now: AUC ${num(auc(st.dB), 2)}. Group A stays at 2.50, AUC ${num(auc(GA.d), 2)}.`}
          />
          <Readout rows={rows} />
          <div className="hint">
            A point is one percentage point of accuracy. Each group gives up accuracy compared with its own hollow dot. The two groups are the same size, so overall accuracy is the plain
            average.
          </div>
        </>
      }
      foot={<Seg label="goal" value={st.goal} options={GOALS} onChange={(goal) => set((o) => ({ ...o, goal }))} />}
    >
      <Plot dom={[0, 1, 0, 1]} equal maxH={380} label="ROC curves of group A and group B with the operating point each goal chooses" xlabel="false positive rate" ylabel="true positive rate">
        {(s) => {
          const key = (i: number) => s.y(0.4 - 0.065 * i) // legend rows, in the empty corner under the chance line
          return (
            <>
              <line x1={s.x(0)} y1={s.y(0)} x2={s.x(1)} y2={s.y(1)} stroke="var(--ink-4)" strokeDasharray="4 4" />
              <text x={s.x(0.8)} y={s.y(0.83)} style={LBL('var(--ink-3)', 400, 11)} transform={`rotate(-45 ${s.x(0.8)} ${s.y(0.83)})`}>
                chance
              </text>
              <path d={pathOf(s, rocA)} fill="none" stroke={CA} strokeWidth={2.2} />
              <path d={pathOf(s, rocB)} fill="none" stroke={CB} strokeWidth={2.2} />
              {st.goal === 'opportunity' && <line x1={s.x(0)} x2={s.x(Math.max(ax, bx))} y1={s.y(ay)} y2={s.y(ay)} stroke="var(--ink-2)" strokeDasharray="3 4" />}
              {mixed && (
                <>
                  <line x1={s.x(mixed.op.curve[0])} y1={s.y(mixed.op.curve[1])} x2={s.x(mixed.op.coin)} y2={s.y(mixed.op.coin)} stroke={mixed.col} strokeWidth={1.4} strokeDasharray="3 4" />
                  <rect x={s.x(mixed.op.curve[0]) - 4} y={s.y(mixed.op.curve[1]) - 4} width={8} height={8} fill={mixed.col} stroke="var(--sheet)" strokeWidth={1.5} />
                </>
              )}
              <circle cx={s.x(best.a.fpr)} cy={s.y(best.a.tpr)} r={5.5} fill="var(--sheet)" stroke={CA} strokeWidth={1.8} />
              <circle cx={s.x(best.b.fpr)} cy={s.y(best.b.tpr)} r={5.5} fill="var(--sheet)" stroke={CB} strokeWidth={1.8} />
              <circle cx={s.x(bx)} cy={s.y(by)} r={7} fill={CB} stroke="var(--sheet)" strokeWidth={2} />
              <circle cx={s.x(ax)} cy={s.y(ay)} r={same ? 4 : 7} fill={CA} stroke="var(--sheet)" strokeWidth={same ? 1.2 : 2} />
              <text x={s.x(ax) + (same ? -13 : 11)} y={s.y(ay) + (same ? 5 : 17)} textAnchor={same ? 'end' : 'start'} style={LBL(CA, 700, 13)}>
                A
              </text>
              <text x={s.x(bx) + (same ? 13 : 11)} y={s.y(by) + (same ? 5 : 17)} style={LBL(CB, 700, 13)}>
                B
              </text>
              <line x1={s.x(0.5)} x2={s.x(0.555)} y1={key(0)} y2={key(0)} stroke={CA} strokeWidth={2.2} />
              <line x1={s.x(0.5)} x2={s.x(0.555)} y1={key(1)} y2={key(1)} stroke={CB} strokeWidth={2.2} />
              <circle cx={s.x(0.5275)} cy={key(2)} r={5.5} fill="var(--ink-2)" />
              <circle cx={s.x(0.5275)} cy={key(3)} r={4.5} fill="none" stroke="var(--ink-2)" strokeWidth={1.6} />
              {['group A', 'group B', 'point the goal picks', 'most accurate point'].map((t, i) => (
                <text key={t} x={s.x(0.58)} y={key(i) + 4} style={LBL('var(--ink-2)', 400, 11.5)}>
                  {t}
                </text>
              ))}
              {mixed && (
                <>
                  <rect x={s.x(0.5275) - 3.5} y={key(4) - 3.5} width={7} height={7} fill="var(--ink-2)" />
                  <text x={s.x(0.58)} y={key(4) + 4} style={LBL('var(--ink-2)', 400, 11.5)}>
                    its threshold alone
                  </text>
                </>
              )}
            </>
          )
        }}
      </Plot>
      <div className="hint" style={{ textAlign: 'center', margin: '8px auto 0', maxWidth: 520, color: 'var(--ink-2)' }}>
        {note[st.goal]}
      </div>
      <div style={{ margin: '14px auto 0', width: '100%', maxWidth: 520 }}>
        <div style={{ display: 'grid', gridTemplateColumns: 'auto minmax(36px, 1fr) auto auto', gap: '7px 10px', alignItems: 'center', font: '12.5px var(--sans)', fontVariantNumeric: 'tabular-nums' }}>
          <span style={{ gridColumn: '1 / 2', font: '11.5px var(--sans)', color: 'var(--ink-3)' }}>goal</span>
          <span style={{ gridColumn: '2 / 4', font: '11.5px var(--sans)', color: 'var(--ink-3)' }}>accuracy given up, in points</span>
          <span style={{ font: '11.5px var(--sans)', color: 'var(--ink-3)', textAlign: 'right' }}>overall</span>
          {GOALS.map((g) => {
            const on = g.v === st.goal
            const cost = Math.max(0, best.acc - plans[g.v].acc)
            return (
              <div key={g.v} style={{ display: 'contents', color: on ? 'var(--ink)' : 'var(--ink-3)', fontWeight: on ? 600 : 400 }}>
                <span>{g.l}</span>
                <span style={{ height: 8, borderRadius: 3, background: 'var(--rule)' }}>
                  <span style={{ display: 'block', height: '100%', borderRadius: 3, width: `${(cost / worst) * 100}%`, background: on ? 'var(--ca)' : 'var(--ink-4)', transition: 'width 160ms var(--ease)' }} />
                </span>
                <span style={{ textAlign: 'right' }}>{cost < 0.0005 ? 'none' : `−${num(cost * 100, 1)}`}</span>
                <span style={{ textAlign: 'right' }}>{pct(plans[g.v].acc)}</span>
              </div>
            )
          })}
        </div>
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <GroupsFigure />
    <ConflictFigure />
    <OperateFigure />
  </>
)

export default function Fairness() {
  return (
    <>
      <Question>A lender uses one model and one threshold for every applicant. Is that the same treatment for two groups of applicants? It depends which number you compare, and the numbers cannot all agree.</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A lender scores each loan applicant from 0 to 1 and approves everyone at or above a <span className="c-a">threshold</span>. Call an applicant <em>positive</em> if they would repay.
          As in the metrics lesson, each applicant lands in one of four cells: approved and repays (TP), rejected but would have repaid (FN), approved and does not repay (FP), rejected and
          would not have repaid (TN).
        </p>
        <p>
          Now split the applicants into <span className="c-c">group A</span> and <span className="c-d">group B</span>, by region or age band or any split you care about, and count the four
          cells <strong>once per group</strong>. A single overall number can look fine while the two groups get very different outcomes. Comparing rates between groups is what
          &ldquo;group fairness&rdquo; means in machine learning.
        </p>
        <p>Two facts about a group shape its rates, and neither is in the threshold:</p>
        <ul>
          <li>
            Its <strong>base rate</strong>: the share of the group who would repay. In Figure 1 it is 50% for group A and 20% for group B.
          </li>
          <li>
            How well the model <strong>separates</strong> the group's two kinds of applicant. A model trained mostly on group A's data usually separates group A better.
          </li>
        </ul>
      </Section>

      <Predict
        prompt="Figure 1 applies one model and one threshold of 0.5 to both groups, then compares four rates: the share approved, the share of repayers approved, the share of non-repayers approved, and the share of approvals that get repaid. How many of the four come out equal for group A and group B?"
        answer={2}
        options={['All four', 'Two of them', 'None']}
        reveal="The same threshold cuts two different pairs of humps. Group B's humps overlap more, so more of its repayers fall below the line (true positive rate 0.78 against 0.89) and more of its non-repayers land above it (false positive rate 0.23 against 0.11). Fewer of group B would repay to begin with, so its approvals are right less often: precision 0.46 against 0.89. One rule for everyone does not give one set of rates for everyone."
      />
      <GroupsFigure no="1" />
      <p>
        Read the four pairs of bars, and the gap under each. Then switch to <em>one per group</em> and lower group B's threshold to about 0.38, where its true positive rate catches up with
        group A's. Two gaps close. The other two grow: the false positive rate gap from 0.12 to 0.29, the precision gap from 0.43 to 0.54. The rest of the lesson explains why.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>Four rates, computed separately inside each group. Each divides one part of the group's confusion matrix by another:</p>
        <MB>
          {
            '\\begin{gathered}\\text{selection rate} = \\frac{TP + FP}{\\text{all applicants}}, \\qquad \\text{TPR} = \\frac{TP}{TP + FN},\\\\[10pt] \\text{FPR} = \\frac{FP}{FP + TN}, \\qquad \\text{precision} = \\frac{TP}{TP + FP}\\end{gathered}'
          }
        </MB>
        <p>Read the denominators. They say who is being counted.</p>
        <ul>
          <li>
            <strong>Selection rate</strong>: of everyone in the group, the share approved.
          </li>
          <li>
            <strong>True positive rate</strong> (TPR): of those who would repay, the share approved.
          </li>
          <li>
            <strong>False positive rate</strong> (FPR): of those who would not repay, the share approved anyway.
          </li>
          <li>
            <strong>Precision</strong>: of those approved, the share who repay.
          </li>
        </ul>
        <p>A fairness criterion picks one or two of these rates and asks that they be equal in both groups. The four standard ones:</p>
        <MB>
          {
            '\\begin{aligned}\\text{demographic parity:}&\\quad \\text{selection rate}_{\\cc{A}} = \\text{selection rate}_{\\cd{B}}\\\\ \\text{equal opportunity:}&\\quad \\text{TPR}_{\\cc{A}} = \\text{TPR}_{\\cd{B}}\\\\ \\text{equalized odds:}&\\quad \\text{TPR}_{\\cc{A}} = \\text{TPR}_{\\cd{B}}\\ \\text{ and }\\ \\text{FPR}_{\\cc{A}} = \\text{FPR}_{\\cd{B}}\\\\ \\text{predictive parity:}&\\quad \\text{precision}_{\\cc{A}} = \\text{precision}_{\\cd{B}}\\end{aligned}'
          }
        </MB>
        <p>
          In words. Demographic parity: both groups are approved at the same rate, whoever would have repaid. Equal opportunity: someone who would repay has the same chance of approval in
          either group. Equalized odds adds the same for someone who would not repay. Predictive parity: an approval means the same thing in either group, the same chance of being repaid.
        </p>
        <p>Each one sounds like a fair thing to ask. The question is whether a model can meet them together.</p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Two groups of 100 applicants. In group A, 50 would repay: the model approves 40 of them and 10 of the other 50. In group B, 20 would repay: the model approves 16 of them and 16
            of the other 80.
          </p>
          <ol>
            <li>
              TPR: <M>{'\\cc{A}\\ 40/50 = 0.80'}</M>, <M>{'\\cd{B}\\ 16/20 = 0.80'}</M>. Equal.
            </li>
            <li>
              FPR: <M>{'\\cc{A}\\ 10/50 = 0.20'}</M>, <M>{'\\cd{B}\\ 16/80 = 0.20'}</M>. Equal, so equalized odds holds.
            </li>
            <li>
              Selection rate: <M>{'\\cc{A}\\ (40+10)/100 = 0.50'}</M>, <M>{'\\cd{B}\\ (16+16)/100 = 0.32'}</M>. Demographic parity fails.
            </li>
            <li>
              Precision: <M>{'\\cc{A}\\ 40/50 = 0.80'}</M>, <M>{'\\cd{B}\\ 16/32 = 0.50'}</M>. Predictive parity fails: an approval in group B is repaid half the time.
            </li>
            <li>
              For group B to reach precision 0.80 with its 16 true positives it could afford only 4 false positives, since <M>{'16/(16+4) = 0.80'}</M>. That is an FPR of{' '}
              <M>{'4/80 = 0.05'}</M>, a quarter of group A's.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            The same error rates gave different precision, and equal precision would need different error rates. Figure 2 opens on exactly these numbers, as shares of each group. Press Reset
            there and check each one.
          </p>
        </Worked>
      </Section>

      <Section id="conflict" no="§4" title="Why you cannot have everything">
        <p>
          The worked example is not a coincidence. Precision is tied to the two error rates by the base rate. Write <M>{'\\pi'}</M> for a group's base rate and <M>N</M> for its size.
        </p>
        <Steps
          rows={[
            ['TP = \\ce{\\pi N\\cdot\\text{TPR}}', <>The group has <M>{'\\pi N'}</M> applicants who would repay, and the model approves a share TPR of them.</>],
            ['FP = \\cb{(1-\\pi)N\\cdot\\text{FPR}}', <>The other <M>{'(1-\\pi)N'}</M> would not repay, and a share FPR of them is approved anyway.</>],
            ['\\text{precision} = \\dfrac{TP}{TP + FP}', 'The definition: of everyone approved, the share who repay.'],
            ['= \\dfrac{\\ce{\\pi N\\cdot\\text{TPR}}}{\\ce{\\pi N\\cdot\\text{TPR}} + \\cb{(1-\\pi)N\\cdot\\text{FPR}}}', 'Substitute the two counts from rows 1 and 2.'],
            ['= \\dfrac{\\ce{\\pi\\cdot\\text{TPR}}}{\\ce{\\pi\\cdot\\text{TPR}} + \\cb{(1-\\pi)\\cdot\\text{FPR}}}', <>Every term contains <M>N</M>, so it cancels. The size of a group does not matter. Its base rate does.</>],
            ['= \\dfrac{1}{1 + \\dfrac{1-\\pi}{\\pi}\\cdot\\dfrac{\\text{FPR}}{\\text{TPR}}}', <>Divide top and bottom by <M>{'\\pi\\cdot\\text{TPR}'}</M>. Two ratios are left: non-repayers per repayer, and FPR per TPR.</>],
          ]}
        />
        <p>
          Now give two groups the same TPR and the same FPR. The second ratio is then identical for both. The first ratio, <M>{'(1-\\pi)/\\pi'}</M>, is not, whenever the base rates
          differ. So the precisions differ, and the group with the lower base rate gets the lower precision.
        </p>
        <p>
          Run it the other way. Force the precisions to be equal while the base rates differ, and <M>{'\\text{FPR}/\\text{TPR}'}</M> has to differ between the groups to compensate. The
          error rates cannot both match.
        </p>
        <ConflictFigure no="2" />
        <p>
          With the default settings, <em>error rates</em> lights equal opportunity and equalized odds and leaves the other two dark. Switch to <em>precision</em>: the model has only its
          threshold to work with, so it raises group B's to 0.76. Predictive parity lights up, and group B's true positive rate drops from 0.80 to 0.38.
        </p>
        <p>
          The bottom of the identity is the selection rate, <M>{'\\ce{\\pi\\cdot\\text{TPR}} + \\cb{(1-\\pi)\\cdot\\text{FPR}}'}</M>. With equal error rates it differs between groups too,
          unless TPR equals FPR, which is a model that knows nothing. Drag the two base rates together and all four lamps come on at once.
        </p>
        <Deeper title="The impossibility result, stated carefully">
          <p>
            If two groups have different base rates, no classifier that approves some repayers can have equal TPR, equal FPR and equal precision in both, with one exception: a model that never approves anyone who
            would not repay. The last row of the derivation shows it. Equal error rates and equal precision force <M>{'(1-\\pi)/\\pi'}</M> to be equal, or{' '}
            <M>{'\\text{FPR} = 0'}</M>, which makes precision 1 in both groups.
          </p>
          <p style={{ marginBottom: 0 }}>
            Chouldechova (2017) and Kleinberg, Mullainathan and Raghavan (2016) proved versions of this. It is the arithmetic behind a 2016 dispute over a risk score used in United States
            courts: one analysis found unequal false positive rates between two groups, and the vendor replied that precision was equal. Both calculations were correct. The base rates
            differed, so the two could not both be equal.
          </p>
        </Deeper>
      </Section>

      <Section id="operate" no="§5" title="Choosing where to operate">
        <p>
          No threshold satisfies everything, so a choice has to be made. Recall the ROC curve from the metrics lesson: every threshold is one point, with the FPR across and the TPR up. Each
          group has its own curve, and a threshold per group picks one point on each.
        </p>
        <p>
          Figure 3 takes a goal, finds the pair of points that meets it with the highest overall accuracy, and reports what that costs. Costs are in <em>points</em>: one point is one
          percentage point of accuracy.
        </p>
        <OperateFigure no="3" />
        <p>
          With the default groups, best accuracy scores 87.1% and leaves a wide gap: 89% of group A's repayers are approved and 43% of group B's. Equal opportunity closes that gap for 4.8
          points. Demographic parity costs 7.4.
        </p>
        <p>
          Equalized odds costs 8.0, and the figure shows why. Both groups must share one point, and group A's curve is higher everywhere. The only way to bring group A down to group B's
          curve is to throw away some of what the model knows about group A: 27% of its decisions become a coin flip.
        </p>
        <p>
          Now set group B's sliders to group A's values, 0.50 and 2.50. Every goal picks the same point and every cost is zero. The price of a criterion comes from the difference between
          the groups, in base rate and in how well the model serves them.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Evaluating per group, not only on average.</strong> A model that is 95% accurate on 900 people and 70% accurate on 100 others reports 92.5% overall. Standard practice is
            to slice every metric by group and report the gaps, with the counts behind them.
          </p>
          <p>
            <strong>Choosing thresholds.</strong> Picking per-group operating points after training, as in Figure 3, is called post-processing. Hardt, Price and Srebro (2016) introduced
            the names equal opportunity and equalized odds and showed how to reach them this way, and Fairlearn's <code>ThresholdOptimizer</code> runs the search. Whether a decision may use group membership at all is a
            legal question that varies by field and country.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Picking the criterion is a decision about values.</strong> The maths gives the menu and the prices: which criteria can hold together, and what each costs. It cannot say
            which error matters more or to whom. That choice belongs to the people accountable for the decision and the people affected by it.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Comparing counts and forgetting denominators.</strong> &ldquo;Both groups had 16 wrongful approvals&rdquo; says little. 16 out of 80 is an FPR of 0.20; 16 out of 400
              is 0.04. Always ask: out of how many who could have been in that cell?
            </>,
            <>
              <strong>Deleting the group column and calling it solved.</strong> Other features, such as postcode or purchase history, carry much of the same information, so the model's
              rates can still differ. Without the column you can no longer measure by how much.
            </>,
            <>
              <strong>Treating one metric as the definition of fair.</strong> Meeting one criterion says nothing about the others. In Figure 2, equalized odds holds while precision differs
              by 0.30.
            </>,
            <>
              <strong>Reading a gap from a tiny group.</strong> With 20 positives, one person moves the TPR by 0.05. Report the counts next to every rate, and treat small-group gaps as
              uncertain.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="fpr-b"
          prompt={<>Group B has 200 applicants, of whom 60 would repay. The model approves 45 of those 60 and 28 of the other 140. What is group B's false positive rate?</>}
          answer={0.2}
          tol={0.01}
          hint="Divide by the people who could have been a false positive: the ones who would not repay."
          solution={<M>{'FP = 28,\\ FP + TN = 140,\\ \\text{FPR} = 28/140 = 0.20'}</M>}
        />
        <NumQ
          id="ident"
          prompt={<>A group has base rate 0.25. The model's TPR is 0.9 and its FPR is 0.1. What is the precision in that group? Give two decimals.</>}
          answer={0.75}
          tol={0.01}
          hint="Precision = π·TPR / (π·TPR + (1 − π)·FPR)."
          solution={<M>{'\\frac{0.25\\cdot 0.9}{0.25\\cdot 0.9 + 0.75\\cdot 0.1} = \\frac{0.225}{0.300} = 0.75'}</M>}
        />
        <NumQ
          id="gap"
          prompt={<>A model has TPR 0.6 and FPR 0.1 in both groups. Group A's base rate is 0.5 and group B's is 0.25. How far apart are the two precisions? Give two decimals.</>}
          answer={0.19}
          tol={0.03}
          hint="Use the identity once per group, then subtract."
          solution={<M>{'\\cc{A}\\colon \\tfrac{0.30}{0.30 + 0.05} = 0.857,\\quad \\cd{B}\\colon \\tfrac{0.15}{0.15 + 0.075} = 0.667,\\quad \\text{gap} \\approx 0.19'}</M>}
        />
        <MCQ
          id="which"
          prompt="A lender wants this guarantee: an applicant who would repay has the same chance of approval whichever group they are in. Applicants who would not repay are not part of the guarantee. Which criterion is that?"
          choices={[
            { t: 'Demographic parity', why: 'That compares approval rates over everyone in each group, whether or not they would repay.' },
            { t: 'Equal opportunity', ok: true, why: 'It equalizes the true positive rate: of those who would repay, the share approved.' },
            { t: 'Equalized odds', why: 'That asks for more: the false positive rates must match as well.' },
            { t: 'Predictive parity', why: 'That starts from the approved applicants and asks how many repay. The guarantee starts from the people who would repay.' },
          ]}
        />
        <MCQ
          id="imposs"
          prompt="Two groups have base rates 0.5 and 0.2. A model has the same TPR and the same FPR in both, and neither rate is zero. What follows?"
          choices={[
            { t: 'Precision is the same in both groups', why: 'Precision depends on the base rate through (1 − π)/π, which is 1 for one group and 4 for the other.' },
            { t: 'Precision is lower in the group with base rate 0.2', ok: true, why: 'That group has four non-repayers per repayer, so the same FPR produces more false positives for each true one.' },
            { t: 'The selection rates are equal', why: 'Selection rate is π·TPR + (1 − π)·FPR. With TPR above FPR, the group with more repayers is approved more often.' },
          ]}
        />
        <MCQ
          id="proxy"
          prompt="A team removes the group column from the training data and reports that the model now treats both groups the same. What is wrong with the claim?"
          choices={[
            { t: 'Nothing: a model cannot treat groups differently if it never sees the group', why: 'Other features correlate with the group, so the scores can still be distributed differently in each.' },
            { t: 'Other features can stand in for the group, and the gaps still have to be measured', ok: true, why: 'Proxies carry the information, and the only way to know the rates is to compute them per group, which needs the column at evaluation time.' },
            { t: 'Removing a column always lowers accuracy, so both groups are worse off', why: 'It may or may not change accuracy. Either way, accuracy is not what the claim is about.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        These rates say how a model's decisions fall on each group. The lesson on explaining predictions looks inside, to see which features a model leans on to make them.
      </Callout>
    </>
  )
}
