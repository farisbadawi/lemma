import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  applyScaler,
  centredOffsets,
  describe,
  equalSpacingGap,
  fillGaps,
  histogram,
  indicatorFit,
  integerFit,
  makeSkewed,
  makeSurvey,
  mean,
  missingMask,
  oneHot,
  prepare,
  quantile,
  robustScaler,
  rowsFrom,
  standardScaler,
  summarise,
  variance,
  type Strategy,
} from '../math/data'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, Toggle } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot } from '../ui/Plot'
import { M, MB, fmt, fmtPlain, tex } from '../ui/Tex'

/* Colour key: blue = values you have, red = what you control (fills, dragged averages, the outlier),
   gold = the fragile choice (integer codes, mean and standard deviation), green = the result that holds up
   (line after your strategy, indicators, median and IQR), violet = the "was missing" column. */
const lbl = (fill: string, weight = 600, size = 11.5) => ({ font: `${weight} ${size}px var(--sans)`, fill })
/** Text with a dark outline, so it stays readable where a line passes behind it. */
const halo = (fill: string, weight = 600, size = 11.5) => ({ ...lbl(fill, weight, size), paintOrder: 'stroke' as const, stroke: 'var(--sheet)', strokeWidth: 4, strokeLinejoin: 'round' as const })
const tidy = (v: number) => (Math.abs(v) < 5e-7 ? 0 : v)
const signed = (v: number, d: number) => (tidy(v) >= 0 ? '+' : '') + fmtPlain(tidy(v), d)
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v))

function useWidth(min = 260) {
  const ref = useRef<HTMLDivElement>(null)
  const [W, setW] = useState(600)
  useLayoutEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.max(min, Math.floor(e.contentRect.width))))
    ro.observe(ref.current!)
    return () => ro.disconnect()
  }, [min])
  return [ref, W] as const
}

type Mark = 'dot' | 'ring' | 'line' | 'dash' | 'bar'
/** One line under a figure saying what every colour and mark means. */
const Legend = ({ items }: { items: [Mark, string, ReactNode][] }) => (
  <div className="hint" style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 16px', marginTop: 10 }}>
    {items.map(([mark, c, text], i) => (
      <span key={i} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
        <svg width={16} height={10} aria-hidden="true" style={{ flex: 'none' }}>
          {mark === 'dot' && <circle cx={8} cy={5} r={4} fill={c} />}
          {mark === 'ring' && <circle cx={8} cy={5} r={3.6} fill="none" stroke={c} strokeWidth={1.6} />}
          {mark === 'line' && <line x1={1} x2={15} y1={5} y2={5} stroke={c} strokeWidth={2.4} />}
          {mark === 'dash' && <line x1={1} x2={15} y1={5} y2={5} stroke={c} strokeWidth={2} strokeDasharray="4 3" />}
          {mark === 'bar' && <rect x={3} y={0} width={10} height={10} rx={2} fill={c} />}
        </svg>
        {text}
      </span>
    ))}
  </div>
)

const ResetBtn = ({ onClick }: { onClick: () => void }) => (
  <button className="btn ghost" onClick={onClick}>
    <Icon name="reset" size={13} /> Reset
  </button>
)

/* ---------------- Figure 1: missing values ---------------- */

const N1 = 40
const HOW: { v: Strategy; l: string }[] = [
  { v: 'drop', l: 'Drop rows' },
  { v: 'mean', l: 'Mean' },
  { v: 'median', l: 'Median' },
  { v: 'line', l: 'Line' },
]
const Versus = ({ now, truth, d = 1 }: { now: number; truth: number; d?: number }) => (
  <>
    {fmtPlain(now, d)} <span style={{ color: 'var(--ink-3)', fontWeight: 400 }}>· truth {fmtPlain(truth, d)}</span>
  </>
)

export function GapsFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('data-fig1', { how: 'drop' as Strategy, share: 0.3, nar: false, flag: false, seed: 7 })
  const d = useMemo(() => makeSurvey(st.seed, N1), [st.seed])
  const miss = useMemo(() => missingMask(d.y, st.share, st.nar, st.seed), [d, st.share, st.nar, st.seed])
  const f = fillGaps(d.x, d.y, miss, st.how)
  const truth = describe(d.x, d.y)
  const now = describe(f.x, f.y)
  const seen = d.y.filter((_, i) => !miss[i])
  const nMiss = N1 - seen.length
  const [vNow, vSeen] = [variance(f.y), variance(seen)]
  const gapX = nMiss ? mean(d.x.filter((_, i) => miss[i])) : 0
  const restX = mean(d.x.filter((_, i) => !miss[i]))
  const filling = st.how !== 'drop'
  const [ref, W] = useWidth()
  const barW = (v: number) => (v / 20) * Math.max(60, W - 230)
  const note =
    st.how === 'drop'
      ? st.nar
        ? 'The rows you kept are no longer a fair sample: the high earners are gone, so the average reads too low, and usually the slope does too.'
        : 'Random gaps: the rows you kept are a smaller but fair sample, so every number stays near the truth, give or take some noise.'
      : st.how === 'line'
        ? 'The fills sit exactly on the line, so the slope equals that of the complete rows. They have no scatter of their own, so the correlation comes out higher than in the rows you really have.'
        : `Every gap got the same value, so the fills form a flat row. Spread, correlation and slope all shrink.${st.nar ? ' The fill value is itself too low: it was computed from the people who answered.' : ''}`
  return (
    <Figure
      no={no}
      title="Missing values, and what each way of handling them does"
      actions={<ResetBtn onClick={reset} />}
      side={
        <>
          <Seg value={st.how} label="Handle the gaps by" options={HOW} onChange={(how) => set((q) => ({ ...q, how }))} />
          <Slider label="\text{share missing}" value={st.share} min={0} max={0.6} step={0.05} color="var(--ca)" onChange={(v) => set((q) => ({ ...q, share: v }))} hint={`${nMiss} of ${N1} incomes are blank.`} />
          <Toggle checked={st.nar} onChange={(b) => set((q) => ({ ...q, nar: b }))}>High incomes go missing more often (not at random)</Toggle>
          <Toggle checked={st.flag} onChange={(b) => set((q) => ({ ...q, flag: b }))}>Add a “was missing” column</Toggle>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\frac{\\text{variance now}}{\\text{variance you have}} = \\frac{${fmt(vNow, 0)}}{${fmt(vSeen, 0)}} = \\cd{${fmt(vNow / vSeen, 2)}}`, true) }} />
          <Readout
            rows={[
              ['Average income', <Versus now={now.mean} truth={truth.mean} />],
              ['Spread (std dev)', <Versus now={now.sd} truth={truth.sd} />],
              ['Correlation with experience', <Versus now={now.corr} truth={truth.corr} d={2} />],
              ['Slope of the line', <Versus now={now.slope} truth={truth.slope} d={2} />],
            ]}
          />
          <div className="hint">{st.how === 'mean' ? `With mean fill the variance ratio always equals the share of rows you have, here ${seen.length}/${N1} = ${fmtPlain(seen.length / N1, 2)}. ` : ''}{note}</div>
        </>
      }
      foot={
        <button className="btn" onClick={() => set((q) => ({ ...q, seed: (q.seed % 30) + 1 }))}>
          <Icon name="shuffle" size={13} /> New survey
        </button>
      }
    >
      <Plot dom={[0, 26, W < 480 ? -22 : -11, 118]} aspect={1.25} maxH={420} label="Income against experience, with the blank incomes handled by the chosen strategy" xlabel="years of experience" ylabel="income ($1000s)">
        {(s) => {
          const at = (l: { slope: number; intercept: number }, x: number) => s.y(clamp(l.intercept + l.slope * x, 0, 118))
          const whisker = (x: number, m: number, sd: number, c: string, name: string, row: number) => (
            <g>
              <line x1={s.x(x)} x2={s.x(x)} y1={s.y(clamp(m + sd, 0, 110))} y2={s.y(clamp(m - sd, 0, 110))} stroke={c} strokeWidth={2.6} strokeLinecap="round" />
              <line x1={s.x(x) - 5} x2={s.x(x) + 5} y1={s.y(clamp(m + sd, 0, 110))} y2={s.y(clamp(m + sd, 0, 110))} stroke={c} strokeWidth={2} />
              <line x1={s.x(x) - 5} x2={s.x(x) + 5} y1={s.y(clamp(m - sd, 0, 110))} y2={s.y(clamp(m - sd, 0, 110))} stroke={c} strokeWidth={2} />
              <circle cx={s.x(x)} cy={s.y(m)} r={4.2} fill={c} stroke="var(--sheet)" strokeWidth={1.2} />
              <text x={s.x(x)} y={s.y(118) + 13 + row * 12} textAnchor="middle" style={lbl(c, 600, 10.5)}>{name}</text>
            </g>
          )
          return (
            <>
              <line x1={s.x(21.4)} x2={s.x(21.4)} y1={s.y(118)} y2={s.y(0)} stroke="var(--rule)" />
              {d.x.map((x, i) => miss[i] && <circle key={'g' + i} cx={s.x(x)} cy={s.y(d.y[i])} r={4} fill="none" stroke="var(--ink-2)" strokeWidth={1.1} strokeDasharray="2 2.4" />)}
              {filling && d.x.map((x, i) => miss[i] && <line key={'c' + i} x1={s.x(x)} x2={s.x(x)} y1={s.y(0)} y2={s.y(f.y[i])} stroke="var(--ca)" strokeWidth={1} opacity={0.3} />)}
              <line x1={s.x(0.6)} x2={s.x(20.6)} y1={at(truth, 0.6)} y2={at(truth, 20.6)} stroke="var(--ink)" strokeWidth={1.6} strokeDasharray="6 5" />
              <line x1={s.x(0.6)} x2={s.x(20.6)} y1={at(now, 0.6)} y2={at(now, 20.6)} stroke="var(--cd)" strokeWidth={2.6} strokeLinecap="round" />
              {d.x.map((x, i) => !miss[i] && <circle key={'o' + i} cx={s.x(x)} cy={s.y(d.y[i])} r={4.2} fill="var(--cb)" stroke="var(--sheet)" strokeWidth={1.2} />)}
              {filling && d.x.map((x, i) => miss[i] && <circle key={'f' + i} cx={s.x(x)} cy={s.y(f.y[i])} r={4.4} fill="var(--ca)" stroke="var(--sheet)" strokeWidth={1.2} />)}
              {filling && st.flag && d.x.map((x, i) => miss[i] && <circle key={'k' + i} cx={s.x(x)} cy={s.y(f.y[i])} r={8} fill="none" stroke="var(--ce)" strokeWidth={1.8} />)}
              {d.x.map((x, i) => miss[i] && <circle key={'a' + i} cx={s.x(x)} cy={s.y(0)} r={4} fill="var(--sheet)" stroke="var(--ca)" strokeWidth={1.8} />)}
              {whisker(22.8, truth.mean, truth.sd, 'var(--ink)', 'truth', 0)}
              {whisker(24.8, now.mean, now.sd, 'var(--cd)', 'now', 1)}
            </>
          )
        }}
      </Plot>
      <div ref={ref} style={{ width: '100%' }}>
        {st.flag && nMiss > 0 && (
          <svg viewBox={`0 0 ${W} 60`} width="100%" role="img" aria-label="Average experience of the rows with a gap against the rows without" style={{ display: 'block', marginTop: 6 }}>
            <text x={0} y={11} style={lbl('var(--ce)', 600, 11.5)}>average experience, split by the “was missing” column</text>
            {([['rows with a gap', gapX, 'var(--ce)'], ['rows without a gap', restX, 'var(--cb)']] as const).map(([name, v, c], r) => (
              <g key={name}>
                <text x={0} y={32 + r * 18} style={lbl('var(--ink-2)', 500, 11)}>{name}</text>
                <rect x={118} y={22 + r * 18} width={barW(v)} height={12} rx={3} fill={c} />
                <text x={124 + barW(v)} y={32 + r * 18} style={lbl('var(--ink)', 600, 11)}>{fmtPlain(v, 1)} years</text>
              </g>
            ))}
          </svg>
        )}
      </div>
      <Legend
        items={[
          ['dot', 'var(--cb)', 'income you have'],
          ['ring', 'var(--ca)', 'on the axis: a row whose income is blank'],
          ['dot', 'var(--ca)', 'the value filled in'],
          ['ring', 'var(--ink-2)', 'the true income, which real data never shows you'],
          ['dash', 'var(--ink)', 'line through the complete truth'],
          ['line', 'var(--cd)', 'line after your strategy'],
          ['line', 'var(--ink-2)', 'right-hand bars: average ± one std dev'],
          ...(st.flag && filling ? ([['ring', 'var(--ce)', 'flagged by the “was missing” column']] as [Mark, string, ReactNode][]) : []),
        ]}
      />
    </Figure>
  )
}

/* ---------------- Figure 2: encoding categories ---------------- */

const CITIES = ['Cairo', 'Lima', 'Oslo']
const PER = 6
const OFFSETS = centredOffsets(11, CITIES.length, PER, 0.8)
const START2 = { means: [10, 4, 7], codes: [1, 2, 3] }

export function EncodeFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('data-fig2', START2)
  const rows = useMemo(() => rowsFrom(st.means, OFFSETS), [st.means])
  const int = integerFit(rows, st.codes)
  const ind = indicatorFit(rows, CITIES.length)
  const [w, b] = int.weights.map(tidy)
  const lineAt = (x: number) => w * x + b
  const setMean = (c: number, y: number) => set((q) => ({ ...q, means: q.means.map((m, i) => (i === c ? clamp(Math.round(y * 2) / 2, 3, 12) : m)) }))
  const swap = (a: number, bb: number) => set((q) => ({ ...q, codes: q.codes.map((c) => (c === a ? bb : c === bb ? a : c)) }))
  // The error depends only on which city holds the middle code: try all three.
  const byMiddle = CITIES.map((_, mid) => {
    const rest = CITIES.map((_, i) => i).filter((i) => i !== mid)
    const codes = CITIES.map((_, i) => (i === mid ? 2 : i === rest[0] ? 1 : 3))
    return tidy(integerFit(rows, codes).gapMse)
  })
  const midNow = st.codes.indexOf(2)
  const top = Math.max(...byMiddle, 0.5)
  const [ref, W] = useWidth()
  const bar = (v: number) => (v / top) * Math.max(40, W - 250)
  // Plot asks for about one tick per 80px. Keep the range between half a unit and one unit per tick so the ticks are whole codes.
  const half = clamp(0.56 * Math.max(3, Math.round((W - 50) / 80)), 3, 3.9) / 2
  return (
    <Figure
      no={no}
      title="Encoding categories: integer codes against one indicator per city"
      actions={<ResetBtn onClick={reset} />}
      side={
        <>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12.5, textAlign: 'center', lineHeight: 1.9 }} aria-label="How each city is written under the two encodings">
            <thead>
              <tr>
                <th style={{ textAlign: 'left', fontWeight: 500, color: 'var(--ink-3)' }}>city</th>
                <th style={{ fontWeight: 600, color: 'var(--cc)' }}>code</th>
                {CITIES.map((c) => (
                  <th key={c} style={{ fontWeight: 600, color: 'var(--cd)' }}>is {c}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {CITIES.map((name, c) => (
                <tr key={name} style={{ borderTop: '1px solid var(--rule-2)' }}>
                  <td style={{ textAlign: 'left' }}>{name}</td>
                  <td style={{ fontWeight: 600 }}>{st.codes[c]}</td>
                  {oneHot(c, CITIES.length).map((v, j) => (
                    <td key={j} style={{ color: v ? 'var(--ink)' : 'var(--ink-4)', fontWeight: v ? 600 : 400 }}>{v}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\text{prediction} = \\cc{${fmt(w, 2)}} \\times \\text{code} ${b < 0 ? '-' : '+'} ${fmt(Math.abs(b), 2)}`, true) }} />
          <Readout
            rows={[
              [<Key c="cc">{'\\text{error, integer codes}'}</Key>, fmt(tidy(int.gapMse), 2)],
              [<Key c="cd">{'\\text{error, indicators}'}</Key>, fmt(tidy(ind.gapMse), 2)],
              ['Step added per code', signed(w, 2)],
            ]}
          />
          <div className="hint">
            Error is the mean squared gap between a city's prediction and its average rent. Drag a red dot to change an average, or swap two codes. The cities stay the same; only the
            numbers standing for them change.
          </div>
        </>
      }
      foot={
        <>
          <button className="btn" onClick={() => swap(1, 2)}>
            <Icon name="shuffle" size={13} /> Swap codes 1 and 2
          </button>
          <button className="btn" onClick={() => swap(2, 3)}>
            <Icon name="shuffle" size={13} /> Swap codes 2 and 3
          </button>
        </>
      }
    >
      <Plot dom={[2 - half, 2 + half, W < 480 ? -3 : -1.8, 18.5]} aspect={1.4} maxH={400} label="Average rent of each city against the integer code it was given, with both models' predictions" xlabel="integer code given to the city" ylabel="rent ($100s a month)">
        {(s) => {
          const wide = s.w >= 380
          const hw = wide ? 26 : 16
          return (
            <>
              {rows.cats.map((c, i) => <circle key={i} cx={s.x(st.codes[c] + ((i % PER) - (PER - 1) / 2) * 0.075)} cy={s.y(rows.ys[i])} r={3} fill="var(--cb)" opacity={0.6} />)}
              <line x1={s.x(0.65)} x2={s.x(3.35)} y1={s.y(lineAt(0.65))} y2={s.y(lineAt(3.35))} stroke="var(--cc)" strokeWidth={2.4} strokeLinecap="round" />
              {CITIES.map((name, c) => {
                const [x, m, p] = [s.x(st.codes[c]), s.y(st.means[c]), s.y(int.preds[c])]
                const below = p >= m - 0.5 // the diamond sits at or under the dot, so the labels go above the dot and under the diamond
                return (
                  <g key={name}>
                    <line x1={x} x2={x} y1={m} y2={p} stroke="var(--cc)" strokeWidth={1.6} strokeDasharray="3 3" />
                    <line x1={x - hw} x2={x + hw} y1={s.y(ind.preds[c])} y2={s.y(ind.preds[c])} stroke="var(--cd)" strokeWidth={4} strokeLinecap="round" />
                    <path d={`M${x} ${p - 6}L${x + 6} ${p}L${x} ${p + 6}L${x - 6} ${p}Z`} fill="var(--cc)" stroke="var(--sheet)" strokeWidth={1.2} />
                    <text x={x} y={below ? p + 20 : p - 11} textAnchor="middle" style={halo('var(--cc)', 600, 11)}>{wide ? 'line says ' : 'line '}{fmtPlain(tidy(int.preds[c]), 1)}</text>
                    <text x={x} y={below ? m - 16 : m + 26} textAnchor="middle" style={halo('var(--ink)', 600, 11.5)}>
                      {name}{wide ? ': average ' : ' '}<tspan fill="var(--ca)">{fmtPlain(st.means[c], 1)}</tspan>
                    </text>
                  </g>
                )
              })}
              {CITIES.map((name, c) => <Handle key={name} s={s} x={st.codes[c]} y={st.means[c]} onMove={(_, y) => setMean(c, y)} label={`Average rent in ${name}`} />)}
            </>
          )
        }}
      </Plot>
      <div ref={ref} style={{ width: '100%' }}>
        <svg viewBox={`0 0 ${W} 92`} width="100%" role="img" aria-label="Integer-code error for each choice of which city gets the middle code" style={{ display: 'block', marginTop: 6 }}>
          <text x={0} y={11} style={lbl('var(--ink-2)', 600, 11.5)}>integer-code error, by which city gets code 2</text>
          {CITIES.map((name, c) => (
            <g key={name} opacity={c === midNow ? 1 : 0.5}>
              <text x={0} y={32 + c * 18} style={lbl(c === midNow ? 'var(--ink)' : 'var(--ink-2)', c === midNow ? 600 : 500, 11)}>{name} gets code 2{c === midNow ? ' (now)' : ''}</text>
              <rect x={150} y={22 + c * 18} width={Math.max(2, bar(byMiddle[c]))} height={12} rx={3} fill="var(--cc)" />
              <text x={158 + bar(byMiddle[c])} y={32 + c * 18} style={lbl('var(--ink)', 600, 11)}>{fmtPlain(byMiddle[c], 2)}</text>
            </g>
          ))}
          <text x={0} y={86} style={lbl('var(--cd)', 600, 11)}>indicators: {fmtPlain(tidy(ind.gapMse), 2)} under every order</text>
        </svg>
      </div>
      <Legend
        items={[
          ['dot', 'var(--ca)', 'a city’s average rent (drag it)'],
          ['dot', 'var(--cb)', 'individual flats'],
          ['line', 'var(--cc)', 'integer-code model: one straight line, diamonds mark its predictions'],
          ['line', 'var(--cd)', 'indicator model: one free level per city'],
        ]}
      />
    </Figure>
  )
}

/* ---------------- Figure 3: skew, outliers and scale ---------------- */

type Kind = 'standard' | 'robust'
const N3 = 40
const AX = [-3, 7]

export function ScaleFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('data-fig3', { out: 300, clip: 100, log: false, kind: 'standard' as Kind })
  const base = useMemo(() => makeSkewed(5, N3), [])
  const opts = { clipPct: st.clip, log: st.log }
  const all = [...base, st.out]
  const vals = prepare(all, opts)
  const ord = vals.slice(0, N3)
  const outV = vals[N3]
  const ref = prepare(base, opts) // the same preparation with the outlier left out of the data
  const [now, was] = [summarise(vals), summarise(ref)]
  const fit = (v: number[]) => (st.kind === 'standard' ? standardScaler(v) : robustScaler(v))
  const sc = fit(vals)
  const scaled = applyScaler(vals, sc)
  const refScaled = applyScaler(ref, fit(ref))
  const ordScaled = scaled.slice(0, N3)
  const span = (v: number[]) => [Math.min(...v), Math.max(...v)]
  const [sLo, sHi] = span(ordScaled)
  const [rLo, rHi] = span(refScaled)
  const [lo, hi, bins] = st.log ? [0.8, 2.8, 20] : [0, 420, 42]
  const tx = (v: number) => (st.log ? Math.log10(v) : v)
  const counts = histogram(ord, lo, hi, bins)
  const bw = (hi - lo) / bins
  const outBin = clamp(Math.floor((outV - lo) / bw), 0, bins - 1)
  const ymax = Math.max(...counts, counts[outBin] + 1)
  const cap = st.clip < 100 ? quantile(all, st.clip / 100) : null
  const clipped = cap !== null && st.out > cap
  const dg = st.log ? 2 : 1
  const [q1, q3] = [quantile(vals, 0.25), quantile(vals, 0.75)]
  const [ref2, W] = useWidth()
  const aspect = W < 480 ? 1.15 : 1.25
  // Leave 76px above the tallest bar for the labels and 24px under the zero line for the axis title.
  const perUnit = (Math.min(W / aspect, 380) - 40 - 100) / ymax
  const [yBot, yTop] = [-24 / perUnit, ymax + 76 / perUnit]
  const sx = (v: number) => 16 + ((clamp(v, AX[0], AX[1]) - AX[0]) / (AX[1] - AX[0])) * (W - 32)
  const [cName, sName, col, tc] = st.kind === 'standard' ? ['mean', 'std dev', 'var(--cc)', 'cc'] : ['median', 'IQR', 'var(--cd)', 'cd']
  const jit = (i: number) => (((i * 7) % 5) - 2) * 2.3
  return (
    <Figure
      no={no}
      title="A skewed feature, one outlier, and two ways to scale"
      actions={<ResetBtn onClick={reset} />}
      side={
        <>
          <Slider label="\text{outlier (minutes)}" value={st.out} min={100} max={400} step={10} digits={0} color="var(--ca)" onChange={(v) => set((q) => ({ ...q, out: Math.round(v) }))} />
          <Slider label="\text{clip above percentile}" value={st.clip} min={80} max={100} step={1} digits={0} onChange={(v) => set((q) => ({ ...q, clip: Math.round(v) }))} hint={cap === null ? 'Values above this percentile are pulled down to it. 100 means no clipping.' : `Values above ${fmtPlain(cap, 1)} minutes are pulled down to ${fmtPlain(cap, 1)}.`} />
          <Toggle checked={st.log} onChange={(b) => set((q) => ({ ...q, log: b }))}>Log transform (log base 10 of every value)</Toggle>
          <Seg value={st.kind} label="Scale with" options={[{ v: 'standard', l: 'Mean, std dev' }, { v: 'robust', l: 'Median, IQR' }]} onChange={(kind) => set((q) => ({ ...q, kind }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\text{scaled} = \\frac{\\text{value} - \\overbrace{\\${tc}{${fmt(sc.centre, dg)}}}^{\\text{${cName}}}}{\\underbrace{\\${tc}{${fmt(sc.scale, dg)}}}_{\\text{${sName}}}}`, true) }} />
          <Readout
            rows={[
              [<Key c="cc">{'\\text{mean}'}</Key>, `${fmtPlain(now.mean, dg)} (${signed(now.mean - was.mean, dg)})`],
              [<Key c="cd">{'\\text{median}'}</Key>, `${fmtPlain(now.median, dg)} (${signed(now.median - was.median, dg)})`],
              [<Key c="cc">{'\\text{std dev}'}</Key>, `${fmtPlain(now.sd, dg)} (${signed(now.sd - was.sd, dg)})`],
              [<Key c="cd">{'\\text{IQR}'}</Key>, `${fmtPlain(now.iqr, dg)} (${signed(now.iqr - was.iqr, dg)})`],
              ['Ordinary points, scaled, span', `${fmtPlain(sHi - sLo, 2)} wide`],
              ['Outlier, scaled, lands at', fmtPlain(scaled[N3], 2)],
            ]}
          />
          <div className="hint">In brackets: how far the one outlier moved that summary. Without it the ordinary points would span {fmtPlain(rHi - rLo, 2)} after scaling.</div>
        </>
      }
    >
      <div ref={ref2} style={{ width: '100%' }}>
        <Plot dom={[lo, hi, yBot, yTop]} aspect={aspect} maxH={380} label="Histogram of delivery times with the mean, the median and both measures of spread" xlabel={st.log ? 'log10 of minutes (1 = 10 min, 2 = 100 min)' : 'delivery time (minutes)'}>
          {(s) => {
            const [topY, botY] = [s.y(yTop), s.y(0)]
            const mn = { v: now.mean, name: 'mean', c: 'var(--cc)' }
            const md = { v: now.median, name: 'median', c: 'var(--cd)' }
            const [L, R] = md.v <= mn.v ? [md, mn] : [mn, md]
            const sdR = s.x(clamp(now.mean + now.sd, lo, hi))
            const hx = s.x(tx(st.out))
            const blockY = s.y(counts[outBin] + 1)
            return (
              <>
                <text className="axislabel" x={s.x(hi) - 5} y={topY + 16} textAnchor="end">{s.w < 380 ? 'deliveries' : 'number of deliveries'}</text>
                {counts.map((c, i) => c > 0 && <rect key={i} x={s.x(lo + i * bw) + 0.5} y={s.y(c)} width={Math.max(1, s.x(lo + (i + 1) * bw) - s.x(lo + i * bw) - 1)} height={botY - s.y(c)} rx={1.5} fill="var(--cb)" opacity={0.85} />)}
                <rect x={s.x(lo + outBin * bw) + 0.5} y={blockY} width={Math.max(1, s.x(lo + (outBin + 1) * bw) - s.x(lo + outBin * bw) - 1)} height={s.y(counts[outBin]) - blockY} rx={1.5} fill="var(--ca)" />
                {cap !== null && (
                  <>
                    <line x1={s.x(tx(cap))} x2={s.x(tx(cap))} y1={topY + 66} y2={botY} stroke="var(--ink-2)" strokeDasharray="4 4" />
                    <text x={s.x(tx(cap)) + 5} y={topY + 80} style={lbl('var(--ink-2)', 500, 10.5)}>cap at {fmtPlain(cap, 1)} min</text>
                  </>
                )}
                {clipped && <line x1={hx} x2={s.x(lo + (outBin + 0.5) * bw)} y1={s.y(0.5)} y2={(blockY + s.y(counts[outBin])) / 2} stroke="var(--ca)" strokeWidth={1.4} strokeDasharray="4 3" />}
                <line x1={s.x(L.v)} x2={s.x(L.v)} y1={topY} y2={botY} stroke={L.c} strokeWidth={2} />
                <text x={s.x(L.v) + 5} y={topY + 11} style={lbl(L.c, 600, 11)}>{L.name} {fmtPlain(L.v, dg)}</text>
                <line x1={s.x(R.v)} x2={s.x(R.v)} y1={topY + 17} y2={botY} stroke={R.c} strokeWidth={2} />
                <text x={s.x(R.v) + 5} y={topY + 27} style={lbl(R.c, 600, 11)}>{R.name} {fmtPlain(R.v, dg)}</text>
                <line x1={s.x(clamp(now.mean - now.sd, lo, hi))} x2={sdR} y1={topY + 41} y2={topY + 41} stroke="var(--cc)" strokeWidth={3.2} strokeLinecap="round" />
                <text x={Math.max(sdR, s.x(R.v)) + 8} y={topY + 45} style={lbl('var(--cc)', 500, 10.5)}>mean ± 1 std dev</text>
                <line x1={s.x(q1)} x2={s.x(q3)} y1={topY + 57} y2={topY + 57} stroke="var(--cd)" strokeWidth={3.2} strokeLinecap="round" />
                <text x={Math.max(s.x(q3), s.x(R.v)) + 8} y={topY + 61} style={lbl('var(--cd)', 500, 10.5)}>middle half (IQR)</text>
                <text x={Math.min(hx, s.x(hi) - 40)} y={s.y(0.5) - 15} textAnchor="middle" style={lbl('var(--ca)', 600, 11)}>outlier {st.out} min</text>
                <Handle s={s} x={tx(st.out)} y={0.5} onMove={(x) => set((q) => ({ ...q, out: clamp(Math.round((st.log ? 10 ** x : x) / 10) * 10, 100, 400) }))} label="The outlier delivery time" />
              </>
            )
          }}
        </Plot>
        <svg viewBox={`0 0 ${W} 132`} width="100%" role="img" aria-label="Every point after scaling, fitted with and without the outlier" style={{ display: 'block', marginTop: 8 }}>
          <text x={0} y={12} style={lbl('var(--ink)', 600, 11.5)}>scaled value = (value − <tspan fill={col}>{cName}</tspan>) ÷ <tspan fill={col}>{sName}</tspan></text>
          <text x={0} y={33} style={lbl('var(--ink-2)', 500, 11)}>with the outlier in the data</text>
          {ordScaled.map((v, i) => <circle key={i} cx={sx(v)} cy={51 + jit(i)} r={3.3} fill="var(--cb)" opacity={0.75} />)}
          <path d={`M${sx(sLo)} 61v5H${sx(sHi)}v-5`} fill="none" stroke="var(--ink-2)" strokeWidth={1.2} />
          {scaled[N3] > AX[1] ? (
            <text x={W - 2} y={55} textAnchor="end" style={lbl('var(--ca)', 600, 11)}>outlier at {fmtPlain(scaled[N3], 1)} →</text>
          ) : (
            <>
              <circle cx={sx(scaled[N3])} cy={51} r={5} fill="var(--ca)" stroke="var(--sheet)" strokeWidth={1.2} />
              <text x={sx(scaled[N3]) + (scaled[N3] > 5.6 ? -10 : 10)} y={55} textAnchor={scaled[N3] > 5.6 ? 'end' : 'start'} style={lbl('var(--ca)', 600, 11)}>outlier</text>
            </>
          )}
          <text x={0} y={83} style={lbl('var(--ink-3)', 500, 11)}>the same points if the outlier were not there</text>
          {refScaled.map((v, i) => <circle key={i} cx={sx(v)} cy={95 + jit(i) * 0.6} r={3} fill="var(--cb)" opacity={0.35} />)}
          <path d={`M${sx(rLo)} 102v4H${sx(rHi)}v-4`} fill="none" stroke="var(--ink-3)" strokeWidth={1.1} />
          <line x1={16} x2={W - 16} y1={113} y2={113} stroke="var(--rule)" />
          {Array.from({ length: AX[1] - AX[0] + 1 }, (_, i) => AX[0] + i).map((t) => (
            <text key={t} x={sx(t)} y={127} textAnchor="middle" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>{String(t).replace('-', '−')}</text>
          ))}
        </svg>
      </div>
      <Legend
        items={[
          ['bar', 'var(--cb)', '40 ordinary deliveries'],
          ['dot', 'var(--ca)', 'the one outlier (drag it)'],
          ['line', 'var(--cc)', 'mean and std dev'],
          ['line', 'var(--cd)', 'median and IQR'],
          ['line', 'var(--ink-2)', 'brackets: range covered by the ordinary points'],
        ]}
      />
    </Figure>
  )
}

export const Lab = () => (
  <>
    <GapsFigure />
    <EncodeFigure />
    <ScaleFigure />
  </>
)

/* ---------------- Numbers quoted in the prose, computed from the same functions ---------------- */

function EncodeNumbers() {
  const rows = useMemo(() => rowsFrom(START2.means, OFFSETS), [])
  const [a, b] = [integerFit(rows, [1, 2, 3]), integerFit(rows, [1, 3, 2])]
  return (
    <p style={{ margin: 0 }}>
      Figure 2 starts at exactly these numbers. Its readout shows an integer-code error of <M>{`\\cc{${fmt(tidy(a.gapMse), 2)}}`}</M>, and after pressing <em>Swap codes 2 and 3</em> it shows{' '}
      <M>{`\\cc{${fmt(tidy(b.gapMse), 2)}}`}</M>. The shortcut from the box below agrees: <M>{`\\tfrac{2}{9}(4 - 8.5)^2 = ${fmt(equalSpacingGap(10, 4, 7), 2)}`}</M>.
    </p>
  )
}

const Row = ({ children }: { children: ReactNode }) => <li>{children}</li>

export default function MessyData() {
  return (
    <>
      <Question>A real table has blank cells, city names and one absurd number. A model needs a full grid of sensible numbers. What does each repair do to the data on the way in?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A model does arithmetic on a grid of numbers. A real table is not that. It has blank cells (an income nobody typed in), labels (a city name) and wild values (one delivery
          that took six hours).
        </p>
        <p>
          Each of these needs a repair before training, and every repair changes the data. A good repair keeps the patterns that were really there. A bad one hides a pattern or invents
          one, and the model learns the invention faithfully.
        </p>
        <ul>
          <li><strong>Gaps:</strong> drop the row, or fill the blank with a guess (Figure 1).</li>
          <li><strong>Labels:</strong> turn categories into numbers without inventing an order (Figure 2).</li>
          <li><strong>Skew and scale:</strong> tame long tails and put features on a common scale (Figure 3).</li>
        </ul>
        <p>
          One habit goes with all three: look first. Count the blanks in each column, list the categories, draw a histogram. Then repair, then check what the repair did to the numbers.
        </p>
        <p>
          Figure 1 is a survey of 40 people. Everyone gave their years of experience, but some left their income blank. Because it is a simulation, the figure also knows the true
          incomes behind the blanks, which real data never tells you.
        </p>
      </Section>

      <Predict
        prompt={<>Figure 1 starts by dropping the rows with a blank. Suppose you switch to <strong>Mean</strong>: every blank income gets the average of the incomes you do have. What happens to the spread of the income column?</>}
        answer={1}
        options={['It stays the same', 'It shrinks: the fills sit at the centre', 'It grows: rows were added']}
        reveal="A filled row sits at distance zero from the mean, so it adds a row without adding any spread. With 30% missing, the variance falls to exactly 70% of the variance of the values you have. The green line flattens too, because the fills form a flat row that ignores experience."
      />
      <GapsFigure no="1" />

      <Section id="missing" no="§2" title="Missing values">
        <p>The figure offers four ways to handle a gap. Each has a cost.</p>
        <ul>
          <li><strong>Drop the rows.</strong> Nothing is invented, but data are lost, and the rows left over may no longer be a fair sample.</li>
          <li><strong>Fill with the mean or the median.</strong> Every blank gets one central value computed from the values you have. All rows survive, but the fills pile up at the centre.</li>
          <li><strong>Fill from another feature.</strong> Fit a line on the complete rows and read each blank off it. The fills follow the trend, with none of the real scatter around it.</li>
          <li><strong>Add a “was missing” column.</strong> It holds 1 where a value was filled and 0 elsewhere, so the model can still tell a guess from a measurement.</li>
        </ul>
        <p>
          <strong>Why a value is missing matters more than how you fill it.</strong> If blanks fall at random, the values you have are a fair sample of all of them. If high earners
          skip the question, the values you have are too low, and so is every mean, median or line built from them. Turn on the “not at random” toggle and watch dropping rows go from
          harmless to biased.
        </p>
        <p>
          That is where the extra column earns its place. With one fill value for every gap, a linear model scores a flagged row as weight × fill + flag weight + bias. The flag
          weight is free, so it can absorb whatever fill you chose and place the flagged rows wherever fits best. When gaps are not random the flag is also a clue in itself: switch
          it on and the flagged rows turn out to have more experience than the rest.
        </p>
        <h3>Why mean filling shrinks the spread</h3>
        <p>
          Take a column with <M>n</M> rows, of which <M>{'\\ca{m}'}</M> have a value. Write <M>{'\\cb{x_i}'}</M> for the value in row <M>i</M> and <M>{'\\bar x'}</M> for the mean of
          the values you have. Variance here means the average squared distance from the mean.
        </p>
        <Steps
          rows={[
            ['\\text{mean after filling} = \\frac{\\ca{m}\\,\\bar x + (n - \\ca{m})\\,\\bar x}{n} = \\bar x', 'The m values you have add up to m times their mean. Each of the n − m fills equals that mean too. So the mean of the filled column does not move.'],
            ['\\text{Var}_{\\text{filled}} = \\frac{1}{n}\\Big[\\sum_{\\text{have}} (\\cb{x_i} - \\bar x)^2 + \\sum_{\\text{filled}} 0^2\\Big]', 'Variance is the average squared distance from the mean over all n rows. A filled row sits exactly on the mean, so its distance is zero.'],
            ['= \\frac{1}{n}\\sum_{\\text{have}} (\\cb{x_i} - \\bar x)^2', 'The zeros add nothing. Only the rows you have are left in the sum, but it is still divided by all n rows.'],
            ['= \\frac{\\ca{m}}{n}\\cdot\\frac{1}{\\ca{m}}\\sum_{\\text{have}} (\\cb{x_i} - \\bar x)^2 = \\cd{\\frac{m}{n}}\\,\\text{Var}_{\\text{have}}', 'Multiply and divide by m. What is left is the variance of the values you have, scaled by m/n: the share of rows observed.'],
          ]}
        />
        <p>
          So the variance is multiplied by the share observed, and the standard deviation by its square root. The same zeros shrink the column's{' '}
          <Term t="covariance">covariance</Term> with every other feature by <M>{'m/n'}</M>, which is why the green line in Figure 1 flattens. Set the strategy to Mean and move the
          slider: the live ratio always equals the share of rows you have.
        </p>
        <Worked title="Worked example: filling two blanks">
          <p style={{ margin: 0 }}>A column holds 2, 4, 12 and two blanks.</p>
          <ol>
            <Row>
              Mean of the values you have: <M>{'(2 + 4 + 12)/3 = 6'}</M>. The filled column is 2, 4, 12, <M>{'\\ca{6}'}</M>, <M>{'\\ca{6}'}</M>.
            </Row>
            <Row>
              Variance of the three you have: <M>{'\\big((-4)^2 + (-2)^2 + 6^2\\big)/3 = 56/3 \\approx 18.67'}</M>.
            </Row>
            <Row>
              Variance of the filled column: <M>{'(16 + 4 + 36 + 0 + 0)/5 = 56/5 = 11.2'}</M>.
            </Row>
            <Row>
              Ratio: <M>{'11.2 / 18.67 = \\cd{0.6}'}</M>, which is <M>{'3/5'}</M>, the share observed.
            </Row>
          </ol>
          <p style={{ margin: 0 }}>The median of 2, 4, 12 is 4, not 6. It ignores how far out the 12 sits, which makes it the safer fill for skewed columns.</p>
        </Worked>
      </Section>

      <Section id="categories" no="§3" title="Categories into numbers">
        <p>A city name is a label, not a quantity. There are two common ways to turn it into numbers.</p>
        <ul>
          <li><strong>Integer codes:</strong> Cairo 1, Lima 2, Oslo 3. One column.</li>
          <li><strong>Indicators</strong> (also called one-hot encoding): one column per city, holding 1 in the row's own city and 0 elsewhere.</li>
        </ul>
        <p>
          Integer codes look harmless, but a linear model multiplies its input by a weight. It will treat Oslo as three times Cairo, with Lima exactly in between. Nobody decided
          that. It came from the alphabet.
        </p>
        <Predict
          prompt={<>In Figure 2 the cities are coded alphabetically. You swap the codes of Lima and Oslo. No rent changes. What happens to the error of the integer-code model?</>}
          answer={1}
          options={['Nothing: same data, same error', 'It changes: the code order matters', 'It doubles']}
          reveal="It falls from 4.50 to 0. In the new order the three averages happen to lie on a straight line. The indicator model scores 0 under every order, because it never used an order in the first place."
        />
        <EncodeFigure no="2" />
        <p>The integer-code model has this form:</p>
        <MB>{'\\hat y = \\cc{w}\\cdot\\text{code} + \\cc{b}'}</MB>
        <p>
          Read it as: the prediction <M>{'\\hat y'}</M> ("y hat") is a weight <M>{'\\cc{w}'}</M> times the code, plus a bias <M>{'\\cc{b}'}</M>. Two free numbers for three cities.
          Here is what that forces.
        </p>
        <Steps
          rows={[
            ['\\begin{aligned}\\hat y(1) &= \\cc{w} + \\cc{b}\\\\ \\hat y(2) &= 2\\cc{w} + \\cc{b}\\\\ \\hat y(3) &= 3\\cc{w} + \\cc{b}\\end{aligned}', 'Put each code into the model: ŷ(1) is the prediction for the city coded 1, and so on.'],
            ['\\hat y(2) - \\hat y(1) = \\cc{w} = \\hat y(3) - \\hat y(2)', 'Subtract neighbours. Each step up one code adds the same amount w, whatever the cities are. That is the equal spacing.'],
            ['\\hat y(2) = \\tfrac{1}{2}\\big(\\hat y(1) + \\hat y(3)\\big)', 'Rearrange: the middle prediction is forced exactly halfway between the other two. Unless the middle city’s average happens to sit there, the model must miss.'],
            ['\\hat y = \\cd{w_1}[\\text{Cairo}] + \\cd{w_2}[\\text{Lima}] + \\cd{w_3}[\\text{Oslo}]', 'The indicator model. Each bracket is 1 for that city and 0 otherwise, so exactly one term survives: the prediction for a city is its own weight.'],
            ['\\cd{w_k} = \\text{average outcome of category } k', 'Least squares picks, for each weight, the single number closest to that city’s rows in squared distance. That number is their mean. Three free numbers, three averages matched.'],
          ]}
        />
        <Worked title="Worked example: three cities">
          <p style={{ margin: 0 }}>Average rents (in $100s): Cairo 10, Lima 4, Oslo 7, with the same number of flats in each. Codes 1, 2, 3 in that order.</p>
          <ol>
            <Row>
              A least squares line passes through the mean point: mean code 2, mean rent <M>{'(10 + 4 + 7)/3 = 7'}</M>. For codes 1, 2, 3 its slope is (last − first)/2 ={' '}
              <M>{'(7 - 10)/2 = \\cc{-1.5}'}</M>.
            </Row>
            <Row>
              Predictions: <M>{'8.5,\\ 7,\\ 5.5'}</M>. Gaps to the averages: <M>{'1.5,\\ -3,\\ 1.5'}</M>.
            </Row>
            <Row>
              Mean squared gap: <M>{'(2.25 + 9 + 2.25)/3 = \\cc{4.5}'}</M>.
            </Row>
            <Row>
              Swap the codes of Lima and Oslo. In code order the averages are now 10, 7, 4: a perfect straight line, error <M>{'\\cc{0}'}</M>. The cities did not change.
            </Row>
            <Row>
              Indicators: weights 10, 4 and 7, error <M>{'\\cd{0}'}</M> in every order.
            </Row>
          </ol>
          <EncodeNumbers />
        </Worked>
        <Deeper title="How big is the miss? A shortcut for three categories">
          <p>
            Call the averages in code order <M>{'y_1, y_2, y_3'}</M> and let <M>{'d = y_2 - \\tfrac12(y_1 + y_3)'}</M>: how far the middle average sits from the halfway point of the
            other two.
          </p>
          <Steps
            rows={[
              ['\\begin{aligned} s &= \\tfrac12(y_3 - y_1)\\\\ \\hat y &= \\bar y - s,\\ \\ \\bar y,\\ \\ \\bar y + s \\end{aligned}', 'The fitted line passes through the mean point with slope s = (last − first)/2, as in the worked example. So its three predictions are these, where ȳ is the mean of the three averages.'],
              ['y_2 - \\bar y = \\tfrac13(2y_2 - y_1 - y_3) = \\tfrac23 d', 'The gap at the middle code.'],
              ['\\begin{aligned} y_1 - (\\bar y - s) &= \\tfrac16(y_1 + y_3 - 2y_2)\\\\ &= -\\tfrac13 d \\end{aligned}', 'The gap at code 1. Code 3 gives the same value.'],
              ['\\text{error} = \\tfrac13\\big(\\tfrac19 d^2 + \\tfrac49 d^2 + \\tfrac19 d^2\\big) = \\tfrac29 d^2', 'Average the three squared gaps. The error depends only on d, so it depends only on which city was handed the middle code.'],
            ]}
          />
        </Deeper>
        <p>
          Integer codes are fine when the order is real (small, medium, large), though even then they assume equal steps. The price of indicators is width: a column with 500 categories
          becomes 500 columns.
        </p>
      </Section>

      <Section id="scale" no="§4" title="Skew, outliers and scale">
        <p>
          Many real quantities are <strong>right-skewed</strong>: most values are small and a long tail runs out to the right. Incomes, prices and waiting times all look like this.
          Figure 3 shows 40 ordinary delivery times plus one delivery that went badly wrong.
        </p>
        <p>
          Models that use distances or gradient descent work best when every feature covers a similar range. So features are <strong>scaled</strong>: subtract a centre, divide by a
          spread. There are two common choices of centre and spread.
        </p>
        <MB>{'\\text{standard: } \\frac{\\cb{x} - \\cc{\\text{mean}}}{\\cc{\\text{std dev}}} \\qquad\\qquad \\text{robust: } \\frac{\\cb{x} - \\cd{\\text{median}}}{\\cd{\\text{IQR}}}'}</MB>
        <p>
          Read both as: how many spreads away from the centre is the value <M>{'\\cb{x}'}</M>? The <strong>IQR</strong> (interquartile range) is the width of the middle half of the
          data: the 75th percentile minus the 25th.
        </p>
        <ScaleFigure no="3" />
        <p>Three things to try, in order.</p>
        <ul>
          <li><strong>Drag the outlier.</strong> The gold mean and standard deviation chase it. The green median and IQR barely notice. Under standard scaling the ordinary points bunch together.</li>
          <li><strong>Log transform.</strong> A logarithm turns “ten times bigger” into “plus one”, so the long tail folds in and the outlier lands a few steps from the bulk.</li>
          <li><strong>Clip.</strong> Values above a chosen percentile are pulled down to it. The outlier stays in the data but can no longer drag anything.</li>
        </ul>
        <h3>Why one outlier squashes standard scaling</h3>
        <p>
          Let <M>n</M> be the number of values, <M>{'\\bar x'}</M> their mean, and <M>{'\\ca{D}'}</M> the outlier's distance from that mean.
        </p>
        <Steps
          rows={[
            ['\\text{std}^2 = \\frac{1}{n}\\sum_i (\\cb{x_i} - \\bar x)^2 \\;\\ge\\; \\frac{\\ca{D}^2}{n}', 'The outlier’s own squared distance is one of the terms in the sum, and the other terms cannot be negative.'],
            ['\\text{std} \\;\\ge\\; \\frac{\\ca{D}}{\\sqrt n}', 'Take the square root. The standard deviation grows in step with the outlier.'],
            ['\\text{scaled outlier} = \\frac{\\ca{D}}{\\text{std}} \\;\\le\\; \\sqrt n', 'Divide D by something at least D/√n. However far you drag it, the outlier’s scaled value cannot pass √n. In Figure 3, n = 41, so the limit is about 6.4.'],
            ['\\text{scaled gap between two ordinary points} = \\frac{\\cb{x_i} - \\cb{x_k}}{\\text{std}} \\;\\to\\; 0', 'The ordinary points pay for it. The gaps between them do not change while the std keeps growing, so their scaled values are squeezed into a narrow band.'],
          ]}
        />
        <p>
          The median and the IQR depend only on the values at the middle and at the two quarter marks of the sorted list. Dragging the largest value further out changes neither, so robust scaling leaves the ordinary points alone.
        </p>
        <Worked title="Worked example: five values">
          <p style={{ margin: 0 }}>Values 2, 4, 6, 8 and one outlier, 80.</p>
          <ol>
            <Row>
              Mean: <M>{'100/5 = \\cc{20}'}</M>. Median: the middle value, <M>{'\\cd{6}'}</M>.
            </Row>
            <Row>
              Squared distances from 20: <M>{'324 + 256 + 196 + 144 + 3600 = 4520'}</M>. Variance <M>{'4520/5 = 904'}</M>, so std <M>{'\\approx \\cc{30.1}'}</M>.
            </Row>
            <Row>
              Standard scaling: <M>{'-0.60,\\ -0.53,\\ -0.47,\\ -0.40'}</M> and <M>{'2.00'}</M>. Four different values squeezed into a band 0.2 wide. The outlier stays below the limit{' '}
              <M>{'\\sqrt 5 \\approx 2.24'}</M>.
            </Row>
            <Row>
              Quartiles are 4 and 8, so IQR <M>{'= \\cd{4}'}</M>. Robust scaling: <M>{'-1,\\ -0.5,\\ 0,\\ 0.5'}</M> and <M>{'18.5'}</M>. The ordinary points keep their spacing and the
              outlier is plainly extreme.
            </Row>
          </ol>
        </Worked>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Fit on training data only.</strong> Every repair learns numbers from data: the fill value, the list of categories, the clipping threshold, the centre and the
            spread. Learn them from the training rows, store them, then apply those same stored numbers to validation and test rows.
          </p>
          <MB>{'\\text{scaled test value} = \\frac{\\cb{x_{\\text{test}}} - \\text{mean}_{\\text{train}}}{\\text{std}_{\\text{train}}}'}</MB>
          <p>
            A blank in the test set is filled with the training mean, even if the test rows have a different mean of their own. Learning any of these numbers from all the rows is the
            leakage from the cross-validation lesson. Libraries bundle the repairs and the model into one pipeline so each fold refits them automatically.
          </p>
          <p>
            <strong>Which models care.</strong> Linear models, neural networks and nearest-neighbour methods need indicators, and all but plain least squares also need scaling, because they multiply inputs by weights or
            measure distances. Decision trees only ask “is the value above a threshold?”, so scaling and log transforms do not change them.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Many categories.</strong> A language model has tens or hundreds of thousands of tokens in its vocabulary. Its embedding table is an indicator encoding followed by a weight matrix: each category
            picks out its own learned row of numbers. A category never seen in training gets all-zero indicators, or a reserved “other” column.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Repairing before splitting.</strong> Computing the fill value or the scaler on all rows lets the test set shape the training data. Split first, fit every repair
              on the training rows, then apply it.
            </>,
            <>
              <strong>Leaving placeholder values in.</strong> A blank stored as 0, −1 or 999 is not a number. Left alone, it acts as an outlier and drags the mean and the scaler with
              it.
            </>,
            <>
              <strong>Integer codes for unordered labels.</strong> In a linear model or a neural network they invent an order and equal steps. The fit then depends on how the labels
              happened to be sorted.
            </>,
            <>
              <strong>Deleting outliers because they are inconvenient.</strong> First ask whether the value is a typo or a real rare event. Clipping, a log transform or robust scaling
              keep the row while limiting its pull.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="fillmean"
          prompt={<>A column holds 3, 9, 12 and one blank. What value does mean filling put in the blank?</>}
          answer={8}
          tol={0.001}
          hint="Use only the values you have."
          solution={<M>{'(3 + 9 + 12)/3 = 24/3 = 8'}</M>}
        />
        <NumQ
          id="shrink"
          prompt={<>A column has 10 rows and 4 of them are blank. The 6 values you have have variance 50. You fill the blanks with their mean. What is the variance of the filled column?</>}
          answer={30}
          tol={0.001}
          hint="Mean filling multiplies the variance by the share of rows observed."
          solution={<M>{'\\tfrac{6}{10} \\times 50 = 30'}</M>}
        />
        <NumQ
          id="robust"
          prompt={<>On the training rows, delivery time has median 30 minutes and quartiles 22 and 42. What is the robust-scaled value of a 70 minute delivery?</>}
          answer={2}
          tol={0.001}
          hint="The IQR is the upper quartile minus the lower one. Subtract the median, divide by the IQR."
          solution={<M>{'\\text{IQR} = 42 - 22 = 20, \\qquad (70 - 30)/20 = 2'}</M>}
        />
        <MCQ
          id="order"
          prompt={<>You re-sort the city names, so each city gets a different integer code. The data are otherwise unchanged. What happens to the two linear models?</>}
          choices={[
            { t: 'The integer-code fit can change; the indicator fit cannot', ok: true, why: 'The line must space its predictions evenly in code order, so the order matters. Indicators give every city its own weight and never use an order.' },
            { t: 'Neither changes, because the data are the same', why: 'The rows are the same, but the integer column the model sees is different. Figure 2 shows the error moving from 4.50 to 0 on one swap.' },
            { t: 'Both change, because both depend on the labels', why: 'Reordering indicator columns only renames the weights. Each city still gets its own free level.' },
          ]}
        />
        <MCQ
          id="nar"
          prompt={<>In a health survey, the heaviest drinkers most often skip the alcohol question. You fill the blanks with the mean of the answers you have. The mean of the filled column is:</>}
          choices={[
            { t: 'Too low, and filling did nothing to fix it', ok: true, why: 'The answers you have come mostly from lighter drinkers, so their mean is too low. Filling with that mean leaves the column mean exactly where it was.' },
            { t: 'About right, because mean filling keeps the mean', why: 'It keeps the mean of the values you have. That mean is already biased when the gaps depend on the value.' },
            { t: 'Too high, because rows were added', why: 'Adding rows at the mean does not move the mean at all.' },
          ]}
        />
        <MCQ
          id="trainonly"
          prompt={<>You standardize a feature, train a model, and then score it on a test set. Which mean and standard deviation scale the test rows?</>}
          choices={[
            { t: 'The ones computed from the training rows', ok: true, why: 'The scaler is part of the model. It is fitted once on training data and then applied unchanged to anything new.' },
            { t: 'The ones computed from the test rows', why: 'Then the same raw value would mean different things in training and in testing, and a single new row could not be scaled at all.' },
            { t: 'The ones computed from all rows together', why: 'That lets test data shape the preprocessing: leakage.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Every repair here was fitted on training data and then trusted on new data. That trust assumes new data look like the old. Distribution shift is what happens when they stop
        doing so.
      </Callout>
    </>
  )
}
