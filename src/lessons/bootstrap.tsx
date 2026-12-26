import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  accuracyDiffs,
  bootstrapStat,
  cellCounts,
  gridBins,
  histogram,
  leftOutShare,
  makeTestSet,
  meanOf,
  normalInterval,
  percentileInterval,
  pickCounts,
  probLeftOut,
  quantile,
  resampleIndices,
  sdOf,
  statistic,
  studyData,
  waitTimes,
  type Bins,
  type StatId,
} from '../math/bootstrap'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { REDUCED } from '../ui/motion'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { Plot, type Scale } from '../ui/Plot'
import { M, MB, fmt, fmtPlain, tex } from '../ui/Tex'

const CAP = { fontSize: 12, color: 'var(--ink-3)', margin: '2px 0 4px' }
const DROP_CSS = '@keyframes boot-drop{from{transform:translateY(calc(-1 * var(--drop)));opacity:.25}80%{opacity:1}to{transform:none;opacity:0}}'
const sans = (px: number, weight = 500) => `${weight} ${px}px var(--sans)`
/** Share of a histogram's height kept free under the bars, so the axis label never sits on them. */
const GUTTER = 0.14
const pct = (x: number, d = 1) => (isNaN(x) ? 'none yet' : `${(x * 100).toFixed(d)}%`)
const Sw = ({ c }: { c: string }) => <i className="swatch" style={{ background: `var(--${c})` }} />

/** One line under a stage saying what each colour and mark means. */
function Legend({ items }: { items: [string, ReactNode][] }) {
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 16px', fontSize: 12, color: 'var(--ink-2)', margin: '8px 0 2px' }}>
      {items.map(([c, t], i) => (
        <span key={i}>
          <Sw c={c} />
          {t}
        </span>
      ))}
    </div>
  )
}

/** Width of a container, so hand-drawn SVG rows can re-flow on a phone. */
function useWidth() {
  const ref = useRef<HTMLDivElement>(null)
  const [w, setW] = useState(640)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => setW(Math.max(240, Math.floor(e.contentRect.width))))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  return [ref, w] as const
}

/** Histogram bars. `dim` fades the bars that fall outside an interval. */
function Bars({ s, counts, bins, color, dim, hot }: { s: Scale; counts: number[]; bins: Bins; color: string; dim?: (mid: number) => boolean; hot?: number }) {
  return (
    <>
      {counts.map((c, j) =>
        c > 0 ? (
          <rect
            key={j}
            x={s.x(bins.e0 + j * bins.bw) + 0.5}
            y={s.y(c)}
            width={Math.max(1, s.x(bins.e0 + (j + 1) * bins.bw) - s.x(bins.e0 + j * bins.bw) - 1)}
            height={s.y(0) - s.y(c)}
            fill={color}
            fillOpacity={j === hot ? 0.95 : dim?.(bins.e0 + (j + 0.5) * bins.bw) ? 0.25 : 0.62}
          />
        ) : null,
      )}
    </>
  )
}

/** An interval drawn as a whisker with end caps and a short name. */
function Whisker({ s, lo, hi, y, color, label, above }: { s: Scale; lo: number; hi: number; y: number; color: string; label: string; above?: boolean }) {
  const a = s.x(lo)
  const b = s.x(hi)
  return (
    <g>
      <path d={`M${a} ${y - 5}V${y + 5}M${a} ${y}H${b}M${b} ${y - 5}V${y + 5}`} fill="none" stroke={color} strokeWidth={2} />
      <text x={above ? (a + b) / 2 : b + 7} y={above ? y - 8 : y + 4} textAnchor={above ? 'middle' : 'start'} style={{ font: sans(11.5), fill: color }}>
        {label}
      </text>
    </g>
  )
}

/* ---------- Figure 1: resampling with replacement ---------- */

const WAITS = waitTimes(30, mulberry32(12))
const TINY = [1, 2, 6]
const waits = (k: number) => WAITS.slice(0, Math.max(5, Math.min(30, Math.round(k))))
const MAX_RESAMPLES = 20000
type Run = { idx: number[]; shown: number; means: number[]; outs: number[] }
type Mode = 'idle' | 'one' | 'play'
const EMPTY: Run = { idx: [], shown: 0, means: [], outs: [] }
/** File a finished resample: its mean goes on the pile, with the share of points it left out. */
const record = (run: Run, idx: number[], data: number[]): Run => ({
  idx,
  shown: idx.length,
  means: [...run.means, meanOf(idx.map((i) => data[i]))],
  outs: [...run.outs, leftOutShare(idx, data.length)],
})

/** Dots in as few rows as fit: wraps to more rows when the stage is narrow or n is large. */
function dotLayout(n: number, W: number) {
  const rows = Math.ceil(n / Math.max(3, Math.floor(W / 27)))
  const per = Math.ceil(n / rows)
  const pitch = Math.min(56, W / per)
  const x0 = (W - per * pitch) / 2 + pitch / 2
  return { rows, r: Math.min(11, pitch * 0.38), x: (i: number) => x0 + (i % per) * pitch, row: (i: number) => Math.floor(i / per) }
}
const ROW = 52
const LINK = 58

export function ResampleFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('bootstrap-fig1', { data: 'waits' as 'waits' | 'tiny', n: 10 })
  const data = useMemo(() => (st.data === 'tiny' ? TINY : waits(st.n)), [st.data, st.n])
  const n = data.length
  const rng = useRef(mulberry32(1))
  const live = useRef<Run>(EMPTY)
  const begin = (d: number[]) => {
    rng.current = mulberry32(1)
    return (live.current = record(EMPTY, resampleIndices(d.length, rng.current), d))
  }
  const [run, setRun] = useState<Run>(() => begin(data))
  const [mode, setMode] = useState<Mode>('idle')
  const modeRef = useRef<Mode>('idle')
  const [speed, setSpeed] = useState(8)
  const [wrap, W] = useWidth()
  const go = (m: Mode) => {
    modeRef.current = m
    setMode(m)
  }
  const restart = (d: number[]) => {
    go('idle')
    setRun(begin(d))
  }
  /** One pick. Starts a new resample when the last one is complete. */
  const tick = () => {
    if (modeRef.current === 'idle') return
    const r = live.current
    if (r.means.length >= MAX_RESAMPLES) return go('idle')
    let next: Run = r.shown >= n ? { ...r, idx: resampleIndices(n, rng.current), shown: 1 } : { ...r, shown: r.shown + 1 }
    if (next.shown >= n) {
      next = record(r, next.idx, data)
      if (modeRef.current === 'one') go('idle')
    }
    live.current = next
    setRun(next)
  }
  useLoop(tick, mode !== 'idle', speed)
  const addMany = (k: number) => {
    go('idle')
    let r = live.current
    for (let i = 0; i < k && r.means.length < MAX_RESAMPLES; i++) r = record(r, resampleIndices(n, rng.current), data)
    live.current = r
    setRun(r)
  }

  const idx = run.idx.length === n ? run.idx : []
  const shown = Math.min(run.shown, idx.length)
  const done = shown >= n
  const counts = pickCounts(idx.slice(0, shown), n)
  const leftOut = counts.filter((c) => c === 0).length
  const xbar = meanOf(data)
  const lastMean = done ? run.means[run.means.length - 1] : NaN
  const L = dotLayout(n, W)
  const y1 = (i: number) => 26 + L.row(i) * ROW
  const top2 = 26 + L.rows * ROW + LINK - 22
  const y2 = (j: number) => top2 + 12 + L.row(j) * ROW
  const H = top2 + L.rows * ROW - 4

  const bins = useMemo(() => {
    const se = Math.sqrt(meanOf(data.map((v) => (v - xbar) ** 2)) / n)
    const [lo, hi] = [Math.min(...data), Math.max(...data)]
    const pad = 0.06 * (hi - lo)
    return gridBins(Math.max(lo - pad, xbar - 4.2 * se), Math.min(hi + pad, xbar + 4.2 * se), 36, 1 / n)
  }, [data, xbar, n])
  const hist = useMemo(() => histogram(run.means, bins), [run.means, bins])
  const top = 1.25 * Math.max(4, ...hist)
  const lastBin = done ? Math.floor((lastMean - bins.e0) / bins.bw) : -1
  const p = probLeftOut(n)
  return (
    <Figure
      no={no}
      title="Pick with replacement: some points repeat, some are left out"
      actions={
        <button className="btn ghost" onClick={() => (reset(), restart(waits(10)))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg
            value={st.data}
            label="Data"
            options={[
              { v: 'waits', l: 'Waiting times' },
              { v: 'tiny', l: '1, 2, 6' },
            ]}
            onChange={(d) => (set((s) => ({ ...s, data: d })), restart(d === 'tiny' ? TINY : waits(st.n)))}
          />
          {st.data === 'waits' && (
            <Slider
              label="n\ \text{(data points)}"
              value={st.n}
              min={5}
              max={30}
              step={1}
              digits={0}
              color="var(--ca)"
              onChange={(v) => {
                const k = waits(v).length
                set((s) => ({ ...s, n: k }))
                restart(waits(k))
              }}
            />
          )}
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(`\\begin{aligned}\\ce{P(\\text{left out})} &= \\Big(1-\\tfrac{1}{\\ca{n}}\\Big)^{\\ca{n}}\\\\ &= \\Big(1-\\tfrac{1}{\\ca{${n}}}\\Big)^{\\ca{${n}}} = \\ce{${fmt(p, 3)}}\\end{aligned}`, true),
            }}
          />
          <Readout
            rows={[
              [<><Sw c="cb" />Mean of your data</>, fmt(xbar, 2)],
              [<><Sw c="cd" />Mean of this resample</>, done ? fmt(lastMean, 2) : 'picking'],
              [<><Sw c="ce" />Left out this time</>, done ? `${leftOut} of ${n} (${pct(leftOut / n, 0)})` : 'picking'],
              ['Left out, average so far', pct(meanOf(run.outs))],
              ['Mean of all resample means', fmt(meanOf(run.means), 2)],
              ['Spread (sd) of those means', run.means.length > 1 ? fmt(sdOf(run.means), 2) : 'none yet'],
            ]}
          />
          <div className="hint">
            {st.data === 'tiny'
              ? 'With 3 points, a given point is missed by one pick with chance 2/3, so by all three picks with chance (2/3)³ = 29.6%. The worked example lists all 27 possible resamples.'
              : `One pick misses a given point with chance 1 − 1/${n}. All ${n} picks must miss it for it to be left out. Slide n up and this chance settles near 1/e = 36.8%.`}
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={mode === 'play'} onPlay={(v) => go(v ? 'play' : 'idle')} onStep={() => go('one')} stepLabel="Draw one resample" onReset={() => restart(data)} speed={speed} onSpeed={setSpeed} counter={`${run.means.length} resample${run.means.length === 1 ? '' : 's'}`} />
          <button className="btn" disabled={mode === 'play'} onClick={() => addMany(200)}>
            <Icon name="plus" size={13} /> 200 resamples
          </button>
        </>
      }
    >
      <style>{DROP_CSS}</style>
      <div style={CAP}>
        Top: <span className="c-b">your data</span>, {n} {st.data === 'tiny' ? 'values' : 'waiting times in minutes'}. The number in a dot names the point, the number under it is its value. Bottom:
        one resample of {n} picks.
      </div>
      <div ref={wrap} style={{ width: '100%' }}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`A dataset of ${n} points and one resample drawn from it with replacement`} style={{ display: 'block' }}>
          {idx.slice(0, shown).map((i, j) => (
            <line
              key={j}
              x1={L.x(i)}
              y1={y1(i) + L.r + 18}
              x2={L.x(j)}
              y2={y2(j) - L.r}
              stroke={counts[i] > 1 ? 'var(--cc)' : 'var(--cb)'}
              strokeWidth={j === shown - 1 && !done ? 2 : 1.1}
              strokeOpacity={j === shown - 1 && !done ? 0.95 : n > 15 ? 0.22 : 0.36}
            />
          ))}
          {data.map((v, i) => {
            const c = counts[i]
            const out = c === 0 && done
            const col = c > 1 ? 'var(--cc)' : out ? 'var(--ce)' : 'var(--cb)'
            return (
              <g key={i}>
                {c > 1 && (
                  <text x={L.x(i)} y={y1(i) - L.r - 4} textAnchor="middle" style={{ font: sans(11, 600), fill: 'var(--cc)' }}>
                    ×{c}
                  </text>
                )}
                <circle cx={L.x(i)} cy={y1(i)} r={L.r} fill={c > 0 ? col : 'var(--paper)'} stroke={col} strokeWidth={1.6} strokeDasharray={out ? '3 3' : undefined} strokeOpacity={c === 0 && !done ? 0.55 : 1} />
                <text x={L.x(i)} y={y1(i) + 3.8} textAnchor="middle" style={{ font: sans(10.5, 600), fill: c > 0 ? 'var(--paper)' : col }}>
                  {i + 1}
                </text>
                <text x={L.x(i)} y={y1(i) + L.r + 13} textAnchor="middle" style={{ font: sans(11), fill: 'var(--ink-3)' }}>
                  {v}
                </text>
              </g>
            )
          })}
          {Array.from({ length: n }, (_, j) => {
            const picked = j < shown
            const i = idx[j]
            const col = picked && counts[i] > 1 ? 'var(--cc)' : 'var(--cb)'
            return (
              <g key={j}>
                <circle cx={L.x(j)} cy={y2(j)} r={L.r} fill={picked ? col : 'var(--paper)'} stroke={picked ? col : 'var(--ink-4)'} strokeWidth={1.4} strokeDasharray={picked ? undefined : '2 3'} />
                {picked && (
                  <>
                    <text x={L.x(j)} y={y2(j) + 3.8} textAnchor="middle" style={{ font: sans(10.5, 600), fill: 'var(--paper)' }}>
                      {i + 1}
                    </text>
                    <text x={L.x(j)} y={y2(j) + L.r + 13} textAnchor="middle" style={{ font: sans(11), fill: 'var(--ink-3)' }}>
                      {data[i]}
                    </text>
                  </>
                )}
              </g>
            )
          })}
        </svg>
      </div>
      <Legend
        items={[
          ['cb', 'picked once'],
          ['cc', 'picked more than once (×2 means twice)'],
          ['ce', 'dashed ring: left out of this resample'],
        ]}
      />
      <div style={{ ...CAP, marginTop: 12 }}>
        Each finished resample adds its mean to the <span className="c-d">green histogram</span>.{' '}
        {done ? (
          <>
            The latest one landed at <span className="c-d">{fmt(lastMean, 2)}</span>.
          </>
        ) : (
          `Pick ${shown} of ${n}.`
        )}
      </div>
      <Plot dom={[bins.e0, bins.e0 + bins.k * bins.bw, -GUTTER * top, top]} aspect={2.1} maxH={250} label="Histogram of resample means" xlabel="resample mean" ylabel="resamples">
        {(s) => (
          <>
            <Bars s={s} counts={hist} bins={bins} color="var(--cd)" hot={lastBin} />
            <line x1={s.x(xbar)} x2={s.x(xbar)} y1={s.y(0)} y2={s.y(top)} stroke="var(--cb)" strokeWidth={1.6} strokeDasharray="5 4" />
            <text x={s.x(xbar) + 6} y={s.pad.t + 14} style={{ font: sans(11.5), fill: 'var(--cb)' }}>
              mean of your data
            </text>
            {done && !REDUCED && mode !== 'idle' && speed <= 30 && lastBin >= 0 && lastBin < hist.length && (
              <circle
                key={run.means.length}
                cx={s.x(lastMean)}
                cy={s.y(hist[lastBin])}
                r={4.5}
                fill="var(--cd)"
                style={{ animation: 'boot-drop 420ms cubic-bezier(.4,0,.9,.6) both', ['--drop' as string]: `${s.y(hist[lastBin]) - s.pad.t}px` }}
              />
            )}
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 2: from the pile to an interval ---------- */

const STUDY = studyData(25, mulberry32(5))
const STATS: Record<StatId, { l: string; name: string; row: string; axis: string; step?: number; d: number }> = {
  mean: { l: 'Mean', name: 'mean score', row: 'Mean of the data', axis: 'resampled mean', step: 1 / 25, d: 1 },
  median: { l: 'Median', name: 'median score', row: 'Median of the data', axis: 'resampled median', step: 1, d: 1 },
  corr: { l: 'Correlation', name: 'correlation', row: 'Correlation in the data', axis: 'resampled correlation', d: 3 },
}
const STAT_OPTS = (Object.keys(STATS) as StatId[]).map((v) => ({ v, l: STATS[v].l }))
const LEVELS = [0.8, 0.9, 0.95, 0.99].map((v) => ({ v, l: `${Math.round(v * 100)}%` }))
const share = (x: number) => `${+(x * 100).toFixed(1)}%`

/** The dataset itself: a dot plot of scores, or a scatter of hours against score for the correlation. */
function StudyData({ stat, value }: { stat: StatId; value: number }) {
  const { hours, score } = STUDY
  if (stat === 'corr')
    return (
      <Plot dom={[0, 11, 30, 100]} aspect={3.4} maxH={180} label="Hours studied against exam score for 25 students" xlabel="hours studied" ylabel="exam score">
        {(s) => (
          <>
            {hours.map((h, i) => (
              <circle key={i} cx={s.x(h)} cy={s.y(score[i])} r={4} fill="var(--cb)" fillOpacity={0.85} />
            ))}
          </>
        )}
      </Plot>
    )
  const seen = new Map<number, number>()
  const stack = score.map((v) => (seen.set(v, (seen.get(v) ?? 0) + 1), seen.get(v)!))
  // Dots stack upward from 1; the strip under zero keeps the axis label clear of them.
  const ymax = Math.max(...stack) + 1
  return (
    <Plot dom={[Math.min(...score) - 4, Math.max(...score) + 4, -0.3 * ymax, ymax]} aspect={2.7} maxH={170} label="Dot plot of 25 exam scores" xlabel="exam score" ylabel="students">
      {(s) => (
        <>
          {score.map((v, i) => (
            <circle key={i} cx={s.x(v)} cy={s.y(stack[i])} r={4} fill="var(--cb)" fillOpacity={0.85} />
          ))}
          <line x1={s.x(value)} x2={s.x(value)} y1={s.y(0)} y2={s.pad.t} stroke="var(--cb)" strokeWidth={1.6} strokeDasharray="5 4" />
          <text x={s.x(value) + 6} y={s.pad.t + 13} style={{ font: sans(11.5), fill: 'var(--cb)' }}>
            {stat} {fmt(value, 1)}
          </text>
        </>
      )}
    </Plot>
  )
}

export function IntervalFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('bootstrap-fig2', { stat: 'mean' as StatId, B: 1000, level: 0.95 })
  const [seed, setSeed] = useState(1)
  const stat: StatId = st.stat in STATS ? st.stat : 'mean'
  const S = STATS[stat]
  const { hours, score } = STUDY
  const value = statistic(stat, hours, score)
  const pile = useMemo(() => bootstrapStat(stat, hours, score, st.B, mulberry32(100 + seed)), [stat, st.B, seed, hours, score])
  // A fixed frame per statistic, so the axis holds still while B, the level and the seed change.
  const bins = useMemo(() => {
    const ref = bootstrapStat(stat, hours, score, 3000, mulberry32(77)).sort((a, b) => a - b)
    const [a, b] = [quantile(ref, 0.001), quantile(ref, 0.999)]
    const pad = 0.12 * (b - a)
    return gridBins(a - pad, stat === 'corr' ? Math.min(1, b + pad) : b + pad, 44, S.step)
  }, [stat, hours, score, S.step])
  const hist = useMemo(() => histogram(pile, bins), [pile, bins])
  const ci = useMemo(() => percentileInterval(pile, st.level), [pile, st.level])
  const book = normalInterval(score, st.level)
  const isMean = stat === 'mean'
  const top = (isMean ? 1.8 : 1.5) * Math.max(1, ...hist)
  const cut = ci.tail * st.B
  const agree = Math.max(Math.abs(ci.lo - book.lo), Math.abs(ci.hi - book.hi)) < 0.04 * (book.hi - book.lo)
  return (
    <Figure
      no={no}
      title="Sort the pile, cut off both tails, read the interval"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setSeed(1))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={stat} label="Statistic" options={STAT_OPTS} onChange={(v) => set((s) => ({ ...s, stat: v }))} />
          <Slider
            label="B\ \text{(resamples)}"
            value={st.B}
            min={50}
            max={5000}
            log
            digits={0}
            color="var(--ca)"
            onChange={(v) => set((s) => ({ ...s, B: Math.max(50, Math.min(5000, Math.round(v / 10) * 10)) }))}
            hint="Each resample adds one value to the pile."
          />
          <Seg value={st.level} label="Confidence level" options={LEVELS} onChange={(v) => set((s) => ({ ...s, level: v }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}\\text{cut per tail} &= \\tfrac{1-${st.level}}{2}\\times\\ca{B}\\\\ &= ${+ci.tail.toFixed(3)}\\times\\ca{${st.B}} = ${+cut.toFixed(2)}\\\\ \\text{interval} &= [\\cd{${fmt(ci.lo, S.d)}},\\ \\cd{${fmt(ci.hi, S.d)}}]\\end{aligned}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              [<><Sw c="cb" />{S.row}</>, fmt(value, S.d)],
              [<><Sw c="cd" />Lower cut ({share(ci.tail)} below)</>, fmt(ci.lo, S.d)],
              [<><Sw c="cd" />Upper cut ({share(ci.tail)} above)</>, fmt(ci.hi, S.d)],
              ['Spread (sd) of the pile', fmt(sdOf(pile), S.d + 1)],
              ...(isMean
                ? ([
                    [<><Sw c="ce" />Textbook interval</>, `${fmt(book.lo, 1)} to ${fmt(book.hi, 1)}`],
                    ['Textbook standard error', fmt(book.se, 2)],
                  ] as [ReactNode, ReactNode][])
                : ([['Textbook formula', stat === 'median' ? 'none' : 'not simple']] as [ReactNode, ReactNode][])),
            ]}
          />
          <div className="hint">
            {isMean
              ? `The violet whisker is the textbook interval: mean ± ${fmt(book.z, 2)} standard errors. ${
                  agree
                    ? 'It lands almost exactly on the green band, so for a mean the bootstrap agrees with the formula.'
                    : 'Here the green band misses it a little. Few resamples make the cut points noisy, and far-out cuts such as 99% need more resamples to pin down. Raise B.'
                }`
              : stat === 'median'
                ? 'A resampled median is always one of the 25 scores, so the pile is lumpy and the interval is lopsided. No formula was needed: the same recipe just recomputed the median.'
                : 'A correlation cannot exceed 1, so the pile leans: it has a long tail to the left. The percentile interval is lopsided to match, with no extra work.'}
          </div>
        </>
      }
      foot={
        <>
          <button className="btn" onClick={() => setSeed((k) => k + 1)}>
            <Icon name="shuffle" size={13} /> New resamples
          </button>
          <span style={{ color: 'var(--ink-3)' }}>With B near 50 the cut points jump on every redraw. With B in the thousands they hold still.</span>
        </>
      }
    >
      <div style={CAP}>
        The data: {stat === 'corr' ? 'hours studied and exam score' : 'exam scores'} of 25 students (<span className="c-b">blue dots</span>). On these data the {S.name} is{' '}
        <span className="c-b">{fmt(value, S.d)}</span>.
      </div>
      <StudyData stat={stat} value={value} />
      <div style={{ ...CAP, marginTop: 12 }}>
        The pile: the {S.name} of each of <span className="c-a">{st.B}</span> resamples. The <span className="c-d">green band</span> holds the middle {share(st.level)} of them.
      </div>
      <Plot dom={[bins.e0, bins.e0 + bins.k * bins.bw, -GUTTER * top, top]} aspect={1.5} maxH={320} label={`Histogram of the ${S.name} over the resamples, with the percentile interval`} xlabel={S.axis} ylabel="resamples">
        {(s) => {
          const [a, b] = [s.x(ci.lo), s.x(ci.hi)]
          const T = s.pad.t
          // A tail label goes outside the band unless the plot edge is too close; then it moves inside.
          const inL = a - s.pad.l < 64
          const inR = s.pad.l + s.w - b < 64
          return (
            <>
              <rect x={a} y={T} width={Math.max(0, b - a)} height={s.y(0) - T} fill="var(--cd)" fillOpacity={0.1} />
              <Bars s={s} counts={hist} bins={bins} color="var(--cd)" dim={(m) => m < ci.lo || m > ci.hi} />
              <line x1={s.x(value)} x2={s.x(value)} y1={s.y(0)} y2={T + (isMean ? 66 : 46)} stroke="var(--cb)" strokeWidth={1.6} strokeDasharray="5 4" />
              {[a, b].map((x, k) => (
                <line key={k} x1={x} x2={x} y1={s.y(0)} y2={T + 22} stroke="var(--cd)" strokeWidth={2} />
              ))}
              <text x={(a + b) / 2} y={T + 15} textAnchor="middle" style={{ font: sans(11.5, 600), fill: 'var(--cd)' }}>
                middle {share(st.level)}
              </text>
              <text x={inL ? a + 6 : a - 6} y={T + 33} textAnchor={inL ? 'start' : 'end'} style={{ font: sans(11.5), fill: 'var(--ink-2)' }}>
                {share(ci.tail)} cut
              </text>
              <text x={inR ? b - 6 : b + 6} y={T + 33} textAnchor={inR ? 'end' : 'start'} style={{ font: sans(11.5), fill: 'var(--ink-2)' }}>
                {share(ci.tail)} cut
              </text>
              {isMean && <Whisker s={s} lo={book.lo} hi={book.hi} y={T + 60} color="var(--ce)" label="textbook" above />}
            </>
          )
        }}
      </Plot>
      <Legend
        items={[
          ['cd', 'bright bars: inside the interval'],
          ['cb', 'dashed line: the statistic on your data'],
          ...(isMean ? ([['ce', 'whisker: textbook interval for a mean']] as [string, ReactNode][]) : []),
        ]}
      />
    </Figure>
  )
}

/* ---------- Figure 3: two models on one test set ---------- */

const B3 = 1000
const ACC_B = 0.8
const GAP = 0.04
const X3: [number, number] = [-9, 17]
const pts = (x: number) => fmtPlain(100 * x, 1)

export function CompareFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('bootstrap-fig3', { n: 500, dis: 10, broken: false })
  const [wrap, W] = useWidth()
  const n = Math.max(200, Math.min(1500, Math.round(st.n)))
  const ts = useMemo(() => makeTestSet(n, ACC_B, GAP, st.dis / 100, mulberry32(9)), [n, st.dis])
  const c = useMemo(() => cellCounts(ts), [ts])
  const paired = useMemo(() => accuracyDiffs(ts, B3, true, mulberry32(21)).map((d) => 100 * d), [ts])
  const unpaired = useMemo(() => accuracyDiffs(ts, B3, false, mulberry32(22)).map((d) => 100 * d), [ts])
  const pI = useMemo(() => percentileInterval(paired, 0.95), [paired])
  const uI = useMemo(() => percentileInterval(unpaired, 0.95), [unpaired])
  const pile = st.broken ? unpaired : paired
  const ci = st.broken ? uI : pI
  const col = st.broken ? 'var(--ce)' : 'var(--cd)'
  const bins = useMemo(() => {
    const target = Math.max(30, Math.min(170, Math.round((X3[1] - X3[0]) / (sdOf(pile) / 2.5))))
    return gridBins(X3[0], X3[1], target, 100 / n)
  }, [pile, n])
  const hist = useMemo(() => histogram(pile, bins), [pile, bins])
  const top = 1.8 * Math.max(1, ...hist)
  const gap = (c.onlyA - c.onlyB) / n
  const clear = ci.lo > 0 || ci.hi < 0
  const ratio = (uI.hi - uI.lo) / (pI.hi - pI.lo)

  // The first few test examples, one column each: model A on top, model B underneath.
  const LAB = 58
  const PITCH = 14
  const m = Math.min(n, Math.floor((W - LAB - 4) / PITCH))
  return (
    <Figure
      no={no}
      title="Is model A really better? Resample the test set and see"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="n\ \text{(test examples)}" value={n} min={200} max={1500} step={50} digits={0} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, n: Math.round(v) }))} />
          <Slider
            label="\text{models disagree, \%}"
            value={st.dis}
            min={4}
            max={30}
            step={1}
            digits={0}
            color="var(--ca)"
            onChange={(v) => set((s) => ({ ...s, dis: Math.round(v) }))}
            hint="Share of test examples where exactly one of the two models is right."
          />
          <Toggle checked={st.broken} onChange={(b) => set((s) => ({ ...s, broken: b }))}>
            Break the pairing
          </Toggle>
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}\\text{gap} &= \\frac{\\cb{\\text{only A right}} - \\cc{\\text{only B right}}}{\\ca{n}}\\\\[3pt] &= \\frac{\\cb{${c.onlyA}} - \\cc{${c.onlyB}}}{\\ca{${n}}} = ${fmt(100 * gap, 1)}\\ \\text{points}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              [<><Sw c="cb" />Accuracy of model A</>, pct(meanOf(ts.a))],
              [<><Sw c="cc" />Accuracy of model B</>, pct(meanOf(ts.b))],
              [<><Sw c="cd" />Pairs kept: 95% interval</>, `${pts(pI.lo / 100)} to ${pts(pI.hi / 100)}`],
              [<><Sw c="ce" />Pairs broken: 95% interval</>, `${pts(uI.lo / 100)} to ${pts(uI.hi / 100)}`],
              ['Shown interval excludes 0?', clear ? 'yes' : 'no'],
            ]}
          />
          <div className="hint">
            {st.broken
              ? ratio < 1.15
                ? 'With this much disagreement the two models are right or wrong almost independently. There is little shared luck left to cancel, so breaking the pairing changes almost nothing.'
                : `Each model now gets its own resample, so their luck no longer cancels. Same gap, but the interval is ${fmt(ratio, 1)} times as wide as with the pairs kept.`
              : `Examples where both models are right, or both wrong, add nothing to the gap. Only the ${c.onlyA + c.onlyB} disagreements make it wobble, so fewer disagreements mean a narrower interval.`}
          </div>
        </>
      }
    >
      <div style={CAP}>
        The first {m} of {n} test examples. {st.broken ? 'Pairing broken: each row is resampled on its own, so a column is no longer one example.' : 'Each column is one example, answered by both models.'}
      </div>
      <div ref={wrap} style={{ width: '100%' }}>
        <svg width={W} height={62} viewBox={`0 0 ${W} 62`} role="img" aria-label="Which test examples each model got right" style={{ display: 'block' }}>
          {(['a', 'b'] as const).map((k, row) => (
            <text key={k} x={0} y={row ? 51 : 25} style={{ font: sans(11.5), fill: row ? 'var(--cc)' : 'var(--cb)' }}>
              model {k.toUpperCase()}
            </text>
          ))}
          {Array.from({ length: m }, (_, i) => {
            const x = LAB + i * PITCH
            const differ = ts.a[i] !== ts.b[i]
            const op = st.broken ? 0.85 : differ ? 1 : 0.4
            return (
              <g key={i} opacity={op}>
                {!st.broken && <line x1={x + 5} x2={x + 5} y1={28} y2={40} stroke="var(--ink-3)" strokeWidth={1} />}
                {!st.broken && differ && <circle cx={x + 5} cy={5} r={2.5} fill="var(--ink)" />}
                <rect x={x} y={12} width={10} height={16} rx={2.5} fill={ts.a[i] ? 'var(--cb)' : 'transparent'} stroke="var(--cb)" strokeWidth={1.2} />
                <rect x={x + (st.broken ? PITCH / 2 : 0)} y={40} width={10} height={16} rx={2.5} fill={ts.b[i] ? 'var(--cc)' : 'transparent'} stroke="var(--cc)" strokeWidth={1.2} />
              </g>
            )
          })}
        </svg>
      </div>
      <Legend
        items={[
          ['cb', 'A right (filled), wrong (hollow)'],
          ['cc', 'B right (filled), wrong (hollow)'],
          ...(st.broken ? [] : ([['ink', 'dot on top: the models disagree']] as [string, ReactNode][])),
        ]}
      />
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '2px 18px', fontSize: 12.5, color: 'var(--ink-2)', margin: '6px 0 2px' }}>
        <span>
          <strong>{c.both}</strong> both right
        </span>
        <span className="c-b">
          <strong>{c.onlyA}</strong> only A right
        </span>
        <span className="c-c">
          <strong>{c.onlyB}</strong> only B right
        </span>
        <span>
          <strong>{c.neither}</strong> both wrong
        </span>
      </div>
      <div style={{ ...CAP, marginTop: 12 }}>
        The accuracy gap on each of {B3} resamples, {st.broken ? <span className="c-e">pairing broken</span> : <span className="c-d">pairs kept</span>}. The 95% interval runs from {pts(ci.lo / 100)} to{' '}
        {pts(ci.hi / 100)} points, so it{' '}
        <strong style={{ color: 'var(--ink)' }}>{clear ? 'excludes 0: A is reliably ahead.' : 'includes 0: A’s lead could be luck.'}</strong>
      </div>
      <Plot dom={[X3[0], X3[1], -GUTTER * top, top]} aspect={1.6} maxH={300} label="Histogram of the resampled accuracy gap with its 95 percent interval" xlabel="gap: A minus B, in points" ylabel="resamples">
        {(s) => {
          const T = s.pad.t
          return (
            <>
              <rect x={s.x(ci.lo)} y={T} width={Math.max(0, s.x(ci.hi) - s.x(ci.lo))} height={s.y(0) - T} fill={col} fillOpacity={0.1} />
              <Bars s={s} counts={hist} bins={bins} color={col} dim={(v) => v < ci.lo || v > ci.hi} />
              <line x1={s.x(0)} x2={s.x(0)} y1={T + s.h} y2={T} stroke="var(--ink)" strokeWidth={1.8} />
              <text x={s.x(0) - 7} y={s.y(0) + 15} textAnchor="end" style={{ font: sans(11.5), fill: 'var(--ink-2)' }}>
                no difference
              </text>
              <Whisker s={s} lo={pI.lo} hi={pI.hi} y={T + 32} color="var(--cd)" label="pairs kept" above />
              {st.broken && <Whisker s={s} lo={uI.lo} hi={uI.hi} y={T + 58} color="var(--ce)" label="pairs broken" above />}
            </>
          )
        }}
      </Plot>
      <Legend
        items={[
          [st.broken ? 'ce' : 'cd', 'band and bright bars: the middle 95% of resamples'],
          ['ink', 'solid line: zero, where the models tie'],
        ]}
      />
    </Figure>
  )
}

export const Lab = () => (
  <>
    <ResampleFigure />
    <IntervalFigure />
    <CompareFigure />
  </>
)

export default function Bootstrap() {
  return (
    <>
      <Question>
        You have one dataset and one number computed from it: an average, a median, a model’s accuracy. If you collected the data again, how different would that number be? And how can you tell when
        you cannot collect it again?
      </Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          You time 10 bus waits and the average is 5.9 minutes. Ten different waits would give a different average. To see how different, you would repeat the whole study many times and watch
          the average wobble. You only get to run it once.
        </p>
        <p>
          The bootstrap’s trick is to let your sample stand in for the world. Write each of the 10 waits on a card and put the cards in a hat. Draw one, note it, <strong>put it back</strong>,
          and repeat until you have 10 notes. That is one <em>resample</em>. Because every card goes back, some waits show up twice and some not at all.
        </p>
        <p>
          Average each resample. Do it a thousand times and the thousand averages form a pile. The width of that pile is your estimate of how much the original average could have wobbled.
        </p>
      </Section>

      <Predict
        prompt={<>Ten data points. One resample makes 10 picks, and all 10 points are available on every pick. On average, how many of the original 10 are never picked?</>}
        answer={2}
        options={['None: each point is picked once', 'About 1', 'About 3 or 4', 'About 7']}
        reveal="About 3.5. One pick misses a given point 9 times in 10, and ten misses in a row have chance 0.9¹⁰ ≈ 0.349. In Figure 1 the left-out points get a dashed violet ring: draw several resamples and count them."
      />
      <ResampleFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Your data are <M>n</M> values <M>{'\\cb{x_1, \\dots, x_n}'}</M>. A <strong>statistic</strong> is any single number computed from them: the mean, the median, a correlation, an
          accuracy. Call its value on your data <M>{'\\cb{\\hat\\theta}'}</M> (“theta hat”; the hat means “estimated from data”).
        </p>
        <MB>{'\\begin{gathered}\\cb{x^*_1, \\dots, x^*_n}:\\ n \\text{ picks from } \\{\\cb{x_1, \\dots, x_n}\\}\\\\[4pt] \\cd{\\hat\\theta^*_b} = \\text{statistic}\\big(\\cb{x^*_1, \\dots, x^*_n}\\big)\\end{gathered}'}</MB>
        <p>
          Read it as: “make <M>n</M> picks from your own data, every point equally likely on every pick, then compute the statistic on what you picked”. The star means “from a resample”.
          Doing this <M>{'\\ca{B}'}</M> times gives a pile of values <M>{'\\cd{\\hat\\theta^*_1}, \\dots, \\cd{\\hat\\theta^*_B}'}</M>, where <M>b</M> counts the resamples.
        </p>
        <p>Two summaries of the pile matter. The first is its width:</p>
        <MB>{'\\text{SE}_{\\text{boot}} = \\operatorname{sd}\\big(\\cd{\\hat\\theta^*_1}, \\dots, \\cd{\\hat\\theta^*_B}\\big)'}</MB>
        <p>
          The <strong>bootstrap standard error</strong> is the standard deviation of the pile: how far a resampled statistic typically sits from the centre. The second summary is a range:
        </p>
        <MB>{'\\text{interval at level } 1-\\alpha \\;=\\; \\big[\\, \\cd{q_{\\alpha/2}},\\ \\cd{q_{1-\\alpha/2}} \\,\\big]'}</MB>
        <p>
          Read: “sort the pile and cut a share <M>{'\\alpha/2'}</M> off each end”. Here <M>{'q_p'}</M> is the value with a share <M>p</M> of the pile below it. For 95%,{' '}
          <M>{'\\alpha = 0.05'}</M>, so the interval runs from the 2.5% point to the 97.5% point. This is the <strong>percentile interval</strong>.
        </p>
        <p>
          What the 95% promises: if you reran the whole study many times and built an interval each time, roughly 95% of those intervals would contain the true value. For a mean there is also
          a textbook shortcut, <M>{'\\bar x \\pm z \\cdot s/\\sqrt n'}</M>, with <M>s</M> the sample standard deviation and <M>{'z = 1.96'}</M> for 95%. For a median there is no equally simple
          formula. The bootstrap does not need one, as Figure 2 shows.
        </p>
        <IntervalFigure no="2" />
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Three scores: <M>{'1,\\ 2,\\ 6'}</M>. Their mean is <M>{'(1 + 2 + 6)/3 = 3'}</M>. Small enough to list every possible resample.
          </p>
          <ol>
            <li>
              One resample: pick three times with replacement. Say the picks are point 3, point 1, point 1, giving values <M>{'6, 1, 1'}</M> and mean <M>{'8/3 \\approx 2.67'}</M>. Point 1
              appears twice and point 2 is left out.
            </li>
            <li>
              Each of the 3 picks has 3 choices, so there are <M>{'3^3 = 27'}</M> equally likely resamples. Only one of them (<M>{'6, 6, 6'}</M>) has mean 6, and six of them (
              <M>{'1, 2, 6'}</M> in some order) have mean 3.
            </li>
            <li>
              Chance that point 2 is left out: each pick misses it with chance <M>{'2/3'}</M>, so all three miss with chance <M>{'(2/3)^3 = 8/27 \\approx 0.296'}</M>.
            </li>
            <li>
              Width of the pile: one pick has variance <M>{'\\frac{(1-3)^2 + (2-3)^2 + (6-3)^2}{3} = \\frac{14}{3}'}</M>. A mean of 3 independent picks has a third of that, so{' '}
              <M>{'\\text{SE}_{\\text{boot}} = \\sqrt{14/9} \\approx 1.25'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            In Figure 1 choose the data “1, 2, 6” and add 200 resamples a few times. The mean of the resample means settles near 3.00, their spread near 1.25, and the average share left out
            near 29.6%.
          </p>
        </Worked>
        <Worked title="Worked example: cutting the interval">
          <p style={{ margin: 0 }}>
            Suppose <M>{'B = 11'}</M> resampled means, sorted: 2.1, 2.4, 2.6, 2.7, 2.9, 3.0, 3.1, 3.3, 3.4, 3.8, 4.2. For an 80% interval,{' '}
            <M>{'\\alpha = 0.2'}</M>, so cut 10% off each end. Counting positions from 0 to 10, the lower cut is at position <M>{'10 \\times 0.1 = 1'}</M> and the upper cut at{' '}
            <M>{'10 \\times 0.9 = 9'}</M>. The interval is <M>{'[2.4,\\ 3.8]'}</M>: the second smallest to the second largest.
          </p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why about 37% of the points are left out">
        <p>
          Follow one point, say point <M>i</M>, through a resample of <M>n</M> picks. The number <M>{'e \\approx 2.718'}</M> appears because of a limit you can watch in Figure 1 by sliding{' '}
          <M>n</M> up.
        </p>
        <Steps
          rows={[
            ['P(\\text{one pick misses point } i) = 1 - \\tfrac1n', 'Each pick lands on one of n points with equal chance, so it lands elsewhere n − 1 times out of n.'],
            ['P(\\text{all } n \\text{ picks miss it}) = \\big(1 - \\tfrac1n\\big)^n', 'The point goes back after every pick, so the picks are independent and their chances multiply.'],
            ['n \\ln\\big(1 - \\tfrac1n\\big) \\approx n \\cdot \\big(-\\tfrac1n\\big) = -1', 'Take the logarithm of step 2, which brings the power n down in front. For a small number t, ln(1 − t) ≈ −t, and here t = 1/n.'],
            ['\\big(1 - \\tfrac1n\\big)^n \\to e^{-1} \\approx 0.368', 'Undo the logarithm. For n = 10 the exact value is 0.349, for n = 30 it is 0.362.'],
            ['\\text{share left out} \\approx 0.368', 'Every point has the same chance, so that chance is also the average share of points missing. The share present is the rest, about 0.632.'],
          ]}
        />
        <p>
          So a typical resample holds about 63% of your distinct points, with repeats filling the remaining slots. That unevenness is the whole source of the wobble: each resample leans on a
          different subset of the data.
        </p>
        <Deeper title="Why the bootstrap matches the textbook formula for a mean">
          <Steps
            rows={[
              ['\\operatorname{Var}(x^*_j) = \\hat\\sigma^2 = \\tfrac1n \\textstyle\\sum_i (x_i - \\bar x)^2', 'One pick is a draw from your data with chance 1/n per point, so its variance is the average squared distance from the sample mean.'],
              ['\\operatorname{Var}(\\bar x^*) = \\hat\\sigma^2 / n', 'The n picks are independent, so the central limit lesson’s argument applies: the variance of a mean is the variance of one draw over n.'],
              ['\\text{SE}_{\\text{boot}} = \\hat\\sigma/\\sqrt n = \\sqrt{\\tfrac{n-1}{n}} \\cdot s/\\sqrt n', 'The sample sd s divides by n − 1 where σ̂ divides by n. That is the only difference from the textbook s/√n.'],
            ]}
          />
          <p style={{ margin: 0 }}>
            For <M>{'n = 25'}</M> the factor is 0.98, which is why the two intervals in Figure 2 nearly coincide. For <M>{'n = 3'}</M> it is 0.82: the bootstrap gives 1.25 where the formula
            gives 1.53. With tiny samples the bootstrap is too confident.
          </p>
        </Deeper>
        <Deeper title="When the percentile interval struggles">
          <p style={{ margin: 0 }}>
            A resample can only reuse values that are already in your sample. For a statistic that lives at the edge, such as the maximum, this fails: the resample’s maximum equals the sample
            maximum whenever that one point is picked, which happens 63% of the time, so most of the pile is a single spike. Skewed statistics and small samples also make the cut points less
            trustworthy. Refinements such as the BCa interval (bias-corrected and accelerated) shift the cut points to compensate. The plain percentile version is the place to start.
          </p>
        </Deeper>
      </Section>

      <Section id="compare" no="§5" title="Comparing two models on one test set">
        <p>
          The everyday use in ML. Model A scores 84% on your test set and model B scores 80%. Is A really better, or did these particular examples happen to suit it?
        </p>
        <p>
          Both models answered the same examples, so their results come in pairs. Keep the pairs together: resample <em>examples</em>, take both models’ results for each example you pick,
          and compute the accuracy gap on every resample.
        </p>
        <MB>{'\\begin{aligned}\\cd{\\text{gap}^*} &= \\text{acc}_A^* - \\text{acc}_B^*\\\\[4pt] &= \\frac{\\cb{(\\text{only A right})^*} - \\cc{(\\text{only B right})^*}}{n}\\end{aligned}'}</MB>
        <p>
          Read: “the gap on a resample is the number of picked examples that only A got right, minus the number that only B got right, divided by the test set size <M>n</M>”. Examples both
          models got right, or both got wrong, cancel. If the 95% interval for the gap excludes 0, the lead is unlikely to be luck.
        </p>
        <p>Before you switch on “Break the pairing” in Figure 3, guess: will the interval get wider or narrower?</p>
        <CompareFigure no="3" />
        <p>
          Breaking the pairing makes the interval wider, often wide enough to swallow 0. An easy resample lifts both models at once; with the pairs kept, that shared luck cancels in the
          difference. Resample each model separately and nothing cancels.
        </p>
        <Deeper title="The variance behind it">
          <Steps
            rows={[
              ['d_i = \\cb{a_i} - \\cc{b_i} \\in \\{+1,\\ 0,\\ -1\\}', 'Score each example 1 if right and 0 if wrong. The per-example difference is +1 when only A is right, −1 when only B is right, 0 otherwise.'],
              ['\\operatorname{Var}(d_i) = \\text{share that disagree} - \\text{gap}^2', 'The mean of d is the gap. Its square is 1 exactly when the models disagree. Variance is mean of squares minus squared mean.'],
              ['\\text{SE}_{\\text{kept}} = \\sqrt{\\tfrac{0.10 - 0.04^2}{500}} \\approx 0.014', 'Pairs kept, with the default settings: 10% disagreement, a gap of 0.04 and 500 examples. That is 1.4 points.'],
              ['\\text{SE}_{\\text{broken}} = \\sqrt{\\tfrac{0.84 \\cdot 0.16 + 0.80 \\cdot 0.20}{500}} \\approx 0.024', 'Pairs broken: each accuracy p is resampled on its own with variance p(1 − p)/n, and the two simply add. That is 2.4 points.'],
            ]}
          />
          <p style={{ margin: 0 }}>
            Two standard errors on each side of a 4 point gap: with the pairs kept the interval is about 1.2 to 6.8, clear of 0. With them broken it is about −0.9 to 8.9, which includes 0.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Error bars on benchmark scores.</strong> A leaderboard number is a statistic of a finite test set. Resample the test examples a thousand times, recompute the metric each
            time and report the percentile interval. It works even for metrics whose standard error formula is missing or awkward: F1, BLEU, median latency.
          </p>
          <p>
            <strong>Comparing models.</strong> The paired bootstrap of Figure 3 is the standard way to ask whether one system beats another on a shared test set. It is common in machine
            translation and other language-model evaluations.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Bagging.</strong> Short for bootstrap aggregating: train each model of an ensemble on its own resample of the training set, then average their predictions. A random
            forest is bagged decision trees that also choose each split from a random subset of the features. Each tree sees about 63% of the distinct rows, and the 37% it never saw (its out-of-bag rows) give a free validation set.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Shuffling instead of resampling.</strong> A shuffle keeps every point exactly once, so the mean of every shuffle is identical and the pile has no width. The wobble comes
              from replacement: repeats and left-out points.
            </>,
            <>
              <strong>Trusting it on tiny samples.</strong> The bootstrap only knows the values in your sample. With <M>{'n = 3'}</M> its standard error is 18% too small, and no resample can
              ever go beyond your smallest or largest value. Treat anything under a few dozen points with suspicion.
            </>,
            <>
              <strong>Resampling rows that depend on each other.</strong> Ten answers from one user, sentences from one document, or neighbouring days in a time series are not independent.
              Resample whole users, documents or blocks, or the interval comes out too narrow.
            </>,
            <>
              <strong>Reading the interval as a range for single examples.</strong> An interval of 4.5 to 7.5 minutes for the <em>mean</em> wait does not say most waits fall in that range.
              Single waits spread far wider. The interval describes the statistic.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="leftout"
          prompt={
            <>
              A dataset has <M>{'n = 4'}</M> points. What is the chance that one particular point is left out of a resample? Give a decimal.
            </>
          }
          answer={0.316}
          tol={0.02}
          hint="Each of the 4 picks misses it with chance 3/4, and all 4 must miss."
          solution={<M>{'(3/4)^4 = 81/256 \\approx 0.316'}</M>}
        />
        <NumQ
          id="tails"
          prompt={
            <>
              You draw <M>{'B = 2000'}</M> resamples and want a 90% percentile interval. How many of the sorted values are cut off below its lower end?
            </>
          }
          answer={100}
          tol={0}
          hint="A 90% interval leaves 10% outside, split equally between the two ends."
          solution={
            <>
              Each tail holds <M>{'(1 - 0.9)/2 = 5\\%'}</M> of the pile, and <M>{'0.05 \\times 2000 = 100'}</M>.
            </>
          }
        />
        <NumQ
          id="cut"
          prompt={
            <>
              Eleven resampled medians, sorted: 40, 42, 43, 43, 45, 46, 46, 48, 49, 51, 55. What is the upper end of the 80% percentile interval?
            </>
          }
          answer={51}
          tol={0}
          hint="Cut 10% off each end. Counting positions from 0 to 10, the upper cut is at position 10 × 0.9 = 9."
          solution={
            <>
              Position 9, counting from 0, is the tenth value: <M>{'51'}</M>. The lower cut is at position 1, so the interval is <M>{'[42,\\ 51]'}</M>.
            </>
          }
        />
        <MCQ
          id="shuffle"
          prompt="A colleague “bootstraps” a mean by shuffling the dataset 1000 times and averaging each shuffle. What do the 1000 means look like?"
          choices={[
            { t: 'A bell-shaped pile around the sample mean', why: 'A shuffle only reorders the same n values, and a mean ignores order. Nothing varies, so there is no bell.' },
            { t: 'All exactly equal to the sample mean', ok: true, why: 'Shuffling keeps every point exactly once. The spread comes from picking with replacement, where some points repeat and others drop out.' },
            { t: 'A pile centred on the true population mean', why: 'No resampling scheme knows the true mean. A real bootstrap pile centres on the sample’s own value, and here there is no pile at all.' },
          ]}
        />
        <MCQ
          id="paired"
          prompt="Models A and B were scored on the same 1000 test examples. How should you bootstrap the accuracy gap?"
          choices={[
            { t: 'Resample examples, taking both models’ results for each picked example', ok: true, why: 'Easy and hard examples then move both models together, and that shared luck cancels in the gap.' },
            { t: 'Resample A’s results and B’s results separately', why: 'This breaks the pairing. The interval comes out wider than it should and can hide a real difference.' },
            { t: 'Resample only the examples where the models disagree', why: 'Then you are no longer estimating an accuracy gap over the test set. The agreeing examples contribute zeros, and those zeros belong in the average.' },
            { t: 'Shuffle the examples and recompute the gap', why: 'A shuffle keeps every example exactly once, so the gap never changes and you learn nothing about its uncertainty.' },
          ]}
        />
        <MCQ
          id="meaning"
          prompt="A 95% bootstrap interval for the mean response time of a service is 180 to 220 ms. Which reading is right?"
          choices={[
            { t: 'About 95% of requests take between 180 and 220 ms', why: 'That is a claim about single requests, which spread far wider than their average does. The interval is about the mean.' },
            { t: 'The mean response time is plausibly between 180 and 220 ms', ok: true, why: 'The interval describes the uncertainty in the statistic, here the mean, given a sample of this size.' },
            { t: 'Collecting more requests would leave the interval just as wide', why: 'A mean gets steadier as the sample grows, so the interval narrows, roughly like 1/√n.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        The bootstrap assumes your rows are a fair, independent picture of the world. The lessons on messy data and distribution shift look at what happens when they are not. And the
        ensembles lesson turns the same resampling trick into better models: bagging trains one model per resample and averages them.
      </Callout>
    </>
  )
}
