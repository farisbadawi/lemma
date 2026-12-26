import { useMemo, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { RULES, anyFalseAlarm, drawPValues, histogram, latticeBins, pValue, power, powerParts, reject, sampleSizeFor, scoreRuns, seDiff, shareBeyond, simulateDiff, tally, threshold, zCrit, type Rule } from '../math/testing'
import { mulberry32, normalPdf } from '../math/prob'
import { usePersistent } from '../lib/store'
import { useGlide } from '../ui/motion'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath, pathOf, type Scale } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

// The running example: answers score 100 (right) or 0 (wrong), the old model averages 80 points,
// so one score has sd 100 * sqrt(0.8 * 0.2) = 40 points.
const SIGMA = 40
const BASE = 0.8
const X1 = 10 // Figure 1 shows gains from -10 to +10 points
const X2: [number, number] = [-10, 12]
// Phones get taller plots, so in-plot labels keep their room.
const NARROW = typeof window !== 'undefined' && window.innerWidth < 600
const N1: [number, number] = [250, 10000]
const N2: [number, number] = [500, 40000]
const MAX_RUNS = 20000
const CAP: CSSProperties = { fontSize: 12.5, lineHeight: 1.5, color: 'var(--ink-3)', margin: '2px 0 6px' }
// In-plot labels carry a dark halo so a line passing behind them never cuts through the letters.
const LBL: CSSProperties = { font: '500 12px var(--sans)', paintOrder: 'stroke', stroke: 'var(--paper)', strokeWidth: 4, strokeLinejoin: 'round' }
const pct = (x: number, d = 1) => (isNaN(x) ? 'none yet' : `${(x * 100).toFixed(d)}%`)
const pShow = (p: number) => (p >= 0.001 ? p.toFixed(3) : p >= 0.0001 ? p.toFixed(4) : '< 0.0001')
const big = (n: number) => n.toLocaleString('en-US')
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v))
/** Round a dragged sample size to a tidy value, finer when small. */
const niceN = (v: number) => {
  const q = v < 1000 ? 10 : v < 3000 ? 50 : v < 10000 ? 100 : 500
  return Math.round(v / q) * q
}

/** Filled area under a Normal(mu, sd) curve between a and b. */
function areaPath(s: Scale, mu: number, sd: number, a: number, b: number) {
  const lo = Math.max(a, s.dom[0])
  const hi = Math.min(b, s.dom[1])
  if (hi <= lo) return ''
  const pts = Array.from({ length: 61 }, (_, i) => lo + ((hi - lo) * i) / 60).map((x) => [x, normalPdf(x, mu, sd)])
  return pathOf(s, [[lo, 0], ...pts, [hi, 0]]) + 'Z'
}

const N_TICKS = [250, 500, 1000, 2000, 5000, 10000, 20000, 40000]

/** A quantity between 0 and 1 plotted against sample size on a doubling (log) axis, with a draggable dot at the current n. */
function NChart({ range, n, onN, f, color, level, levelLabel, pin, label }: { range: [number, number]; n: number; onN: (n: number) => void; f: (n: number) => number; color: string; level: number; levelLabel: string; pin?: number; label: string }) {
  const a = Math.log10(range[0])
  const b = Math.log10(range[1])
  return (
    <Plot dom={[a, b, 0, 1]} aspect={NARROW ? 2 : 2.7} maxH={180} axes={false} grid={false} label={label}>
      {(s0) => {
        // Inset frame, leaving room for hand-drawn tick labels on the left and below.
        const L = s0.pad.l + 26
        const R = s0.pad.l + s0.w - 12
        const T = s0.pad.t + 10
        const B = s0.pad.t + s0.h - 36
        const s: Scale = { ...s0, x: (v) => L + ((v - a) / (b - a)) * (R - L), y: (v) => B - v * (B - T), ix: (px) => a + ((px - L) / (R - L)) * (b - a), iy: (py) => (B - py) / (B - T) }
        const x = Math.log10(n)
        const y = f(n)
        // The level label sits just above its line. Put it at the end where the curve stays clear of it.
        const wide = levelLabel.length * 6.4 + 14
        const clear = (x0: number) => Array.from({ length: 9 }, (_, i) => s.y(f(10 ** s.ix(x0 + (wide * i) / 8)))).every((py) => py > s.y(level) + 4 || py < s.y(level) - 27)
        const right = !clear(L) && clear(R - wide)
        const px = pin && pin >= range[0] && pin <= range[1] ? s.x(Math.log10(pin)) : null
        return (
          <>
            {[0, 0.5, 1].map((t) => (
              <g key={t}>
                <line className="gridline" x1={L} x2={R} y1={s.y(t)} y2={s.y(t)} />
                <text x={L - 7} y={s.y(t) + 3.5} textAnchor="end">
                  {t}
                </text>
              </g>
            ))}
            {N_TICKS.filter((t) => t >= range[0] && t <= range[1]).map((t) => (
              <g key={t}>
                <line className="gridline" x1={s.x(Math.log10(t))} x2={s.x(Math.log10(t))} y1={T} y2={B} />
                <text x={s.x(Math.log10(t))} y={B + 15} textAnchor="middle">
                  {t >= 1000 ? `${t / 1000}k` : t}
                </text>
              </g>
            ))}
            <text x={(L + R) / 2} y={B + 31} textAnchor="middle" style={{ fill: 'var(--ink-2)' }}>
              examples per model n
            </text>
            <line x1={L} x2={R} y1={s.y(level)} y2={s.y(level)} stroke="var(--ce)" strokeDasharray="5 4" />
            <text x={right ? R - 3 : L + 5} y={s.y(level) - 5} textAnchor={right ? 'end' : 'start'} style={{ ...LBL, fill: 'var(--ce)' }}>
              {levelLabel}
            </text>
            <path d={fnPath(s, (v) => f(10 ** v), 200)} fill="none" stroke={color} strokeWidth={2} />
            {px !== null && (
              <>
                <path d={`M${px} ${s.y(level) - 6}l5 6l-5 6l-5 -6Z`} fill="var(--ce)" />
                <text x={px + (px > L + 0.7 * (R - L) ? -9 : 9)} y={s.y(level) + (px > L + 0.7 * (R - L) ? -7 : 15)} textAnchor={px > L + 0.7 * (R - L) ? 'end' : 'start'} style={{ ...LBL, fill: 'var(--ce)' }}>
                  n = {big(pin!)}
                </text>
              </>
            )}
            <line x1={s.x(x)} x2={s.x(x)} y1={B} y2={s.y(y)} stroke="var(--cb)" strokeDasharray="3 4" />
            <Handle s={s} x={x} y={y} r={6} color="var(--cb)" label="examples per model n" onMove={(v) => onN(10 ** v)} />
          </>
        )
      }}
    </Plot>
  )
}

/* ---------- Figure 1: the null distribution and the p-value ---------- */

export function NullFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('testing-fig1', { d: 2, n: 1000 })
  const [diffs, setDiffs] = useState<number[]>([])
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(12)
  const rng = useRef(mulberry32(1))
  const { d, n } = st
  const se = seDiff(SIGMA, n)
  const z = d / se
  const p = pValue(d, SIGMA, n)
  const clear = () => {
    setPlaying(false)
    setDiffs([])
    rng.current = mulberry32(1)
  }
  const setN = (v: number) => {
    const k = niceN(clamp(v, N1[0], N1[1]))
    if (k === n) return
    set((s) => ({ ...s, n: k }))
    clear()
  }
  const setD = (v: number) => set((s) => ({ ...s, d: clamp(Math.round(v * 10) / 10, 0, 6) }))
  // Each simulated experiment scores two equally good models on n fresh questions each.
  const draw = (k: number) => {
    if (diffs.length >= MAX_RUNS) return setPlaying(false)
    const add: number[] = []
    for (let i = 0; i < k; i++) add.push(100 * simulateDiff(n, BASE, BASE, rng.current))
    setDiffs((q) => [...q, ...add])
  }
  useLoop(() => draw(1), playing, speed)

  const bins = useMemo(() => latticeBins(100 / n, se / 4, -X1, X1), [n, se])
  // Bar heights are densities. For the first 40 experiments each one adds a fixed-size block instead, so early bars build up under the curve rather than towering over it.
  const dens = useMemo(() => histogram(diffs, bins).map((c) => c / (Math.max(40, diffs.length) * bins.bw)), [diffs, bins])
  const lastBin = diffs.length ? Math.floor((diffs[diffs.length - 1] - bins.e0) / bins.bw) : -1
  const [seShown] = useGlide([se], se * 0.2)
  const peak = normalPdf(0, 0, seShown)
  const top = 1.4 * Math.max(peak, Math.min(1.6 * peak, Math.max(0, ...dens)))
  const share = shareBeyond(diffs, d)
  const oneIn = p > 0 ? 1 / p : Infinity
  return (
    <Figure
      no={no}
      title="How surprising is your gain if nothing changed?"
      actions={
        <button className="btn ghost" onClick={() => (reset(), clear())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\text{observed gain } d" hint="New model accuracy minus old model accuracy, in points." value={d} min={0} max={6} step={0.1} digits={1} color="var(--ca)" onChange={setD} />
          <Slider label="\text{examples per model } n" hint="Questions each model answers. More questions, less luck." value={n} min={N1[0]} max={N1[1]} log digits={0} color="var(--cb)" onChange={setN} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}\\text{SE} &= \\sigma\\sqrt{2/\\cb{n}} = 40\\sqrt{2/\\cb{${n}}}\\\\ &= ${fmt(se, 2)}\\ \\text{points}\\\\ z &= \\frac{\\ca{d}}{\\text{SE}} = \\frac{\\ca{${d.toFixed(1)}}}{${fmt(se, 2)}} = ${fmt(z, 2)}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              [<>Spread of one score <M>{'\\sigma'}</M></>, '40 points'],
              [<>Gain in standard errors <M>z</M></>, fmt(z, 2)],
              [<Key c="ca" name="p-value, area of both tails">{'p'}</Key>, pShow(p)],
              ['Experiments simulated', diffs.length],
              [<>Simulated beyond <M>{'\\pm d'}</M></>, pct(share)],
            ]}
          />
          <div className="hint">
            {d === 0
              ? 'A gain of zero is the least surprising result there is, so the tails cover everything and p = 1.'
              : diffs.length < 50
                ? `If the two models were equally good, luck alone would still give a gap this big in about 1 of every ${oneIn < 10 ? oneIn.toFixed(1) : big(Math.round(oneIn))} experiments. Press Play to check by simulation.`
                : `${big(diffs.length)} experiments with no real difference: ${pct(share)} of them landed at least ${d.toFixed(1)} points from zero (exact ties count half). The curve predicts ${pct(p)}.`}
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={() => draw(1)} stepLabel="One experiment" onReset={clear} speed={speed} onSpeed={setSpeed} counter={`${diffs.length} experiments`} />
          <button className="btn" disabled={playing} onClick={() => draw(500)}>
            <Icon name="plus" size={13} /> 500 experiments
          </button>
        </>
      }
    >
      <div style={CAP}>
        <span className="c-b">Blue curve</span>: the gaps that luck alone produces between two equally good models. <span className="c-a">Red tails</span>: gaps at least as far from zero as
        yours. Their area is the p-value. Blue bars: simulated experiments, with the latest one brighter.
      </div>
      <Plot dom={[-X1, X1, -0.11 * top, top]} aspect={NARROW ? 1.2 : 1.55} maxH={320} label="Null distribution of the accuracy gain with the tails beyond the observed gain shaded" xlabel="gain in accuracy (points)" ylabel="density">
        {(s) => (
          <>
            {dens.map((v, j) =>
              v > 0 ? (
                <rect
                  key={j}
                  x={s.x(bins.e0 + j * bins.bw) + 0.5}
                  y={s.y(v)}
                  width={Math.max(1, s.x(bins.e0 + (j + 1) * bins.bw) - s.x(bins.e0 + j * bins.bw) - 1)}
                  height={s.y(0) - s.y(v)}
                  fill="var(--cb)"
                  fillOpacity={j === lastBin ? 0.8 : 0.4}
                />
              ) : null,
            )}
            <path d={areaPath(s, 0, seShown, d, X1)} fill="var(--ca)" fillOpacity={0.55} />
            <path d={areaPath(s, 0, seShown, -X1, -d)} fill="var(--ca)" fillOpacity={0.55} />
            <path d={fnPath(s, (x) => normalPdf(x, 0, seShown), 400)} fill="none" stroke="var(--cb)" strokeWidth={1.8} />
            <text x={s.x(0) - 8} y={s.y(peak) - 10} textAnchor="end" style={{ ...LBL, fill: 'var(--cb)' }}>
              luck alone
            </text>
            <line x1={s.x(-d)} x2={s.x(-d)} y1={s.y(0)} y2={s.y(0.3 * top)} stroke="var(--ca)" strokeWidth={1.4} strokeDasharray="5 4" />
            {d > 0 && (
              <text x={s.x(-d) - 6} y={s.y(0.3 * top) + 10} textAnchor="end" style={{ ...LBL, fill: 'var(--ca)' }}>
                −{d.toFixed(1)}
              </text>
            )}
            <line x1={s.x(d)} x2={s.x(d)} y1={s.y(0)} y2={s.pad.t + (s.x(d) > s.pad.l + s.w - 140 ? 42 : 4)} stroke="var(--ca)" strokeWidth={2.2} />
            <text x={s.pad.l + s.w - 8} y={s.pad.t + 16} textAnchor="end" style={{ ...LBL, fontWeight: 600, fill: 'var(--ca)' }}>
              your gain +{d.toFixed(1)}
            </text>
            <text x={s.pad.l + s.w - 8} y={s.pad.t + 33} textAnchor="end" style={{ ...LBL, fill: 'var(--ca)' }}>
              tail area p = {pShow(p)}
            </text>
            <Handle s={s} x={d} y={0.5 * top} r={6} color="var(--ca)" label="Observed gain d" onMove={(x) => setD(x)} />
          </>
        )}
      </Plot>
      <div style={{ ...CAP, marginTop: 12 }}>
        The <span className="c-a">p-value</span> of this same gain at every sample size. <span className="c-e">Dashed violet</span>: 0.05, the usual bar for “significant”. Drag the{' '}
        <span className="c-b">blue dot</span> to change n.
      </div>
      <NChart range={N1} n={n} onN={setN} f={(k) => pValue(d, SIGMA, k)} color="var(--ca)" level={0.05} levelLabel="0.05" label="p-value of the observed gain against sample size" />
    </Figure>
  )
}

/* ---------- Figure 2: power ---------- */

export function PowerFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('testing-fig2', { delta: 2, n: 2000, alpha: 0.05 })
  const { delta, n, alpha } = st
  const q = powerParts(delta, SIGMA, n, alpha)
  const zc = zCrit(alpha)
  const need = sampleSizeFor(delta, SIGMA, alpha, 0.8)
  const [seShown] = useGlide([q.se], q.se * 0.2)
  const c = zc * seShown
  const peak = normalPdf(0, 0, seShown)
  const top = 1.4 * peak
  const setN = (v: number) => set((s) => ({ ...s, n: niceN(clamp(v, N2[0], N2[1])) }))
  const setDelta = (v: number) => set((s) => ({ ...s, delta: clamp(Math.round(v * 10) / 10, 0, 6) }))
  const reach = isFinite(need) && need <= N2[1]
  return (
    <Figure
      no={no}
      title="Power: will the test notice a real gain?"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\text{true gain } \delta" hint="How much better the new model really is, in points." value={delta} min={0} max={6} step={0.1} digits={1} color="var(--cd)" onChange={setDelta} />
          <Slider label="\text{examples per model } n" value={n} min={N2[0]} max={N2[1]} log digits={0} color="var(--cb)" onChange={setN} />
          <Slider
            label="\alpha\ \text{(false alarm rate)}"
            hint="How often you accept crying wolf when nothing is real."
            value={alpha}
            min={0.001}
            max={0.2}
            log
            digits={3}
            color="var(--ca)"
            onChange={(v) => set((s) => ({ ...s, alpha: clamp(Math.round(v * 1000) / 1000, 0.001, 0.2) }))}
          />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}\\text{SE} &= 40\\sqrt{2/\\cb{${n}}} = ${fmt(q.se, 2)}\\\\ \\ce{\\text{cutoff}} &= \\underbrace{${fmt(zc, 2)}}_{\\text{set by } \\ca{\\alpha}}\\times ${fmt(q.se, 2)} = \\ce{${fmt(q.cutoff, 2)}}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              [<Key c="cd" name="Power, chance to detect">{'1-\\beta'}</Key>, pct(q.power)],
              [<Key c="cc" name="Miss rate">{'\\beta'}</Key>, pct(q.miss)],
              [<Key c="ca" name="False alarm rate">{'\\alpha'}</Key>, pct(alpha)],
              [<>Needed for 80% power, <M>n</M></>, isFinite(need) ? big(need) : 'never'],
            ]}
          />
          <div className="hint">
            {delta === 0
              ? 'With no real gain the two curves sit on top of each other. Every “detection” is a false alarm, so the test fires at exactly the rate α.'
              : q.power < 0.5
                ? `Underpowered. More often than not this experiment would miss a real gain of ${delta.toFixed(1)} points.`
                : q.power < 0.8
                  ? `Better than a coin flip, but a real gain of ${delta.toFixed(1)} points still slips through about 1 time in ${(1 / q.miss).toFixed(1)}.`
                  : `Well powered. A real gain of ${delta.toFixed(1)} points is caught at least 4 times in 5.`}
          </div>
        </>
      }
      foot={
        <>
          <button className="btn" disabled={!reach} onClick={() => set((s) => ({ ...s, n: Math.max(N2[0], need) }))}>
            <Icon name="target" size={13} /> Jump to 80% power
          </button>
          <span>
            {!isFinite(need)
              ? 'With no real gain there is nothing to detect.'
              : reach
                ? `A ${delta.toFixed(1)}-point gain needs ${big(need)} examples per model.`
                : `A ${delta.toFixed(1)}-point gain needs ${big(need)} examples per model, more than this slider holds.`}
          </span>
        </>
      }
    >
      <div style={CAP}>
        <span className="c-a">Red</span>: false alarms, the no-effect curve beyond a cutoff (area α, split over two tails). <span className="c-c">Gold</span>: misses, the real-effect curve
        that stays inside the cutoffs (area β). <span className="c-d">Green shading</span>: detections (area = power).
      </div>
      <Plot dom={[X2[0], X2[1], -0.11 * top, top]} aspect={NARROW ? 1.2 : 1.5} maxH={330} label="Sampling distributions of the measured gain with no effect and with a real effect" xlabel="measured gain (points)" ylabel="density">
        {(s) => {
          // Labels go where they have room: the plot is much narrower on a phone.
          const edge = s.pad.l + s.w
          const ylab = s.pad.l + 66 // right end of the "density" axis label
          const cRight = s.x(c) + 100 < edge
          const mSide = s.x(-c) - 54 > ylab ? -1 : s.x(-c) + 7 >= ylab && s.x(c) - s.x(-c) > 60 ? 1 : 0
          const gRoom = s.x(delta) + 104 < edge
          return (
            <>
              <path d={areaPath(s, delta, seShown, c, X2[1])} fill="var(--cd)" fillOpacity={0.22} />
              <path d={areaPath(s, delta, seShown, X2[0], -c)} fill="var(--cd)" fillOpacity={0.22} />
              <path d={areaPath(s, delta, seShown, -c, c)} fill="var(--cc)" fillOpacity={0.5} />
              <path d={areaPath(s, 0, seShown, c, X2[1])} fill="var(--ca)" fillOpacity={0.75} />
              <path d={areaPath(s, 0, seShown, X2[0], -c)} fill="var(--ca)" fillOpacity={0.75} />
              <path d={fnPath(s, (x) => normalPdf(x, 0, seShown), 400)} fill="none" stroke="var(--cb)" strokeWidth={1.8} />
              <path d={fnPath(s, (x) => normalPdf(x, delta, seShown), 400)} fill="none" stroke="var(--cd)" strokeWidth={1.8} />
              {[c, -c].map((v) => (
                <line key={v} x1={s.x(v)} x2={s.x(v)} y1={s.y(0)} y2={s.pad.t} stroke="var(--ce)" strokeWidth={1.4} strokeDasharray="5 4" />
              ))}
              <text x={s.x(c) + (cRight ? 7 : -7)} y={s.pad.t + 15} textAnchor={cRight ? 'start' : 'end'} style={{ ...LBL, fill: 'var(--ce)' }}>
                cutoff +{fmt(c, 2)}
              </text>
              {mSide !== 0 && (
                <text x={s.x(-c) + 7 * mSide} y={s.pad.t + 15} textAnchor={mSide > 0 ? 'start' : 'end'} style={{ ...LBL, fill: 'var(--ce)' }}>
                  −{fmt(c, 2)}
                </text>
              )}
              <text x={s.x(0) - 9} y={s.y(peak) - 9} textAnchor="end" style={{ ...LBL, fill: 'var(--cb)' }}>
                no effect
              </text>
              <text x={gRoom ? s.x(delta) + 12 : edge - 4} y={s.y(peak) - (gRoom ? 9 : 17)} textAnchor={gRoom ? 'start' : 'end'} style={{ ...LBL, fill: 'var(--cd)' }}>
                real gain +{delta.toFixed(1)}
              </text>
              <line x1={s.x(delta)} x2={s.x(delta)} y1={s.y(0)} y2={s.y(peak)} stroke="var(--cd)" strokeOpacity={0.55} strokeDasharray="2 4" />
              <Handle s={s} x={delta} y={peak} r={6} color="var(--cd)" label="True gain delta" onMove={(x) => setDelta(x)} />
            </>
          )
        }}
      </Plot>
      <div style={{ ...CAP, marginTop: 12 }}>
        <span className="c-d">Power</span> at every sample size, for this gain and this α. Drag the <span className="c-b">blue dot</span> to change n. The violet diamond marks the smallest n
        that reaches 80%.
      </div>
      <NChart range={N2} n={n} onN={setN} f={(k) => power(delta, SIGMA, k, alpha)} color="var(--cd)" level={0.8} levelLabel="80% power" pin={isFinite(need) ? need : undefined} label="Power against sample size" />
    </Figure>
  )
}

/* ---------- Figure 3: many tests at once ---------- */

const EFFECT = 3 // each planted effect is worth 3 standard errors
const SEED = 19
const MAX_SETS = 3000
const RULE_NAME: Record<Rule, string> = { none: 'No correction', bonferroni: 'Bonferroni', bh: 'Benjamini-Hochberg' }
const RULE_OPTS: { v: Rule; l: string }[] = [
  { v: 'none', l: 'None' },
  { v: 'bonferroni', l: 'Bonferroni' },
  { v: 'bh', l: 'BH' },
]
const pCell = (v: number) => (v < 0.001 ? '<.001' : v < 0.01 ? v.toFixed(3).slice(1) : v >= 0.995 ? '1.0' : v.toFixed(2).slice(1))
const cellStyle = (isReal: boolean, hit: boolean): CSSProperties => ({
  height: 38,
  borderRadius: 9,
  display: 'grid',
  placeItems: 'center',
  font: '600 11.5px var(--sans)',
  ...(hit
    ? { background: isReal ? 'var(--cd)' : 'var(--ca)', color: 'var(--paper)' }
    : isReal
      ? { boxShadow: 'inset 0 0 0 1.5px var(--cc)', color: 'var(--cc)' }
      : { background: 'color-mix(in oklab, var(--ink) 7%, transparent)', color: 'var(--ink-3)' }),
})
const Chip = ({ c, hollow, children }: { c: string; hollow?: boolean; children: ReactNode }) => (
  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, whiteSpace: 'nowrap' }}>
    <i style={{ width: 10, height: 10, borderRadius: 3, background: hollow ? 'transparent' : c, boxShadow: hollow ? `inset 0 0 0 1.5px ${c}` : undefined }} />
    {children}
  </span>
)

export function ManyFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('testing-fig3', { m: 20, real: 0, alpha: 0.05, rule: 'none' as Rule })
  const [runs, setRuns] = useState(1)
  const m = clamp(Math.round(st.m), 1, 40)
  const real = clamp(Math.round(st.real), 0, m)
  const { alpha, rule } = st
  // Every run is a fresh set of m test results. Run r always uses the same seed, so Reset replays the same story.
  const all = useMemo(() => Array.from({ length: runs }, (_, r) => drawPValues(m, real, EFFECT, mulberry32(SEED + 7919 * r))), [runs, m, real])
  const p = all[runs - 1]
  const scores = useMemo(() => RULES.map((r) => scoreRuns(all, real, alpha, r)), [all, real, alpha])
  const now = RULES.map((r) => tally(reject(p, alpha, r), real))
  const ri = RULES.indexOf(rule)
  const rej = reject(p, alpha, rule)
  const nulls = m - real
  const theory = anyFalseAlarm(alpha, nulls)
  const seen = scores[ri].anyFalse
  const enough = runs >= 20 // one run says little about a long-run rate
  const th: CSSProperties = { padding: '0 8px 7px', fontWeight: 500, color: 'var(--ink-3)', textAlign: 'right' }
  const td: CSSProperties = { padding: '8px 8px', textAlign: 'right', borderTop: '1px solid var(--rule-2)', whiteSpace: 'nowrap' }
  const count = (v: number, avg: number, c: string) => (
    <td style={td}>
      <b style={{ font: '600 15px var(--sans)', color: v > 0 ? c : 'var(--ink-3)' }}>{v}</b>
      {runs > 1 && <span style={{ marginLeft: 6, fontSize: 11.5, color: 'var(--ink-3)' }}>avg {avg.toFixed(1)}</span>}
    </td>
  )
  return (
    <Figure
      no={no}
      title="Run many tests and some will fire by luck"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setRuns(1))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\text{number of tests } m" value={m} min={1} max={40} step={1} digits={0} color="var(--cb)" onChange={(v) => set((s) => ({ ...s, m: clamp(Math.round(v), 1, 40), real: Math.min(s.real, clamp(Math.round(v), 1, 40)) }))} />
          <Slider
            label="\text{real effects planted}"
            hint="The first squares get a true effect worth 3 standard errors. Alone, a test at 0.05 would catch each one 85% of the time."
            value={real}
            min={0}
            max={10}
            step={1}
            digits={0}
            color="var(--cd)"
            onChange={(v) => set((s) => ({ ...s, real: clamp(Math.round(v), 0, m) }))}
          />
          <Slider label="\alpha\ \text{(false alarm rate)}" value={alpha} min={0.01} max={0.1} step={0.01} digits={2} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, alpha: clamp(v, 0.01, 0.1) }))} />
          <Seg value={rule} label="Decision rule" options={RULE_OPTS} onChange={(r) => set((s) => ({ ...s, rule: r }))} />
          <div>
            <div className="hint" style={{ marginBottom: 8 }}>
              Chance of at least one false alarm with no correction:
            </div>
            <div
              className="live"
              dangerouslySetInnerHTML={{
                __html: tex(
                  `\\begin{aligned}&1-(1-\\ca{\\alpha})^{${real ? '\\text{tests with no effect}' : '\\cb{m}'}}\\\\ &= 1-(1-\\ca{${alpha.toFixed(2)}})^{${real ? `\\cb{${m}}-\\cd{${real}}` : `\\cb{${m}}`}} = ${fmt(theory, 3)}\\end{aligned}`,
                  true,
                ),
              }}
            />
          </div>
          <Readout
            rows={[
              ['Runs so far', runs],
              ['Runs with a false alarm', `${Math.round(seen * runs)} of ${big(runs)}`],
              ['Wrong share of discoveries', pct(scores[ri].wrongShare)],
            ]}
          />
          <div className="hint">
            {real === 0
              ? rule === 'none'
                ? `Nothing here is real, yet red squares keep appearing. With ${m} tests you expect ${m} × ${alpha.toFixed(2)} = ${(m * alpha).toFixed(1)} false alarms per run.`
                : 'With a correction, a run with any false alarm becomes about as rare as α. Now plant some real effects to see what the correction costs.'
              : rule === 'none'
                ? 'No correction finds the most real effects and pays for it in false alarms. Compare the three rows of the scorecard.'
                : rule === 'bonferroni'
                  ? 'Bonferroni almost never raises a false alarm, but its strict cutoff leaves real effects unfound (gold outlines).'
                  : 'BH tolerates a few false alarms, about α of its discoveries on average, and finds more real effects than Bonferroni.'}
          </div>
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={() => setRuns((r) => Math.min(MAX_SETS, r + 1))}>
            <Icon name="shuffle" size={14} /> Run
          </button>
          <button className="btn" onClick={() => setRuns((r) => Math.min(MAX_SETS, r + 200))}>
            <Icon name="plus" size={13} /> 200 runs
          </button>
          <button className="btn ghost" onClick={() => setRuns(1)}>
            <Icon name="reset" size={14} /> Start over
          </button>
          <span>
            Run {big(runs)}: each run repeats all {m} tests on fresh data.
          </span>
        </>
      }
    >
      <div style={CAP}>
        Each square is one test, labelled with its p-value. The colour shows what the chosen rule ({RULE_NAME[rule].toLowerCase()}) does with it.
      </div>
      <div role="img" aria-label={`${m} tests, ${now[ri].falseAlarms} false alarms, ${now[ri].hits} real effects found, ${now[ri].misses} missed`} style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(40px, 1fr))', gap: 5 }}>
        {p.map((v, i) => (
          <div key={i} style={cellStyle(i < real, rej[i])}>
            {pCell(v)}
          </div>
        ))}
      </div>
      <div style={{ ...CAP, display: 'flex', flexWrap: 'wrap', gap: '4px 16px', margin: '10px 0 0' }}>
        <Chip c="var(--ca)">false alarm</Chip>
        <Chip c="var(--cd)">real effect, found</Chip>
        <Chip c="var(--cc)" hollow>
          real effect, missed
        </Chip>
        <Chip c="color-mix(in oklab, var(--ink) 16%, transparent)">no effect, quiet</Chip>
      </div>
      <table style={{ width: '100%', borderCollapse: 'collapse', font: '500 12.5px var(--sans)', color: 'var(--ink-2)', margin: '18px 0 4px' }}>
        <thead>
          <tr>
            <th style={{ ...th, textAlign: 'left' }}>this run, by rule</th>
            <th style={th}>p at most</th>
            <th style={th}>found</th>
            <th style={th}>false alarms</th>
            <th style={th}>missed</th>
          </tr>
        </thead>
        <tbody>
          {RULES.map((r, i) => {
            const t = threshold(p, alpha, r)
            return (
              <tr key={r} style={{ background: r === rule ? 'color-mix(in oklab, var(--ink) 9%, transparent)' : undefined }}>
                <td style={{ ...td, textAlign: 'left', whiteSpace: 'normal', color: r === rule ? 'var(--ink)' : undefined }}>{RULE_NAME[r]}</td>
                <td style={td}>{t > 0 ? (t >= 0.01 ? t.toFixed(3) : t.toFixed(4)) : 'none pass'}</td>
                {count(now[i].hits, scores[i].hits, 'var(--cd)')}
                {count(now[i].falseAlarms, scores[i].falseAlarms, 'var(--ca)')}
                {count(now[i].misses, scores[i].misses, 'var(--cc)')}
              </tr>
            )
          })}
        </tbody>
      </table>
      <div style={{ ...CAP, marginTop: 14 }}>
        Chance of at least one false alarm. <span className="c-a">Red curve</span>: theory with no correction, open circle at your settings. White dot: the share of your runs that had one
        under the chosen rule{enough ? ` (${pct(seen)})` : ', shown after 20 runs'}. <span className="c-e">Dashed violet</span>: α.
      </div>
      <Plot dom={[0, 41, -0.16, 1.05]} aspect={NARROW ? 1.7 : 2.2} maxH={220} label="Chance of at least one false alarm against the number of tests with no real effect" xlabel="tests with no real effect">
        {(s) => (
          <>
            <line x1={s.x(0)} x2={s.x(41)} y1={s.y(alpha)} y2={s.y(alpha)} stroke="var(--ce)" strokeDasharray="5 4" />
            <path d={fnPath(s, (x) => anyFalseAlarm(alpha, x), 200)} fill="none" stroke="var(--ca)" strokeWidth={2} />
            <line x1={s.x(nulls)} x2={s.x(nulls)} y1={s.y(0)} y2={s.y(theory)} stroke="var(--ca)" strokeOpacity={0.6} strokeDasharray="3 4" />
            <circle cx={s.x(nulls)} cy={s.y(theory)} r={6.5} fill="var(--sheet)" stroke="var(--ca)" strokeWidth={2} />
            {enough && <circle cx={s.x(nulls)} cy={s.y(seen)} r={4.5} fill="var(--ink)" />}
            <text x={s.x(nulls) + (nulls < 6 ? 11 : -11)} y={s.y(theory) - 10} textAnchor={nulls < 6 ? 'start' : 'end'} style={{ ...LBL, fill: 'var(--ca)' }}>
              {pct(theory)}
            </text>
          </>
        )}
      </Plot>
    </Figure>
  )
}

// The lab leads with the many-tests figure so that its first control is the whole-number slider for m.
export const Lab = () => (
  <>
    <ManyFigure />
    <NullFigure />
    <PowerFigure />
  </>
)

/* ---------- Small tables used in the prose ---------- */

function Table({ head, rows }: { head: ReactNode[]; rows: ReactNode[][] }) {
  const cell: CSSProperties = { padding: '9px 12px', borderTop: '1px solid var(--rule)', textAlign: 'left', verticalAlign: 'top' }
  return (
    <div style={{ overflowX: 'auto', margin: '10px 0 20px' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse', font: '400 15px/1.45 var(--sans)' }}>
        <thead>
          <tr>
            {head.map((h, i) => (
              <th key={i} style={{ padding: '6px 12px', textAlign: 'left', fontWeight: 500, fontSize: 13.5, color: 'var(--ink-3)' }}>
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((c, j) => (
                <td key={j} style={{ ...cell, color: j === 0 ? 'var(--ink)' : undefined, fontWeight: j === 0 ? 500 : undefined }}>
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function Testing() {
  return (
    <>
      <Question>Your new model scores 2 points higher than the old one on the test set. Is it really better, or did it just get a lucky draw of questions?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A test score is an average over a random handful of questions, so it wobbles. Score the same model on two different sets of 1000 questions and you get two different numbers. That
          means a gap between two models can appear even when neither is better.
        </p>
        <p>
          A hypothesis test asks one question: <em>if there were truly no difference, how often would luck alone produce a gap at least this big?</em> The “no difference” assumption is
          called the <strong>null hypothesis</strong>. The answer is a probability called the <strong>p-value</strong>. A small p-value means luck is a poor explanation.
        </p>
        <p>This lesson builds three ideas, one figure each:</p>
        <ul>
          <li>
            <strong>The p-value.</strong> How surprising is your result if nothing is going on?
          </li>
          <li>
            <strong>Power.</strong> If something <em>is</em> going on, how likely is your test to notice?
          </li>
          <li>
            <strong>Multiple comparisons.</strong> What happens when you run many tests and report the one that fired?
          </li>
        </ul>
      </Section>

      <Predict
        prompt={
          <>
            Two labs each find that a new model beats the old one by <span className="c-a">2 points</span> of accuracy. Lab A scored each model on 1000 questions, lab B on 4000. Whose
            result is stronger evidence that the new model is really better?
          </>
        }
        answer={1}
        why="Luck matters less with more questions. With 4 times as many, a typical lucky gap is half as big, so the same 2 points are much harder to explain away as luck."
        options={['Same evidence: the gain is 2 points in both', 'Lab B, with 4000 questions', 'Lab A, with 1000 questions']}
        reveal="In Figure 1, keep the gain at 2.0 and move the sample size from 1000 to 4000. Watch the blue curve pull in around zero while your gain stays where it is."
      />
      <NullFigure no="1" />

      <Section id="math" no="§2" title="The mathematics of one test">
        <p>
          Score each answer 100 if it is right and 0 if it is wrong. A model’s accuracy is its average score, measured in points. Each model answers its own <M>{'\\cb{n}'}</M> fresh
          questions. The observed gain is
        </p>
        <MB>{'\\ca{d} = \\bar x_{\\text{new}} - \\bar x_{\\text{old}}'}</MB>
        <p>
          Read it as “the new model’s average score minus the old model’s”. The bar means “average”. Now suppose the two models are equally good. How much does <M>{'\\ca{d}'}</M> wobble
          around zero?
        </p>
        <p>
          From the central limit theorem lesson, an average of <M>n</M> scores has standard error <M>{'\\sigma/\\sqrt n'}</M>, where <M>{'\\sigma'}</M> (sigma) is the spread of a single
          score. A difference of two independent averages adds their variances:
        </p>
        <MB>{'\\text{SE} = \\sqrt{\\frac{\\sigma^2}{\\cb{n}} + \\frac{\\sigma^2}{\\cb{n}}} = \\sigma\\sqrt{\\frac{2}{\\cb{n}}}'}</MB>
        <p>
          Read: “the standard error of the gain is the single-score spread times the square root of <M>{'2/n'}</M>”. At 80% accuracy a single score has{' '}
          <M>{'\\sigma = 100\\sqrt{0.8 \\times 0.2} = 40'}</M> points. A model a few points better has almost the same spread, so we use 40 for both.
        </p>
        <p>Next, measure the gain in units of its own wobble:</p>
        <MB>{'z = \\frac{\\ca{d}}{\\text{SE}}'}</MB>
        <p>
          Read: “<M>z</M> is how many standard errors the gain sits from zero”. If the null hypothesis is true, <M>z</M> follows the standard bell curve (centre 0, spread 1). The p-value
          is the area of that bell at least as far out as <M>z</M>, on both sides:
        </p>
        <MB>{'\\ca{p} = P\\big(|Z| \\ge |z|\\big) = 2\\,\\big(1 - \\Phi(|z|)\\big)'}</MB>
        <p>
          Read: “the chance that a draw <M>Z</M> from the standard bell lands at least as far from zero as <M>z</M> did”. <M>{'\\Phi(z)'}</M> (capital phi) is the area of the bell to the
          left of <M>z</M>; for example <M>{'\\Phi(1.96) = 0.975'}</M>. Both tails count because the new model could just as easily have come out worse.
        </p>
        <p>
          <strong>The decision rule.</strong> Before looking at the data, choose a false alarm rate <M>{'\\ca{\\alpha}'}</M> (alpha), most often 0.05. Call the result{' '}
          <strong>significant</strong> when <M>{'p < \\alpha'}</M>. That is the same as asking whether the gain clears a cutoff:
        </p>
        <MB>{'p < \\ca{\\alpha} \\quad\\Longleftrightarrow\\quad |d| > \\ce{z_{\\alpha/2}} \\times \\text{SE}, \\qquad \\ce{z_{0.025}} = 1.96'}</MB>
        <p>
          Read: “significant at 0.05 means more than 1.96 standard errors from zero”. <M>{'\\ce{z_{\\alpha/2}}'}</M> is the point on the standard bell with area <M>{'\\alpha/2'}</M> to
          its right. “Significant” only means “hard to explain by luck”. It does not mean large or important.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Lab A sees a gain of <M>{'d = 2'}</M> points with <M>{'n = 1000'}</M> questions per model. Is that significant at <M>{'\\alpha = 0.05'}</M>?
          </p>
          <ol>
            <li>
              Standard error: <M>{'\\text{SE} = 40\\sqrt{2/1000} = 40 \\times 0.0447 = 1.79'}</M> points.
            </li>
            <li>
              Gain in standard errors: <M>{'z = 2/1.79 = 1.12'}</M>.
            </li>
            <li>
              Tail area: <M>{'\\Phi(1.12) = 0.868'}</M>, so <M>{'p = 2(1 - 0.868) = 0.264'}</M>. Not significant. Two equally good models show a gap this big in about 1 of every 4
              experiments.
            </li>
            <li>
              Lab B has <M>{'n = 4000'}</M>: <M>{'\\text{SE} = 40\\sqrt{2/4000} = 0.894'}</M>, <M>{'z = 2.24'}</M>, <M>{'p = 0.025'}</M>. Significant.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            Same gain, four times the data, half the standard error, and the p-value drops tenfold. In Figure 1, set the gain to 2.0 and <M>n</M> to 1000, then to 4000, and read both
            p-values off the red readout.
          </p>
        </Worked>
        <Deeper title="One tail or two?">
          <p style={{ margin: 0 }}>
            Everything here is a <em>two-sided</em> test: a surprise in either direction counts. If you decided in advance that only “better” matters, a <em>one-sided</em> test counts just
            the right tail, which halves the p-value and lowers the cutoff from 1.96 to 1.645 standard errors. Choosing the side after seeing the data quietly doubles your false alarm
            rate, so two-sided is the honest default.
          </p>
        </Deeper>
      </Section>

      <Section id="power" no="§4" title="Power: two ways to be wrong">
        <p>A test gives a yes or no answer about a world you cannot see, so there are four possible outcomes:</p>
        <Table
          head={['', 'test says “not significant”', 'test says “significant”']}
          rows={[
            ['No real effect', 'Correct', <><span className="c-a">False alarm</span>, with rate <M>{'\\alpha'}</M></>],
            ['Real effect', <><span className="c-c">Miss</span>, with rate <M>{'\\beta'}</M></>, <><span className="c-d">Detection</span>, with rate <M>{'1 - \\beta'}</M></>],
          ]}
        />
        <p>
          You set <M>{'\\alpha'}</M> directly. The miss rate <M>{'\\beta'}</M> (beta) is set by the experiment. <strong>Power</strong> is <M>{'1 - \\beta'}</M>: the chance that the test
          notices an effect of a given size when it is really there.
        </p>
        <p>
          Figure 2 shows both worlds at once. The <span className="c-b">blue curve</span> is the gain you would measure with no effect, the <span className="c-d">green curve</span> the
          gain you would measure when the new model is truly better by <M>{'\\cd{\\delta}'}</M> (delta) points. The test fires whenever the measured gain lands beyond a cutoff.
        </p>
        <PowerFigure no="2" />
        <p>
          Lab A’s experiment is worth a look. Set <M>{'\\delta = 2'}</M> and <M>{'n = 1000'}</M>: power is about 20%. Even if the new model really were 2 points better, that test would
          miss it 4 times out of 5. So how many questions are enough?
        </p>
        <Steps
          rows={[
            ['\\text{fire when } d > \\ce{c}, \\quad \\ce{c} = \\ce{z_{\\alpha/2}}\\,\\text{SE}', 'The cutoff from §2. There is a second cutoff at −c, but a real positive gain almost never lands there, so we drop it.'],
            ['d \\sim \\mathcal N(\\cd{\\delta},\\ \\text{SE}^2)', 'With a real gain δ, measured gains form a bell centred on δ instead of 0, with the same standard error.'],
            ['\\text{power} = P(d > \\ce{c}) = \\Phi\\!\\Big(\\dfrac{\\cd{\\delta}}{\\text{SE}} - \\ce{z_{\\alpha/2}}\\Big)', 'The area of that bell above the cutoff: the green shading in Figure 2.'],
            ['\\dfrac{\\cd{\\delta}}{\\text{SE}} = \\ce{z_{\\alpha/2}} + z_{\\text{power}}', 'For a target power, the bracket must equal the z with that much area to its left. For 80% that z is 0.84.'],
            ['\\cb{n} = \\dfrac{2\\sigma^2\\,(\\ce{z_{\\alpha/2}} + z_{\\text{power}})^2}{\\cd{\\delta}^2}', 'Substitute SE = σ√(2/n) and solve for n.'],
            ['\\cb{n} \\approx 15.7\\,\\dfrac{\\sigma^2}{\\cd{\\delta}^2}', 'For α = 0.05 and 80% power: 2 × (1.96 + 0.84)² = 15.7.'],
          ]}
        />
        <p>
          The last line says the sample you need grows with the <em>square</em> of <M>{'\\sigma/\\delta'}</M>. Halve the gain you want to catch and you need four times the data. For a
          2-point gain: <M>{'n \\approx 15.7 \\times 40^2/2^2 = 6280'}</M> questions per model. Press “Jump to 80% power” in Figure 2 to land on it.
        </p>
      </Section>

      <Section id="many" no="§5" title="Many tests at once">
        <p>
          Now suppose you do not run one test but <M>{'\\cb{m}'}</M> of them: 20 metrics, 20 random seeds, 20 prompt variants. Each test alone has false alarm rate{' '}
          <M>{'\\ca{\\alpha}'}</M>. What is the chance that at least one fires when nothing at all is real?
        </p>
        <Steps
          rows={[
            ['P(\\text{one test stays quiet}) = 1 - \\ca{\\alpha}', 'A test with no real effect fires with probability α, so it stays quiet the rest of the time.'],
            ['P(\\text{all } \\cb{m} \\text{ stay quiet}) = (1-\\ca{\\alpha})^{\\cb{m}}', 'The tests are independent, so their probabilities multiply.'],
            ['P(\\text{one or more fire}) = 1 - (1-\\ca{\\alpha})^{\\cb{m}}', '“At least one false alarm” is the opposite of “all stay quiet”.'],
            ['1 - 0.95^{20} = 0.64', 'Twenty tests at 0.05: more likely than not, something lights up.'],
          ]}
        />
        <p>Two standard fixes change the bar each p-value has to clear.</p>
        <p>
          <strong>Bonferroni.</strong> Test each one at <M>{'\\alpha/m'}</M>. The chance of any false alarm is then at most <M>{'m \\times \\alpha/m = \\alpha'}</M>. It is safe, but the
          bar gets so strict that real effects are missed.
        </p>
        <p>
          <strong>Benjamini-Hochberg (BH).</strong> Sort the p-values from smallest to largest and give the <M>k</M>-th smallest its own, rising bar:
        </p>
        <MB>{'p_{(k)} \\le \\frac{k}{\\cb{m}}\\,\\ca{\\alpha}'}</MB>
        <p>
          Read: “the <M>k</M>-th smallest p-value must be at most <M>{'k/m'}</M> of <M>{'\\alpha'}</M>”. Find the largest <M>k</M> that passes, and call that test and every test with a
          smaller p-value a discovery. BH does not promise zero false alarms. When the tests are independent, or tend to move together, it promises that, on average, at most a share <M>{'\\alpha'}</M> of your discoveries are false.
        </p>
        <Worked title="Worked example: three rules, five p-values">
          <p style={{ margin: 0 }}>
            Five tests at <M>{'\\alpha = 0.05'}</M> give these p-values, already sorted.
          </p>
          <Table
            head={['rank k', 'p-value', 'no correction: 0.05', 'Bonferroni: 0.05/5 = 0.01', 'BH bar: k/5 × 0.05']}
            rows={[
              ['1', '0.004', 'pass', 'pass', '0.01, pass'],
              ['2', '0.015', 'pass', 'fail', '0.02, pass'],
              ['3', '0.027', 'pass', 'fail', '0.03, pass'],
              ['4', '0.045', 'pass', 'fail', '0.04, fail'],
              ['5', '0.610', 'fail', 'fail', '0.05, fail'],
            ]}
          />
          <p style={{ margin: 0 }}>
            No correction reports 4 discoveries, Bonferroni 1, and BH 3 (the largest passing rank is <M>{'k = 3'}</M>). BH sits between the two, which is exactly what Figure 3 shows on
            a larger scale.
          </p>
        </Worked>
        <ManyFigure no="3" />
        <p>
          Start with no planted effects and press Run a few times: red squares come and go although nothing is real. Add 200 runs and the white dot settles on the red curve. Then plant
          5 real effects, add 200 runs again, and read the scorecard averages row by row.
        </p>
        <Deeper title="Two different promises">
          <p style={{ margin: 0 }}>
            Bonferroni controls the <em>family-wise error rate</em>: the chance of even one false alarm across all <M>m</M> tests. BH controls the <em>false discovery rate</em>: the
            expected share of discoveries that are false. With 5 tests that must each be right, the first promise fits. With 10 000 candidate features where a follow-up experiment will
            weed out a few duds, the second is the one you want, because Bonferroni’s bar of <M>{'0.05/10\\,000'}</M> would bury almost every real effect.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>A/B tests of models.</strong> Half the users get the old ranking model, half the new one, and you compare click or conversion rates. The sample size is chosen in
            advance with the formula from §4, and the test is read once, at the planned <M>n</M>. Checking every day and stopping at the first <M>{'p < 0.05'}</M> is a hidden form of
            multiple testing.
          </p>
          <p>
            <strong>Benchmark comparisons.</strong> On a 1000-question benchmark near 80% accuracy, the gap between two models has a standard error of about 1.8 points. A paper claiming a
            new state of the art by 0.5 points on such a benchmark has shown nothing yet. Scoring both models on the <em>same</em> questions and testing the per-question differences (a
            paired test) removes much of the noise.
          </p>
          <p>
            <strong>p-hacking across metrics and seeds.</strong> Train with 5 seeds, track 8 metrics, and you have 40 comparisons. By §5 the chance that at least one looks significant by
            luck would be <M>{'1 - 0.95^{40} = 87\\%'}</M> if they were independent. Metrics from the same run overlap, so the real figure is lower, but still far above 5%. Fix the metric before the run, or correct for the number of comparisons.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Screening at scale.</strong> Interpretability and feature-selection work often tests thousands of neurons or features for a link to some behaviour. BH is the usual
            choice there: it keeps the list of hits mostly real without discarding nearly everything.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading p as the probability that the null is true.</strong> The p-value is computed <em>assuming</em> no effect. It is the chance of data this extreme given the
              null, not the chance of the null given the data. Turning one into the other needs Bayes’ rule and a <Term t="prior">prior</Term>.
            </>,
            <>
              <strong>Treating “not significant” as “no effect”.</strong> Lab A’s test had 20% power. A miss was the expected outcome whether or not the model improved. A null result only
              means something when the power was high.
            </>,
            <>
              <strong>Treating “significant” as “important”.</strong> With a million questions per model, a gain of 0.2 points gives <M>{'p = 0.0004'}</M>. The p-value mixes effect size
              with sample size, so always report the gain itself next to it.
            </>,
            <>
              <strong>Running many tests and reporting the winner.</strong> The best of 20 seeds, metrics or subgroups is not one test at 0.05. Count every comparison you looked at and
              correct for all of them.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="zscore"
          prompt={
            <>
              Two models are each scored on <M>{'n = 800'}</M> questions, with <M>{'\\sigma = 40'}</M> points. The new one is 3 points ahead. How many standard errors is that (the value
              of <M>z</M>)?
            </>
          }
          answer={1.5}
          tol={0.01}
          hint="SE = 40 × √(2/800). Then divide the gain by it."
          solution={
            <>
              <M>{'\\text{SE} = 40\\sqrt{2/800} = 40 \\times 0.05 = 2'}</M>, so <M>{'z = 3/2 = 1.5'}</M>. That is short of 1.96, so not significant at 0.05.
            </>
          }
        />
        <NumQ
          id="anyalarm"
          prompt={
            <>
              You compare two identical models on 10 independent metrics, each tested at <M>{'\\alpha = 0.05'}</M>. What is the chance that at least one metric comes out significant? Give
              a decimal.
            </>
          }
          answer={0.401}
          tol={0.02}
          hint="First find the chance that all ten stay quiet: 0.95 multiplied by itself ten times."
          solution={
            <>
              <M>{'1 - 0.95^{10} = 1 - 0.599 = 0.401'}</M>. Set <M>m</M> to 10 in Figure 3 to see the same number.
            </>
          }
        />
        <NumQ
          id="samplesize"
          prompt={
            <>
              Using <M>{'n \\approx 15.7\\,\\sigma^2/\\delta^2'}</M> with <M>{'\\sigma = 40'}</M>, how many questions per model give 80% power to detect a 4-point gain at{' '}
              <M>{'\\alpha = 0.05'}</M>?
            </>
          }
          answer={1570}
          tol={0.01}
          hint="σ²/δ² = 1600/16 = 100."
          solution={
            <>
              <M>{'15.7 \\times 1600/16 = 1570'}</M>. Doubling the gain from 2 to 4 points cut the requirement from 6280 to a quarter of that.
            </>
          }
        />
        <MCQ
          id="pmeaning"
          prompt="A comparison of two models gives p = 0.03. Which statement is correct?"
          choices={[
            { t: 'There is a 3% chance that the models are equally good', why: 'That would be the probability of the null given the data. The p-value goes the other way: it assumes the null and asks about the data.' },
            { t: 'If they were equal, 3% of runs would show such a gap or more', ok: true, why: 'This is the definition: the tail area of the null distribution beyond the observed gap.' },
            { t: 'The new model is 3% better', why: 'The p-value is not an effect size. A tiny gain can have a tiny p-value when n is huge.' },
            { t: '97% of repeat experiments would also be significant', why: 'That is a question about power, which depends on the true effect and the sample size, not on this one p-value.' },
          ]}
        />
        <MCQ
          id="nullresult"
          prompt="An experiment with 20% power to detect a 2-point gain returns p = 0.30. What can you conclude?"
          choices={[
            { t: 'The new model is no better than the old one', why: 'With 20% power the test misses a real 2-point gain 4 times out of 5, so a miss tells you almost nothing.' },
            { t: 'Very little: the test was too weak to tell', ok: true, why: 'An underpowered test usually fails to fire either way. Collect more data, or report an interval for the gain.' },
            { t: 'The new model is worse', why: 'A large p-value is not evidence for the opposite effect. It only says the data are compatible with no difference.' },
          ]}
        />
        <MCQ
          id="whichrule"
          prompt="You screen 1000 candidate features, expect a few dozen real ones, and can afford follow-up on a list in which about 5% are duds. Which rule fits?"
          choices={[
            { t: 'No correction, p < 0.05', why: 'About 950 features have no effect, and 5% of them, roughly 48, would fire by luck. Half the list could be duds.' },
            { t: 'Bonferroni, p < 0.00005', why: 'It guards against even a single false alarm, which is stricter than you need, and it would miss most of the real features.' },
            { t: 'Benjamini-Hochberg at 0.05', ok: true, why: 'BH targets exactly this: keep the expected share of false discoveries at 5% while finding as many real effects as possible.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        A p-value answers “could this be luck?”. It does not say how large the gain plausibly is. The bootstrap does: it puts a range around any number you measure by resampling the
        data you already have, with no bell-curve formula required.
      </Callout>
    </>
  )
}
