import { useMemo } from 'react'
import { aucRank, averagePrecision, calibrationSample, counts, ece, fitTemperature, fprAt, prPoints, rates, reliability, rocPoints, scoreDensity, sig, tprAt, trapz, type CM } from '../math/metrics'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Slider, Toggle } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { Handle, Plot, pathOf, type Scale } from '../ui/Plot'
import { useGlide } from '../ui/motion'
import { M, MB, fmt, tex } from '../ui/Tex'

type St = { t: number; d: number; pi: number; scale: boolean }
const INIT: St = { t: 0.6, d: 2.5, pi: 0.1, scale: false }
type Shared = [St, (v: St | ((p: St) => St)) => void, () => void]
const useShared = () => usePersistent<St>('metrics', INIT) as Shared
const clampT = (t: number) => Math.max(0.01, Math.min(0.99, +t.toFixed(3)))
const pctOf = (v: number) => (isNaN(v) ? 'undefined' : `${fmt(v * 100, 1)}%`)
const LBL = (fill: string, weight = 400) => ({ font: `${weight} 12px var(--sans)`, fill })

function Sliders({ sh }: { sh: Shared }) {
  const [st, set] = sh
  return (
    <>
      <Slider label="t\text{ (threshold)}" value={st.t} min={0.01} max={0.99} step={0.01} color="var(--ca)" onChange={(t) => set((s) => ({ ...s, t }))} />
      <Slider label="d\text{ (separation)}" value={st.d} min={0} max={5} step={0.05} onChange={(d) => set((s) => ({ ...s, d }))} />
      <Slider label="\pi\text{ (share of positives)}" value={st.pi} min={0.01} max={0.5} step={0.01} onChange={(pi) => set((s) => ({ ...s, pi }))} />
    </>
  )
}

/** Area under y = f(x) between a and b, as an SVG path closed along y = 0. */
function areaPath(s: Scale, f: (x: number) => number, a: number, b: number, n = 120) {
  if (b <= a) return ''
  const pts: number[][] = [[a, 0]]
  for (let i = 0; i <= n; i++) {
    const x = a + ((b - a) * i) / n
    pts.push([x, f(x)])
  }
  pts.push([b, 0])
  return pathOf(s, pts) + 'Z'
}

/** Confusion matrix drawn with each cell's square area proportional to its count. */
function MatrixSquares({ c }: { c: CM }) {
  const N = c.tp + c.fp + c.fn + c.tn
  const cells: [string, number, string, number, number, string][] = [
    ['TP', c.tp, 'var(--ce)', 0, 0, 'caught'],
    ['FN', c.fn, 'color-mix(in oklab, var(--ce) 40%, var(--sheet))', 1, 0, 'missed'],
    ['FP', c.fp, 'var(--cb)', 0, 1, 'false alarm'],
    ['TN', c.tn, 'color-mix(in oklab, var(--cb) 40%, var(--sheet))', 1, 1, 'cleared'],
  ]
  const X0 = 116
  const Y0 = 34
  const W = 150
  const H = 96
  return (
    <svg viewBox="0 0 430 236" width="100%" style={{ maxWidth: 460, display: 'block', margin: '6px auto 0' }} role="img" aria-label={`Confusion matrix: TP ${c.tp}, FN ${c.fn}, FP ${c.fp}, TN ${c.tn}`}>
      <text x={X0 + W / 2} y={20} textAnchor="middle" style={LBL('var(--ink-2)')}>predicted positive</text>
      <text x={X0 + W * 1.5} y={20} textAnchor="middle" style={LBL('var(--ink-2)')}>predicted negative</text>
      <text x={X0 - 10} y={Y0 + H / 2 + 4} textAnchor="end" style={LBL('var(--ce)', 600)}>actual positive</text>
      <text x={X0 - 10} y={Y0 + H * 1.5 + 4} textAnchor="end" style={LBL('var(--cb)', 600)}>actual negative</text>
      {cells.map(([name, v, col, j, i, note]) => {
        const side = Math.max(2, 84 * Math.sqrt(v / N))
        const cx = X0 + j * W + W / 2
        const cy = Y0 + i * H + H / 2
        return (
          <g key={name}>
            <rect x={X0 + j * W} y={Y0 + i * H} width={W} height={H} fill="none" stroke="var(--rule)" />
            <rect x={cx - 34 - side / 2} y={cy - side / 2} width={side} height={side} fill={col} rx={2} style={{ transition: 'all 220ms var(--ease)' }} />
            <text x={cx + 8} y={cy - 2} style={{ font: '600 15px var(--mono)', fill: 'var(--ink)' }}>{v}</text>
            <text x={cx + 8} y={cy + 15} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
              {name} · {note}
            </text>
          </g>
        )
      })}
    </svg>
  )
}

/* ---------- Main figure: score distributions, a threshold, and the four counts ---------- */
export function ThresholdFigure({ no, sh }: { no?: string; sh: Shared }) {
  const [st, set, reset] = sh
  const { t, d, pi } = st
  const c = counts(t, d, pi)
  const r = rates(c)
  // To scale: each hump's area is its class's share of the population. Otherwise each hump fills its half.
  let mp = 0
  let mn = 0
  for (let i = 1; i < 400; i++) (mp = Math.max(mp, scoreDensity(i / 400, d / 2))), (mn = Math.max(mn, scoreDensity(i / 400, -d / 2)))
  const kp = st.scale ? pi : 1 / mp
  const kn = st.scale ? 1 - pi : 1 / mn
  const fp = (s: number) => kp * scoreDensity(s, d / 2)
  const fn = (s: number) => -kn * scoreDensity(s, -d / 2)
  const H = 1.2 * Math.max(kp * mp, kn * mn)
  const base = 1 - pi
  return (
    <Figure
      no={no}
      title="Scores, a threshold, and the four kinds of outcome"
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
                `\\begin{aligned}\\text{precision} &= \\tfrac{\\ce{${c.tp}}}{\\ce{${c.tp}} + \\cb{${c.fp}}} = \\cd{${isNaN(r.precision) ? '\\text{undef.}' : fmt(r.precision, 3)}}\\\\ \\text{recall} &= \\tfrac{\\ce{${c.tp}}}{\\ce{${c.tp}} + ${c.fn}} = \\cd{${fmt(r.recall, 3)}}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Sliders sh={sh} />
          <Readout
            rows={[
              ['Accuracy', pctOf(r.accuracy)],
              ['F1 score', fmt(r.f1, 3)],
              ['False positive rate', pctOf(r.fpr)],
              ['Always say “negative”', pctOf(base)],
            ]}
          />
          {r.accuracy < base && <span className="badge warn">Accuracy is below the do-nothing baseline</span>}
        </>
      }
      foot={
        <Toggle checked={st.scale} onChange={(scale) => set((o) => ({ ...o, scale }))}>
          Areas to scale (each hump sized by its class's share of the 1000 cases)
        </Toggle>
      }
    >
      <Plot dom={[0, 1, -H, H]} aspect={2.1} maxH={320} axes={false} grid={false} label="Score distributions of positives (above) and negatives (below) with a threshold">
        {(s) => (
          <>
            <path d={areaPath(s, fp, 0, t)} fill="var(--ce)" fillOpacity={0.22} />
            <path d={areaPath(s, fp, t, 1)} fill="var(--ce)" fillOpacity={0.75} />
            <path d={areaPath(s, fn, 0, t)} fill="var(--cb)" fillOpacity={0.22} />
            <path d={areaPath(s, fn, t, 1)} fill="var(--cb)" fillOpacity={0.75} />
            <path d={areaPath(s, fp, 0, 1, 240)} fill="none" stroke="var(--ce)" strokeWidth={1.2} />
            <path d={areaPath(s, fn, 0, 1, 240)} fill="none" stroke="var(--cb)" strokeWidth={1.2} />
            <line x1={s.x(0)} x2={s.x(1)} y1={s.y(0)} y2={s.y(0)} stroke="var(--ink-3)" />
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <g key={v}>
                <line x1={s.x(v)} x2={s.x(v)} y1={s.y(0) - 3} y2={s.y(0) + 3} stroke="var(--ink-3)" />
                <text x={s.x(v) + (v === 0 ? 4 : v === 1 ? -4 : 0)} y={s.y(0) + 15} textAnchor={v === 0 ? 'start' : v === 1 ? 'end' : 'middle'} style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
                  {v}
                </text>
              </g>
            ))}
            <line x1={s.x(t)} x2={s.x(t)} y1={s.y(H)} y2={s.y(-H)} stroke="var(--ca)" strokeWidth={1.6} />
            <text x={s.x(t) + 6} y={s.y(-H) - 8} style={LBL('var(--ca)', 600)}>
              t = {fmt(t, 2)}
            </text>
            <text x={s.x(0) + 6} y={s.y(H) + 16} style={LBL('var(--ce)', 600)}>
              actual positives ({c.tp + c.fn})
            </text>
            <text x={s.x(0) + 6} y={s.y(H) + 32} style={LBL('var(--ink-2)')}>
              FN {c.fn}: missed
            </text>
            <text x={s.x(1) - 6} y={s.y(H) + 16} textAnchor="end" style={LBL('var(--ink)', 600)}>
              TP {c.tp}: caught
            </text>
            <text x={s.x(0) + 6} y={s.y(-H) - 24} style={LBL('var(--cb)', 600)}>
              actual negatives ({c.fp + c.tn})
            </text>
            <text x={s.x(0) + 6} y={s.y(-H) - 8} style={LBL('var(--ink-2)')}>
              TN {c.tn}: cleared
            </text>
            <text x={s.x(1) - 6} y={s.y(-H) - 8} textAnchor="end" style={LBL('var(--ink)', 600)}>
              FP {c.fp}: false alarms
            </text>
            <Handle s={s} x={t} y={0} color="var(--ca)" shape="diamond" label="Threshold" onMove={(x) => set((o) => ({ ...o, t: clampT(x) }))} />
          </>
        )}
      </Plot>
      <MatrixSquares c={c} />
    </Figure>
  )
}

/* ---------- ROC and precision-recall curves, sharing the same threshold ---------- */
export function CurvesFigure({ no, sh }: { no?: string; sh: Shared }) {
  const [st, set] = sh
  const { t, d, pi } = st
  const roc = useMemo(() => rocPoints(d), [d])
  const pr = useMemo(() => prPoints(d, pi), [d, pi])
  const auc = trapz(roc)
  const ap = averagePrecision(pr)
  const tpr = tprAt(t, d)
  const fpr = fprAt(t, d)
  const prec = pi * tpr + (1 - pi) * fpr > 0 ? (pi * tpr) / (pi * tpr + (1 - pi) * fpr) : NaN
  const nearest = (pts: number[][], x: number, y: number) => {
    let bi = 1
    for (let i = 1; i < pts.length; i++) if (pts[i].length > 2 && (pts[i][0] - x) ** 2 + (pts[i][1] - y) ** 2 < (pts[bi][0] - x) ** 2 + (pts[bi][1] - y) ** 2) bi = i
    return clampT(pts[bi][2] ?? t)
  }
  return (
    <Figure
      no={no}
      title="Every threshold at once: the ROC and precision-recall curves"
      side={
        <>
          <Sliders sh={sh} />
          <Readout
            rows={[
              ['ROC AUC', fmt(auc, 3)],
              ['Average precision (PR area)', fmt(ap, 3)],
              ['TPR (recall) at t', fmt(tpr, 3)],
              ['FPR at t', fmt(fpr, 3)],
              ['Precision at t', isNaN(prec) ? 'undefined' : fmt(prec, 3)],
            ]}
          />
          <div className="hint">
            Drag either <span className="c-a">red dot</span> along its curve: it is the same threshold as in Figure 1. Now move <M>{'\\pi'}</M>: the ROC curve does not budge, the PR curve
            sinks.
          </div>
        </>
      }
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 10 }}>
        <Plot dom={[0, 1, 0, 1]} equal maxH={320} label="ROC curve: true positive rate against false positive rate" xlabel="FPR" ylabel="TPR">
          {(s) => (
            <>
              <path d={pathOf(s, [...roc, [1, 0], [0, 0]])} fill="var(--cd)" fillOpacity={0.12} />
              <line x1={s.x(0)} y1={s.y(0)} x2={s.x(1)} y2={s.y(1)} stroke="var(--ink-4)" strokeDasharray="4 4" />
              <text x={s.x(0.62)} y={s.y(0.55)} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }} transform={`rotate(-45 ${s.x(0.62)} ${s.y(0.55)})`}>
                chance
              </text>
              <path d={pathOf(s, roc)} fill="none" stroke="var(--cd)" strokeWidth={2.2} />
              <text x={s.x(0.5)} y={s.y(0.18)} style={LBL('var(--cd)', 600)}>
                AUC = {fmt(auc, 3)}
              </text>
              <Handle s={s} x={fpr} y={tpr} color="var(--ca)" label="Threshold on the ROC curve" onMove={(x, y) => set((o) => ({ ...o, t: nearest(roc, x, y) }))} />
            </>
          )}
        </Plot>
        <Plot dom={[0, 1, 0, 1]} equal maxH={320} label="Precision-recall curve" xlabel="recall" ylabel="precision">
          {(s) => (
            <>
              <line x1={s.x(0)} x2={s.x(1)} y1={s.y(pi)} y2={s.y(pi)} stroke="var(--ink-4)" strokeDasharray="4 4" />
              <text x={s.x(0.98)} y={s.y(pi) - 6} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
                chance = π = {fmt(pi, 2)}
              </text>
              <path d={pathOf(s, pr)} fill="none" stroke="var(--cd)" strokeWidth={2.2} />
              <text x={s.x(0.06)} y={s.y(0.08)} style={LBL('var(--cd)', 600)}>
                AP = {fmt(ap, 3)}
              </text>
              {!isNaN(prec) && <Handle s={s} x={tpr} y={prec} color="var(--ca)" label="Threshold on the precision-recall curve" onMove={(x, y) => set((o) => ({ ...o, t: nearest(pr, x, y) }))} />}
            </>
          )}
        </Plot>
      </div>
    </Figure>
  )
}

/* ---------- Calibration: reliability diagram and temperature scaling ---------- */
export function CalibrationFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('metrics-cal', { k: 2.2, T: 1 })
  const sample = useMemo(() => calibrationSample(6000, 7), [])
  const l = useMemo(() => sample.z.map((v) => st.k * v), [sample, st.k])
  const Tfit = useMemo(() => fitTemperature(l, sample.y), [l, sample])
  const auc = useMemo(() => aucRank(sample.z.filter((_, i) => sample.y[i]), sample.z.filter((_, i) => !sample.y[i])), [sample])
  const acc = useMemo(() => sample.z.filter((v, i) => (v > 0 ? 1 : 0) === sample.y[i]).length / sample.z.length, [sample])
  const [T] = useGlide([st.T], 0.05, 700)
  const bins = reliability(l.map((v) => sig(v / T)), sample.y, 10)
  const e = ece(bins)
  const nmax = Math.max(...bins.map((b) => b.n))
  return (
    <Figure
      no={no}
      title="Reliability diagram: does “70% sure” come true 70% of the time?"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\text{ECE} = \\sum_b \\tfrac{n_b}{n}\\,\\big|\\cb{\\text{acc}_b} - \\text{conf}_b\\big| = \\cd{${fmt(e, 3)}}`, true) }} />
          <Slider label="k\text{ (over-confidence)}" value={st.k} min={0.5} max={3} step={0.05} onChange={(k) => set((s) => ({ ...s, k }))} />
          <Slider label="T\text{ (temperature)}" value={st.T} min={0.5} max={4} step={0.01} color="var(--ca)" onChange={(T) => set((s) => ({ ...s, T }))} />
          <button className="btn primary" style={{ margin: '2px 0 10px' }} onClick={() => set((s) => ({ ...s, T: +Tfit.toFixed(2) }))}>
            <Icon name="target" size={13} /> Fit T to the data
          </button>
          <Readout
            rows={[
              ['Fitted temperature', fmt(Tfit, 2)],
              ['Accuracy at 0.5', `${pctOf(acc)} (never changes)`],
              ['AUC', `${fmt(auc, 3)} (never changes)`],
            ]}
          />
          <div className="hint">
            The model's logit is <M>k</M> times the true one, so <M>{'k > 1'}</M> means over-confident. Dividing logits by <M>T</M> undoes it. Rescaling never reorders scores, so accuracy and AUC
            stay put while calibration changes.
          </div>
        </>
      }
    >
      <Plot dom={[0, 1, 0, 1]} equal maxH={380} label="Reliability diagram" xlabel="predicted probability" ylabel="observed frequency">
        {(s) => (
          <>
            <line x1={s.x(0)} y1={s.y(0)} x2={s.x(1)} y2={s.y(1)} stroke="var(--ink-3)" strokeDasharray="4 4" />
            <text x={s.x(0.08)} y={s.y(0.16)} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }} transform={`rotate(-45 ${s.x(0.08)} ${s.y(0.16)})`}>
              perfectly calibrated
            </text>
            {bins.map((b, i) =>
              b.n ? (
                <g key={i}>
                  <rect x={s.x(b.lo + 0.012)} width={s.x(b.hi - 0.012) - s.x(b.lo + 0.012)} y={s.y(b.acc)} height={s.y(0) - s.y(b.acc)} fill="var(--cb)" fillOpacity={0.35} />
                  <rect x={s.x(b.lo + 0.012)} width={s.x(b.hi - 0.012) - s.x(b.lo + 0.012)} y={s.y(Math.max(b.acc, b.conf))} height={Math.abs(s.y(b.acc) - s.y(b.conf))} fill="var(--cc)" fillOpacity={0.45} />
                  <line x1={s.x(b.lo + 0.012)} x2={s.x(b.hi - 0.012)} y1={s.y(b.conf)} y2={s.y(b.conf)} stroke="var(--ink)" strokeWidth={1.6} />
                </g>
              ) : null,
            )}
            <text x={s.x(0.97)} y={s.y(0.06)} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ink-2)' }}>
              bar: how often it happened · line: what the model claimed · gold: the gap
            </text>
          </>
        )}
      </Plot>
      <svg viewBox="0 0 400 54" width="100%" style={{ maxWidth: 420, display: 'block', margin: '4px auto 0' }} role="img" aria-label="Number of predictions in each probability bin">
        {bins.map((b, i) => (
          <rect key={i} x={10 + i * 38} width={32} y={40 - (34 * b.n) / nmax} height={(34 * b.n) / nmax} fill="var(--ink-4)" rx={1.5} />
        ))}
        <text x={200} y={52} textAnchor="middle" style={{ font: '10.5px var(--sans)', fill: 'var(--ink-3)' }}>
          how many predictions land in each bin
        </text>
      </svg>
    </Figure>
  )
}

function SharedLab() {
  const sh = useShared()
  return (
    <>
      <ThresholdFigure sh={sh} />
      <CurvesFigure sh={sh} />
      <CalibrationFigure />
    </>
  )
}
export const Lab = () => <SharedLab />

export default function Metrics() {
  const sh = useShared()
  return (
    <>
      <Question>A fraud model is right 95% of the time. Is it any good? And when it says “90% sure”, should you believe the 90?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A classifier does not output yes or no. It outputs a <em>score</em> between 0 and 1, and we pick a <span className="c-a">threshold</span> <M>t</M>: scores at or above it are
          flagged positive. Real positives (<span className="c-e">violet</span>) tend to score high and negatives (<span className="c-b">blue</span>) low, but the two piles overlap.
        </p>
        <p>
          Wherever the threshold sits, it cuts each pile in two, giving four outcomes: positives caught (true positives, TP) and missed (false negatives, FN), negatives wrongly flagged (false
          positives, FP) and correctly cleared (true negatives, TN). Sliding the threshold trades false alarms for misses. No single number can describe that trade, which is why there are
          so many metrics.
        </p>
      </Section>

      <Predict
        prompt="In Figure 1, keep the threshold where it is and drag π (the share of positives) from 10% down to 2%. Which number stays high and hides the trouble?"
        answer={0}
        options={['Accuracy', 'Precision', 'Recall']}
        reveal="Accuracy stays near 95%, yet it is now below the 98% you would get by always saying “negative”. Precision collapses from 65% to 25%: the false alarms from the huge negative pile swamp the few real positives. Recall does not move at all, because it only looks at actual positives. Switch on “Areas to scale” to see it: the solid blue false-alarm area dwarfs the solid violet caught area."
      />
      <ThresholdFigure no="1" sh={sh} />

      <Section id="math" no="§2" title="The mathematics">
        <p>Each metric divides one part of the confusion matrix by another. Read the denominators: they say which group the metric is about.</p>
        <MB>{'\\text{accuracy} = \\frac{TP + TN}{N}, \\qquad \\text{precision} = \\frac{TP}{TP + FP}, \\qquad \\text{recall} = \\frac{TP}{TP + FN}, \\qquad \\text{FPR} = \\frac{FP}{FP + TN}'}</MB>
        <ul>
          <li>
            <strong>Accuracy</strong>: the fraction of all <M>N</M> cases that are right. Dominated by whichever class is bigger.
          </li>
          <li>
            <strong>Precision</strong>: of the cases we flagged, how many were real? (Of the alarms, how many were fires.)
          </li>
          <li>
            <strong>Recall</strong>, also called the true positive rate (TPR) or sensitivity: of the real positives, how many did we catch?
          </li>
          <li>
            <strong>False positive rate</strong>: of the real negatives, how many did we wrongly flag?
          </li>
        </ul>
        <p>Precision and recall pull against each other as the threshold moves. The <M>{'F_1'}</M> score combines them with a harmonic mean:</p>
        <MB>{'F_1 = \\frac{2\\cdot\\text{precision}\\cdot\\text{recall}}{\\text{precision} + \\text{recall}}'}</MB>
        <p>
          In words: twice the product over the sum. Unlike the ordinary average, it is dragged toward the smaller of the two, so a model with precision 1.0 and recall 0.01 scores 0.02, not 0.5.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Figure 1's starting position: 1000 cases, <M>{'\\pi = 10\\%'}</M> positive, separation <M>{'d = 2.5'}</M>, threshold <M>{'t = 0.6'}</M>. The model catches 80 of the 100 positives and
            wrongly flags 44 of the 900 negatives.
          </p>
          <ol>
            <li>
              Confusion matrix: <M>{'TP = 80,\\ FN = 20,\\ FP = 44,\\ TN = 856'}</M>.
            </li>
            <li>
              Precision <M>{'= 80/(80+44) = 0.645'}</M>; recall <M>{'= 80/(80+20) = 0.800'}</M>.
            </li>
            <li>
              <M>{'F_1 = 2(0.645)(0.8)/(0.645+0.8) = 0.714'}</M>.
            </li>
            <li>
              Accuracy <M>{'= (80 + 856)/1000 = 93.6\\%'}</M>, against <M>{'900/1000 = 90\\%'}</M> for a model that always says “negative”.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Press Reset on Figure 1 and check every number against the live equation, the readout and the matrix.</p>
        </Worked>
      </Section>

      <Section id="curves" no="§4" title="ROC and precision-recall curves">
        <p>
          Instead of judging one threshold, sweep all of them. Each threshold gives one point (FPR, TPR); joining them traces the <strong>ROC curve</strong> (receiver operating characteristic). A
          useless model that scores at random sits on the diagonal. A perfect one hugs the top-left corner. The area under it, <strong>AUC</strong>, summarizes the whole curve in one number.
        </p>
        <CurvesFigure no="2" sh={sh} />
        <p>AUC has a clean meaning, derived below. Write <M>{'f_-'}</M> for the density of negative scores and <M>{'s_+, s_-'}</M> for the scores of a random positive and a random negative.</p>
        <Steps
          rows={[
            ['\\text{AUC} = \\int_0^1 \\text{TPR}\\; d\\,\\text{FPR}', 'The area under the curve, adding thin vertical strips as FPR grows from 0 to 1.'],
            ['d\\,\\text{FPR} = f_-(t)\\,dt', 'Lowering the threshold by dt newly flags the negatives whose scores lie in that sliver: density times width.'],
            ['\\text{TPR}(t) = P(s_+ \\ge t)', 'By definition, the fraction of positives at or above the threshold.'],
            ['\\text{AUC} = \\int P(s_+ \\ge t)\\, f_-(t)\\, dt = P(s_+ > s_-)', 'Averaging over where a random negative lands: the chance a random positive outranks it.'],
          ]}
        />
        <p>
          So an AUC of 0.96 means: pick one positive and one negative at random, and 96% of the time the positive gets the higher score. In Figure 2's model the logits differ by a Normal
          amount with mean <M>d</M> and variance 2, so <M>{'\\text{AUC} = \\Phi(d/\\sqrt2)'}</M>, where <M>{'\\Phi'}</M> is the standard normal cumulative probability. Lemma's tests check the area
          against this formula.
        </p>
        <p>
          The <strong>precision-recall curve</strong> plots precision against recall over the same thresholds. Its baseline is <M>{'\\pi'}</M>, the precision of flagging everyone. Because
          precision mixes the two classes, it reacts to imbalance; TPR and FPR are each computed within one class, so the ROC curve cannot. When positives are rare and false alarms are costly,
          the PR curve tells the truth that the ROC curve politely hides.
        </p>
      </Section>

      <Section id="calibration" no="§5" title="Calibration">
        <p>
          Ranking well is not the same as meaning what you say. A model is <strong>calibrated</strong> if, among all cases where it says 0.7, about 70% are actually positive. To check, group
          predictions into bins (0 to 0.1, 0.1 to 0.2, …) and plot each bin's observed frequency against its average prediction. That is a <em>reliability diagram</em>; a calibrated model
          lies on the diagonal.
        </p>
        <CalibrationFigure no="3" />
        <p>
          The expected calibration error (ECE) in the live box weights each bin's gap by how many predictions fall into it. Modern neural networks are often over-confident like the
          default here. The standard fix is <strong>temperature scaling</strong>: divide every logit by one number <M>T</M>, fitted on held-out data by minimizing cross-entropy. It is the same
          temperature as in softmax.
        </p>
        <Deeper title="Why accuracy and AUC ignore calibration">
          <p>
            Dividing logits by <M>{'T > 0'}</M> keeps their order and their signs. Every pair stays ranked the same way, so AUC is unchanged; every logit stays on the same side of 0, so the
            decisions at threshold 0.5 are unchanged. Calibration is a separate property: you must measure it separately.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Medical screening and fraud detection</strong> report recall (sensitivity) and precision at an operating threshold chosen for the cost of each mistake, not accuracy.
          </p>
          <p>
            <strong>Model comparison</strong> uses threshold-free summaries: ROC AUC when classes are balanced, average precision when positives are rare (object detection's mAP is mean average
            precision).
          </p>
          <p style={{ margin: 0 }}>
            <strong>Probabilities that feed decisions</strong>, such as risk scores or a language model's confidence, need calibration checks. scikit-learn's <code>CalibratedClassifierCV</code> and
            temperature scaling for networks are the usual tools.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reporting accuracy on imbalanced data.</strong> With 2% positives, 98% accuracy is free. Always compare with the always-negative baseline, or use precision and recall.
            </>,
            <>
              <strong>Treating 0.5 as the threshold.</strong> It is a choice. Pick it from the costs of false alarms and misses, on validation data.
            </>,
            <>
              <strong>Mixing up precision and recall.</strong> Precision divides by what you <em>flagged</em>; recall divides by what was <em>really there</em>.
            </>,
            <>
              <strong>Reading a high AUC as calibrated probabilities.</strong> AUC only measures ranking. In Figure 3 the AUC never moves while the ECE swings widely.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="f1"
          prompt={<>A model has <M>{'TP = 40'}</M>, <M>{'FP = 10'}</M>, <M>{'FN = 20'}</M>. What is its <M>{'F_1'}</M> score? Give three decimals.</>}
          answer={0.7273}
          tol={0.003}
          hint="Precision = 40/50, recall = 40/60. Then 2PR/(P + R)."
          solution={<M>{'P = 0.8,\\ R = 0.667,\\ F_1 = \\frac{2(0.8)(0.667)}{1.467} \\approx 0.727'}</M>}
        />
        <NumQ
          id="base"
          prompt={<>1000 people, 1% have a disease. A test has recall 0.9 and false positive rate 0.05. What fraction of positive tests are real cases (the precision)? Give three decimals.</>}
          answer={0.1538}
          tol={0.01}
          hint="Positives: 10, of which 9 are caught. Negatives: 990, of which 5% are flagged."
          solution={<M>{'TP = 9,\\ FP = 0.05\\cdot990 = 49.5,\\ \\text{precision} = 9/58.5 \\approx 0.154'}</M>}
        />
        <MCQ
          id="imb"
          prompt="Positives go from 50% of the data to 2%; the model's scores for each class are unchanged. What happens to the curves?"
          choices={[
            { t: 'Both curves drop', why: 'TPR and FPR are each computed inside one class, so the ROC curve cannot change.' },
            { t: 'The ROC curve is unchanged; the PR curve drops', ok: true, why: 'Precision = TP/(TP + FP) mixes the classes. With 49 negatives per positive, FP grows relative to TP at every threshold.' },
            { t: 'The ROC curve drops; the PR curve is unchanged', why: 'It is the other way round: precision depends on the class balance.' },
          ]}
        />
        <MCQ
          id="temp"
          prompt="You apply temperature scaling with T = 2 to an over-confident model. Which of these changes?"
          choices={[
            { t: 'Accuracy at threshold 0.5', why: 'Halving a logit never changes its sign, so every decision at 0.5 stays the same.' },
            { t: 'ROC AUC', why: 'Dividing by T keeps the order of all scores, and AUC only depends on that order.' },
            { t: 'The calibration (ECE)', ok: true, why: 'Probabilities move toward 0.5, closing the gap between claimed and observed frequencies when the model was over-confident.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        These tools evaluate any classifier. The backpropagation lesson opens up the most flexible one: a neural network, and the backpropagation algorithm that trains it.
      </Callout>
    </>
  )
}
