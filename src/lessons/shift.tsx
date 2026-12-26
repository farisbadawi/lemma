import { useId, useMemo } from 'react'
import { normalPdf } from '../math/prob'
import {
  N_TRAIN, TRAIN, avgSqError, calibrationGap, classRates, effectiveSize, fitLineW, importanceWeights, lineAt, massOutside, mixCounts,
  mixRates, mixtureError, priorCorrect, sampleTraining, scoreAt, truth, weightShares, type Gauss, type Line,
} from '../math/shift'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Slider, Toggle } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath, pathOf, type Scale } from '../ui/Plot'
import { useGlide } from '../ui/motion'
import { M, MB, fmt, tex } from '../ui/Tex'

/* ---------- Shared state and small helpers ---------- */
// Figures 1 and 3 share one scene: the same training sample and the same deployment density.
type Cov = { m: number; s: number; seed: number }
const COV: Cov = { m: 6, s: 0.8, seed: 12 }
type CovShared = [Cov, (v: Cov | ((p: Cov) => Cov)) => void, () => void]
const useCov = () => usePersistent<Cov>('shift-cov', COV) as CovShared

const YD: [number, number] = [-2.5, 13.5]
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v))
const pdf = (x: number, g: Gauss) => normalPdf(x, g.mu, g.sigma)
const pct = (v: number, d = 1) => (isNaN(v) ? 'undefined' : `${fmt(v * 100, d)}%`)
const pctTex = (v: number, d = 1) => `${fmt(v * 100, d)}\\%`
/** An average squared error, with one more digit when it is small. */
const err = (v: number) => fmt(v, v < 0.1 ? 3 : 2)
/** A small positive number as TeX, switching to powers of ten when it gets tiny. */
function small(v: number) {
  if (v >= 0.1) return v.toFixed(2)
  if (v >= 0.001) return v.toFixed(3)
  const [a, b] = v.toExponential(0).split('e')
  return `${a}\\times 10^{${+b}}`
}
const lineTex = (l: Line) => `y = ${fmt(l.slope, 2)}\\,x ${l.intercept < 0 ? '-' : '+'} ${fmt(Math.abs(l.intercept), 2)}`
const LBL = (fill: string, weight = 400, size = 12) => ({ font: `${weight} ${size}px var(--sans)`, fill })

/** Area under y = f(x) between a and b, as an SVG path closed along y = 0. */
function areaPath(s: Scale, f: (x: number) => number, a: number, b: number, n = 160) {
  if (b <= a) return ''
  const pts: number[][] = [[a, 0]]
  for (let i = 0; i <= n; i++) {
    const x = a + ((b - a) * i) / n
    pts.push([x, f(x)])
  }
  pts.push([b, 0])
  return pathOf(s, pts) + 'Z'
}

// 24 further training samples, used in Figure 3 to show how much a reweighted fit depends on the luck of the draw.
const OTHERS = Array.from({ length: 24 }, (_, k) => sampleTraining(N_TRAIN, 1000 + k))

/** Everything Figures 1 and 3 compute from the shared scene. */
function useModel(st: Cov) {
  const data = useMemo(() => sampleTraining(N_TRAIN, st.seed), [st.seed])
  return useMemo(() => {
    const deploy: Gauss = { mu: st.m, sigma: st.s }
    const plain = fitLineW(data.x, data.y)
    const w = importanceWeights(data.x, deploy, TRAIN)
    const refit = fitLineW(data.x, data.y, w)
    const shares = weightShares(w)
    let top = 0
    shares.forEach((v, i) => {
      if (v > shares[top]) top = i
    })
    const lo = Math.min(...data.x)
    const hi = Math.max(...data.x)
    const others = OTHERS.map((d) => fitLineW(d.x, d.y, importanceWeights(d.x, deploy, TRAIN)))
    const otherErr = others.map((l) => avgSqError(l, deploy)).sort((a, b) => a - b)
    return {
      data, deploy, plain, refit, shares, top, lo, hi, others, otherErr,
      ess: effectiveSize(w),
      errTrain: avgSqError(plain, TRAIN),
      errPlain: avgSqError(plain, deploy),
      errRefit: avgSqError(refit, deploy),
      outside: massOutside(deploy, lo, hi),
    }
  }, [data, st.m, st.s])
}
type Model = ReturnType<typeof useModel>

function CovSliders({ sh, hints }: { sh: CovShared; hints?: boolean }) {
  const [st, set] = sh
  return (
    <>
      <Slider label="\text{deployment centre}" hint={hints ? 'Where the deployment inputs are centred. Training is centred at 4.' : undefined} value={st.m} min={1} max={9} step={0.05} color="var(--ca)" onChange={(m) => set((o) => ({ ...o, m }))} />
      <Slider label="\text{deployment width}" hint={hints ? 'How spread out they are. Training has width 1.3.' : undefined} value={st.s} min={0.5} max={2.2} step={0.05} color="var(--ca)" onChange={(s) => set((o) => ({ ...o, s }))} />
    </>
  )
}

type LegendRow = { mark: 'line' | 'dash' | 'thin' | 'dot' | 'stick' | 'hatch'; color: string; text: string }
/** What each mark means, as a wrapping row above the plot so it can never cover the data. */
function Legend({ rows }: { rows: LegendRow[] }) {
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '3px 18px', padding: '0 6px 10px 38px', font: '12px/1.5 var(--sans)', color: 'var(--ink-2)' }}>
      {rows.map((r, i) => (
        <span key={i} style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
          <svg width={20} height={12} viewBox="0 0 20 12" aria-hidden="true" style={{ flex: 'none' }}>
            {(r.mark === 'line' || r.mark === 'dash' || r.mark === 'thin') && (
              <line x1={1} x2={19} y1={6} y2={6} stroke={r.color} strokeWidth={r.mark === 'thin' ? 1.2 : 2.4} strokeOpacity={r.mark === 'thin' ? 0.6 : 1} strokeDasharray={r.mark === 'dash' ? '5 4' : undefined} />
            )}
            {r.mark === 'dot' && <circle cx={10} cy={6} r={3.8} fill={r.color} />}
            {r.mark === 'stick' && [5, 10, 15].map((x) => <line key={x} x1={x} x2={x} y1={1} y2={11} stroke={r.color} strokeWidth={2.4} />)}
            {r.mark === 'hatch' && (
              <>
                <rect x={3} y={0.5} width={14} height={11} fill="none" stroke={r.color} strokeWidth={0.8} />
                {[0, 5, 10].map((x) => (
                  <line key={x} x1={x + 3} y1={11.5} x2={x + 10} y2={0.5} stroke={r.color} strokeWidth={1} />
                ))}
              </>
            )}
          </svg>
          {r.text}
        </span>
      ))}
    </div>
  )
}

/* ---------- The scene of Figures 1 and 3: true curve, training dots, fitted line, and the two input densities ---------- */
function CovStage({ sh, md, weights, on }: { sh: CovShared; md: Model; weights?: boolean; on?: boolean }) {
  const [st, set] = sh
  const { data, deploy, plain, refit, shares, top, lo, hi } = md
  const hatch = 'h' + useId().replace(/:/g, '')
  const reweighted = !!(weights && on)
  const active = reweighted ? refit : plain
  const [gs, gi] = useGlide([active.slope, active.intercept], 0.2, 520)
  const shown: Line = { slope: gs, intercept: gi }
  const peak = pdf(deploy.mu, deploy)
  const wx = st.m + st.s > 9.7 ? st.m - st.s : st.m + st.s
  const xh = data.x[top]
  const rows: LegendRow[] = weights
    ? [
        { mark: 'line', color: 'var(--ink)', text: 'true curve (never moves)' },
        { mark: 'dot', color: 'var(--cb)', text: reweighted ? 'training example, sized by its weight' : 'training example' },
        { mark: reweighted ? 'dash' : 'line', color: 'var(--cd)', text: 'plain fit: every example counts once' },
        ...(reweighted
          ? ([
              { mark: 'line', color: 'var(--cc)', text: 'reweighted fit' },
              { mark: 'thin', color: 'var(--cc)', text: 'same refit on 24 other samples' },
            ] as LegendRow[])
          : []),
        { mark: 'hatch', color: 'var(--ink-3)', text: 'no training examples here' },
      ]
    : [
        { mark: 'line', color: 'var(--ink)', text: 'true curve (never moves)' },
        { mark: 'dot', color: 'var(--cb)', text: 'training example' },
        { mark: 'line', color: 'var(--cd)', text: 'line fitted to the training examples' },
        { mark: 'stick', color: 'var(--ca)', text: 'its gap where deployment inputs fall' },
      ]
  return (
    <>
      <Legend rows={rows} />
      <Plot dom={[0, 10, YD[0], YD[1]]} aspect={1.15} maxH={420} xlabel="input x" ylabel="output y" label="True curve, training examples and the fitted line">
        {(s) => (
          <>
            <defs>
              <pattern id={hatch} width={7} height={7} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <line x1={0} y1={0} x2={0} y2={7} stroke="var(--ink-3)" strokeWidth={1.2} strokeOpacity={0.55} />
              </pattern>
            </defs>
            {weights &&
              [
                [0, lo],
                [hi, 10],
              ].map(([a, b], i) =>
                b > a ? (
                  <g key={i}>
                    <rect x={s.x(a)} y={s.y(YD[1])} width={s.x(b) - s.x(a)} height={s.y(YD[0]) - s.y(YD[1])} fill={`url(#${hatch})`} />
                    <line x1={s.x(i ? a : b)} x2={s.x(i ? a : b)} y1={s.y(YD[0])} y2={s.y(YD[1])} stroke="var(--ink-3)" strokeDasharray="3 4" />
                  </g>
                ) : null,
              )}
            {!weights &&
              Array.from({ length: 80 }, (_, i) => 0.0625 + i * 0.125).map((x, i) => {
                const k = pdf(x, deploy) / peak
                return k < 0.03 ? null : <line key={i} x1={s.x(x)} x2={s.x(x)} y1={s.y(lineAt(shown, x))} y2={s.y(truth(x))} stroke="var(--ca)" strokeWidth={2.6} strokeOpacity={0.2 + 0.8 * k} />
              })}
            {reweighted && md.others.map((l, i) => <line key={i} x1={s.x(0)} x2={s.x(10)} y1={s.y(lineAt(l, 0))} y2={s.y(lineAt(l, 10))} stroke="var(--cc)" strokeWidth={1.1} strokeOpacity={0.24} />)}
            <path d={fnPath(s, truth)} fill="none" stroke="var(--ink)" strokeWidth={2} />
            {reweighted && <line x1={s.x(0)} x2={s.x(10)} y1={s.y(lineAt(plain, 0))} y2={s.y(lineAt(plain, 10))} stroke="var(--cd)" strokeWidth={2} strokeDasharray="6 5" />}
            <line x1={s.x(0)} x2={s.x(10)} y1={s.y(lineAt(shown, 0))} y2={s.y(lineAt(shown, 10))} stroke={reweighted ? 'var(--cc)' : 'var(--cd)'} strokeWidth={2.6} />
            {data.x.map((x, i) => (
              <circle
                key={i}
                cx={s.x(x)}
                cy={s.y(data.y[i])}
                r={reweighted ? clamp(3.4 * Math.sqrt(shares[i] * N_TRAIN), 1.3, 15) : 3.4}
                fill="var(--cb)"
                fillOpacity={0.82}
                stroke="var(--sheet)"
                strokeWidth={0.8}
              />
            ))}
            {reweighted && (
              <>
                <line x1={s.x(xh)} x2={s.x(xh)} y1={s.y(data.y[top])} y2={s.y(YD[0])} stroke="var(--cc)" strokeDasharray="2 4" />
                <circle cx={s.x(xh)} cy={s.y(data.y[top])} r={clamp(3.4 * Math.sqrt(shares[top] * N_TRAIN), 1.3, 15) + 4} fill="none" stroke="var(--cc)" strokeWidth={1.6} />
              </>
            )}
          </>
        )}
      </Plot>
      {/* The strip has no axes, so it is padded by hand to line its inputs up with the plot above. */}
      <div style={{ padding: '2px 6px 0 32px' }}>
        <Plot dom={[0, 10, -0.36, 1.05]} aspect={3} maxH={150} axes={false} grid={false} label="How common each input is in training and in deployment">
          {(s) => (
            <>
              <path d={areaPath(s, (x) => pdf(x, TRAIN), 0, 10)} fill="var(--cb)" fillOpacity={0.3} stroke="var(--cb)" strokeWidth={1.3} />
              <path d={areaPath(s, (x) => pdf(x, deploy), 0, 10)} fill="var(--ca)" fillOpacity={0.3} stroke="var(--ca)" strokeWidth={1.3} />
              <line x1={s.x(0)} x2={s.x(10)} y1={s.y(0)} y2={s.y(0)} stroke="var(--ink-3)" />
              <text x={s.x(0) + 6} y={s.y(1.05) + 15} style={LBL('var(--cb)', 600)}>
                training inputs
              </text>
              <text x={s.x(10) - 6} y={s.y(1.05) + 15} textAnchor="end" style={LBL('var(--ca)', 600)}>
                deployment inputs
              </text>
              <text x={s.x(0) + 6} y={s.y(-0.36) - 6} style={LBL('var(--ink-3)', 400, 11)}>
                taller means more common
              </text>
              {reweighted && (
                <>
                  <line x1={s.x(xh)} x2={s.x(xh)} y1={s.y(1.05)} y2={s.y(0)} stroke="var(--cc)" strokeDasharray="2 4" />
                  <line x1={s.x(xh) - 7} x2={s.x(xh) + 7} y1={s.y(pdf(xh, deploy))} y2={s.y(pdf(xh, deploy))} stroke="var(--ca)" strokeWidth={2.6} />
                  <line x1={s.x(xh) - 7} x2={s.x(xh) + 7} y1={s.y(pdf(xh, TRAIN))} y2={s.y(pdf(xh, TRAIN))} stroke="var(--cb)" strokeWidth={2.6} />
                </>
              )}
              <Handle s={s} x={wx} y={pdf(wx, deploy)} r={5} color="var(--ca)" label="Deployment width" onMove={(x) => set((o) => ({ ...o, s: clamp(+Math.abs(x - o.m).toFixed(2), 0.5, 2.2) }))} />
              <Handle s={s} x={st.m} y={0} color="var(--ca)" shape="diamond" label="Deployment centre" onMove={(x) => set((o) => ({ ...o, m: clamp(+x.toFixed(2), 1, 9) }))} />
            </>
          )}
        </Plot>
      </div>
    </>
  )
}

/* ---------- Figure 1: covariate shift ---------- */
export function CovariateFigure({ no, sh }: { no?: string; sh: CovShared }) {
  const [st, , reset] = sh
  const md = useModel(st)
  return (
    <Figure
      no={no}
      title="Covariate shift: the inputs move, the rule does not"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div>
            <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\frac{\\ca{${err(md.errPlain)}}}{\\cb{${err(md.errTrain)}}} = \\cd{${fmt(md.errPlain / md.errTrain, 1)}\\times}`, true) }} />
            <div className="ctl-hint" style={{ marginTop: 6 }}>
              <span className="c-a">Deployment error</span> over <span className="c-b">training error</span>: how many times worse the same line does on the inputs it now meets.
            </div>
          </div>
          <CovSliders sh={sh} hints />
          <Readout
            rows={[
              ['Error on training inputs', err(md.errTrain)],
              ['Error on deployment inputs', err(md.errPlain)],
              ['Fitted line (never changes)', <M>{lineTex(md.plain)}</M>],
            ]}
          />
          <div className="hint">
            Error is the squared gap between the <span className="c-d">green line</span> and the white curve, averaged over the inputs. The <span className="c-a">red sticks</span> show that gap
            where deployment inputs fall, brighter where they are more common. Drag the <span className="c-a">red diamond</span> under the plot to move them and the{' '}
            <span className="c-a">red dot</span> to spread them.
          </div>
        </>
      }
    >
      <CovStage sh={sh} md={md} />
    </Figure>
  )
}

/* ---------- Figure 3: importance weights ---------- */
function EssBar({ ess, n }: { ess: number; n: number }) {
  const W = 600
  const G = 2
  const bw = (W - G * (n - 1)) / n
  return (
    <div style={{ padding: '10px 12px 0 38px' }}>
      <svg viewBox={`0 0 ${W} 12`} width="100%" height={12} preserveAspectRatio="none" style={{ display: 'block' }} role="img" aria-label={`Effective sample size ${ess.toFixed(1)} of ${n}`}>
        {Array.from({ length: n }, (_, i) => {
          const k = clamp(ess - i, 0, 1)
          return (
            <g key={i}>
              <rect x={i * (bw + G)} y={0} width={bw} height={12} fill="var(--ink-4)" fillOpacity={0.55} />
              {k > 0 && <rect x={i * (bw + G)} y={0} width={bw * k} height={12} fill="var(--cc)" />}
            </g>
          )
        })}
      </svg>
      <div style={{ font: '12.5px var(--sans)', color: 'var(--ink-2)', marginTop: 6 }}>
        effective sample size: the {n} training examples count as <b style={{ color: 'var(--cc)' }}>{fmt(ess, 1)}</b>
      </div>
    </div>
  )
}

export function WeightsFigure({ no, sh }: { no?: string; sh: CovShared }) {
  const [st, set, reset] = sh
  const [opt, setOpt, resetOpt] = usePersistent('shift-iw', { on: true })
  const md = useModel(st)
  const on = opt.on
  const xh = md.data.x[md.top]
  const hd = pdf(xh, md.deploy)
  const ht = pdf(xh, TRAIN)
  const ess = on ? md.ess : N_TRAIN
  const range = `${err(md.otherErr[2])} to ${err(md.otherErr[md.otherErr.length - 3])}`
  return (
    <Figure
      no={no}
      title="Importance weights: make the training examples look like deployment"
      actions={
        <>
          <button className="btn ghost" onClick={() => set((o) => ({ ...o, seed: o.seed + 1 }))}>
            <Icon name="shuffle" size={13} /> New sample
          </button>
          <button
            className="btn ghost"
            onClick={() => {
              reset()
              resetOpt()
            }}
          >
            <Icon name="reset" size={13} /> Reset
          </button>
        </>
      }
      side={
        <>
          <div>
            <div
              className="live"
              dangerouslySetInnerHTML={{
                __html: tex(
                  on
                    ? `\\cc{\\text{weight}} = \\frac{\\ca{${small(hd)}}}{\\cb{${small(ht)}}} = \\cc{${fmt(hd / ht, hd / ht < 10 ? 2 : 1)}}`
                    : `\\cc{\\text{weight}} = 1 \\ \\text{for every example}`,
                  true,
                ),
              }}
            />
            {on && (
              <div className="ctl-hint" style={{ marginTop: 6 }}>
                <span className="c-a">Deployment height</span> over <span className="c-b">training height</span> at the ringed dot, the heaviest example (input x = {fmt(xh, 2)}): the two ticks on the dashed line. It
                holds {pct(md.shares[md.top], 0)} of all the weight.
              </div>
            )}
          </div>
          <CovSliders sh={sh} />
          <Readout
            rows={[
              ['Deployment error, plain fit', err(md.errPlain)],
              ['Deployment error, reweighted', on ? err(md.errRefit) : 'weights off'],
              ['Reweighted error, 24 other samples', on ? range : 'weights off'],
              ['Effective sample size', `${fmt(ess, 1)} of ${N_TRAIN}`],
              ['Deployment inputs past the data', pct(md.outside, 0)],
            ]}
          />
          {on && md.ess < 5 && <span className="badge warn">Refit rests on about {fmt(md.ess, 1)} examples</span>}
          {on && md.ess >= 10 && <span className="badge ok">Weight is spread over many examples</span>}
          <div className="hint">
            A dot's size is its weight: how much it counts in the refit. When the faint <span className="c-c">gold lines</span> fan out, press New sample and watch the refit jump. Past the
            hatched edge there are no examples for the weights to re-use.
          </div>
        </>
      }
      foot={
        <Toggle checked={on} onChange={(v) => setOpt({ on: v })}>
          Reweight the training examples, then refit
        </Toggle>
      }
    >
      <CovStage sh={sh} md={md} weights on={on} />
      <EssBar ess={ess} n={N_TRAIN} />
    </Figure>
  )
}

/* ---------- Figure 2: label shift and the prior correction ---------- */
const D = 2 // gap between the two score piles
const PI_TRAIN = 0.3 // share of positives the model learned from
const CUT = scoreAt(0.5, D, PI_TRAIN) // the fixed threshold: where the model states 50%
const RATES = classRates(CUT, D)
const MISS = 1 - RATES.recall
type Lab = { pi: number; fix: boolean; q: number }
const LAB: Lab = { pi: 0.1, fix: false, q: 0.6 }

/** Overall error as an area: each column is one class, as wide as its share and filled to its error rate. */
function MixtureSquare({ pi }: { pi: number }) {
  const X0 = 40
  const W = 264
  const Y0 = 26
  const H = 118
  const TOP = 0.4
  const xs = X0 + W * pi
  const hy = (r: number) => (H * Math.min(r, TOP)) / TOP
  return (
    <svg viewBox="0 0 316 166" width="100%" style={{ display: 'block', maxWidth: 400, margin: '0 auto' }} role="img" aria-label={`Positives are ${pct(pi, 0)} of cases with ${pct(MISS)} missed; negatives are ${pct(1 - pi, 0)} with ${pct(RATES.fpr)} falsely flagged`}>
      <rect x={X0} y={Y0} width={xs - X0} height={H} fill="var(--ce)" fillOpacity={0.16} />
      <rect x={xs} y={Y0} width={X0 + W - xs} height={H} fill="var(--ink-2)" fillOpacity={0.1} />
      <rect x={X0} y={Y0 + H - hy(MISS)} width={xs - X0} height={hy(MISS)} fill="var(--ce)" fillOpacity={0.9} />
      <rect x={xs} y={Y0 + H - hy(RATES.fpr)} width={X0 + W - xs} height={hy(RATES.fpr)} fill="var(--ink-2)" fillOpacity={0.75} />
      {[0, 0.2, 0.4].map((v) => (
        <g key={v}>
          <line x1={X0 - 4} x2={X0} y1={Y0 + H - hy(v)} y2={Y0 + H - hy(v)} stroke="var(--ink-3)" />
          <text x={X0 - 7} y={Y0 + H - hy(v) + 4} textAnchor="end" style={LBL('var(--ink-3)', 400, 10.5)}>
            {v * 100}%
          </text>
        </g>
      ))}
      <rect x={X0} y={Y0} width={W} height={H} fill="none" stroke="var(--rule)" />
      <line x1={X0 + W * PI_TRAIN} x2={X0 + W * PI_TRAIN} y1={Y0} y2={Y0 + H} stroke="var(--cb)" strokeDasharray="3 3" />
      <text x={X0 + W * PI_TRAIN + 5} y={Y0 + 13} style={LBL('var(--cb)', 500, 10.5)}>
        split in training
      </text>
      <text x={X0} y={16} style={LBL('var(--ce)', 600, 11.5)}>
        positives {pct(pi, 0)}
      </text>
      <text x={X0 + W} y={16} textAnchor="end" style={LBL('var(--ink-2)', 600, 11.5)}>
        negatives {pct(1 - pi, 0)}
      </text>
      <text x={X0} y={Y0 + H + 16} style={LBL('var(--ce)', 400, 11)}>
        {pct(MISS)} missed
      </text>
      <text x={X0 + W} y={Y0 + H + 16} textAnchor="end" style={LBL('var(--ink-2)', 400, 11)}>
        {pct(RATES.fpr)} falsely flagged
      </text>
    </svg>
  )
}

export function LabelFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<Lab>('shift-label', LAB)
  const { pi, fix, q } = st
  const c = mixCounts(pi, RATES.recall, RATES.fpr)
  const r = mixRates(c)
  const error = mixtureError([pi, 1 - pi], [MISS, RATES.fpr])
  const gap = calibrationGap(D, PI_TRAIN, pi, fix)
  const actual = priorCorrect(q, PI_TRAIN, pi) // how often a case the model calls q is really positive
  const says = fix ? actual : q
  const odds = q / (1 - q)
  const newOdds = actual / (1 - actual)
  const factor = pi / (1 - pi) / (PI_TRAIN / (1 - PI_TRAIN))
  const curve = useMemo(() => Array.from({ length: 99 }, (_, i) => [(i + 1) / 100, priorCorrect((i + 1) / 100, PI_TRAIN, pi)]), [pi])
  const H = 0.5
  const fp = (z: number) => pi * normalPdf(z, D / 2)
  const fn = (z: number) => -(1 - pi) * normalPdf(z, -D / 2)
  const cap = { font: '12.5px/1.45 var(--sans)', color: 'var(--ink-2)', textAlign: 'center' as const, marginTop: 6 }
  return (
    <Figure
      no={no}
      title="Label shift: same classifier, different class mix"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div>
            <div
              className="live"
              dangerouslySetInnerHTML={{ __html: tex(`\\text{precision} = \\frac{\\ce{${c.tp}}}{\\ce{${c.tp}} + ${c.fp}} = \\cd{${isNaN(r.precision) ? '\\text{undef.}' : fmt(r.precision, 3)}}`, true) }}
            />
            <div className="ctl-hint" style={{ marginTop: 6 }}>
              <span className="c-e">Caught positives</span> over everything flagged: the caught plus the false alarms.
            </div>
          </div>
          <Slider label="\text{deployment share}" hint="Share of deployment cases that are truly positive. In training it was 0.30." value={pi} min={0.02} max={0.9} step={0.01} color="var(--ca)" onChange={(v) => set((o) => ({ ...o, pi: v }))} />
          <Readout
            rows={[
              ['Precision', pct(r.precision)],
              ['Accuracy', pct(1 - error)],
              ['Recall (never changes)', pct(RATES.recall)],
              ['False positive rate (never changes)', pct(RATES.fpr)],
              ['Calibration gap', fmt(gap < 1e-9 ? 0 : gap, 3)],
            ]}
          />
          <div className="hint">
            <span className="c-e">Violet</span>: actual positives. Grey: actual negatives. The solid part of each hump is flagged. A hump's area is its class's share of 1000 deployment cases,
            so the mix is the only thing you see change. Calibration gap: how far the stated probabilities sit from the truth on average. Zero means you can take them at face value.
          </div>
        </>
      }
      foot={
        <Toggle checked={fix} onChange={(v) => set((o) => ({ ...o, fix: v }))}>
          Apply the prior correction to the model's probabilities
        </Toggle>
      }
    >
      <Plot dom={[-4.6, 4.6, -H, H]} aspect={2.1} maxH={300} axes={false} grid={false} label="Scores of actual positives (above) and actual negatives (below), with a fixed threshold">
        {(s) => (
          <>
            <path d={areaPath(s, fp, -4.6, CUT)} fill="var(--ce)" fillOpacity={0.22} />
            <path d={areaPath(s, fp, CUT, 4.6)} fill="var(--ce)" fillOpacity={0.78} />
            <path d={areaPath(s, fn, -4.6, CUT)} fill="var(--ink-2)" fillOpacity={0.16} />
            <path d={areaPath(s, fn, CUT, 4.6)} fill="var(--ink-2)" fillOpacity={0.62} />
            <path d={areaPath(s, fp, -4.6, 4.6, 240)} fill="none" stroke="var(--ce)" strokeWidth={1.2} />
            <path d={areaPath(s, fn, -4.6, 4.6, 240)} fill="none" stroke="var(--ink-2)" strokeWidth={1.2} />
            <line x1={s.x(-4.6)} x2={s.x(4.6)} y1={s.y(0)} y2={s.y(0)} stroke="var(--ink-3)" />
            <text x={s.x(-4.6) + 6} y={s.y(0) + 15} style={LBL('var(--ink-3)', 400, 11)}>
              low score
            </text>
            <text x={s.x(4.6) - 6} y={s.y(0) + 15} textAnchor="end" style={LBL('var(--ink-3)', 400, 11)}>
              high score
            </text>
            <line x1={s.x(CUT)} x2={s.x(CUT)} y1={s.y(H)} y2={s.y(-H)} stroke="var(--ink)" strokeWidth={1.6} />
            <text x={s.x(CUT) + 7} y={s.y(-H) - 8} style={LBL('var(--ink)', 600)}>
              threshold (fixed)
            </text>
            <text x={s.x(-4.6) + 6} y={s.y(H) + 16} style={LBL('var(--ce)', 600)}>
              actual positives: {c.tp + c.fn}
            </text>
            <text x={s.x(-4.6) + 6} y={s.y(H) + 32} style={LBL('var(--ink-2)')}>
              {c.fn} missed
            </text>
            <text x={s.x(4.6) - 6} y={s.y(H) + 16} textAnchor="end" style={LBL('var(--ink)', 600)}>
              {c.tp} caught
            </text>
            <text x={s.x(-4.6) + 6} y={s.y(-H) - 24} style={LBL('var(--ink-2)', 600)}>
              actual negatives: {c.fp + c.tn}
            </text>
            <text x={s.x(-4.6) + 6} y={s.y(-H) - 8} style={LBL('var(--ink-2)')}>
              {c.tn} cleared
            </text>
            <text x={s.x(4.6) - 6} y={s.y(-H) - 24} textAnchor="end" style={LBL('var(--ink)', 600)}>
              {c.fp} false alarms
            </text>
          </>
        )}
      </Plot>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(230px, 1fr))', gap: 16, alignItems: 'start', marginTop: 14 }}>
        <div>
          <MixtureSquare pi={pi} />
          <div style={cap}>
            Width: a class's share of the cases. Height: its error rate. Filled area: the errors.
            <div style={{ marginTop: 4, color: 'var(--ink)' }}>
              <M>{`\\text{error} = \\ca{${fmt(pi, 2)}} \\times \\ce{${pctTex(MISS)}} + \\ca{${fmt(1 - pi, 2)}} \\times ${pctTex(RATES.fpr)} = \\cd{${pctTex(error)}}`}</M>
            </div>
          </div>
        </div>
        <div>
          <Plot dom={[0, 1, 0, 1]} equal maxH={250} label="Calibration: the probability the model states against how often such cases are really positive">
            {(s) => (
              <>
                {!fix && <path d={pathOf(s, [[0, 0], ...curve, [1, 1]]) + 'Z'} fill="var(--cd)" fillOpacity={0.12} />}
                <line x1={s.x(0)} y1={s.y(0)} x2={s.x(1)} y2={s.y(1)} stroke="var(--ink-3)" strokeDasharray="4 4" />
                <path d={pathOf(s, [[0, 0], ...curve, [1, 1]])} fill="none" stroke="var(--cd)" strokeWidth={fix ? 1.4 : 2.4} strokeOpacity={fix ? 0.55 : 1} strokeDasharray={fix ? '5 4' : undefined} />
                {fix && <line x1={s.x(0)} y1={s.y(0)} x2={s.x(1)} y2={s.y(1)} stroke="var(--cc)" strokeWidth={2.6} />}
                <line x1={s.x(says)} x2={s.x(says)} y1={s.y(actual)} y2={s.y(0)} stroke="var(--ink-3)" strokeDasharray="2 3" />
                <line x1={s.x(says)} x2={s.x(0)} y1={s.y(actual)} y2={s.y(actual)} stroke="var(--ink-3)" strokeDasharray="2 3" />
                <text x={clamp(s.x(says), s.x(0) + 30, s.x(1) - 30)} y={s.y(0) - 6} textAnchor="middle" style={LBL('var(--ink)', 600, 11.5)}>
                  says {fmt(says, 2)}
                </text>
                <text x={s.x(0) + 5} y={clamp(s.y(actual) - 6, s.y(1) + 12, s.y(0) - 22)} style={LBL('var(--ink)', 600, 11.5)}>
                  really {fmt(actual, 2)}
                </text>
                <Handle
                  s={s}
                  x={says}
                  y={actual}
                  color="var(--ca)"
                  label="A case, placed by the probability the model states for it"
                  onMove={(x) => set((o) => ({ ...o, q: clamp(+(o.fix ? priorCorrect(clamp(x, 0.005, 0.995), o.pi, PI_TRAIN) : x).toFixed(3), 0.02, 0.98) }))}
                />
              </>
            )}
          </Plot>
          <div style={cap}>
            Across: the probability the model states. Up: how often such cases really are positive. <span style={{ color: 'var(--cd)' }}>Green</span>: as trained.{' '}
            <span style={{ color: 'var(--cc)' }}>Gold</span>: after the correction. Dashed diagonal: the two agree. Drag the <span style={{ color: 'var(--ca)' }}>red dot</span> to pick a case.
          </div>
        </div>
      </div>
      <div style={{ ...cap, textAlign: 'left' as const, marginTop: 16 }}>The prior correction for the red dot's case. The mix factor is the deployment class odds over the training class odds.</div>
      <div
        className="live"
        style={{ marginTop: 6 }}
        dangerouslySetInnerHTML={{
          __html: tex(
            `\\begin{aligned}\\text{stated odds} &= \\tfrac{${fmt(q, 2)}}{${fmt(1 - q, 2)}} = ${fmt(odds, 2)}\\\\[3pt] \\text{mix factor} &= \\tfrac{\\ca{${fmt(pi, 2)}}\\,/\\,\\ca{${fmt(1 - pi, 2)}}}{\\cb{${fmt(PI_TRAIN, 2)}}\\,/\\,\\cb{${fmt(1 - PI_TRAIN, 2)}}} = ${fmt(factor, 3)}\\\\[3pt] \\cc{\\text{corrected odds}} &= ${fmt(odds, 2)} \\times ${fmt(factor, 3)} = \\cc{${fmt(newOdds, 2)}}\\\\[3pt] \\cc{\\text{corrected probability}} &= \\tfrac{${fmt(newOdds, 2)}}{1 + ${fmt(newOdds, 2)}} = \\cc{${fmt(actual, 2)}}\\end{aligned}`,
            true,
          ),
        }}
      />
    </Figure>
  )
}

function SharedLab() {
  const sh = useCov()
  return (
    <>
      <CovariateFigure sh={sh} />
      <LabelFigure />
      <WeightsFigure sh={sh} />
    </>
  )
}
export const Lab = () => <SharedLab />

/* ---------- Numbers quoted in the prose, computed from the same functions as the figures ---------- */
const BASE = sampleTraining(N_TRAIN, COV.seed)
const BASE_LINE = fitLineW(BASE.x, BASE.y)
const errAt = (m: number) => avgSqError(BASE_LINE, { mu: m, sigma: COV.s })
const DEP = mixCounts(LAB.pi, RATES.recall, RATES.fpr) // 1000 deployment cases at the starting share
const TRN = mixCounts(PI_TRAIN, RATES.recall, RATES.fpr) // the same 1000 cases at the training share
const DEP_ERR = mixtureError([LAB.pi, 1 - LAB.pi], [MISS, RATES.fpr])
const FACTOR = LAB.pi / (1 - LAB.pi) / (PI_TRAIN / (1 - PI_TRAIN))
const FIXED = priorCorrect(LAB.q, PI_TRAIN, LAB.pi)

export default function Shift() {
  const sh = useCov()
  return (
    <>
      <Question>A model passes every test, ships, and then slowly gets worse. Nobody changed the code or the weights. So what moved?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A model learns from one pile of examples, the <strong>training</strong> data. It is then used on another pile: whatever arrives after launch, called <strong>deployment</strong>. Every
          number you measured before launch describes the first pile. It carries over only if the second pile looks like the first.
        </p>
        <p>
          A <em>distribution</em> is a description of which cases turn up and how often. <strong>Distribution shift</strong> means that description is different at deployment from what it
          was in training. The model has not changed. The world it is pointed at has.
        </p>
        <p>It can happen in three ways, and each needs a different repair:</p>
        <ul>
          <li>
            <strong>Covariate shift</strong>: the inputs move, the rule does not. (A covariate is another word for an input.) A stopping-distance model trained on city speeds is used on
            the motorway. The physics is the same. The speeds are new.
          </li>
          <li>
            <strong>Label shift</strong>: the mix of answers moves. A classifier is trained where 30% of patients are ill and used where 10% are. Ill patients look the same as before. There
            are just fewer of them.
          </li>
          <li>
            <strong>Concept drift</strong>: the rule itself changes. What counts as spam this year is not what counted five years ago. Only fresh labelled examples can repair that.
          </li>
        </ul>
        <p>This lesson works through the first two, because both can be measured and partly repaired with arithmetic. Start with covariate shift.</p>
      </Section>

      <Predict
        prompt="In Figure 1 the green line was fitted to the blue training dots, whose inputs are centred at 4. The deployment inputs (red) are centred at 6, two units away. Slide them to 8, twice as far. The white true curve stays put. What happens to the model's average error on deployment inputs?"
        answer={2}
        options={['It stays about the same', 'It roughly doubles', 'It grows more than ten times']}
        reveal={
          <>
            It grows about {fmt(errAt(8) / errAt(6), 0)} times, from {err(errAt(6))} to {err(errAt(8))}. The gap between a straight line and a curve widens faster and faster as you leave the
            place the line was fitted, and the error squares that gap. The model is exactly as good as before on the inputs it was trained on. It is just no longer being asked about those.
          </>
        }
      />
      <CovariateFigure no="1" sh={sh} />

      <Section id="math" no="§2" title="The mathematics of covariate shift">
        <p>
          Write <M>x</M> for an input and <M>{'\\ell(x)'}</M> for the model's <Term t="loss">loss</Term> at that input: here, the squared gap between the green line and the white curve.
          Two densities say how common each input is: <M>{'\\cb{p_{\\text{train}}(x)}'}</M>, the blue hump, and <M>{'\\ca{p_{\\text{deploy}}(x)}'}</M>, the red hump.
        </p>
        <MB>{'\\text{error at deployment} = \\sum_x \\ca{p_{\\text{deploy}}(x)}\\;\\ell(x)'}</MB>
        <p>
          In words: visit every possible input, take the model's loss there, and count it by how often that input turns up at deployment. (For a continuous input the sum becomes an
          integral. The idea is the same.) The training error is the same formula with the blue hump in place of the red one.
        </p>
        <p>Covariate shift is the case where only the humps differ:</p>
        <MB>{'\\cb{p_{\\text{train}}(x)} \\neq \\ca{p_{\\text{deploy}}(x)}, \\qquad p_{\\text{train}}(y \\mid x) = p_{\\text{deploy}}(y \\mid x)'}</MB>
        <p>
          Read <M>{'p(y \\mid x)'}</M> as “the spread of answers <M>y</M> you see for a given input <M>x</M>”. That <Term t="conditional">conditional probability</Term> is the
          rule. The second equation says both worlds share it, so <M>{'\\ell(x)'}</M> is the same function in both.
        </p>
        <p>
          Training made the blue-weighted sum small. Nothing made the loss small where the blue hump is flat, and that is exactly where the red sticks in Figure 1 grow long.
        </p>
      </Section>

      <Section id="label" no="§3" title="Label shift: the class mix changes">
        <p>
          Now a classifier. It gives every case a score and flags the case as positive when the score reaches a fixed threshold. Write <M>{'\\pi'}</M> (the Greek letter pi, used here
          as the name of a fraction) for the share of cases that are truly positive.
        </p>
        <p>Label shift is the mirror image of covariate shift. Each class looks exactly as it did in training. Only the share moves:</p>
        <MB>{'p_{\\text{train}}(x \\mid y) = p_{\\text{deploy}}(x \\mid y), \\qquad \\cb{\\pi_{\\text{train}}} \\neq \\ca{\\pi_{\\text{deploy}}}'}</MB>
        <p>
          Two metrics are measured inside one class, so they cannot move: recall (of the real positives, how many are flagged) and the false positive rate (of the real negatives, how
          many are flagged). Anything that mixes the two classes does move. The overall error is the plainest case:
        </p>
        <MB>{'\\text{error} = \\ca{\\pi} \\cdot \\ce{\\text{miss rate}} \\;+\\; (1 - \\ca{\\pi}) \\cdot \\text{false alarm rate}'}</MB>
        <p>
          In words: each group's error rate, weighted by that group's share of the cases. The miss rate is one minus recall. If one group is harder than the other, sending more of it
          raises the total, even though the model is no worse on anyone.
        </p>
        <LabelFigure no="2" />
        <p>
          Drag the share from 0.10 up to 0.60. Precision climbs and accuracy falls, while recall and the false positive rate stay frozen. Nothing about the classifier changed. You
          changed who walked in.
        </p>
        <p>
          A second thing breaks more quietly: the probabilities. A model that learned where 30% of cases were positive has that 30% baked into every probability it states. Where only
          10% are positive, its “60% sure” is far too confident, which is the gap between the green curve and the diagonal.
        </p>
        <p>
          Bayes' rule gives the repair. Write <M>{'P(1 \\mid x)'}</M> for the probability that a case with input <M>x</M> is positive, and <M>{'p(x \\mid 1)'}</M> for how common
          that input is among positives. A 0 marks the negative class.
        </p>
        <p>Two words first:</p>
        <ul>
          <li>
            <Term t="prior">Prior</Term>: the class share <M>{'\\pi'}</M>, which is what you believe about a case before looking at its input.
          </li>
          <li>
            <Term t="odds">Odds</Term>: the probability of being positive divided by the probability of being negative.
          </li>
        </ul>
        <Steps
          rows={[
            ['P(1 \\mid x) = \\frac{p(x \\mid 1)\\,\\pi}{p(x)}', "Bayes' rule for the positive class: how typical this input is among positives, times the share of positives, over how common the input is overall."],
            [
              '\\frac{P(1 \\mid x)}{P(0 \\mid x)} = \\frac{p(x \\mid 1)}{p(x \\mid 0)} \\cdot \\frac{\\pi}{1 - \\pi}',
              'Write the same rule for the negative class and divide. The p(x) cancels. So the odds are the evidence from the input times the class odds.',
            ],
            [
              '\\frac{\\text{odds}_{\\text{deploy}}}{\\text{odds}_{\\text{train}}} = \\frac{\\ca{\\pi_{\\text{deploy}}} / (1 - \\ca{\\pi_{\\text{deploy}}})}{\\cb{\\pi_{\\text{train}}} / (1 - \\cb{\\pi_{\\text{train}}})}',
              'Under label shift the evidence factor is identical in both worlds, so it cancels when you divide one line by the other. Only the class odds are left.',
            ],
            [
              '\\cc{\\text{odds}_{\\text{deploy}}} = \\text{odds}_{\\text{train}} \\times \\frac{\\ca{\\pi_{\\text{deploy}}} / (1 - \\ca{\\pi_{\\text{deploy}}})}{\\cb{\\pi_{\\text{train}}} / (1 - \\cb{\\pi_{\\text{train}}})}',
              'Multiply across. The model states the training odds, and one multiplication turns them into the odds that are right at deployment.',
            ],
          ]}
        />
        <p>
          In words: turn the stated probability into odds, multiply by the new class odds over the old class odds, then turn back with probability = odds / (1 + odds). This is the{' '}
          <strong>prior correction</strong>. It needs no retraining, only an estimate of the new share, and it assumes the probabilities were honest for the training mix. Switch it on
          under Figure 2 and the curve drops onto the diagonal.
        </p>
      </Section>

      <Section id="worked" no="§4" title="Worked example">
        <Worked title="Worked example: the mix changes">
          <p style={{ margin: 0 }}>
            Figure 2's starting position. The classifier flags {pct(RATES.recall)} of positives (its recall) and {pct(RATES.fpr)} of negatives (its false positive rate). It was trained
            where 30% of cases were positive. Deployment sends 1000 cases, of which 10% are positive.
          </p>
          <ol>
            <li>
              Class sizes: <M>{`${DEP.tp + DEP.fn}`}</M> positives and <M>{`${DEP.fp + DEP.tn}`}</M> negatives.
            </li>
            <li>
              Counts: <M>{`${fmt(RATES.recall, 3)} \\times ${DEP.tp + DEP.fn} \\approx ${DEP.tp}`}</M> caught, so <M>{`${DEP.fn}`}</M> missed.{' '}
              <M>{`${fmt(RATES.fpr, 3)} \\times ${DEP.fp + DEP.tn} \\approx ${DEP.fp}`}</M> false alarms, so <M>{`${DEP.tn}`}</M> cleared.
            </li>
            <li>
              Precision <M>{`= ${DEP.tp}/(${DEP.tp} + ${DEP.fp}) = ${fmt(mixRates(DEP).precision, 3)}`}</M>. With the training mix it was{' '}
              <M>{`${TRN.tp}/(${TRN.tp} + ${TRN.fp}) = ${fmt(mixRates(TRN).precision, 3)}`}</M>. Recall is {pct(RATES.recall)} in both.
            </li>
            <li>
              Error as a mixture: <M>{`${fmt(LAB.pi, 2)} \\times ${pctTex(MISS)} + ${fmt(1 - LAB.pi, 2)} \\times ${pctTex(RATES.fpr)} = ${pctTex(DEP_ERR)}`}</M>, so accuracy is{' '}
              <M>{pctTex(1 - DEP_ERR)}</M>.
            </li>
            <li>
              Prior correction for a case the model calls {fmt(LAB.q, 2)}: odds <M>{`${fmt(LAB.q, 2)}/${fmt(1 - LAB.q, 2)} = ${fmt(LAB.q / (1 - LAB.q), 2)}`}</M>. The mix factor is{' '}
              <M>{`(0.10/0.90) \\div (0.30/0.70) = ${fmt(FACTOR, 3)}`}</M>. Corrected odds <M>{`= ${fmt(LAB.q / (1 - LAB.q), 2)} \\times ${fmt(FACTOR, 3)} = ${fmt(FIXED / (1 - FIXED), 3)}`}</M>,
              so the probability is <M>{`${fmt(FIXED / (1 - FIXED), 3)}/${fmt(1 + FIXED / (1 - FIXED), 3)} = ${fmt(FIXED, 2)}`}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Press Reset on Figure 2 and find each of these numbers in the picture, the readout and the equation under it.</p>
        </Worked>
      </Section>

      <Section id="weights" no="§5" title="Importance weights: repairing covariate shift">
        <p>
          Back to covariate shift. You hold training examples, but you want the error, and the fit, that suit deployment. The trick is to let each training example count more or
          less, depending on how much more common its input is at deployment than it was in training.
        </p>
        <Steps
          rows={[
            ['\\text{error at deployment} = \\sum_x \\ca{p_{\\text{deploy}}(x)}\\;\\ell(x)', 'The definition from §2: the loss at each input, counted by how often deployment sends that input.'],
            [
              '= \\sum_x \\cb{p_{\\text{train}}(x)}\\;\\frac{\\ca{p_{\\text{deploy}}(x)}}{\\cb{p_{\\text{train}}(x)}}\\;\\ell(x)',
              'Multiply and divide by the training density. Nothing has changed, as long as the training density is not zero there.',
            ],
            [
              '= \\sum_x \\cb{p_{\\text{train}}(x)}\\;\\cc{w(x)}\\;\\ell(x)',
              <>
                Give the ratio a name. <M>{'\\cc{w(x)} = \\ca{p_{\\text{deploy}}(x)} / \\cb{p_{\\text{train}}(x)}'}</M> is the importance weight of input <M>x</M>.
              </>,
            ],
            [
              '\\approx \\frac{1}{n} \\sum_{i=1}^{n} \\cc{w(x_i)}\\;\\ell(x_i)',
              'A sum weighted by the training density is an average over training inputs, and you can estimate that with the n training examples you already hold.',
            ],
          ]}
        />
        <p>
          In words: the average loss at deployment equals a <em>weighted</em> average loss over the training examples. The weight <M>{'\\cc{w(x)}'}</M> is the height of the red hump
          over the height of the blue hump at that input. Inputs deployment sends more often than training did get weights above 1. Inputs it rarely sends get weights near 0.
        </p>
        <Worked title="Worked example: weights by hand">
          <p style={{ margin: 0 }}>
            A photo recognizer is wrong on 5% of daylight photos and 25% of night photos. Its 10 training photos are 8 day and 2 night. Deployment is 40% day and 60% night.
          </p>
          <ol>
            <li>
              Training error: <M>{'0.8 \\times 5\\% + 0.2 \\times 25\\% = 9\\%'}</M>.
            </li>
            <li>
              Deployment error: <M>{'0.4 \\times 5\\% + 0.6 \\times 25\\% = 17\\%'}</M>. Same recognizer, different mix.
            </li>
            <li>
              Weights: each day photo gets <M>{'\\cc{0.4/0.8 = 0.5}'}</M>, each night photo gets <M>{'\\cc{0.6/0.2 = 3}'}</M>.
            </li>
            <li>
              Weighted training average: <M>{'0.8 \\times \\cc{0.5} \\times 5\\% + 0.2 \\times \\cc{3} \\times 25\\% = 2\\% + 15\\% = 17\\%'}</M>. It matches step 2, using nothing but
              training photos and their weights.
            </li>
            <li>
              The price: the weights are eight of 0.5 and two of 3. Their sum is 10 and the sum of their squares is <M>{'8 \\times 0.25 + 2 \\times 9 = 20'}</M>, so the photos count as{' '}
              <M>{'10^2 / 20 = 5'}</M>.
            </li>
          </ol>
        </Worked>
        <p>
          That last number has a name. The <strong>effective sample size</strong> says how many equally weighted examples your weighted ones are worth, where <M>{'w_i'}</M> is the
          weight of example <M>i</M>:
        </p>
        <MB>{'n_{\\text{eff}} = \\frac{\\big(\\sum_i \\cc{w_i}\\big)^2}{\\sum_i \\cc{w_i}^2}'}</MB>
        <p>
          In words: square the total weight, then divide by the total of the squared weights. With equal weights it equals the number of examples. When one example holds nearly all
          the weight it falls to 1, and a fit that rests on one example is a guess.
        </p>
        <Predict
          prompt="Figure 3 is Figure 1 with the weights switched on. Drag the deployment inputs far to the right, past the last blue dot. What happens to the weights?"
          answer={1}
          options={['They grow until the fit is right', 'One or two dots take almost all', 'They even out']}
          reveal="One or two dots at the right edge take almost all the weight, and the effective sample size falls toward 1. The refit becomes a line through one or two noisy points. Press New sample a few times and it swings wildly, sometimes better than the plain fit and sometimes far worse."
        />
        <WeightsFigure no="3" sh={sh} />
        <p>
          With the deployment centre at 6 the humps overlap, the weight is shared by a dozen examples, and the gold line tilts to hug the curve where deployment needs it. Slide to 8
          and the picture falls apart, even though the formula is the same.
        </p>
        <p>
          The reason is in step 2 of the derivation, which divides by the training density. Where training has no data that is a division by zero, and no weight exists. Reweighting
          re-uses the examples you have. It cannot stand in for examples you never collected.
        </p>
        <Deeper title="Label shift is importance weighting too">
          <p>
            Under label shift the thing that moved is the class, so the weight depends on the class. Each positive example gets <M>{'\\ca{\\pi_{\\text{deploy}}} / \\cb{\\pi_{\\text{train}}}'}</M>{' '}
            and each negative gets <M>{'(1 - \\ca{\\pi_{\\text{deploy}}}) / (1 - \\cb{\\pi_{\\text{train}}})'}</M>. In Figure 2 those are <M>{'0.10/0.30 = 0.33'}</M> and{' '}
            <M>{'0.90/0.70 = 1.29'}</M>.
          </p>
          <p>
            Divide the first by the second and you get <M>{`${fmt(FACTOR, 3)}`}</M>, the same factor the prior correction multiplies the odds by. The two repairs are one idea: count each
            training case by how much more common its kind has become.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Models degrade after deployment.</strong> A fraud model trained on last year's transactions, a recommender trained before a product launch, a medical model moved to a
            hospital with different scanners. Performance decays with no code change, so teams retrain on a schedule or when a monitor fires.
          </p>
          <p>
            <strong>Monitoring.</strong> True labels arrive late or never, so production systems watch what they can see: the distribution of each input and the distribution of the
            model's predictions, compared with training by a distance such as the <Term t="kl">KL divergence</Term> between the two histograms. A moved histogram is a reason to go and collect labels. It is not
            proof that accuracy fell.
          </p>
          <p>
            <strong>Train and test from different times or sources.</strong> A random split of one pool hides shift, because both halves come from the same world. Training on January
            to October and testing on November, or holding out a whole hospital, gives the honest number.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Reweighting in practice.</strong> Many scikit-learn estimators accept <code>sample_weight</code>, which is where importance weights go. Models trained on a rebalanced
            dataset, such as half fraud and half not, use the prior correction to state believable probabilities in a world where fraud is rare.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading a random test split as a forecast.</strong> It measures the model on the training distribution. Deployment may be a different one.
            </>,
            <>
              <strong>Treating a moved input histogram as a drop in accuracy.</strong> Inputs can move to a region where the model is still right. Only fresh labelled cases measure error.
            </>,
            <>
              <strong>Trusting importance weights without checking the effective sample size.</strong> In Figure 3 the reweighted error can look excellent while resting on two examples.
              If the effective sample size is tiny, collect data from the new region instead.
            </>,
            <>
              <strong>Blaming the model when only the mix changed.</strong> If recall and the false positive rate are steady and precision moved, the classifier is the same. Correct the
              probabilities for the new share and revisit the threshold.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="mix"
          prompt={<>A recognizer is wrong on 5% of daylight photos and 25% of night photos. After launch, 60% of photos are taken at night. What is its overall error rate, in percent?</>}
          answer={17}
          tol={0.01}
          unit="%"
          hint="Weight each group's error rate by its share: 40% day, 60% night."
          solution={<M>{'0.4 \\times 5\\% + 0.6 \\times 25\\% = 2\\% + 15\\% = 17\\%'}</M>}
        />
        <NumQ
          id="prior"
          prompt={<>A model trained where 50% of cases were positive states 0.8 for a case. In deployment only 10% are positive. What is the corrected probability? Give three decimals.</>}
          answer={0.3077}
          tol={0.01}
          hint="Odds are 0.8/0.2 = 4. Multiply by (0.1/0.9) divided by (0.5/0.5), then turn the odds back into a probability."
          solution={<M>{'4 \\times \\tfrac{1/9}{1} = \\tfrac{4}{9}, \\qquad \\tfrac{4/9}{1 + 4/9} = \\tfrac{4}{13} \\approx 0.308'}</M>}
        />
        <NumQ
          id="ess"
          prompt={<>Four training examples have importance weights 3, 1, 1 and 1. What is the effective sample size?</>}
          answer={3}
          tol={0.01}
          hint="Square the sum of the weights, then divide by the sum of the squared weights."
          solution={<M>{'\\frac{(3 + 1 + 1 + 1)^2}{9 + 1 + 1 + 1} = \\frac{36}{12} = 3'}</M>}
        />
        <MCQ
          id="fixed"
          prompt="The share of positives drops from 30% to 5%. The classifier, its scores for each class and its threshold are unchanged. Which number cannot move?"
          choices={[
            { t: 'Precision', why: 'Precision divides the caught positives by everything flagged, which includes false alarms from the negative class. With far more negatives, it falls.' },
            { t: 'Recall', ok: true, why: 'Recall looks only at actual positives. Each of them scores the same way as before, so the same fraction clears the threshold.' },
            { t: 'Accuracy', why: 'Accuracy is a mixture of the two classes, weighted by their shares. Unless both classes have the same error rate, changing the shares changes it.' },
          ]}
        />
        <MCQ
          id="support"
          prompt="Every deployment input lies in a region where you have no training examples at all. What can importance weighting do?"
          choices={[
            { t: 'Give the nearest training examples very large weights, which fixes the fit', why: 'Large weights on one or two examples give an effective sample size near 1. That is a guess, as Figure 3 shows.' },
            { t: 'Nothing useful: the weight divides by a training density of zero', ok: true, why: 'The identity only holds where training has data. You need labelled examples from the new region.' },
            { t: 'Set every weight to 1, which gives the right answer', why: 'Equal weights are the plain fit, which is the model that was already failing there.' },
          ]}
        />
        <MCQ
          id="monitor"
          prompt="A dashboard shows that the histogram of one input has moved well away from its training shape. No new labels have arrived. What can you conclude?"
          choices={[
            { t: 'Accuracy has dropped', why: 'Not necessarily. The inputs may have moved to a region where the model is still right. Only labels can tell.' },
            { t: 'The inputs have shifted, and you should collect labelled cases to see whether accuracy changed', ok: true, why: 'The histogram is evidence of covariate shift. Whether it hurts depends on the model in the new region, which needs labels to measure.' },
            { t: 'Nothing is wrong, since the rule from input to answer never changes', why: 'Even with the rule fixed, Figure 1 shows the error growing when inputs leave the region the model was fitted on.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        The mixture view returns in the fairness lesson with higher stakes. Fairness asks what happens when a model's errors are not shared equally between groups of people.
      </Callout>
    </>
  )
}
