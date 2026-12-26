import { useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { fitPoly } from '../math/ml'
import { earlyStop, gdRun, lambdaSweep, logGrid, makeSplit, polyEval, polyMSE, predictScaled, truth } from '../math/regularization'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Plot, fnPath, ticks } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'
import { useGlide } from '../ui/motion'

const DEG = 9
const NOISE = 0.3
const LAMS = logGrid(1e-8, 100, 81)
const EPOCHS = 20000
const LR = 0.1

/** A number in TeX, switching to a × 10^k form when it is very small or very large. */
function sci(x: number, d = 2) {
  if (x === 0 || (Math.abs(x) >= 0.01 && Math.abs(x) < 1e4)) return x.toFixed(d)
  let k = Math.floor(Math.log10(Math.abs(x)))
  let m = x / 10 ** k
  if (Math.abs(m).toFixed(1) === '10.0') (m /= 10), (k += 1)
  return `${Math.abs(m - 1) < 0.05 ? '' : m.toFixed(1) + '\\times '}10^{${k}}`
}

type Series = { pts: number[][]; color: string; width?: number; dash?: string; label?: string; at?: number; below?: boolean }
type Mark = { x: number; color: string; dash?: string; label?: string }

/** A small line chart whose x axis is logarithmic (powers of ten). Click or drag to pick an x value. */
function LogChart({ x0, x1, y0, y1, series, marks = [], onPick, xlabel, ylabel, label, height = 190 }: { x0: number; x1: number; y0: number; y1: number; series: Series[]; marks?: Mark[]; onPick?: (x: number) => void; xlabel: string; ylabel: string; label: string; height?: number }) {
  const wrap = useRef<HTMLDivElement>(null)
  const [W, setW] = useState(600)
  useLayoutEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.max(260, Math.floor(e.contentRect.width))))
    ro.observe(wrap.current!)
    return () => ro.disconnect()
  }, [])
  const clip = 'lc' + useId().replace(/:/g, '')
  const [pl, pr, pt, pb] = [40, 12, 12, 28]
  const w = W - pl - pr
  const h = height - pt - pb
  const [a, b] = [Math.log10(x0), Math.log10(x1)]
  const X = (v: number) => pl + ((Math.log10(v) - a) / (b - a)) * w
  const Y = (v: number) => pt + (1 - (Math.max(y0 - (y1 - y0), Math.min(y1 + (y1 - y0), v)) - y0) / (y1 - y0)) * h
  const dec: number[] = []
  for (let k = Math.ceil(a - 1e-9); k <= b + 1e-9; k++) dec.push(k)
  const every = dec.length > 6 && W < 520 ? 2 : 1
  const pick = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    onPick?.(10 ** (a + Math.max(0, Math.min(1, (e.clientX - r.left - pl) / w)) * (b - a)))
  }
  return (
    <div ref={wrap} style={{ width: '100%' }}>
      <svg className="plot" width={W} height={height} viewBox={`0 0 ${W} ${height}`} role="img" aria-label={label} style={{ cursor: onPick ? 'ew-resize' : undefined }} onPointerDown={(e) => onPick && (e.currentTarget.setPointerCapture(e.pointerId), pick(e))} onPointerMove={(e) => onPick && e.buttons && pick(e)}>
        <rect x={pl} y={pt} width={w} height={h} fill="var(--sheet)" stroke="var(--rule)" />
        {dec.map((k) => <line key={'g' + k} className="gridline" x1={X(10 ** k)} x2={X(10 ** k)} y1={pt} y2={pt + h} />)}
        {ticks(y0, y1, 4).map((t) => (
          <g key={'y' + t}>
            <line className="gridline" x1={pl} x2={pl + w} y1={Y(t)} y2={Y(t)} />
            <text x={pl - 6} y={Y(t) + 3.5} textAnchor="end">{+t.toPrecision(3)}</text>
          </g>
        ))}
        {dec.map((k, i) => i % every === 0 && (
          <text key={'t' + k} x={X(10 ** k)} y={pt + h + 17} textAnchor="middle">
            {k >= 0 && k <= 4 ? String(10 ** k) : <>10<tspan dy={-5} fontSize={8}>{k < 0 ? '−' + -k : k}</tspan></>}
          </text>
        ))}
        <text className="axislabel" x={pl + w - 4} y={pt + h - 7} textAnchor="end">{xlabel}</text>
        <text className="axislabel" x={pl + 7} y={pt + 16}>{ylabel}</text>
        <defs>
          <clipPath id={clip}>
            <rect x={pl} y={pt} width={w} height={h} />
          </clipPath>
        </defs>
        <g clipPath={`url(#${clip})`}>
          {series.map((sr, i) => <path key={i} d={sr.pts.filter((p) => p[0] > 0 && isFinite(p[1])).map(([x, y], j) => `${j ? 'L' : 'M'}${X(x).toFixed(1)} ${Y(y).toFixed(1)}`).join('')} fill="none" stroke={sr.color} strokeWidth={sr.width ?? 1.8} strokeDasharray={sr.dash} strokeLinejoin="round" />)}
          {series.map((sr, i) => {
            if (!sr.label || sr.at === undefined) return null
            const q = sr.pts.filter((p) => p[0] > 0).reduce((b, p) => (Math.abs(Math.log10(p[0] / sr.at!)) < Math.abs(Math.log10(b[0] / sr.at!)) ? p : b))
            return <text key={'l' + i} x={X(q[0])} y={Y(q[1]) + (sr.below ? 15 : -7)} textAnchor="middle" style={{ fill: sr.color, font: '500 11px var(--sans)' }}>{sr.label}</text>
          })}
          {marks.map((m, i) => (
            <g key={i}>
              <line x1={X(m.x)} x2={X(m.x)} y1={pt} y2={pt + h} stroke={m.color} strokeWidth={1.6} strokeDasharray={m.dash} />
              {m.label && <text x={X(m.x) + 4} y={pt + 12 + 13 * i} style={{ fill: m.color }}>{m.label}</text>}
            </g>
          ))}
        </g>
      </svg>
    </div>
  )
}

/** Training points (blue, filled) and validation points (violet, hollow). */
function Dots({ s, train, val, showVal }: { s: { x: (v: number) => number; y: (v: number) => number }; train: { x: number; y: number }[]; val: { x: number; y: number }[]; showVal: boolean }) {
  return (
    <>
      {showVal && val.map((p, i) => <circle key={'v' + i} cx={s.x(p.x)} cy={s.y(p.y)} r={3.6} fill="none" stroke="var(--ce)" strokeWidth={1.4} opacity={0.75} />)}
      {train.map((p, i) => <circle key={'t' + i} cx={s.x(p.x)} cy={s.y(p.y)} r={5} fill="var(--cb)" stroke="var(--sheet)" strokeWidth={1.5} />)}
    </>
  )
}

export function RidgeFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('regularization-fig1', { logLam: -7, seed: 10, truth: true, val: true })
  const lam = 10 ** st.logLam
  const { train, val } = useMemo(() => makeSplit(st.seed), [st.seed])
  const sweep = useMemo(() => lambdaSweep(train, val, DEG, LAMS), [train, val])
  const best = sweep.reduce((b, s) => (s.val < b.val ? s : b))
  const th = useMemo(() => fitPoly(train, DEG, lam) ?? Array(DEG + 1).fill(0), [train, lam])
  // Presets jump λ by several powers of ten; glide the drawn curve through the intermediate fits so the morph is visible.
  const shownLog = useGlide([st.logLam], 0.6, 700)[0]
  const thShown = useMemo(() => fitPoly(train, DEG, 10 ** shownLog) ?? th, [train, shownLog, th])
  const trE = polyMSE(train, th)
  const vaE = polyMSE(val, th)
  const rss = trE * train.length
  const pen = th.slice(1).reduce((s, c) => s + c * c, 0)
  const mode = lam < best.lambda && vaE > 1.6 * best.val ? 'over' : lam > best.lambda && vaE > 1.6 * best.val ? 'under' : 'good'
  const setLam = (l: number) => set((q) => ({ ...q, logLam: Math.round(Math.log10(l) * 10) / 10 }))
  return (
    <Figure
      no={no}
      title="A degree-9 polynomial with a price on its coefficients"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`J = \\underbrace{${sci(rss, 3)}}_{\\text{misfit}} + \\ca{${sci(lam)}}\\cdot\\underbrace{${sci(pen)}}_{\\sum \\theta_k^2} = ${sci(rss + lam * pen, 3)}`, true) }} />
          <Slider label="\log_{10}\ca{\lambda}" hint="Penalty strength λ as a power of 10. Further right means a heavier penalty." value={st.logLam} min={-8} max={2} step={0.1} digits={1} color="var(--ca)" onChange={(v) => set((q) => ({ ...q, logLam: v }))} />
          <Readout
            rows={[
              [<Key c="ca" name="Penalty strength">{'\\lambda'}</Key>, <span dangerouslySetInnerHTML={{ __html: tex(sci(lam)) }} />],
              [<Key c="cb">{'\\text{train MSE}'}</Key>, fmt(trE, 3)],
              [<Key c="ce">{'\\text{validation MSE}'}</Key>, fmt(vaE, 3)],
              [<>Largest coefficient <M>{'\\max_k |\\theta_k|'}</M></>, fmt(Math.max(...th.slice(1).map(Math.abs)), 1)],
            ]}
          />
          <div className="hint">
            {mode === 'over' && <><b style={{ color: 'var(--neg)' }}>Overfitting.</b> The curve threads the blue points but swings wildly between them, so validation error is high.</>}
            {mode === 'under' && <><b style={{ color: 'var(--neg)' }}>Underfitting.</b> The penalty is so strong the curve flattens and misses the shape of the data.</>}
            {mode === 'good' && <><b style={{ color: 'var(--pos)' }}>Near the sweet spot.</b> Validation error is close to its lowest value on the chart below.</>}
          </div>
        </>
      }
      foot={
        <>
          <Seg
            value=""
            label="Presets"
            options={[
              { v: 'over', l: 'Overfit' },
              { v: 'best', l: 'Best on validation' },
              { v: 'under', l: 'Underfit' },
            ]}
            onChange={(k) => setLam(k === 'over' ? 1e-7 : k === 'under' ? 30 : best.lambda)}
          />
          <Toggle checked={st.truth} onChange={(b) => set((q) => ({ ...q, truth: b }))}>True curve</Toggle>
          <Toggle checked={st.val} onChange={(b) => set((q) => ({ ...q, val: b }))}>Validation points</Toggle>
          <button className="btn ghost" onClick={() => set((q) => ({ ...q, seed: q.seed + 1 }))}>
            <Icon name="shuffle" size={13} /> New data
          </button>
        </>
      }
    >
      <Plot dom={[-1.05, 1.05, -2.2, 2.2]} aspect={1.9} maxH={330} label="Noisy points with a penalized degree-9 polynomial fit" xlabel="x" ylabel="y">
        {(s) => (
          <>
            {st.truth && <path d={fnPath(s, truth)} fill="none" stroke="var(--ink-3)" strokeWidth={1.4} strokeDasharray="5 5" />}
            <Dots s={s} train={train} val={val} showVal={st.val} />
            <path d={fnPath(s, (x) => polyEval(thShown, x), 400)} fill="none" stroke="var(--cd)" strokeWidth={2.4} strokeLinejoin="round" />
          </>
        )}
      </Plot>
      <LogChart
        x0={1e-8}
        x1={100}
        y0={0}
        y1={0.8}
        label="Training and validation error against lambda"
        xlabel="λ"
        ylabel="MSE"
        onPick={setLam}
        series={[
          { pts: [[1e-8, NOISE ** 2], [100, NOISE ** 2]], color: 'var(--ink-4)', width: 1.2, dash: '3 4', label: 'noise σ²', at: 20, below: false },
          { pts: sweep.map((q) => [q.lambda, q.train]), color: 'var(--cb)', label: 'training', at: 1e-7, below: false },
          { pts: sweep.map((q) => [q.lambda, q.val]), color: 'var(--ce)', label: 'validation', at: 3, below: false },
        ]}
        marks={[
          { x: lam, color: 'var(--ca)', label: 'your λ' },
          { x: best.lambda, color: 'var(--cd)', dash: '4 4', label: 'lowest validation' },
        ]}
      />
    </Figure>
  )
}

export function EarlyStopFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('regularization-fig2', { seed: 10, patience: 300, halt: true })
  const [ep, setEp] = useState(1)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(30)
  const { train, val } = useMemo(() => makeSplit(st.seed), [st.seed])
  const run = useMemo(() => gdRun(train, val, DEG, LR, EPOCHS), [train, val])
  const es = earlyStop(run.val, st.patience)
  const stopped = st.halt && ep >= es.stop
  const tick = () =>
    setEp((e) => {
      const n = Math.min(EPOCHS, Math.max(e + 1, Math.round(e * 1.035)))
      if (st.halt && e < es.stop && n >= es.stop) return setPlaying(false), es.stop
      if (n >= EPOCHS) setPlaying(false)
      return n
    })
  useLoop(tick, playing, speed)
  const w = run.ws[ep]
  const wBest = run.ws[es.best]
  return (
    <Figure
      no={no}
      title="Early stopping: watch validation loss while gradient descent trains"
      actions={
        <button className="btn ghost" onClick={() => (setPlaying(false), setEp(es.stop))}>
          <Icon name="target" size={13} /> Jump to the stop
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\text{epoch } ${ep}:\\; \\cb{L_{\\text{train}}} = ${fmt(run.train[ep], 3)},\\; \\ce{L_{\\text{val}}} = ${fmt(run.val[ep], 3)}`, true) }} />
          <Slider label="\text{epoch}" value={ep} min={1} max={EPOCHS} log digits={0} color="var(--ca)" onChange={(v) => (setPlaying(false), setEp(Math.round(v)))} />
          <Slider label="\text{patience}" value={st.patience} min={10} max={3000} step={10} digits={0} onChange={(v) => set((q) => ({ ...q, patience: Math.round(v) }))} />
          <Readout
            rows={[
              ['Lowest validation loss at epoch', <span className="c-d">{es.best}</span>],
              ['Rule stops at epoch', es.stop],
              [<Key c="ce">{'L_{\\text{val}}\\text{ at the end}'}</Key>, fmt(run.val[EPOCHS], 3)],
            ]}
          />
          <div className="hint">
            {stopped ? (
              <><span className="badge ok">Stopped</span> No new best for {st.patience} epochs. Keep the weights from epoch {es.best} (dashed green curve).</>
            ) : (
              <>Each epoch is one full-batch step with <M>{'\\eta = 0.1'}</M> on the 12 blue points. The violet points are never trained on.</>
            )}
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(p) => (p && ep >= (st.halt && ep < EPOCHS ? es.stop : EPOCHS) && setEp(1), setPlaying(p))} onStep={tick} onReset={() => (setPlaying(false), setEp(1), reset())} speed={speed} onSpeed={setSpeed} counter={`epoch ${ep}`} />
          <Toggle checked={st.halt} onChange={(b) => set((q) => ({ ...q, halt: b }))}>Halt at the stop</Toggle>
          <button className="btn ghost" onClick={() => (setPlaying(false), setEp(1), set((q) => ({ ...q, seed: q.seed + 1 })))}>
            <Icon name="shuffle" size={13} /> New data
          </button>
        </>
      }
    >
      <Plot dom={[-1.05, 1.05, -2.2, 2.2]} aspect={1.9} maxH={310} label="Gradient descent fit at the current epoch" xlabel="x" ylabel="y">
        {(s) => (
          <>
            <Dots s={s} train={train} val={val} showVal />
            {ep > es.best && <path d={fnPath(s, (x) => predictScaled(wBest, x, run.sc), 300)} fill="none" stroke="var(--cd)" strokeWidth={1.6} strokeDasharray="6 4" opacity={0.8} />}
            <path d={fnPath(s, (x) => predictScaled(w, x, run.sc), 300)} fill="none" stroke="var(--cd)" strokeWidth={2.6} />
          </>
        )}
      </Plot>
      <LogChart
        x0={1}
        x1={EPOCHS}
        y0={0}
        y1={0.6}
        label="Training and validation loss per epoch"
        xlabel="epoch"
        ylabel="MSE"
        onPick={(x) => (setPlaying(false), setEp(Math.round(x)))}
        series={[
          { pts: run.train.map((v, i) => [i, v]).filter((_, i) => i < 200 || i % 20 === 0), color: 'var(--cb)', label: 'training', at: 30, below: true },
          { pts: run.val.map((v, i) => [i, v]).filter((_, i) => i < 200 || i % 20 === 0), color: 'var(--ce)', label: 'validation', at: 30, below: false },
        ]}
        marks={[
          { x: ep, color: 'var(--ca)', label: 'now' },
          { x: Math.max(1, es.best), color: 'var(--cd)', dash: '4 4', label: 'best' },
          { x: es.stop, color: 'var(--ink-3)', dash: '2 3', label: 'stop' },
        ]}
      />
    </Figure>
  )
}

export const Lab = () => (
  <>
    <RidgeFigure />
    <EarlyStopFigure />
  </>
)

function WorkedNumbers() {
  const v = useMemo(() => {
    const { train } = makeSplit(10)
    const cost = (th: number[], lam: number) => {
      const rss = polyMSE(train, th) * train.length
      const pen = th.slice(1).reduce((s, c) => s + c * c, 0)
      return { rss, pen, J: rss + lam * pen }
    }
    return { smooth: cost(fitPoly(train, DEG, 0.01)!, 0.01), wiggly: cost(fitPoly(train, DEG, 1e-7)!, 0.01) }
  }, [])
  const row = (label: ReactNode, c: { rss: number; pen: number; J: number }) => (
    <li>
      {label}: <M>{`J = ${sci(c.rss, 3)} + 0.01\\times ${sci(c.pen)} = ${sci(c.J, 3)}`}</M>
    </li>
  )
  return (
    <ol>
      {row(<>The smooth curve (the fit at <M>{'\\lambda = 0.01'}</M>, slider at <M>{'-2'}</M>)</>, v.smooth)}
      {row(<>The wiggly curve (the fit at <M>{'\\lambda = 10^{-7}'}</M>, slider at <M>{'-7'}</M>), charged at the same price</>, v.wiggly)}
    </ol>
  )
}

export default function Regularization() {
  return (
    <>
      <Question>A model that fits its training data perfectly can still predict badly. How do we stop a flexible model from memorizing noise?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Give a degree-9 polynomial twelve noisy points and it can bend through almost every one. The price is wild swings between the points, because the curve has learned the noise,
          not the pattern. This is <Term t="overfit">overfitting</Term>, and it shows up as low error on the training points and high error on new ones.
        </p>
        <p>
          <strong>Regularization</strong> means making complexity cost something. Wiggly polynomials need huge coefficients that nearly cancel each other, so we add a charge for big
          coefficients to the loss. A <Term t="hyper">hyperparameter</Term> <M>{'\\ca{\\lambda}'}</M> (lambda) sets the price. A second trick, <strong>early stopping</strong>, gets a
          similar effect for free: halt training before the model has had time to memorize.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Drag <M>{'\\ca{\\lambda}'}</M> from tiny to huge. What will the <span className="c-e">violet validation error</span> (error on points the fit never saw) do?
          </>
        }
        answer={2}
        options={['Fall steadily', 'Rise steadily', 'Fall, then rise again']}
        reveal="It falls, then rises: a U. Tiny λ lets the curve chase noise (overfit). Huge λ flattens it (underfit). The bottom of the U is the λ worth keeping. Meanwhile the blue training error only ever rises."
      />
      <RidgeFigure no="1" />
      <p>
        The slider moves <M>{'\\ca{\\lambda}'}</M> in powers of ten: a setting of <M>{'-3'}</M> means <M>{'\\lambda = 10^{-3} = 0.001'}</M>. The chart under the plot uses the same scale,
        and you can click it to set <M>{'\\ca{\\lambda}'}</M>. The dashed grey line is the noise level <M>{'\\sigma^2 = 0.09'}</M>: no curve can predict the random part of new points, so
        validation error cannot go meaningfully below it.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>
          The data are pairs <M>{'(\\cb{x_i}, \\cb{y_i})'}</M> for <M>{'i = 1, \\dots, n'}</M>. The model is a polynomial with coefficients <M>{'\\theta_0, \\dots, \\theta_d'}</M>:
        </p>
        <MB>{'\\hat y = \\theta_0 + \\theta_1 x + \\theta_2 x^2 + \\dots + \\theta_d x^d'}</MB>
        <p>
          Read it as: the prediction <M>{'\\hat y'}</M> (y-hat) is a weighted sum of powers of <M>x</M>. Ordinary least squares picks the <M>{'\\theta'}</M> values that make the squared{' '}
          <Term t="residual">residuals</Term> <M>{'\\hat y_i - \\cb{y_i}'}</M> as small as possible. Ridge regularization adds one term:
        </p>
        <MB>{'J(\\theta) = \\underbrace{\\sum_{i=1}^{n} (\\hat y_i - \\cb{y_i})^2}_{\\text{misfit}} \\;+\\; \\ca{\\lambda} \\underbrace{\\sum_{k=1}^{d} \\theta_k^2}_{\\text{size of the coefficients}}'}</MB>
        <p>
          In words: the cost <M>J</M> is how badly the curve misses the training points, plus <M>{'\\ca{\\lambda}'}</M> times the sum of the squared coefficients. The intercept{' '}
          <M>{'\\theta_0'}</M> is left out of the penalty, because shifting the whole curve up or down adds no wiggle. With <M>{'\\ca{\\lambda} = 0'}</M> this is plain least squares; as{' '}
          <M>{'\\ca{\\lambda}'}</M> grows, every coefficient is pulled toward zero and the curve flattens toward a horizontal line at the mean of <M>{'\\cb{y}'}</M>.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked title="Why the penalty rejects the wiggly curve">
          <p style={{ margin: 0 }}>
            Press Reset on Figure 1 so it shows the default data. Compare two candidate curves under the same price <M>{'\\lambda = 0.01'}</M>, using the live equation in the figure:
          </p>
          <WorkedNumbers />
          <p style={{ margin: 0 }}>
            The wiggly curve misses the points less, but its coefficients are enormous, so its penalty term dwarfs everything. Under <M>{'\\lambda = 0.01'}</M> the smooth curve is far
            cheaper, and that is the one the minimizer returns. Set the slider to <M>{'-2'}</M> and then <M>{'-7'}</M> to read both bracketed numbers yourself.
          </p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Solving for the best coefficient">
        <p>
          To see exactly how <M>{'\\ca{\\lambda}'}</M> shrinks a coefficient, take the simplest case: one weight and no intercept, so <M>{'\\hat y = \\theta x'}</M>. Set the derivative of{' '}
          <M>J</M> to zero, as for any minimum.
        </p>
        <Steps
          rows={[
            ['J(\\theta) = \\sum_i (\\theta \\cb{x_i} - \\cb{y_i})^2 + \\ca{\\lambda}\\theta^2', 'The ridge cost with a single weight.'],
            ['\\frac{dJ}{d\\theta} = \\sum_i 2\\cb{x_i}(\\theta \\cb{x_i} - \\cb{y_i}) + 2\\ca{\\lambda}\\theta', 'Chain rule on each square: the derivative of (stuff)² is 2·stuff·(derivative of stuff), and d(θx)/dθ = x.'],
            ['\\theta\\sum_i \\cb{x_i}^2 - \\sum_i \\cb{x_i}\\cb{y_i} + \\ca{\\lambda}\\theta = 0', 'Set the derivative to zero, divide by 2 and expand the sum.'],
            ['\\cd{\\theta} = \\dfrac{\\sum_i \\cb{x_i}\\cb{y_i}}{\\sum_i \\cb{x_i}^2 + \\ca{\\lambda}}', 'Collect the θ terms and divide.'],
          ]}
        />
        <p>
          The penalty only adds <M>{'\\ca{\\lambda}'}</M> to the denominator. A bigger denominator means a smaller <M>{'\\theta'}</M>, so the coefficient shrinks smoothly toward zero
          without ever changing sign. With <M>{'\\ca{\\lambda} = 0'}</M> you get ordinary least squares back.
        </p>
        <Deeper title="Many coefficients: the matrix version Figure 1 solves">
          <p>
            Stack the powers of each <M>{'x_i'}</M> into a row <M>{'(1, x_i, x_i^2, \\dots, x_i^d)'}</M>; the <M>n</M> rows form the design matrix <M>X</M>. The same steps give
          </p>
          <MB>{'(X^\\top X + \\ca{\\lambda} I^\\prime)\\,\\theta = X^\\top \\cb{y}'}</MB>
          <p>
            where <M>{"I'"}</M> is the identity matrix with a 0 in the intercept's slot. With 12 points and 10 coefficients, <M>{'X^\\top X'}</M> is nearly singular (some combination of
            coefficients barely changes the fit), which is exactly where the wild solutions live. Adding <M>{'\\ca{\\lambda}'}</M> to the diagonal makes the system well behaved.
          </p>
        </Deeper>
        <p>
          With gradient descent the penalty shows up in each update. Its gradient is <M>{'2\\ca{\\lambda}\\theta'}</M>, so with <Term t="lr">learning rate</Term> <M>{'\\eta'}</M>:
        </p>
        <Steps
          rows={[
            ['\\theta \\leftarrow \\theta - \\eta\\big(\\cc{\\nabla L} + 2\\ca{\\lambda}\\theta\\big)', 'A gradient step on misfit plus penalty.'],
            ['\\theta \\leftarrow (1 - 2\\eta\\ca{\\lambda})\\,\\theta - \\eta\\,\\cc{\\nabla L}', 'Group the θ terms: first shrink every weight by a fixed factor, then take the usual step.'],
          ]}
        />
        <p>
          That shrink factor is why deep learning calls an L2 penalty <strong>weight decay</strong>: every step, each weight decays a little toward zero unless the data push back. The two are the same only for plain gradient descent: with Adam, a penalty added to the loss is rescaled along with the gradient, so it acts differently.
        </p>
      </Section>

      <Section id="early" no="§5" title="Early stopping">
        <p>
          Gradient descent from all-zero weights picks up the broad shape of the data first and the fine wiggles much later. So the model's complexity grows with training time. Stop at the
          right <Term t="epoch">epoch</Term> and you get a smooth fit without ever writing a penalty.
        </p>
        <p>
          The rule used in practice: after each epoch, measure loss on a validation set. Remember the best epoch so far. If <strong>patience</strong> epochs pass without a new best,
          stop and restore the weights from the best epoch. Press Play and watch the violet curve bottom out and turn up while the blue one keeps falling.
        </p>
        <EarlyStopFigure no="2" />
        <p>
          The epoch axis is logarithmic, like the <M>{'\\lambda'}</M> axis: the training here runs to 20,000 epochs, and the training loss falls fastest in the first few hundred. With the default data the validation curve turns up only after roughly 2,000.
          The features are standardized (rescaled to mean 0 and spread 1) so that one learning rate suits every power of <M>x</M>.
        </p>
        <Deeper title="Why stopping early behaves like a penalty">
          <p>
            Take one direction in weight space where the loss is a bowl with steepness <M>s</M> and bottom <M>{'w^\\star'}</M>, so <M>{'L(w) = s(w - w^\\star)^2'}</M>. Compare training for{' '}
            <M>t</M> steps from zero with ridge:
          </p>
          <Steps
            rows={[
              ['w_t = \\big(1 - (1 - 2\\eta s)^t\\big)\\,w^\\star', 'Each step closes the fraction 2ηs of the remaining gap, so the gap left after t steps is (1 − 2ηs)^t.'],
              ['w_{\\lambda} = \\dfrac{s}{s + \\lambda}\\,w^\\star', 'Ridge on the same bowl: the one-weight formula of §4 with Σx² = s and Σxy = s·w*.'],
              ['s \\text{ large: both} \\approx w^\\star;\\quad s \\text{ small: } w_t \\approx 2\\eta s t\\, w^\\star,\\; w_\\lambda \\approx \\tfrac{s}{\\lambda} w^\\star', 'Steep directions are learned fast and barely shrunk. Shallow ones stay near zero in both.'],
              ['\\lambda \\approx \\dfrac{1}{2\\eta t}', 'Matching the two small-s answers: stopping after t steps acts like ridge with this λ.'],
            ]}
          />
          <p>The wiggles of a polynomial live in the shallow directions, which is why early stopping removes them. Training longer is like lowering λ.</p>
        </Deeper>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Weight decay in neural networks.</strong> The optimizer AdamW applies a shrink step like that of §4 directly to the weights (its factor is <M>{'1 - \\eta\\lambda'}</M>) instead of adding a penalty to the loss, and large language models are routinely trained
            with it.
          </p>
          <p>
            <strong>Early stopping callbacks.</strong> Training libraries offer a callback that watches validation loss with a patience setting and can restore the best weights, the
            rule in Figure 2.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Choosing λ.</strong> λ is a hyperparameter, picked by comparing validation error across values as in Figure 1, or more reliably by cross-validation.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Choosing λ by training error.</strong> Training error always falls as <M>{'\\lambda \\to 0'}</M> (the blue curve), so it always votes for no penalty. Only error on
              held-out data can find the bottom of the U.
            </>,
            <>
              <strong>Penalizing unscaled features.</strong> The penalty compares coefficient sizes, and those depend on units: measure a feature in millimetres instead of metres and its
              coefficient shrinks 1000-fold, dodging the penalty. Standardize features first, and leave the intercept unpenalized.
            </>,
            <>
              <strong>Reporting the validation score as the final result.</strong> Once you used validation error to pick λ or the stopping epoch, it is optimistic. Keep a separate test
              set for the final number.
            </>,
            <>
              <strong>Assuming more regularization is always safer.</strong> Past the bottom of the U, a bigger <M>{'\\lambda'}</M> underfits and validation error climbs again.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="shrink"
          prompt={
            <>
              Fit <M>{'\\hat y = \\theta x'}</M> (no intercept) to the points <M>{'(1, 1), (2, 2), (3, 2)'}</M> with ridge penalty <M>{'\\lambda = 6'}</M>. What is <M>{'\\theta'}</M>?
            </>
          }
          answer={0.55}
          tol={0.005}
          hint="Use θ = Σxy / (Σx² + λ). Σxy = 1·1 + 2·2 + 3·2 and Σx² = 1 + 4 + 9."
          solution={<M>{'\\theta = \\frac{1 + 4 + 6}{14 + 6} = \\frac{11}{20} = 0.55,\\ \\text{down from } \\tfrac{11}{14} \\approx 0.786 \\text{ without the penalty.}'}</M>}
        />
        <NumQ
          id="decay"
          prompt={
            <>
              A weight starts at 2 and its loss gradient is zero. With <M>{'\\eta = 0.1'}</M> and <M>{'\\lambda = 0.5'}</M>, what is it after 3 weight-decay steps? Give three decimals.
            </>
          }
          answer={1.458}
          tol={0.001}
          hint="Each step multiplies the weight by (1 − 2ηλ). Work out that factor, then apply it three times."
          solution={<M>{'1 - 2(0.1)(0.5) = 0.9,\\quad 2 \\times 0.9^3 = 1.458'}</M>}
        />
        <MCQ
          id="trainerr"
          prompt={<>As λ increases from 0, what happens to the training error of a ridge fit?</>}
          choices={[
            { t: 'It falls, because the curve becomes smoother', why: 'Smoother helps on new data, not on the training points. The unpenalized fit already had the lowest possible training error.' },
            { t: 'It never decreases', ok: true, why: 'Least squares (λ = 0) minimizes training error by definition. Any penalty trades some training fit for smaller coefficients, so training error can only stay level or rise.' },
            { t: 'It is U-shaped', why: 'That is the validation error. Training error has no reason to turn back down.' },
            { t: 'It stays the same; only the coefficients change', why: 'Different coefficients mean a different curve, so the residuals change too.' },
          ]}
        />
        <MCQ
          id="restore"
          prompt={<>Validation loss was lowest at epoch 400. With patience 100, training stops at epoch 500. Which weights should you deploy?</>}
          choices={[
            { t: 'The weights from epoch 500', why: 'Those are 100 epochs past the best; validation loss has not improved since epoch 400.' },
            { t: 'The weights from epoch 400', ok: true, why: 'Patience only decides when to give up waiting for a new best. The best checkpoint is still epoch 400, so restore it.' },
            { t: 'Train to convergence instead; early stopping wastes the data', why: 'Training to convergence lets the model memorize noise, which is what the rising validation curve shows.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Ridge charges for the squares of the coefficients. Charging for their absolute values instead (L1) behaves very differently: it sets some coefficients to exactly zero. The next
        lesson shows why, with a picture of diamonds and circles.
      </Callout>
    </>
  )
}
