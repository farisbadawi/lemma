import { useMemo, useRef, useState } from 'react'
import { FOUR, aeLoss, curveData, decode, encode, initAdam, initAE, paramCount, pcaLine, pointError, reconstruct, train, trainStep, type AEKind, type Curve, type Vec2 } from '../math/autoencoder'
import { mulberry32, randn } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

type DS = Curve | 'four'
const DSS: { v: DS; l: string }[] = [
  { v: 'arc', l: 'Arc' },
  { v: 'wave', l: 'Wave' },
  { v: 'line', l: 'Line' },
  { v: 'four', l: 'Four points' },
]
const dataOf = (ds: DS) => (ds === 'four' ? { X: FOUR, t: [0, 1 / 3, 2 / 3, 1] } : curveData(ds))
const H = 8
const LR = 0.02
/** Colour along the true curve: blue at the start, violet at the end. The same ramp marks each point's code on the strip. */
const ramp = (t: number) => `color-mix(in oklab, var(--ce) ${Math.round(t * 100)}%, var(--cb))`

function ArchDiagram({ kind }: { kind: AEKind }) {
  const cols = kind === 'linear' ? [2, 1, 2] : [2, H, 1, H, 2]
  const xs = cols.map((_, i) => 18 + (i * 204) / (cols.length - 1))
  const ys = (n: number) => Array.from({ length: n }, (_, i) => 36 + (i - (n - 1) / 2) * 7.5)
  const mid = (cols.length - 1) / 2
  return (
    <svg viewBox="0 0 240 84" width="100%" role="img" aria-label={`${kind} autoencoder: ${cols.join(' → ')} units`} style={{ display: 'block', maxWidth: 260 }}>
      {cols.slice(1).map((n, c) =>
        ys(cols[c]).flatMap((y1, i) => ys(n).map((y2, j) => <line key={`${c}-${i}-${j}`} x1={xs[c]} y1={y1} x2={xs[c + 1]} y2={y2} stroke="var(--ink-4)" strokeOpacity={0.35} strokeWidth={0.6} />)),
      )}
      {cols.map((n, c) => ys(n).map((y, i) => <circle key={`${c}-${i}`} cx={xs[c]} cy={y} r={c === mid ? 6 : 3} fill={c === mid ? 'var(--ce)' : c === 0 ? 'var(--cb)' : c === cols.length - 1 ? 'var(--cd)' : 'var(--ink-3)'} />))}
      <text x={xs[mid]} y={20} textAnchor="middle" style={{ font: 'italic 600 12px var(--serif)', fill: 'var(--ce)' }}>
        z
      </text>
      <text x={(xs[0] + xs[mid]) / 2} y={80} textAnchor="middle" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
        encoder
      </text>
      <text x={(xs[mid] + xs[cols.length - 1]) / 2} y={80} textAnchor="middle" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
        decoder
      </text>
    </svg>
  )
}

/* ---------- Figure 1: training an autoencoder with a one-number bottleneck ---------- */

export function AEFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('autoencoder-fig1', { ds: 'arc' as DS, kind: 'nonlinear' as AEKind, seed: 1, f: 0.5, speed: 12, byT: true })
  const data = useMemo(() => dataOf(st.ds), [st.ds])
  const X = data.X
  const pca = useMemo(() => pcaLine(X), [X])
  const fresh = (kind: AEKind, seed: number, Xs: Vec2[]) => {
    const ae = initAE(kind, H, seed)
    return { ae, opt: initAdam(ae.p.length), hist: [aeLoss(ae, Xs)] }
  }
  const [run, setRun] = useState(() => fresh(st.kind, st.seed, X))
  const [playing, setPlaying] = useState(false)
  const restart = (kind = st.kind, seed = st.seed, ds = st.ds) => {
    setPlaying(false)
    setRun(fresh(kind, seed, dataOf(ds).X))
  }
  const step = (n = 1) =>
    setRun((r) => {
      let { ae, opt } = r
      for (let i = 0; i < n; i++) ({ ae, opt } = trainStep(ae, opt, X, LR))
      return { ae, opt, hist: [...r.hist, aeLoss(ae, X)].slice(-4000) }
    })
  useLoop(() => step(1), playing, st.speed * 5)
  const { ae, hist } = run
  const steps = run.opt.t
  const zs = X.map((x) => encode(ae, x))
  const zlo = Math.min(...zs)
  const zhi = Math.max(...zs)
  const R = Math.max(zhi - zlo, 1e-6)
  const z = zlo + st.f * R
  const pz = decode(ae, z)
  const curve = Array.from({ length: 161 }, (_, i) => decode(ae, zlo - 0.12 * R + (i / 160) * 1.24 * R))
  const rec = X.map((x) => reconstruct(ae, x))
  const loss = hist[hist.length - 1]
  const strip = useRef<SVGSVGElement>(null)
  const setF = (e: React.PointerEvent) => {
    const r = strip.current!.getBoundingClientRect()
    const u = ((e.clientX - r.left) / r.width) * 640
    set((s) => ({ ...s, f: Math.max(0, Math.min(1, (u - 20) / 600)) }))
  }
  // loss chart on a log scale
  const lg = hist.map((v) => Math.log10(Math.max(v, 1e-6)))
  const y0 = Math.min(Math.log10(Math.max(pca.err, 1e-6)) - 0.4, ...lg) - 0.1
  const y1 = Math.max(Math.log10(Math.max(pca.err, 1e-6)), lg[0]) + 0.2
  const stride = Math.max(1, Math.ceil(hist.length / 500))
  const off = steps - (hist.length - 1)
  return (
    <Figure
      no={no}
      title="Squeeze each point to one number, then rebuild it"
      side={
        <>
          <Seg value={st.kind} label="Model" options={[{ v: 'linear', l: 'Linear' }, { v: 'nonlinear', l: 'Nonlinear' }]} onChange={(kind) => (set((s) => ({ ...s, kind })), restart(kind))} />
          <ArchDiagram kind={st.kind} />
          <div
            className="live"
            dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned} L &= \\tfrac1n\\textstyle\\sum_i \\|\\cd{\\hat{\\mathbf x}_i} - \\cb{\\mathbf x_i}\\|^2 = ${fmt(loss, 4)} \\\\ \\lambda_2 &= ${fmt(pca.err, 4)} \\;\\;(\\text{best linear}) \\end{aligned}`, true) }}
          />
          <Plot dom={[off, Math.max(off + 60, steps), y0, y1]} aspect={1.9} maxH={140} xlabel="step" ylabel="log₁₀ L" label="Training loss on a log scale">
            {(s) => (
              <>
                <line x1={s.x(off)} x2={s.x(Math.max(off + 60, steps))} y1={s.y(Math.log10(Math.max(pca.err, 1e-6)))} y2={s.y(Math.log10(Math.max(pca.err, 1e-6)))} stroke="var(--ink-3)" strokeDasharray="4 4" />
                <text x={s.x(Math.max(off + 60, steps)) - 4} y={s.y(Math.log10(Math.max(pca.err, 1e-6))) - 5} textAnchor="end" style={{ font: '10.5px var(--sans)', fill: 'var(--ink-3)' }}>
                  PCA
                </text>
                <path d={pathOf(s, lg.filter((_, i) => i % stride === 0 || i === lg.length - 1).map((v, i, a) => [i === a.length - 1 ? steps : off + i * stride, v]))} fill="none" stroke="var(--cd)" strokeWidth={1.8} />
              </>
            )}
          </Plot>
          <Readout
            rows={[
              ['Parameters', String(paramCount(st.kind, H))],
              [<Key c="ce" name="Code">{'z'}</Key>, `${fmt(z, 2)} → (${fmt(pz[0])}, ${fmt(pz[1])})`],
            ]}
          />
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={() => step(10)} stepLabel="10 steps" onReset={() => restart()} speed={st.speed} onSpeed={(speed) => set((s) => ({ ...s, speed }))} counter={`step ${steps}`} />
          <Seg value={st.ds} label="Data" options={DSS} onChange={(ds) => (set((s) => ({ ...s, ds })), restart(st.kind, st.seed, ds))} />
          <button className="btn ghost" onClick={() => (set((s) => ({ ...s, seed: s.seed + 1 })), restart(st.kind, st.seed + 1))}>
            <Icon name="shuffle" size={13} /> New initialization
          </button>
          <Toggle checked={st.byT} onChange={(byT) => set((s) => ({ ...s, byT }))}>
            Colour by position on the curve
          </Toggle>
          <button className="btn ghost" onClick={() => (reset(), restart('nonlinear', 1, 'arc'))}>
            <Icon name="reset" size={13} /> Defaults
          </button>
        </>
      }
    >
      <Plot dom={[-2.6, 2.6, -1.8, 1.6]} equal maxH={400} xlabel="x₁" ylabel="x₂" label="Data points, their reconstructions and the decoder's curve">
        {(s) => {
          const span = (k: number) => [pca.mu[0] + k * pca.u[0], pca.mu[1] + k * pca.u[1]]
          return (
            <>
              <path d={pathOf(s, [span(-6), span(6)])} stroke="var(--ink-3)" strokeDasharray="5 5" fill="none" />
              <text x={s.x(span(1.9)[0]) + 6} y={s.y(span(1.9)[1]) + 14} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
                PCA line
              </text>
              <path d={pathOf(s, curve)} fill="none" stroke="var(--cd)" strokeWidth={2.2} strokeLinecap="round" />
              {X.map((x, i) => (
                <line key={'r' + i} x1={s.x(x[0])} y1={s.y(x[1])} x2={s.x(rec[i][0])} y2={s.y(rec[i][1])} stroke="var(--ink-3)" strokeOpacity={0.55} strokeWidth={0.9} />
              ))}
              {X.map((x, i) => (
                <circle key={'x' + i} cx={s.x(x[0])} cy={s.y(x[1])} r={X.length < 10 ? 6 : 3.6} fill={st.byT ? ramp(data.t[i]) : 'var(--cb)'} />
              ))}
              {rec.map((p, i) => (
                <circle key={'h' + i} cx={s.x(p[0])} cy={s.y(p[1])} r={X.length < 10 ? 4 : 2.2} fill="var(--cd)" />
              ))}
              <path d={`M${s.x(pz[0])} ${s.y(pz[1]) - 8}l8 8l-8 8l-8 -8z`} fill="var(--ce)" stroke="var(--sheet)" strokeWidth={1.5} />
              <text x={s.x(pz[0]) + 11} y={s.y(pz[1]) - 9} style={{ font: 'italic 600 13px var(--serif)', fill: 'var(--ce)' }}>
                g(z)
              </text>
            </>
          )
        }}
      </Plot>
      <svg
        ref={strip}
        viewBox="0 0 640 54"
        width="100%"
        role="slider"
        tabIndex={0}
        aria-label="Latent code z: drag to decode a point"
        aria-valuenow={+z.toFixed(2)}
        style={{ display: 'block', touchAction: 'none', cursor: 'ew-resize', outline: 'none', marginTop: 4 }}
        onPointerDown={(e) => ((e.currentTarget as Element).setPointerCapture(e.pointerId), setF(e))}
        onPointerMove={(e) => e.buttons && setF(e)}
        onKeyDown={(e) => {
          const d = e.key === 'ArrowRight' ? 0.02 : e.key === 'ArrowLeft' ? -0.02 : 0
          if (d) (e.preventDefault(), set((s) => ({ ...s, f: Math.max(0, Math.min(1, s.f + d)) })))
        }}
      >
        <line x1={20} x2={620} y1={24} y2={24} stroke="var(--rule)" strokeWidth={6} strokeLinecap="round" />
        {zs.map((v, i) => (
          <line key={i} x1={20 + ((v - zlo) / R) * 600} x2={20 + ((v - zlo) / R) * 600} y1={15} y2={33} stroke={st.byT ? ramp(data.t[i]) : 'var(--cb)'} strokeWidth={X.length < 10 ? 3 : 1.6} />
        ))}
        <path d={`M${20 + st.f * 600} 14l7 10l-7 10l-7 -10z`} fill="var(--ce)" stroke="var(--sheet)" strokeWidth={1.5} />
        <text x={20} y={50} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
          the code space: one number z per point (drag the diamond to decode any z)
        </text>
      </svg>
    </Figure>
  )
}

/* ---------- Figure 2: uses of a trained autoencoder ---------- */

const CURVES: { v: Curve; l: string }[] = DSS.filter((d) => d.v !== 'four') as { v: Curve; l: string }[]

export function UsesFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('autoencoder-uses', { ds: 'arc' as Curve, probe: [0.1, -0.55] as Vec2, tau: 0.05, noisy: true })
  const X = useMemo(() => curveData(st.ds).X, [st.ds])
  const ae = useMemo(() => train(initAE('nonlinear', H, 1), X, 3000, LR), [X])
  const zs = X.map((x) => encode(ae, x))
  const zlo = Math.min(...zs)
  const zhi = Math.max(...zs)
  const curve = Array.from({ length: 161 }, (_, i) => decode(ae, zlo + (i / 160) * (zhi - zlo)))
  const { noisy, dense } = useMemo(() => {
    const clean = curveData(st.ds, 14, 1, 0).X
    const r = mulberry32(42)
    return { noisy: clean.map((c) => [c[0] + randn(r) * 0.28, c[1] + randn(r) * 0.28] as Vec2), dense: curveData(st.ds, 600, 1, 0).X }
  }, [st.ds])
  // Distance from a point to the true (noise-free) curve.
  const toCurve = (p: Vec2) => Math.min(...dense.map((c) => Math.hypot(p[0] - c[0], p[1] - c[1])))
  const fixed = noisy.map((p) => reconstruct(ae, p))
  const before = noisy.reduce((s, p) => s + toCurve(p), 0) / noisy.length
  const after = fixed.reduce((s, p) => s + toCurve(p), 0) / fixed.length
  const pr = reconstruct(ae, st.probe)
  const err = pointError(ae, st.probe)
  const odd = err > st.tau
  return (
    <Figure
      no={no}
      title="A trained autoencoder as an anomaly detector and a denoiser"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\text{threshold } \tau" value={st.tau} min={0.005} max={1} log digits={3} onChange={(tau) => set((s) => ({ ...s, tau }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\|\\cd{\\hat{\\mathbf x}} - \\cb{\\mathbf x}\\|^2 = (${fmt(pr[0] - st.probe[0])})^2 + (${fmt(pr[1] - st.probe[1])})^2 = ${fmt(err, 3)}`, true) }} />
          <Readout
            rows={[
              [<Key c="cb" name="Input">{'\\mathbf x'}</Key>, `(${fmt(st.probe[0])}, ${fmt(st.probe[1])})`],
              [<Key c="cd" name="Reconstruction">{'\\hat{\\mathbf x}'}</Key>, `(${fmt(pr[0])}, ${fmt(pr[1])})`],
            ]}
          />
          <span className={'badge ' + (odd ? 'warn' : 'ok')} style={{ alignSelf: 'flex-start' }}>
            {odd ? 'Anomaly: error above τ' : 'Normal: error below τ'}
          </span>
          {st.noisy && (
            <Readout
              rows={[
                ['Noisy points: distance to true curve', fmt(before, 3)],
                ['After reconstruction', fmt(after, 3)],
              ]}
            />
          )}
        </>
      }
      foot={
        <>
          <Seg value={st.ds} label="Data" options={CURVES} onChange={(ds) => set((s) => ({ ...s, ds }))} />
          <Toggle checked={st.noisy} onChange={(noisy) => set((s) => ({ ...s, noisy }))}>
            Denoise noisy points
          </Toggle>
        </>
      }
    >
      <Plot
        dom={[-2.6, 2.6, -1.8, 1.6]}
        equal
        maxH={400}
        xlabel="x₁"
        ylabel="x₂"
        label="Reconstruction error over the plane, with a draggable test point"
        heat={{ key: `${st.ds}|${st.tau}`, f: (x, y) => 0.5 + 0.5 * Math.tanh(1.6 * Math.log10(pointError(ae, [x, y]) / st.tau)), colors: ['--cd', '--ca', '--paper'], alpha: 0.4 }}
      >
        {(s) => (
          <>
            {X.map((x, i) => (
              <circle key={i} cx={s.x(x[0])} cy={s.y(x[1])} r={2.4} fill="var(--cb)" fillOpacity={0.45} />
            ))}
            <path d={pathOf(s, curve)} fill="none" stroke="var(--cd)" strokeWidth={2} />
            {st.noisy &&
              noisy.map((p, i) => (
                <g key={'n' + i}>
                  <line x1={s.x(p[0])} y1={s.y(p[1])} x2={s.x(fixed[i][0])} y2={s.y(fixed[i][1])} stroke="var(--ink-2)" strokeWidth={1} strokeDasharray="3 3" />
                  <circle cx={s.x(p[0])} cy={s.y(p[1])} r={4} fill="var(--sheet)" stroke="var(--cb)" strokeWidth={1.6} />
                  <circle cx={s.x(fixed[i][0])} cy={s.y(fixed[i][1])} r={3} fill="var(--cd)" />
                </g>
              ))}
            <line x1={s.x(st.probe[0])} y1={s.y(st.probe[1])} x2={s.x(pr[0])} y2={s.y(pr[1])} stroke="var(--ink)" strokeWidth={1.4} />
            <circle cx={s.x(pr[0])} cy={s.y(pr[1])} r={5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.5} />
            <Handle s={s} x={st.probe[0]} y={st.probe[1]} shape="square" color="var(--cb)" label="Test point" onMove={(x, y) => set((q) => ({ ...q, probe: [+x.toFixed(2), +y.toFixed(2)] }))} />
          </>
        )}
      </Plot>
      <p className="hint" style={{ margin: '6px 4px 0' }}>
        Green background: the autoencoder rebuilds points there with error below τ. Red: error above τ. Drag the blue square around.
      </p>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <AEFigure />
    <UsesFigure />
  </>
)

export default function Autoencoder() {
  return (
    <>
      <Question>Can a network discover, with no labels at all, that a cloud of 2D points really lies along a 1D curve?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          An autoencoder is two networks back to back. The <strong>encoder</strong> squeezes each input into a short <strong>code</strong>; the <strong>decoder</strong> tries to rebuild the
          input from that code alone. Training asks only one thing: make the output match the input. No labels are needed, because the input is its own target.
        </p>
        <p>
          The trick is the narrow middle, the <strong>bottleneck</strong>. Below, every 2D point must pass through a single number <M>{'\\ce{z}'}</M>. The only way to rebuild points well
          from one number is to learn the curve they lie on and use <M>{'\\ce{z}'}</M> as “how far along the curve”.
        </p>
      </Section>

      <Predict
        prompt="Choose the Linear model on the Arc data and press Play. Where will the green reconstructions end up?"
        answer={1}
        options={['On the arc, like the data', 'All on one straight line', 'Exactly on top of the blue points']}
        reveal="A linear decoder can only output points on a line, so the best it can do is the dashed PCA line. Switch to Nonlinear and watch the green curve bend onto the arc."
      />
      <AEFigure no="1" />
      <p>
        Watch the code strip under the plot while training. With colouring on, each tick has the colour of its point’s position along the arc. When the nonlinear model has learned, the
        colours run in order along the strip, from blue to violet or the other way round: neighbours on the curve got neighbouring codes. The linear model only records how far left or right a point is. Where the arc bends back at each side, points from two different stretches get the same code, so their colours mix.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>
          The encoder is a function <M>{'f'}</M> from <M>{'\\R^2'}</M> to <M>{'\\R'}</M> and the decoder a function <M>{'g'}</M> back. The reconstruction of a point{' '}
          <M>{'\\cb{\\mathbf x}'}</M> is <M>{'\\cd{\\hat{\\mathbf x}} = g(f(\\cb{\\mathbf x}))'}</M>, and training minimizes the average squared distance between the two:
        </p>
        <MB>{'L = \\frac1n \\sum_{i=1}^{n} \\big\\| \\cd{\\hat{\\mathbf x}_i} - \\cb{\\mathbf x_i} \\big\\|^2, \\qquad \\cd{\\hat{\\mathbf x}_i} = g\\big(f(\\cb{\\mathbf x_i})\\big)'}</MB>
        <p>
          Read it as: rebuild every point, measure how far each rebuild landed from the original, square, and average. Our nonlinear model has 8 hidden units on each side:
        </p>
        <MB>{'\\ce{z} = \\mathbf w_2 \\cdot \\tanh(W_1 \\cb{\\mathbf x} + \\mathbf b_1) + b_2, \\qquad \\cd{\\hat{\\mathbf x}} = V_2 \\tanh(\\mathbf v_1 \\ce{z} + \\mathbf c_1) + \\mathbf c_2'}</MB>
        <p>
          <M>{'W_1'}</M> is 8×2, <M>{'V_2'}</M> is 2×8, while <M>{'\\mathbf w_2'}</M>, <M>{'\\mathbf b_1'}</M>, <M>{'\\mathbf v_1'}</M> and <M>{'\\mathbf c_1'}</M> are vectors of 8 numbers and <M>{'\\mathbf c_2'}</M> has 2. All 67 weights are learned together by{' '}
          <Term t="backprop">backpropagation</Term> and the Adam optimizer. The linear model drops both tanh layers: <M>{'\\ce{z} = \\mathbf e\\cdot\\cb{\\mathbf x} + b_e'}</M> and{' '}
          <M>{'\\cd{\\hat{\\mathbf x}} = \\mathbf d\\,\\ce{z} + \\mathbf b_d'}</M>.
        </p>
        <p>Why does the linear model land exactly on the PCA line? Follow the decoder.</p>
        <Steps
          rows={[
            ['\\hat{\\mathbf x} = \\mathbf b_d + \\mathbf d\\, z', 'A linear decoder turns a number z into a point on the line through b_d in direction d. Whatever the encoder does, every output lies on that one line.'],
            ['\\text{best } z \\text{ for } \\mathbf x: \\text{ the closest point on the line}', 'For a fixed line, squared error is smallest when each point is sent to its nearest point on the line: its perpendicular projection.'],
            ['z = \\mathbf u\\cdot(\\mathbf x - \\boldsymbol\\mu)', 'Projection is itself a linear function of x, so a linear encoder can learn it exactly (μ is the mean, u the line’s unit direction).'],
            ['\\text{best line: through } \\boldsymbol\\mu \\text{ along the top } \\textbf{principal component}', 'Choosing the line that minimizes average squared projection error is exactly what PCA does.'],
            ['L_{\\min} = \\lambda_2', 'What is left over is the variance across the line, the smaller eigenvalue of the covariance matrix.'],
          ]}
        />
        <p>
          So a linear autoencoder rediscovers PCA, and no amount of training gets it below <M>{'\\lambda_2'}</M>: the loss chart flattens on the dashed line. The nonlinear decoder can output a
          curve instead of a line, which is why it goes far below. In this sense an autoencoder is nonlinear PCA.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Four points: <M>{'(-2,-1),\\ (-1,1),\\ (1,-1),\\ (2,1)'}</M>. How low can a linear autoencoder’s loss go?
          </p>
          <ol>
            <li>
              Mean: both coordinates sum to 0, so <M>{'\\boldsymbol\\mu = (0, 0)'}</M>.
            </li>
            <li>
              Covariance (dividing by 4): <M>{'\\text{var}(x_1) = \\tfrac{4+1+1+4}{4} = 2.5'}</M>, <M>{'\\text{var}(x_2) = \\tfrac{1+1+1+1}{4} = 1'}</M>,{' '}
              <M>{'\\text{cov} = \\tfrac{2 - 1 - 1 + 2}{4} = 0.5'}</M>.
            </li>
            <li>
              Eigenvalues of a 2×2 symmetric matrix <M>{'\\begin{pmatrix} a & b \\\\ b & c\\end{pmatrix}'}</M> are <M>{'\\tfrac{a+c}{2} \\pm \\sqrt{(\\tfrac{a-c}{2})^2 + b^2}'}</M>:{' '}
              <M>{'1.75 \\pm \\sqrt{0.5625 + 0.25} = 1.75 \\pm 0.901'}</M>.
            </li>
            <li>
              So <M>{'\\lambda_1 = 2.651'}</M> and <M>{'\\lambda_2 = 0.849'}</M>. The best linear autoencoder has loss 0.849.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            In Figure 1 choose <b>Four points</b> and <b>Linear</b>, press Play: the loss settles at 0.849. Then try <b>Nonlinear</b>: it threads a curve through all four points and drives
            the loss towards 0. With so few points that is memorising, not learning a shape.
          </p>
        </Worked>
      </Section>

      <Section id="uses" no="§4" title="What a trained autoencoder is good for">
        <p>
          A trained autoencoder knows what normal data looks like: points near the learned curve come back almost unchanged, points far from it do not. That one fact gives two tools.
        </p>
        <p>
          <strong>Anomaly detection.</strong> Feed in a new point and measure its reconstruction error. A large error means “nothing like the training data”, so flag it when the error
          exceeds a threshold <M>{'\\tau'}</M>. <strong>Denoising.</strong> A noisy point is pulled back onto the learned curve, because the decoder can only output points on it.
        </p>
        <UsesFigure no="2" />
        <p>
          Drag the square into the empty middle of the arc: the error jumps and the point is flagged. The hollow points show denoising. The readout compares their average distance to the true,
          noise-free curve before and after the round trip: on the arc it drops from about 0.29 to 0.02.
        </p>
        <Deeper title="Why one number cannot encode a closed loop">
          <p style={{ margin: 0 }}>
            Our curves all have two ends. A circle does not, and a continuous encoder from a circle to a line must fold it: walking once around the circle, <M>z</M> has to come back to
            where it started, so two different points on the circle share a code. A ring of data therefore needs at least two latent numbers, or an encoder that jumps at a seam. The size
            of the bottleneck must be at least the true number of degrees of freedom in the data, its intrinsic dimension. Sometimes it must be more: a ring has intrinsic dimension 1 and still needs 2.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Compressing images for generators.</strong> Stable Diffusion runs its diffusion process not on pixels but on the code of an autoencoder that shrinks each side of the
            image 8 times. The decoder turns the generated code back into an image.
          </p>
          <p>
            <strong>Anomaly detection.</strong> Train on normal transactions, sensor readings or machine sounds; flag what reconstructs badly. No examples of the rare failure are needed.
          </p>
          <p>
            <strong>Denoising and pre-training.</strong> A denoising autoencoder is trained to rebuild clean inputs from corrupted ones. Masked autoencoders hide most of an image and learn
            features by rebuilding it.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Reading a model’s mind.</strong> Sparse autoencoders trained on a language model’s internal activations split them into many interpretable features.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Making the bottleneck too wide.</strong> If the code is as large as the input, the network can learn to copy and learns nothing about the data. Narrowness, noise or a
              sparsity penalty is what forces structure.
            </>,
            <>
              <strong>Expecting the linear weights to be the eigenvectors.</strong> A linear autoencoder finds the same line (the same subspace) as PCA, but its weights can be any scaled
              version of the principal direction or, with a longer code, any invertible mix of the top ones.
            </>,
            <>
              <strong>Decoding arbitrary codes and expecting realistic samples.</strong> Codes between or beyond the training codes can decode to nonsense. Nothing in plain training shapes
              the empty parts of the code space; variational autoencoders fix that.
            </>,
            <>
              <strong>Trusting a low training loss.</strong> With four points, the nonlinear model reaches almost zero by memorising. Judge reconstruction on held-out data.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="recerr"
          prompt={
            <>
              A point <M>{'\\mathbf x = (1, 2)'}</M> is reconstructed as <M>{'\\hat{\\mathbf x} = (1.3, 1.6)'}</M>. What is its squared reconstruction error?
            </>
          }
          answer={0.25}
          tol={0.001}
          hint="Subtract coordinate by coordinate, square each difference, add."
          solution={<M>{'(0.3)^2 + (-0.4)^2 = 0.09 + 0.16 = 0.25'}</M>}
        />
        <NumQ
          id="pcafloor"
          prompt={
            <>
              2D data has covariance <M>{'\\begin{pmatrix} 2 & 0 \\\\ 0 & 0.5 \\end{pmatrix}'}</M>. What is the lowest loss a linear autoencoder with a one-number code can reach?
            </>
          }
          answer={0.5}
          tol={0.001}
          hint="For a diagonal covariance the eigenvalues are the diagonal entries. The floor is the smaller one."
          solution={<>The eigenvalues are 2 and 0.5. Keeping the direction with variance 2 leaves <M>{'\\lambda_2 = 0.5'}</M> unexplained.</>}
        />
        <MCQ
          id="anom"
          prompt="An autoencoder trained only on normal heartbeats gets a reconstruction error 40 times larger than usual on a new heartbeat. Best reading?"
          choices={[
            { t: 'The new heartbeat is unlike the training data and worth flagging', ok: true, why: 'The model only learned to rebuild what it saw. Large error means the input is off the learned shape.' },
            { t: 'The autoencoder is broken and must be retrained', why: 'It still rebuilds normal beats well; the large error is the signal you want.' },
            { t: 'The heartbeat is normal; error size carries no information', why: 'Error size is exactly the anomaly score.' },
          ]}
        />
        <MCQ
          id="wide"
          prompt="You widen the bottleneck of the 2D autoencoder from 1 number to 2. What happens to the training loss, and why is that not progress?"
          choices={[
            { t: 'It rises, because the code is harder to learn', why: 'More capacity cannot make the best achievable loss worse.' },
            { t: 'It can fall to about zero: the network just copies', ok: true, why: 'With a code as large as the input, the identity map is available, and the model need not learn anything about the curve.' },
            { t: 'Nothing changes; bottleneck size does not matter', why: 'The bottleneck is what forces the model to find structure.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        The code space of a plain autoencoder has gaps: decode a random <M>z</M> and you may get nonsense. Variational autoencoders shape the code space into a smooth distribution you can
        sample from, which turns the decoder into a generator.
      </Callout>
    </>
  )
}
