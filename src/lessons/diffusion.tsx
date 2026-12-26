import { useState, type CSSProperties } from 'react'
import { DATA, EPS, SCHED, T, denoise, nearest, noised, reverseStep, startNoise, stepNoise, type DS, type Sampler, type Sched } from '../math/diffusion'
import { usePersistent } from '../lib/store'
import { useGlide } from '../ui/motion'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const lbl = (c: string, size = 13): CSSProperties => ({ font: `italic 600 ${size}px var(--serif)`, fill: c })
const small: CSSProperties = { font: '11px var(--sans)', fill: 'var(--ink-3)' }
const r2 = (v: number) => Math.round(v * 20) / 20
const vec = (v: number[], d = 2) => `(${fmt(v[0], d)},\\ ${fmt(v[1], d)})`
const DS_OPTS = [
  { v: 'spiral' as DS, l: 'Spiral' },
  { v: 'moons' as DS, l: 'Two moons' },
]

/** Path of one point as t runs from 0 to the given ᾱ: cos φ·x₀ + sin φ·ε, a quarter-ellipse. */
function arc(x0: number[], e: number[], abar = 0) {
  const phi = Math.acos(Math.sqrt(abar))
  return Array.from({ length: 41 }, (_, i) => {
    const p = (phi * i) / 40
    return [Math.cos(p) * x0[0] + Math.sin(p) * e[0], Math.cos(p) * x0[1] + Math.sin(p) * e[1]]
  })
}

/* ---------- Figure 1: the forward (noising) process ---------- */
export function ForwardFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('diff-fig1', { ds: 'spiral' as DS, sched: 'linear' as Sched, t: 30, x0: [1, -0.5], eps: [0.5, 1], paths: true })
  const [playing, setPlaying] = useState(false)
  useLoop(
    () =>
      set((s) => {
        if (s.t >= T) {
          setPlaying(false)
          return s
        }
        return { ...s, t: s.t + 1 }
      }),
    playing,
    25,
  )
  const S = SCHED[st.sched]
  const ab = S.abar[st.t]
  const a = Math.sqrt(ab)
  const b = Math.sqrt(1 - ab)
  const data = DATA[st.ds]
  const xt = noised(st.x0, st.eps, ab)
  const xg = useGlide(xt, 0.3)
  const sig = [a * st.x0[0], a * st.x0[1]]
  return (
    <Figure
      no={no}
      title="The forward process: data dissolve into Gaussian noise"
      actions={
        <button className="btn ghost" onClick={() => (setPlaying(false), reset())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="t\ \text{(noise step)}" hint="Step 0 is the clean data. Every step adds a little more noise." value={st.t} min={0} max={T} step={1} digits={0} color="var(--ce)" onChange={(t) => (setPlaying(false), set((s) => ({ ...s, t: Math.round(t) })))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}\\cd{\\mathbf x_t} &= \\sqrt{\\bar\\alpha_t}\\,\\cb{\\mathbf x_0} + \\sqrt{1-\\bar\\alpha_t}\\,\\ce{\\boldsymbol\\varepsilon}\\\\ &= ${fmt(a, 3)}\\,\\cb{${vec(st.x0)}} + ${fmt(b, 3)}\\,\\ce{${vec(st.eps)}}\\\\ &= \\cd{${vec(xt, 3)}}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              [<>Noise added this step <M>{'\\beta_t'}</M></>, fmt(S.beta[st.t], 4)],
              [<>Signal left <M>{'\\bar\\alpha_t = \\prod_{s\\le t}(1-\\beta_s)'}</M></>, fmt(ab, 4)],
              [<Key c="cb">{'\\sqrt{\\bar\\alpha_t}\\ \\text{(signal)}'}</Key>, fmt(a, 3)],
              [<Key c="ce">{'\\sqrt{1-\\bar\\alpha_t}\\ \\text{(noise)}'}</Key>, fmt(b, 3)],
            ]}
          />
          <div className="hint">Drag the blue square (a data point) and the violet diamond (its noise). Click the schedule chart to jump to a time.</div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(v) => (v && st.t >= T && set((s) => ({ ...s, t: 0 })), setPlaying(v))} onReset={() => (setPlaying(false), set((s) => ({ ...s, t: 0 })))} counter={`t = ${st.t} / ${T}`} />
          <Seg value={st.ds} label="Data" options={DS_OPTS} onChange={(ds) => set((s) => ({ ...s, ds }))} />
          <Seg value={st.sched} label="Schedule" options={[{ v: 'linear' as Sched, l: 'Linear β' }, { v: 'cosine' as Sched, l: 'Cosine' }]} onChange={(sched) => set((s) => ({ ...s, sched }))} />
          <Toggle checked={st.paths} onChange={(paths) => set((s) => ({ ...s, paths }))}>
            Paths
          </Toggle>
        </>
      }
    >
      <Plot dom={[-3.3, 3.3, -3.3, 3.3]} equal maxH={450} label="Data points and their noised versions at time t" xlabel="x₁" ylabel="x₂" grid={false}>
        {(s) => (
          <>
            {[1, 2].map((r) => (
              <circle key={r} cx={s.x(0)} cy={s.y(0)} r={s.x(r) - s.x(0)} fill="none" stroke="var(--ce)" strokeWidth={1} strokeDasharray="4 4" strokeOpacity={0.7} />
            ))}
            <text x={s.x(1.5)} y={s.y(1.55)} style={lbl('var(--ce)', 12)}>
              N(0, I)
            </text>
            {data.map((p, i) => (
              <circle key={'d' + i} cx={s.x(p[0])} cy={s.y(p[1])} r={2} fill="var(--cb)" fillOpacity={st.t === 0 ? 0.8 : 0.22} />
            ))}
            {st.paths && data.slice(0, 40).map((p, i) => <path key={'p' + i} d={pathOf(s, arc(p, EPS[i], ab))} fill="none" stroke="var(--ink-3)" strokeOpacity={0.35} strokeWidth={0.8} />)}
            {data.map((p, i) => {
              const x = noised(p, EPS[i], ab)
              return <circle key={'x' + i} cx={s.x(x[0])} cy={s.y(x[1])} r={2.4} fill="var(--cd)" fillOpacity={0.75} />
            })}
            <path d={pathOf(s, arc(st.x0, st.eps, 0))} fill="none" stroke="var(--ink-3)" strokeDasharray="3 4" strokeWidth={1} />
            <path d={pathOf(s, arc(st.x0, st.eps, ab))} fill="none" stroke="var(--ink)" strokeWidth={1.4} />
            <Arrow s={s} from={[0, 0]} to={st.eps} color="var(--ce)" width={1} dash="3 3" head={7} />
            <Arrow s={s} from={[0, 0]} to={sig} color="var(--cb)" width={2} />
            <Arrow s={s} from={sig} to={xg} color="var(--ce)" width={2} />
            <circle cx={s.x(xg[0])} cy={s.y(xg[1])} r={6} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={2} />
            <text x={s.x(xg[0]) + 9} y={s.y(xg[1]) - 8} style={lbl('var(--cd)', 14)}>
              noisy point
            </text>
            <text x={s.x(st.x0[0]) + 10} y={s.y(st.x0[1]) + 16} style={lbl('var(--cb)', 14)}>
              x₀
            </text>
            <text x={s.x(st.eps[0]) + 10} y={s.y(st.eps[1]) - 8} style={lbl('var(--ce)', 14)}>
              ε
            </text>
            <Handle s={s} x={st.x0[0]} y={st.x0[1]} color="var(--cb)" shape="square" r={6} label="Data point x0" onMove={(x, y) => set((q) => ({ ...q, x0: [r2(x), r2(y)] }))} />
            <Handle s={s} x={st.eps[0]} y={st.eps[1]} color="var(--ce)" shape="diamond" r={6} label="Noise epsilon" onMove={(x, y) => set((q) => ({ ...q, eps: [r2(x), r2(y)] }))} />
          </>
        )}
      </Plot>
      <Plot dom={[0, T, 0, 1.04]} aspect={3.6} maxH={170} label="Noise schedule: beta and alpha-bar against t" xlabel="noise step t" grid={false} onBackground={(x) => (setPlaying(false), set((q) => ({ ...q, t: Math.max(0, Math.min(T, Math.round(x))) })))}>
        {(s) => {
          const other = SCHED[st.sched === 'linear' ? 'cosine' : 'linear']
          const tt = Array.from({ length: T + 1 }, (_, i) => i)
          return (
            <>
              <path d={pathOf(s, tt.map((i) => [i, other.abar[i]]))} fill="none" stroke="var(--cd)" strokeOpacity={0.35} strokeDasharray="4 4" strokeWidth={1.2} />
              <path d={pathOf(s, tt.map((i) => [i, S.abar[i]]))} fill="none" stroke="var(--cd)" strokeWidth={2} />
              <path d={pathOf(s, tt.slice(1).map((i) => [i, Math.min(1, S.beta[i])]))} fill="none" stroke="var(--ca)" strokeWidth={1.6} />
              <line x1={s.x(st.t)} x2={s.x(st.t)} y1={s.y(0)} y2={s.y(1.04)} stroke="var(--ink-2)" strokeWidth={1} style={{ pointerEvents: 'none' }} />
              <circle cx={s.x(st.t)} cy={s.y(ab)} r={4} fill="var(--cd)" style={{ pointerEvents: 'none' }} />
              <text x={s.x(T * 0.16)} y={s.y(0.88)} style={lbl('var(--cd)', 13)}>
                signal left
              </text>
              <text x={s.x(T * 0.62)} y={s.y(0.16)} style={lbl('var(--ca)', 13)}>
                noise added
              </text>
              <text x={s.x(T * 0.99)} y={s.y(0.92)} textAnchor="end" style={small}>
                dashed: the other schedule's ᾱ
              </text>
            </>
          )
        }}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 2: the reverse process with the exact denoiser ---------- */
const MP = 150
type Run = { t: number; xs: number[][]; trails: number[][][]; seed: number }
const fresh = (seed: number): Run => {
  const xs = startNoise(MP, seed)
  return { t: T, xs, trails: xs.map((x) => [x]), seed }
}
const GRID = Array.from({ length: 13 }, (_, i) => -3 + i * 0.5)

export function ReverseFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('diff-fig2', { ds: 'spiral' as DS, sampler: 'ddpm' as Sampler, field: true, guess: true })
  const [run, setRun] = useState<Run>(() => fresh(1))
  const [playing, setPlaying] = useState(false)
  const S = SCHED.linear
  const data = DATA[st.ds]
  const heatData = data.filter((_, i) => i % 2 === 0)
  const step = () =>
    setRun((r) => {
      if (r.t < 1) {
        setPlaying(false)
        return r
      }
      const z = stepNoise(MP, r.seed, r.t)
      const xs = r.xs.map((x, i) => reverseStep(x, r.t, data, S, st.sampler, z[i]))
      return { ...r, t: r.t - 1, xs, trails: r.trails.map((tr, i) => [...tr, xs[i]]) }
    })
  useLoop(step, playing, 20)
  const restart = (seed = run.seed) => (setPlaying(false), setRun(fresh(seed)))
  const ab = S.abar[Math.max(run.t, 1)]
  const tr = run.xs[0]
  const d0 = denoise(tr, data, ab)
  const guess = useGlide(d0.x0, 0.6)
  const dist = run.xs.map((x) => nearest(x, data))
  const meanDist = dist.reduce((s, v) => s + v, 0) / dist.length
  const copies = dist.filter((v) => v < 0.05).length / dist.length
  const tt = Math.max(run.t, 1)
  const live =
    st.sampler === 'ddpm'
      ? `\\mathbf x_{t-1} = \\underbrace{${fmt(1 / Math.sqrt(S.alpha[tt]), 3)}}_{1/\\sqrt{\\alpha_t}}\\Big(\\mathbf x_t - \\underbrace{${fmt(S.beta[tt] / Math.sqrt(1 - S.abar[tt]), 3)}}_{\\beta_t/\\sqrt{1-\\bar\\alpha_t}}\\,\\cc{\\hat{\\boldsymbol\\varepsilon}}\\Big) + \\underbrace{${fmt(tt > 1 ? Math.sqrt((S.beta[tt] * (1 - S.abar[tt - 1])) / (1 - S.abar[tt])) : 0, 3)}}_{\\sigma_t}\\,\\mathbf z`
      : `\\mathbf x_{t-1} = \\underbrace{${fmt(Math.sqrt(S.abar[tt - 1]), 3)}}_{\\sqrt{\\bar\\alpha_{t-1}}}\\,\\cd{\\hat{\\mathbf x}_0} + \\underbrace{${fmt(Math.sqrt(1 - S.abar[tt - 1]), 3)}}_{\\sqrt{1-\\bar\\alpha_{t-1}}}\\,\\cc{\\hat{\\boldsymbol\\varepsilon}}`
  return (
    <Figure
      no={no}
      title="Running the film backwards: noise becomes data"
      actions={
        <button className="btn ghost" onClick={() => (reset(), restart(1))}>
          <Icon name="reset" size={13} /> Defaults
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(live, true) }} />
          <Readout
            rows={[
              ['Step', `t = ${run.t}`],
              [<>Signal left <M>{'\\bar\\alpha_t'}</M></>, fmt(S.abar[run.t], 4)],
              [<Key c="cc">{'\\hat{\\boldsymbol\\varepsilon}\\text{ (tracked)}'}</Key>, `(${fmt(d0.eps[0])}, ${fmt(d0.eps[1])})`],
              [<Key c="cd">{'\\hat{\\mathbf x}_0\\text{ (tracked)}'}</Key>, `(${fmt(d0.x0[0])}, ${fmt(d0.x0[1])})`],
              ['Mean distance to nearest training point', fmt(meanDist, 3)],
              ['Samples that copy a training point', `${Math.round(copies * 100)}%`],
            ]}
          />
          <div className="hint">
            The denoiser here is computed exactly from the {data.length} training points. It stands in for a trained network, which would learn a smoothed version of it.
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(v) => (v && run.t < 1 && restart(), setPlaying(v))} onStep={step} onReset={() => restart()} counter={`t = ${run.t}`} stepLabel="Reverse step" />
          <Seg value={st.sampler} label="Sampler" options={[{ v: 'ddpm' as Sampler, l: 'DDPM (adds noise)' }, { v: 'ddim' as Sampler, l: 'DDIM (deterministic)' }]} onChange={(sampler) => (set((s) => ({ ...s, sampler })), restart())} />
          <Seg value={st.ds} label="Data" options={DS_OPTS} onChange={(ds) => (set((s) => ({ ...s, ds })), restart())} />
          <button className="btn ghost" onClick={() => restart(run.seed + 1)}>
            <Icon name="shuffle" size={13} /> New noise
          </button>
          <Toggle checked={st.field} onChange={(field) => set((s) => ({ ...s, field }))}>
            Denoising directions
          </Toggle>
          <Toggle checked={st.guess} onChange={(guess) => set((s) => ({ ...s, guess }))}>
            Tracked guess of x̂₀
          </Toggle>
        </>
      }
    >
      <Plot
        dom={[-3.3, 3.3, -3.3, 3.3]}
        equal
        maxH={470}
        label="Particles moving from noise to data, with their trajectories"
        xlabel="x₁"
        ylabel="x₂"
        grid={false}
        heat={{ key: `${st.ds}-${Math.ceil(run.t / 2)}`, f: (x, y) => 1 - Math.exp(-Math.exp(denoise([x, y], heatData, ab).logq) / 0.08), colors: ['--paper', '--cb'], alpha: 0.32 }}
      >
        {(s) => (
          <>
            {data.map((p, i) => (
              <circle key={'d' + i} cx={s.x(p[0])} cy={s.y(p[1])} r={1.8} fill="var(--cb)" fillOpacity={0.45} />
            ))}
            {st.field &&
              GRID.flatMap((gx) =>
                GRID.map((gy) => {
                  const e = denoise([gx, gy], data, ab).eps
                  const L = Math.hypot(e[0], e[1])
                  const k = Math.min(0.34, 0.14 * L) / (L || 1)
                  return k * L > 0.03 ? <Arrow key={gx + ',' + gy} s={s} from={[gx, gy]} to={[gx - k * e[0], gy - k * e[1]]} color="var(--cc)" width={1} head={5} /> : null
                }),
              )}
            {run.trails.map((t, i) => (
              <path key={'t' + i} d={pathOf(s, t)} fill="none" stroke="var(--ca)" strokeOpacity={i === 0 ? 0.9 : 0.18} strokeWidth={i === 0 ? 1.6 : 0.8} />
            ))}
            {run.xs.map((x, i) => (
              <circle key={'x' + i} cx={s.x(x[0])} cy={s.y(x[1])} r={i === 0 ? 5 : 2.6} fill="var(--ca)" stroke={i === 0 ? 'var(--sheet)' : 'none'} strokeWidth={1.5} />
            ))}
            {st.guess && run.t > 0 && (
              <>
                <line x1={s.x(tr[0])} y1={s.y(tr[1])} x2={s.x(guess[0])} y2={s.y(guess[1])} stroke="var(--cd)" strokeDasharray="3 3" />
                <circle cx={s.x(guess[0])} cy={s.y(guess[1])} r={7} fill="none" stroke="var(--cd)" strokeWidth={2} />
                <text x={s.x(guess[0]) + 10} y={s.y(guess[1]) + 4} style={lbl('var(--cd)', 13)}>
                  x̂₀
                </text>
              </>
            )}
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <ForwardFigure />
    <ReverseFigure />
  </>
)

export default function Diffusion() {
  return (
    <>
      <Question>How can a model turn pure random noise into a realistic sample, one small step at a time?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Destroying data is easy. Take a data point, shrink it slightly toward the origin and add a little random noise. Repeat a hundred times and nothing of the original is left: every
          point, whatever it was, has become a draw from a standard bell-shaped cloud <M>{'\\ce{N(0, I)}'}</M>.
        </p>
        <p>
          A diffusion model learns to undo <em>one</em> of those small steps. Undoing a single small step is a gentle problem: the noisy point is still near where it came from. Chain a
          hundred undo-steps, starting from fresh noise, and you have generated new data. Our data are 200 points on a spiral (or two moons) in the plane.
        </p>
      </Section>

      <Predict
        prompt="Drag the time slider t from 0 to 100. What does the spiral turn into?"
        answer={1}
        why="Each step fades the original a little and adds random noise. After enough steps the spiral is gone and only the noise is left, which is a round blob."
        options={['A larger, blurrier spiral', 'A round blob centred on the origin', 'The points stay where they are']}
        reveal="Turn on Paths to see the route each point takes. Each route is a quarter of an ellipse; §2 explains why."
      />
      <ForwardFigure no="1" />

      <Section id="math" no="§2" title="The mathematics of noising">
        <p>One forward step mixes a little noise into the current point:</p>
        <MB>{'\\mathbf x_t = \\sqrt{1 - \\ca{\\beta_t}}\\;\\mathbf x_{t-1} + \\sqrt{\\ca{\\beta_t}}\\;\\boldsymbol\\varepsilon_t, \\qquad \\boldsymbol\\varepsilon_t \\sim N(0, I)'}</MB>
        <p>
          Read aloud: "shrink the previous point a little, then add a little fresh noise". <M>{'\\ca{\\beta_t}'}</M> is the <em>noise schedule</em>: a small number for each step{' '}
          <M>t = 1, ..., T</M> (here <M>T = 100</M>), chosen by hand. The square roots are there to keep the total spread fixed: if <M>{'\\mathbf x_{t-1}'}</M> has variance 1, then{' '}
          <M>{'(1-\\beta_t) + \\beta_t = 1'}</M>. Stacking <M>t</M> steps collapses into a single closed-form jump straight from the data, derived in §4:
        </p>
        <MB>{'\\cd{\\mathbf x_t} = \\sqrt{\\bar\\alpha_t}\\;\\cb{\\mathbf x_0} + \\sqrt{1-\\bar\\alpha_t}\\;\\ce{\\boldsymbol\\varepsilon}, \\qquad \\bar\\alpha_t = \\prod_{s=1}^{t}(1 - \\ca{\\beta_s})'}</MB>
        <p>
          Read aloud: "the noisy point at time <M>t</M> is a shrunken copy of the clean point plus a scaled noise vector". <M>{'\\bar\\alpha_t'}</M> ("alpha bar") is the fraction of the
          original variance still carried by the signal; it falls from 1 to almost 0. Because <M>{'(\\sqrt{\\bar\\alpha})^2 + (\\sqrt{1-\\bar\\alpha})^2 = 1'}</M>, the two weights
          are a cosine and a sine of one angle, which is why every path in Figure 1 is a quarter-ellipse from <M>{'\\cb{\\mathbf x_0}'}</M> to <M>{'\\ce{\\boldsymbol\\varepsilon}'}</M>.
        </p>
        <p>
          The schedule chart shows the trade-off. The linear schedule destroys signal quickly in the middle; the cosine schedule keeps <M>{'\\bar\\alpha_t'}</M> high for longer and
          spends more steps at low noise, where fine detail lives.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Defaults of Figure 1: linear schedule, <M>{'t = 30'}</M>, <M>{'\\cb{\\mathbf x_0} = (1, -0.5)'}</M>, <M>{'\\ce{\\boldsymbol\\varepsilon} = (0.5, 1)'}</M>.
          </p>
          <ol>
            <li>
              Read <M>{'\\bar\\alpha_{30} = 0.6251'}</M> from the side panel, so <M>{'\\sqrt{\\bar\\alpha} = 0.791'}</M> and <M>{'\\sqrt{1 - \\bar\\alpha} = \\sqrt{0.3749} = 0.612'}</M>.
            </li>
            <li>
              Signal: <M>{'0.791 \\times (1, -0.5) = (0.791, -0.395)'}</M>, the blue arrow.
            </li>
            <li>
              Noise: <M>{'0.612 \\times (0.5, 1) = (0.306, 0.612)'}</M>, the violet arrow.
            </li>
            <li>
              Sum: <M>{'\\cd{\\mathbf x_{30}} = (1.097, 0.217)'}</M>. Check: <M>{'0.791^2 + 0.612^2 = 0.626 + 0.375 \\approx 1'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Move the slider to t = 100: the blue arrow shrinks to almost nothing and x_t sits almost exactly on ε.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Deriving the closed form">
        <p>
          Two facts do all the work: a sum of independent Gaussian noises is Gaussian, and its variance is the sum of the variances. Write <M>{'\\alpha_t = 1 - \\beta_t'}</M>.
        </p>
        <Steps
          rows={[
            ['\\mathbf x_t = \\sqrt{\\alpha_t}\\,\\mathbf x_{t-1} + \\sqrt{1-\\alpha_t}\\,\\boldsymbol\\varepsilon_t', 'One step, with α = 1 − β.'],
            ['= \\sqrt{\\alpha_t}\\big(\\sqrt{\\alpha_{t-1}}\\,\\mathbf x_{t-2} + \\sqrt{1-\\alpha_{t-1}}\\,\\boldsymbol\\varepsilon_{t-1}\\big) + \\sqrt{1-\\alpha_t}\\,\\boldsymbol\\varepsilon_t', 'Substitute the step before it.'],
            ['= \\sqrt{\\alpha_t\\alpha_{t-1}}\\,\\mathbf x_{t-2} + \\underbrace{\\sqrt{\\alpha_t(1-\\alpha_{t-1})}\\,\\boldsymbol\\varepsilon_{t-1} + \\sqrt{1-\\alpha_t}\\,\\boldsymbol\\varepsilon_t}_{\\text{two independent noises}}', 'Expand the bracket.'],
            ['\\text{variance of the noise} = \\alpha_t(1-\\alpha_{t-1}) + (1-\\alpha_t) = 1 - \\alpha_t\\alpha_{t-1}', 'Variances of independent noises add; a scale c multiplies the variance by c².'],
            ['\\mathbf x_t = \\sqrt{\\alpha_t\\alpha_{t-1}}\\,\\mathbf x_{t-2} + \\sqrt{1-\\alpha_t\\alpha_{t-1}}\\,\\boldsymbol\\varepsilon', 'Replace the two noises by one standard noise with that variance.'],
            ['\\mathbf x_t = \\sqrt{\\bar\\alpha_t}\\,\\mathbf x_0 + \\sqrt{1-\\bar\\alpha_t}\\,\\boldsymbol\\varepsilon', 'The same pattern repeats down to x₀: the α\u2019s multiply into ᾱ_t.'],
          ]}
        />
      </Section>

      <Section id="reverse" no="§5" title="Learning to reverse">
        <p>
          The model is a network <M>{'\\cc{\\boldsymbol\\varepsilon_\\theta}(\\mathbf x_t, t)'}</M> that looks at a noisy point and the time, and guesses which noise was added. Training is
          plain regression, the <em>denoising objective</em>:
        </p>
        <MB>{'L(\\theta) = \\E_{t,\\;\\cb{\\mathbf x_0},\\;\\ce{\\boldsymbol\\varepsilon}}\\Big[\\big\\|\\,\\ce{\\boldsymbol\\varepsilon} - \\cc{\\boldsymbol\\varepsilon_\\theta}\\big(\\sqrt{\\bar\\alpha_t}\\,\\cb{\\mathbf x_0} + \\sqrt{1-\\bar\\alpha_t}\\,\\ce{\\boldsymbol\\varepsilon},\\; t\\big)\\big\\|^2\\Big]'}</MB>
        <p>
          Read aloud: "pick a random data point, a random time and a random noise; build the noisy point with the closed form; ask the network for the noise; penalise the squared
          error". It is a <Term t="mse">mean squared error</Term> loss, which is why diffusion trains so stably compared with a GAN.
        </p>
        <p>
          The best possible answer to a squared-error question is the average: <M>{'\\cc{\\hat{\\boldsymbol\\varepsilon}} = \\E[\\boldsymbol\\varepsilon \\mid \\mathbf x_t]'}</M>.
          For a finite training set we can compute it exactly, which is what our figure does instead of training a network:
        </p>
        <Steps
          rows={[
            ['q_t(\\mathbf x) = \\frac1n\\sum_{i=1}^{n} N\\big(\\mathbf x;\\ \\sqrt{\\bar\\alpha_t}\\,\\mathbf x_i,\\ (1-\\bar\\alpha_t)I\\big)', 'N(x; mean, variance) is the height at x of the bell curve with that mean and variance. Noising each of the n training points gives one such bump per point. The noisy data are a mixture of them.'],
            ['w_i(\\mathbf x) = \\frac{N(\\mathbf x;\\ \\sqrt{\\bar\\alpha_t}\\mathbf x_i,\\ (1-\\bar\\alpha_t)I)}{\\sum_j N(\\mathbf x;\\ \\sqrt{\\bar\\alpha_t}\\mathbf x_j,\\ (1-\\bar\\alpha_t)I)}', 'Bayes\u2019 rule: how likely each training point is to be the origin of x. This is a softmax of negative squared distances.'],
            ['\\cd{\\hat{\\mathbf x}_0} = \\sum_i w_i\\,\\mathbf x_i', 'The best guess of the clean point: a weighted average of the training points.'],
            ['\\cc{\\hat{\\boldsymbol\\varepsilon}} = \\frac{\\mathbf x - \\sqrt{\\bar\\alpha_t}\\,\\cd{\\hat{\\mathbf x}_0}}{\\sqrt{1-\\bar\\alpha_t}}', 'Rearrange the closed form for ε and plug in the best guess of x₀.'],
          ]}
        />
        <p>
          Generation starts at <M>{'\\mathbf x_T \\sim N(0, I)'}</M> and repeatedly removes a bit of the predicted noise (the DDPM sampler):
        </p>
        <MB>{'\\mathbf x_{t-1} = \\frac{1}{\\sqrt{\\alpha_t}}\\Big(\\mathbf x_t - \\frac{\\beta_t}{\\sqrt{1-\\bar\\alpha_t}}\\,\\cc{\\hat{\\boldsymbol\\varepsilon}}\\Big) + \\sigma_t\\,\\mathbf z, \\qquad \\mathbf z \\sim N(0, I)'}</MB>
        <p>
          Read aloud: "subtract a small slice of the predicted noise, undo the shrinking, then add back a little fresh noise of size <M>{'\\sigma_t'}</M>". The fresh noise keeps samples
          diverse; the deterministic DDIM sampler drops it and jumps along the predicted path instead.
        </p>
        <Predict prompt="Press Play in Figure 2. Early on (t near 100), where does the green guess x̂₀ of the tracked particle sit?" answer={1} options={['On one specific training point', 'Near the centre of the whole data set', 'Exactly at the particle']} reveal="Watch it commit to one arm of the spiral as t falls: at high noise every training point is an equally likely origin, so the best guess is their average." />
        <ReverseFigure no="2" />
        <p>
          The gold arrows show <M>{'-\\hat{\\boldsymbol\\varepsilon}'}</M>, the direction the model would move a point at the current time; up to a scale this is the{' '}
          <em>score</em> <M>{'\\nabla \\log q_t(\\mathbf x)'}</M>, the uphill direction of the noisy data density (blue shading). Early on it points at the centre; later it points at
          the nearest arm. Each red trail is one sample's journey.
        </p>
        <Deeper title="Why every sample copies a training point, and why real models do not">
          <p>
            The readout says nearly all samples end within 0.05 of a training point. That is the exact optimum for a finite training set: the perfect denoiser knows only those 200
            points, so the reverse process can only rebuild them. A trained network usually does not fit this spiky function exactly. It learns a smoother approximation, and that smoothing is what
            fills the gaps and produces genuinely new samples. Large models that memorise training images are, in this sense, fitting the objective too well.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Image and video generation.</strong> Stable Diffusion, DALL-E 2, Imagen and many video models are diffusion models whose <M>{'\\boldsymbol\\varepsilon_\\theta'}</M> is a large
            U-Net or transformer. Stable Diffusion runs the whole process inside a VAE's latent space to save compute.
          </p>
          <p>
            <strong>Steering with guidance.</strong> Text prompts enter as an extra input to <M>{'\\boldsymbol\\varepsilon_\\theta'}</M>. Classifier-free guidance pushes each step
            further toward the prompt by mixing predictions made with and without it.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Beyond images.</strong> The same recipe generates audio, protein structures and robot action sequences. Its objective is, up to weighting, an ELBO, which ties it
            directly to the VAE lesson.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Confusing β and ᾱ.</strong> <M>{'\\beta_t'}</M> is the noise added in one step; <M>{'\\bar\\alpha_t'}</M> is the signal left after all steps so far. The closed form
              uses <M>{'\\bar\\alpha_t'}</M>, never <M>{'\\beta_t'}</M> directly.
            </>,
            <>
              <strong>Thinking the network outputs the clean image.</strong> It is usually trained to predict the noise <M>{'\\boldsymbol\\varepsilon'}</M>. The clean-image guess{' '}
              <M>{'\\hat{\\mathbf x}_0'}</M> is recovered from it with the closed form, as in §5.
            </>,
            <>
              <strong>Forgetting the time input.</strong> The same noisy point needs different treatment at different <M>t</M>: early it should move toward the data mean, late toward a
              nearby detail. Without <M>t</M> the network cannot know how much noise to remove.
            </>,
            <>
              <strong>Adding noise on the final step.</strong> At <M>{'t = 1'}</M> the DDPM update uses <M>{'\\sigma_1 = 0'}</M>; adding noise there leaves a grainy result.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="xt"
          prompt={
            <>
              In one dimension, <M>{'\\bar\\alpha_t = 0.64'}</M>, <M>{'x_0 = 2'}</M> and <M>{'\\varepsilon = -1'}</M>. What is <M>{'x_t'}</M>?
            </>
          }
          answer={1}
          tol={0.001}
          hint="√0.64 = 0.8 and √(1 − 0.64) = 0.6. Then x_t = 0.8·x₀ + 0.6·ε."
          solution={<M>{'x_t = 0.8 \\times 2 + 0.6 \\times (-1) = 1.6 - 0.6 = 1.0'}</M>}
        />
        <NumQ
          id="abar2"
          prompt={
            <>
              Two steps with <M>{'\\beta_1 = 0.1'}</M> and <M>{'\\beta_2 = 0.2'}</M>. What is <M>{'\\bar\\alpha_2'}</M>?
            </>
          }
          answer={0.72}
          tol={0.001}
          hint="ᾱ is the product of (1 − β) over the steps so far."
          solution={<M>{'\\bar\\alpha_2 = (1 - 0.1)(1 - 0.2) = 0.9 \\times 0.8 = 0.72'}</M>}
        />
        <MCQ
          id="objective"
          prompt="What does the denoising objective ask the network to do?"
          choices={[
            { t: 'Output the previous step x_{t−1} exactly', why: 'x_{t−1} involves fresh randomness, so no network can predict it exactly. The target is the noise that was added.' },
            { t: 'Predict the noise ε that was mixed into a training point', ok: true, why: 'Yes. The noisy input is built with the closed form, so each training example costs one network call, no simulation of the chain.' },
            { t: 'Tell real samples from generated ones', why: 'That is the GAN discriminator. Diffusion training has no adversary, only regression.' },
            { t: 'Maximise the exact log-likelihood through invertible layers', why: 'That is a normalizing flow. A diffusion network need not be invertible.' },
          ]}
        />
        <MCQ
          id="memorise"
          prompt="Figure 2 uses the exact optimal denoiser for its 200 training points. Why do its samples land on training points?"
          choices={[
            { t: 'Because the sampler has a bug', why: 'The sampler is standard. The behaviour comes from the denoiser being exact.' },
            { t: 'Because its target only knows the training points', ok: true, why: 'Right. Generalisation in real diffusion models comes from the network failing to fit this spiky optimum exactly and smoothing between examples.' },
            { t: 'Because there were not enough reverse steps', why: 'More steps make the samples land even more precisely on the training points.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Diffusion generates a whole sample by refining it many times. Autoregressive language models take the opposite route: they generate text one token at a time, each chosen from a
        probability distribution conditioned on everything before it.
      </Callout>
    </>
  )
}
