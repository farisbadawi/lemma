import { useMemo, useState } from 'react'
import { SURFACES, initOpt, optStep, type OptKind, type OptState } from '../math/optim'
import { usePersistent } from '../lib/store'
import { PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { contours, geoLevels, segPath } from '../ui/contour'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

/* ---------------- 1-D ---------------- */
const F1 = {
  bowl: { label: 'Parabola', tex: 'x^2', f: (x: number) => x * x, df: (x: number) => 2 * x, dom: [-3, 3, -0.6, 9] as [number, number, number, number] },
  wells: { label: 'Two wells', tex: '\\tfrac14x^4 - x^2 + 0.35x', f: (x: number) => x ** 4 / 4 - x * x + 0.35 * x, df: (x: number) => x ** 3 - 2 * x + 0.35, dom: [-2.4, 2.4, -1.8, 2.6] as [number, number, number, number] },
}
type F1Id = keyof typeof F1
const PRESETS_1D: { l: string; lr: number }[] = [
  { l: 'Converge', lr: 0.1 },
  { l: 'Oscillate', lr: 0.9 },
  { l: 'Diverge', lr: 1.05 },
]

function History({ vals, colors, label }: { vals: number[][]; colors: string[]; label: string }) {
  const n = Math.max(2, ...vals.map((v) => v.length))
  const fin = vals.flat().filter((v) => isFinite(v) && Math.abs(v) < 1e4)
  const lo = Math.min(0, ...fin)
  const hi = Math.max(lo + 1e-6, ...fin)
  return (
    <Plot dom={[0, n - 1, lo, hi + (hi - lo) * 0.08]} aspect={2.2} maxH={150} label={label} xlabel="step" ylabel="loss">
      {(s) => vals.map((v, k) => <path key={k} d={pathOf(s, v.map((y, i) => [i, y]))} fill="none" stroke={colors[k]} strokeWidth={1.8} />)}
    </Plot>
  )
}

export function GD1Figure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('gd1', { fn: 'bowl' as F1Id, x0: 2.5, lr: 0.1 })
  const F = F1[st.fn]
  const [path, setPath] = useState<number[]>([st.x0])
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(4)
  const x = path[path.length - 1]
  const diverged = !isFinite(x) || Math.abs(x) > 20
  const restart = (x0 = st.x0) => (setPlaying(false), setPath([x0]))
  const step = () =>
    setPath((p) => {
      const xt = p[p.length - 1]
      if (!isFinite(xt) || Math.abs(xt) > 20 || p.length > 300) return (setPlaying(false), p)
      const nx = xt - st.lr * F.df(xt)
      if (Math.abs(nx - xt) < 1e-6) setPlaying(false)
      return [...p, nx]
    })
  useLoop(step, playing, speed)
  const g = F.df(x)
  return (
    <Figure
      no={no}
      title="Gradient descent in one dimension"
      actions={<Seg value={st.fn} label="Function" options={(Object.keys(F1) as F1Id[]).map((k) => ({ v: k, l: F1[k].label }))} onChange={(fn) => (set((s) => ({ ...s, fn })), restart())} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(diverged ? '\\text{diverged: } |x_t| \\to \\infty' : `x_{t+1} = \\ca{${fmt(x, 3)}} - \\ce{${fmt(st.lr, 3)}}\\cdot\\cc{(${fmt(g, 3)})} = ${fmt(x - st.lr * g, 3)}`, true) }} />
          <Slider label="\eta\ \text{(learning rate)}" value={st.lr} min={0.01} max={1.2} log digits={3} color="var(--ce)" onChange={(lr) => (set((s) => ({ ...s, lr })), restart())} />
          <Seg value="" label="Learning-rate presets" options={PRESETS_1D.map((p) => ({ v: p.l, l: p.l }))} onChange={(l) => (set((s) => ({ ...s, fn: 'bowl', lr: PRESETS_1D.find((p) => p.l === l)!.lr })), restart())} />
          <Readout rows={[[<>Step <M>t</M></>, path.length - 1], [<>Position <M>{'x_t'}</M></>, diverged ? '∞' : fmt(x, 4)], [<>Loss there <M>{'f(x_t)'}</M></>, diverged ? '∞' : fmt(F.f(x), 4)]]} />
          <History vals={[path.map(F.f)]} colors={['var(--ca)']} label="Loss per step" />
        </>
      }
      foot={<PlayBar playing={playing} onPlay={setPlaying} onStep={step} onReset={() => (reset(), restart(2.5))} speed={speed} onSpeed={setSpeed} counter={diverged ? <span className="badge warn">Diverged</span> : `step ${path.length - 1}`} />}
    >
      <Plot dom={F.dom} aspect={1.5} label="Function with gradient descent iterates" xlabel="x" ylabel="f(x)">
        {(s) => (
          <>
            <path d={fnPath(s, F.f)} fill="none" stroke="var(--ink)" strokeWidth={2} />
            <path d={pathOf(s, path.slice(-60).map((p) => [p, F.f(p)]))} fill="none" stroke="var(--ca)" strokeOpacity={0.5} strokeWidth={1.2} />
            {path.slice(-60).map((p, i, a) => isFinite(p) && <circle key={i} cx={s.x(p)} cy={s.y(F.f(p))} r={i === a.length - 1 ? 0 : 3} fill="var(--ca)" opacity={0.3 + (0.7 * i) / a.length} />)}
            {!diverged && <path d={fnPath(s, (t) => F.f(x) + g * (t - x))} stroke="var(--cc)" strokeWidth={1.4} fill="none" strokeDasharray="5 4" />}
            {!diverged && <Handle s={s} x={x} y={F.f(x)} label="Starting point" onMove={(nx) => (set((q) => ({ ...q, x0: +nx.toFixed(3) })), restart(+nx.toFixed(3)))} />}
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------------- 2-D with optimizers ---------------- */
const OPTS: { k: OptKind; l: string; c: string }[] = [
  { k: 'gd', l: 'Gradient descent', c: 'var(--ca)' },
  { k: 'momentum', l: 'Momentum', c: 'var(--cb)' },
  { k: 'rmsprop', l: 'RMSProp', c: 'var(--cd)' },
  { k: 'adam', l: 'Adam', c: 'var(--ce)' },
]

export function GD2Figure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('gd2', { surf: 'ravine', start: [-2.6, 1.2], lr: 0.18, opt: 'gd' as OptKind, race: false })
  const S = SURFACES.find((s) => s.id === st.surf)!
  const active = st.race ? OPTS.map((o) => o.k) : [st.opt]
  const init = () => Object.fromEntries(OPTS.map((o) => [o.k, { st: initOpt(st.start), path: [st.start] }])) as Record<OptKind, { st: OptState; path: number[][] }>
  const [runs, setRuns] = useState(init)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(6)
  const restart = (start = st.start) => {
    setPlaying(false)
    setRuns(Object.fromEntries(OPTS.map((o) => [o.k, { st: initOpt(start), path: [start] }])) as typeof runs)
  }
  const step = () =>
    setRuns((r) => {
      const out = { ...r }
      let any = false
      for (const k of active) {
        const cur = r[k]
        const x = cur.st.x
        if (!x.every((v) => isFinite(v) && Math.abs(v) < 1e3) || cur.path.length > 500) continue
        const g = S.grad(x)
        if (Math.hypot(...g) < 1e-5) continue
        any = true
        const ns = optStep(cur.st, g, { kind: k, lr: st.lr })
        out[k] = { st: ns, path: [...cur.path, ns.x] }
      }
      if (!any) setPlaying(false)
      return out
    })
  useLoop(step, playing, speed)
  const { iso, lo, hi } = useMemo(() => {
    const [a, b, c, d] = S.dom
    const vals: number[] = []
    for (let i = 0; i <= 40; i++) for (let j = 0; j <= 40; j++) vals.push(S.f([a + ((b - a) * i) / 40, c + ((d - c) * j) / 40]))
    const lo = Math.min(...vals)
    const hi = Math.max(...vals)
    const levels = S.id === 'saddle' ? Array.from({ length: 16 }, (_, i) => -7 + i * 0.9) : geoLevels(lo, hi, 16)
    return { iso: contours((x, y) => S.f([x, y]), S.dom, levels), lo, hi }
  }, [S])
  const main = runs[st.opt]
  const cur = main.st.x
  const bad = !cur.every((v) => isFinite(v) && Math.abs(v) < 1e3)
  return (
    <Figure
      no={no}
      title="Optimizers on a loss landscape"
      actions={<Seg value={st.surf} label="Landscape" options={SURFACES.map((s) => ({ v: s.id, l: s.label }))} onChange={(surf) => { const s2 = SURFACES.find((s) => s.id === surf)!; set((q) => ({ ...q, surf, start: s2.start })); restart(s2.start) }} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`f = ${S.tex}`, true) }} />
          <div className="hint">{S.note}</div>
          <Seg value={st.opt} label="Optimizer" options={OPTS.map((o) => ({ v: o.k, l: o.l.replace('Gradient descent', 'GD') }))} onChange={(opt) => (set((q) => ({ ...q, opt })), restart())} />
          <Slider label="\eta\ \text{(learning rate)}" value={st.lr} min={0.001} max={1.5} log digits={3} color="var(--ce)" onChange={(lr) => (set((q) => ({ ...q, lr })), restart())} />
          <Toggle checked={st.race} onChange={(race) => (set((q) => ({ ...q, race })), restart())}>
            Race all four optimizers
          </Toggle>
          <Readout rows={[[<>Position <M>{'\\mathbf x_t'}</M></>, bad ? '∞' : `(${fmt(cur[0])}, ${fmt(cur[1])})`], [<>Loss there <M>{'f(\\mathbf x_t)'}</M></>, bad ? '∞' : fmt(S.f(cur), 4)], [<>Steepness <M>{'\\|\\nabla f\\|'}</M></>, bad ? '∞' : fmt(Math.hypot(...S.grad(cur)), 4)]]} />
          <History vals={active.map((k) => runs[k].path.map((p) => S.f(p)))} colors={active.map((k) => OPTS.find((o) => o.k === k)!.c)} label="Loss per step" />
          {st.race && (
            <div className="hint" style={{ display: 'flex', flexWrap: 'wrap', gap: 10 }}>
              {OPTS.map((o) => (
                <span key={o.k}>
                  <i className="swatch" style={{ background: o.c }} />
                  {o.l}
                </span>
              ))}
            </div>
          )}
        </>
      }
      foot={<PlayBar playing={playing} onPlay={setPlaying} onStep={step} onReset={() => (reset(), restart(SURFACES.find((s) => s.id === 'ravine')!.start))} speed={speed} onSpeed={setSpeed} counter={bad ? <span className="badge warn">Diverged</span> : `step ${main.path.length - 1}`} />}
    >
      <Plot dom={S.dom} equal maxH={500} label="Contour map with optimizer trajectories" xlabel="x" ylabel="y" heat={{ key: S.id, f: (x, y) => Math.log1p(S.f([x, y]) - lo) / Math.log1p(hi - lo), colors: ['--paper', '--cb'], alpha: 0.26, paths: active.map((k) => ({ pts: runs[k].path, color: OPTS.find((o) => o.k === k)!.c })) }}>
        {(s) => (
          <>
            {iso.map((c, i) => (
              <path key={i} d={segPath(s, c.segs)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.4} />
            ))}
            {active.map((k) => {
              const o = OPTS.find((q) => q.k === k)!
              const p = runs[k].path
              return (
                <g key={k}>
                  <path d={pathOf(s, p)} fill="none" stroke={o.c} strokeWidth={2} strokeLinejoin="round" />
                  {p.length < 120 && p.map((q, i) => <circle key={i} cx={s.x(q[0])} cy={s.y(q[1])} r={2.4} fill={o.c} />)}
                </g>
              )
            })}
            <Handle s={s} x={st.start[0]} y={st.start[1]} color="var(--ink)" shape="diamond" label="Starting point" onMove={(x, y) => { const p = [+x.toFixed(2), +y.toFixed(2)]; set((q) => ({ ...q, start: p })); restart(p) }} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <GD2Figure />
    <GD1Figure />
  </>
)

export default function GradientDescent() {
  return (
    <>
      <Question>Most models have no formula for their best parameters. How do we find the bottom of a loss surface we cannot see all at once?</Question>
      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Imagine standing on a hillside in fog. You cannot see the valley, but you can feel which way the ground slopes under your feet. Take a step downhill, feel again, repeat. That is
          gradient descent: the gradient gives the uphill direction, so step the opposite way.
        </p>
        <p>
          The one decision you must make is how big each step is: the <Term t="lr">learning rate</Term> <M>\eta</M> (eta). Too small and you crawl. Too large and you overshoot the bottom,
          landing on the opposite wall, possibly higher than where you started.
        </p>
      </Section>
      <Predict prompt={<>On the parabola, choose the Diverge preset (<M>{'\\eta = 1.05'}</M>) and press Play. Where do the iterates go?</>} answer={2} why="The step is too big. Each jump lands on the other side of the valley and a little higher than before, so the loss keeps growing." options={['To the minimum, slowly', 'They bounce side to side forever at the same height', 'They bounce side to side, climbing higher']} reveal="Compare all three presets. The derivation below predicts the exact thresholds: 0.5 for oscillation, 1 for divergence." />
      <GD1Figure no="1" />

      <Section id="math" no="§2" title="The update rule">
        <MB>{'\\ca{\\theta_{t+1}} = \\ca{\\theta_t} - \\ce{\\eta}\\,\\cc{\\nabla L(\\theta_t)}'}</MB>
        <p>
          <M>{'\\theta_t'}</M> is the parameter vector after <M>t</M> steps, <M>{'\\nabla L(\\theta_t)'}</M> the gradient of the loss there, and <M>\eta &gt; 0</M> the learning rate. The minus sign
          turns “uphill” into “downhill”. Each coordinate moves in proportion to how strongly the loss depends on it.
        </p>
        <h3>Why the thresholds are 0.5 and 1</h3>
        <Steps
          rows={[
            ['x_{t+1} = x_t - \\eta\\cdot 2x_t', 'For f(x) = x², f′(x) = 2x.'],
            ['x_{t+1} = (1 - 2\\eta)\\,x_t', 'Factor out xₜ. Every step multiplies x by the same number r = 1 − 2η.'],
            ['x_t = (1-2\\eta)^t\\,x_0', 'Apply the step t times.'],
            ['|1 - 2\\eta| < 1 \\iff 0 < \\eta < 1', 'xₜ shrinks to 0 only if |r| < 1. At η = 1, r = −1: endless bouncing. Beyond 1, |r| > 1: divergence.'],
            ['\\tfrac12 < \\eta < 1 \\Rightarrow r < 0', 'A negative r flips the sign every step: the iterates oscillate across the minimum while still converging.'],
          ]}
        />
        <p>
          For a general bowl with second derivative (curvature) <M>c</M>, the same argument gives <M>{'r = 1 - \\eta c'}</M> and the condition <M>{'\\eta < 2/c'}</M>. Sharper bowls demand smaller
          steps. Keep that in mind for the next figure.
        </p>
        <Worked>
          On <M>{'f(x) = x^2'}</M> from <M>{'x_0 = 1'}</M> with <M>{'\\eta = 0.1'}</M>: <M>{'r = 0.8'}</M>, so <M>{'x_1 = 0.8'}</M>, <M>{'x_2 = 0.64'}</M>, <M>{'x_3 = 0.512'}</M>. Each step removes
          20% of the remaining distance: fast at first in absolute terms, then ever smaller steps, because the gradient itself shrinks near the minimum.
        </Worked>
      </Section>

      <Section id="landscapes" no="§3" title="Two dimensions and harder landscapes">
        <p>
          In two dimensions the iterates move on a contour map. The interesting cases are the ones where plain gradient descent struggles. On the <strong>narrow valley</strong> the curvature is
          10 times larger across the valley than along it. The learning rate must be small enough for the steep direction (<M>{'\\eta < 2/10'}</M>), which makes progress along the shallow
          direction painfully slow, and the path zig-zags. This is <em>ill-conditioning</em>, and it is the main reason better optimizers exist.
        </p>
        <GD2Figure no="2" />
        <h3>Momentum, RMSProp and Adam</h3>
        <MB>{'\\begin{aligned} &\\textbf{Momentum:} && \\mathbf v_{t} = \\beta\\mathbf v_{t-1} + \\mathbf g_t, && \\theta_{t+1} = \\theta_t - \\eta\\,\\mathbf v_t \\\\ &\\textbf{RMSProp:} && \\mathbf s_{t} = \\beta_2\\mathbf s_{t-1} + (1-\\beta_2)\\mathbf g_t^2, && \\theta_{t+1} = \\theta_t - \\eta\\,\\mathbf g_t / (\\sqrt{\\mathbf s_t} + \\epsilon) \\\\ &\\textbf{Adam:} && \\text{both, with bias correction} && \\theta_{t+1} = \\theta_t - \\eta\\,\\hat{\\mathbf m}_t / (\\sqrt{\\hat{\\mathbf s}_t} + \\epsilon) \\end{aligned}'}</MB>
        <p>
          Here <M>{'\\mathbf g_t'}</M> is the gradient at step <M>t</M>, squares and square roots act on each coordinate separately, and <M>{'\\beta, \\beta_2'}</M> (typically 0.9 and 0.999 in Adam; RMSProp usually takes <M>{'\\beta_2'}</M> between 0.9 and 0.99)
          control how long the running averages remember. The tiny number <M>\epsilon</M> (epsilon), such as <M>{'10^{-8}'}</M>, prevents division by zero, and a hat marks an average after bias correction (explained below).
        </p>
        <ul>
          <li>
            <strong>
              <Term t="momentum">Momentum</Term>
            </strong>{' '}
            keeps a velocity. Zig-zag components alternate sign and cancel in the running sum; the consistent downhill component accumulates. Try it on the narrow valley with a small learning rate such as 0.01: plain gradient descent needs about 290 steps to bring the loss below 0.01, momentum about 50. At the default 0.18 momentum overshoots and is the slower of the two.
          </li>
          <li>
            <strong>RMSProp</strong> divides each coordinate's step by the recent size of that coordinate's gradient. Steep directions get smaller steps, shallow ones larger: a cheap fix for
            ill-conditioning.
          </li>
          <li>
            <strong>
              <Term t="adam">Adam</Term>
            </strong>{' '}
            combines both. Its first step has size about <M>\eta</M> in every coordinate regardless of gradient scale, which is why it tolerates poorly scaled problems.
          </li>
        </ul>
        <Deeper title="Why Adam needs bias correction">
          <p>
            The running average starts at <M>{'\\mathbf m_0 = 0'}</M>. After one step, <M>{'\\mathbf m_1 = (1-\\beta_1)\\mathbf g_1'}</M>, which is only 10% of the gradient when{' '}
            <M>{'\\beta_1 = 0.9'}</M>. In general, if gradients were constant, <M>{'\\mathbf m_t = (1-\\beta_1^t)\\,\\mathbf g'}</M> (a geometric series). Dividing by{' '}
            <M>{'1-\\beta_1^t'}</M> removes exactly that shrinkage: <M>{'\\hat{\\mathbf m}_t = \\mathbf m_t/(1-\\beta_1^t)'}</M>. The correction fades as <M>{'\\beta_1^t \\to 0'}</M>.
          </p>
        </Deeper>
        <Callout label="Higher dimensions">
          A real network has millions of parameters, so the landscape cannot be drawn. The update rule is identical, applied to every coordinate at once. In high dimensions, points with zero
          gradient are far more often <Term t="saddle">saddle points</Term> than local minima: try the Saddle landscape and watch gradient descent stall near the centre before escaping.
        </Callout>
      </Section>

      <Section id="ml" no="§4" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Almost every deep network is trained by a descendant of this loop.</strong> The gradient comes from backpropagation; the update is usually Adam or SGD with momentum.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Data enters through the gradient.</strong> The loss is an average over training examples, so its gradient is an average too. Stochastic gradient descent estimates it from a
            small random batch at each step: noisier, but far cheaper per step.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§5" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Treating the learning rate as a detail.</strong> It is usually the most important hyperparameter. A factor of 2 can separate convergence from divergence.
            </>,
            <>
              <strong>Expecting a fixed step length.</strong> The step is <M>{'\\eta\\,\\nabla L'}</M>, so it shrinks automatically as the gradient shrinks near a minimum.
            </>,
            <>
              <strong>Blaming local minima for every stall.</strong> In high dimensions, badly conditioned valleys, plateaus and saddle points are often the real cause.
            </>,
            <>
              <strong>Ignoring feature scales.</strong> If one input is measured in thousands and another in fractions, the loss surface becomes a narrow valley. Standardizing features rounds
              the bowl.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§6" title="Check your understanding">
        <NumQ id="onestep" prompt={<>Gradient descent on <M>{'f(x) = x^2'}</M> from <M>{'x_0 = 2'}</M> with <M>{'\\eta = 0.25'}</M>. What is <M>{'x_1'}</M>?</>} answer={1} tol={0} hint="f′(2) = 4. Subtract η times that from 2." solution={<M>{'x_1 = 2 - 0.25\\cdot 4 = 1'}</M>} />
        <NumQ id="maxlr" prompt={<>For <M>{'f(x) = 3x^2'}</M>, what is the limit below which every positive learning rate converges? (At the limit itself, gradient descent bounces forever.)</>} answer={1 / 3} tol={0.01} hint="The curvature is c = f″(x) = 6. Use η < 2/c." solution={<M>{'\\eta < 2/6 = 1/3 \\approx 0.333'}</M>} />
        <MCQ
          id="zigzag"
          prompt="On the narrow valley, plain gradient descent zig-zags across the valley. What is the underlying cause?"
          choices={[
            { t: 'The learning rate is too small', why: 'A smaller rate reduces zig-zag but makes progress along the valley even slower. The root cause is the shape.' },
            { t: 'The curvature differs greatly between directions', ok: true, why: 'The steep direction limits η, so the iterates overshoot across the valley while crawling along it. Momentum, RMSProp, Adam or feature scaling all address this.' },
            { t: 'The function is not convex', why: '0.5x² + 5y² is convex. Convex problems can still be badly conditioned.' },
          ]}
        />
        <MCQ
          id="mom"
          prompt="Why does momentum reduce zig-zagging?"
          choices={[
            { t: 'It uses a smaller learning rate', why: 'Momentum keeps the same η; it changes the direction of the step.' },
            { t: 'Zig-zag components cancel, consistent ones add up', ok: true, why: 'Across the valley the gradient flips sign every step, so those components cancel in v. Along the valley they agree and add up.' },
            { t: 'It computes the exact minimum along each direction', why: 'That would be a line search. Momentum only averages past gradients.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">With a loss and a way to minimize it, we can train a classifier. Logistic regression does that by turning a dot product into a probability.</Callout>
    </>
  )
}
