import { useMemo, useState } from 'react'
import { FNS1, SURFACES } from '../math/optim'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { contours, geoLevels, segPath } from '../ui/contour'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, fnPath } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

export function SecantFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('deriv1', { fn: 'cubic', x: 1.5, h: 1 })
  const [playing, setPlaying] = useState(false)
  const F = FNS1.find((f) => f.id === st.fn)!
  const { f, df } = F
  const [x0, x1] = F.dom
  const ys = useMemo(() => Array.from({ length: 200 }, (_, i) => f(x0 + ((x1 - x0) * i) / 199)), [f, x0, x1])
  const lo = Math.min(...ys)
  const hi = Math.max(...ys)
  const padY = (hi - lo) * 0.15 + 0.5
  const dom: [number, number, number, number] = [x0, x1, lo - padY, hi + padY]
  const sec = (f(st.x + st.h) - f(st.x)) / st.h
  const tan = df(st.x)
  useLoop(() => set((s) => (s.h <= 0.0011 ? (setPlaying(false), s) : { ...s, h: Math.max(0.001, +(s.h * 0.9).toFixed(5)) })), playing, 12)
  return (
    <Figure
      no={no}
      title="From secant to tangent: the derivative as a limit"
      actions={<Seg value={st.fn} label="Function" options={FNS1.map((g) => ({ v: g.id, l: g.label }))} onChange={(fn) => set((s) => ({ ...s, fn, x: 1.5 }))} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`f(x) = ${F.tex}`, true) }} />
          <Slider label="x\ \text{(point on the curve)}" value={st.x} min={x0 + 0.2} max={x1 - 0.2} color="var(--ca)" onChange={(x) => set((s) => ({ ...s, x }))} />
          <Slider label="h\ \text{(gap to second point)}" value={st.h} min={0.001} max={2} log digits={3} color="var(--cb)" onChange={(h) => set((s) => ({ ...s, h }))} />
          <Readout
            rows={[
              [<Key c="cb" name="Secant slope">{'\\frac{f(x+h)-f(x)}{h}'}</Key>, fmt(sec, 4)],
              [<Key c="cc" name="Tangent slope">{"f'(x)"}</Key>, fmt(tan, 4)],
              ['Gap', fmt(Math.abs(sec - tan), 4)],
            ]}
          />
          <div className="hint">{st.fn === 'abs' && Math.abs(st.x) < 0.25 ? 'Near x = 0 the slopes from the left (−1) and right (+1) disagree: |x| has no derivative at 0.' : 'Shrink h and the blue secant rotates onto the gold tangent. The gap shrinks roughly in proportion to h.'}</div>
        </>
      }
      foot={<PlayBar playing={playing} onPlay={setPlaying} onReset={() => (setPlaying(false), reset())} counter={`h = ${fmt(st.h, 4)}`} />}
    >
      <Plot dom={dom} aspect={1.5} label="Function with secant and tangent lines" xlabel="x" ylabel="f(x)">
        {(s) => (
          <>
            <path d={fnPath(s, f)} fill="none" stroke="var(--ink)" strokeWidth={2} />
            <path d={fnPath(s, (x) => f(st.x) + tan * (x - st.x))} fill="none" stroke="var(--cc)" strokeWidth={2} />
            <path d={fnPath(s, (x) => f(st.x) + sec * (x - st.x))} fill="none" stroke="var(--cb)" strokeWidth={1.6} strokeDasharray="6 4" />
            <line x1={s.x(st.x)} x2={s.x(st.x + st.h)} y1={s.y(f(st.x))} y2={s.y(f(st.x))} stroke="var(--ink-3)" strokeDasharray="2 3" />
            <line x1={s.x(st.x + st.h)} x2={s.x(st.x + st.h)} y1={s.y(f(st.x))} y2={s.y(f(st.x + st.h))} stroke="var(--ink-3)" strokeDasharray="2 3" />
            <circle cx={s.x(st.x + st.h)} cy={s.y(f(st.x + st.h))} r={5} fill="var(--cb)" />
            <Handle s={s} x={st.x} y={f(st.x)} label="Point x on the curve" onMove={(x) => set((q) => ({ ...q, x: +Math.max(x0 + 0.2, Math.min(x1 - 0.2, x)).toFixed(3) }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

const SURF2 = SURFACES.filter((s) => ['bowl', 'ravine', 'saddle', 'twomin'].includes(s.id))

export function GradientFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('deriv2', { surf: 'twomin', p: [0.9, 0.8], dir: 0.6 })
  const S = SURF2.find((s) => s.id === st.surf) ?? SURF2[0]
  const g = S.grad(st.p)
  const u = [Math.cos(st.dir), Math.sin(st.dir)]
  const Du = g[0] * u[0] + g[1] * u[1]
  const gn = Math.hypot(g[0], g[1])
  const { levels, lo, hi } = useMemo(() => {
    const vals: number[] = []
    const [a, b, c, d] = S.dom
    for (let i = 0; i <= 40; i++) for (let j = 0; j <= 40; j++) vals.push(S.f([a + ((b - a) * i) / 40, c + ((d - c) * j) / 40]))
    const lo = Math.min(...vals)
    const hi = Math.max(...vals)
    const levels = S.id === 'saddle' ? Array.from({ length: 15 }, (_, i) => -6 + i * 0.9) : geoLevels(lo, hi, 14)
    return { levels, lo, hi }
  }, [S])
  const iso = useMemo(() => contours((x, y) => S.f([x, y]), S.dom, levels), [S, levels])
  const k = 0.35 // arrow display scale: drawn length = 0.35 × |∇f| (capped)
  const sc = Math.min(k, 1.6 / Math.max(gn, 1e-9))
  return (
    <Figure
      no={no}
      title="The gradient on a surface"
      actions={
        <>
          <Seg value={st.surf} label="Surface" options={SURF2.map((x) => ({ v: x.id, l: x.label }))} onChange={(surf) => set((q) => ({ ...q, surf }))} />
          <button className="btn ghost" onClick={reset} aria-label="Reset">
            <Icon name="reset" size={13} />
          </button>
        </>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`f(x,y) = ${S.tex}`, true) }} />
          <Readout
            rows={[
              [<>Slope along x <M>{'\\partial f/\\partial x'}</M></>, fmt(g[0], 3)],
              [<>Slope along y <M>{'\\partial f/\\partial y'}</M></>, fmt(g[1], 3)],
              [<Key c="cc" name="Steepest slope">{'\\|\\nabla f\\|'}</Key>, fmt(gn, 3)],
              [<Key c="ce" name="Slope along u">{'D_{\\mathbf u} f = \\nabla f\\cdot\\mathbf u'}</Key>, fmt(Du, 3)],
            ]}
          />
          <Slider label="\text{direction of }\mathbf u\text{ (rad)}" value={st.dir} min={-Math.PI} max={Math.PI} color="var(--ce)" onChange={(dir) => set((q) => ({ ...q, dir }))} />
          <div className="hint">
            Drag the point. The gold arrow is <M>{'\\nabla f'}</M>, always perpendicular to the contour line through the point. Turn <M>{'\\mathbf u'}</M>: the rate of change peaks when{' '}
            <M>{'\\mathbf u'}</M> lines up with the gradient and is zero along the contour.
          </div>
        </>
      }
    >
      <Plot dom={S.dom} equal maxH={480} label="Contour plot with gradient arrow" xlabel="x" ylabel="y" heat={{ key: S.id, f: (x, y) => Math.log1p(S.f([x, y]) - lo) / Math.log1p(hi - lo), colors: ['--paper', '--cc'], alpha: 0.5, points: [{ p: st.p, color: '--ca' }] }}>
        {(s) => (
          <>
            {iso.map((c, i) => (
              <path key={i} d={segPath(s, c.segs)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.45} strokeWidth={1} />
            ))}
            <Arrow s={s} from={st.p} to={[st.p[0] + u[0] * 0.9, st.p[1] + u[1] * 0.9]} color="var(--ce)" width={2} />
            <Arrow s={s} from={st.p} to={[st.p[0] + g[0] * sc, st.p[1] + g[1] * sc]} color="var(--cc)" width={3} />
            <Handle s={s} x={st.p[0]} y={st.p[1]} color="var(--ca)" label="Point on the surface" onMove={(x, y) => set((q) => ({ ...q, p: [+x.toFixed(3), +y.toFixed(3)] }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <GradientFigure />
    <SecantFigure />
  </>
)

export default function Derivatives() {
  return (
    <>
      <Question>If I nudge an input a little, how much does the output change? And with many inputs, which way should I nudge to increase the output fastest?</Question>
      <Section id="intuition" no="§1" title="Intuition">
        <p>
          For a straight line, “how fast does the output change?” has one answer: the slope, rise over run. A curve has a different steepness at every point. The trick is to zoom in.
          Close enough to any smooth point, a curve is indistinguishable from a straight line, and the slope of that line is the <Term t="derivative">derivative</Term>.
        </p>
        <p>
          You cannot measure the slope at a single point directly, since rise over run needs two points. So take a second point a small step <M>h</M> away, compute the slope of the line through
          both (a <em>secant</em>), and watch what happens as <M>h</M> shrinks.
        </p>
      </Section>
      <Predict prompt="On the Cubic, put x at 1.5 and press Play to shrink h. Will the secant slope settle on a value, or keep changing?" answer={0} why="Zoom in far enough on a smooth curve and it looks like a straight line. So as h shrinks, the slope between the two points settles on the slope of that line." options={['Settles on a value', 'Keeps changing']} reveal="Notice the gap column: it shrinks steadily as h shrinks. The value it settles on is f′(x)." />
      <SecantFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <MB>{"\\cc{f'(x)} = \\lim_{h\\to 0}\\cb{\\frac{f(x+h)-f(x)}{h}}"}</MB>
        <p>
          Read <M>{'\\lim_{h\\to0}'}</M> as “the value this expression approaches as <M>h</M> gets arbitrarily close to zero” (a <Term t="limit">limit</Term>). We never set <M>h=0</M>{' '}
          (that would divide by zero); we ask where the secant slopes are heading. The notations <M>{"f'(x)"}</M> and <M>{'\\frac{df}{dx}'}</M> mean the same thing. Applying the definition to
          common functions gives rules you will use constantly:
        </p>
        <MB>{"\\begin{array}{lll} f(x) & f'(x) & \\text{why} \\\\ \\hline x^n & n x^{n-1} & \\text{expand }(x+h)^n\\text{; only the }h^1\\text{ term survives} \\\\ e^x & e^x & \\text{the exponential's growth rate equals its value} \\\\ \\ln x & 1/x & \\text{inverse of } e^x \\\\ a f + b g & a f' + b g' & \\text{limits split over sums} \\\\ f\\,g & f'g + f g' & \\text{each factor's change, the other held fixed} \\\\ f(g(x)) & f'(g(x))\\,g'(x) & \\text{chain rule: rates multiply} \\end{array}"}</MB>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p>
            Find the derivative of <M>{'f(x) = x^2'}</M> at <M>{'x = 3'}</M> straight from the definition.
          </p>
          <Steps
            rows={[
              ['\\frac{f(3+h)-f(3)}{h} = \\frac{(3+h)^2 - 9}{h}', 'Substitute into the secant slope.'],
              ['= \\frac{9 + 6h + h^2 - 9}{h}', 'Expand the square.'],
              ['= \\frac{6h + h^2}{h} = 6 + h', 'Cancel the 9s, then divide by h (allowed because h ≠ 0).'],
              ['\\lim_{h\\to0}(6+h) = 6', 'As h shrinks, 6 + h approaches 6. So f′(3) = 6, matching the rule 2x.'],
            ]}
          />
          <p style={{ margin: 0 }}>
            The leftover <M>h</M> is exactly the “gap” the figure reports: for <M>{'x^2'}</M> the secant slope overshoots the true slope by precisely <M>h</M>.
          </p>
        </Worked>
      </Section>

      <Section id="gradient" no="§4" title="Many inputs: partial derivatives and the gradient">
        <p>
          A loss function depends on many parameters at once. Hold all inputs fixed except one and differentiate as usual: that is a <Term t="partial">partial derivative</Term>, written{' '}
          <M>{'\\partial f/\\partial x'}</M>. Stack all the partials into a vector and you get the <Term t="gradient">gradient</Term>:
        </p>
        <MB>{'\\cc{\\nabla f(x, y)} = \\begin{pmatrix} \\partial f/\\partial x \\\\ \\partial f/\\partial y \\end{pmatrix}'}</MB>
        <p>
          How fast does <M>f</M> change if you walk in some unit direction <M>{'\\mathbf u'}</M>? To first order, the change is a weighted sum of the partials, which is a dot product:
          the <Term t="directional">directional derivative</Term> <M>{'D_{\\mathbf u}f = \\nabla f\\cdot\\mathbf u'}</M>.
        </p>
        <GradientFigure no="2" />
        <p>Why does the gradient point in the direction of steepest ascent? The dot product lesson gives the answer in three lines:</p>
        <Steps
          rows={[
            ['D_{\\mathbf u} f = \\nabla f \\cdot \\mathbf u', 'Rate of change along unit direction u.'],
            ['= \\|\\nabla f\\|\\,\\|\\mathbf u\\|\\cos\\theta = \\|\\nabla f\\|\\cos\\theta', 'Geometric form of the dot product; ‖u‖ = 1.'],
            ['\\max_{\\mathbf u} D_{\\mathbf u} f = \\|\\nabla f\\| \\text{ at } \\theta = 0', 'cos θ is largest (1) when u points along ∇f. At θ = 90° the rate is 0: that direction runs along the contour line.'],
          ]}
        />
        <Worked>
          For <M>{'f(x,y) = x^2 + 3xy'}</M> at <M>{'(1, 2)'}</M>: treating <M>y</M> as a constant, <M>{'\\partial f/\\partial x = 2x + 3y = 8'}</M>. Treating <M>x</M> as constant,{' '}
          <M>{'\\partial f/\\partial y = 3x = 3'}</M>. So <M>{'\\nabla f(1,2) = (8, 3)'}</M>, and walking along <M>{'\\mathbf u = (0, 1)'}</M> changes <M>f</M> at rate <M>{'(8,3)\\cdot(0,1) = 3'}</M>.
        </Worked>
        <Deeper title="Why the power rule works for every positive whole number n">
          <p>
            By the binomial theorem, <M>{'(x+h)^n = x^n + n x^{n-1} h + \\binom{n}{2}x^{n-2}h^2 + \\dots + h^n'}</M>. Subtract <M>{'x^n'}</M> and divide by <M>h</M>: you get{' '}
            <M>{'n x^{n-1}'}</M> plus terms that each still contain at least one factor of <M>h</M>. Those vanish in the limit, leaving <M>{'n x^{n-1}'}</M>.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Training is gradient computation.</strong> A model's loss is a function of its parameters. The gradient of the loss with respect to the parameters says, for every weight at
            once, which way to nudge it to increase the loss. Gradient descent steps the opposite way.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Gradient checking uses the secant.</strong> To test a hand-written backward pass, compare it to <M>{'(f(x+h)-f(x-h))/2h'}</M>, the central difference. Lemma's own test suite does
            this for many of the derivatives in these lessons.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Stepping along the gradient to reduce loss.</strong> The gradient points uphill. Minimizing means moving along <M>{'-\\nabla f'}</M>.
            </>,
            <>
              <strong>Forgetting to hold other variables fixed.</strong> In <M>{'\\partial(x^2 y)/\\partial x'}</M>, <M>y</M> is a constant, so the answer is <M>{'2xy'}</M>, not <M>{'2x'}</M> and not{' '}
              <M>{'2xy + x^2'}</M>.
            </>,
            <>
              <strong>Using a tiny h in floating point.</strong> Below about <M>{'10^{-8}'}</M>, <M>{'f(x+h)-f(x)'}</M> loses most of its significant digits (catastrophic cancellation) and the
              estimate gets <em>worse</em>. Central differences with <M>{'h\\approx10^{-5}'}</M> are the practical sweet spot.
            </>,
            <>
              <strong>Assuming every function has a derivative everywhere.</strong> <M>{'|x|'}</M> and ReLU have a corner at 0. Frameworks pick a convention there (usually 0).
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ id="cube" prompt={<>What is the derivative of <M>{'f(x) = x^3'}</M> at <M>{'x = 2'}</M>?</>} answer={12} tol={0} hint="Power rule: bring the exponent down and reduce it by one, then substitute x = 2." solution={<M>{"f'(x) = 3x^2,\\; f'(2) = 3\\cdot4 = 12"}</M>} />
        <NumQ id="partial" prompt={<>For <M>{'f(x, y) = x^2 y'}</M>, compute <M>{'\\partial f/\\partial x'}</M> at <M>{'(3, 1)'}</M>.</>} answer={6} tol={0} hint="Treat y as a constant multiplier while differentiating x²." solution={<M>{'\\partial f/\\partial x = 2xy = 2\\cdot3\\cdot1 = 6'}</M>} />
        <MCQ
          id="contour"
          prompt="At some point the gradient of a loss is (4, 0). Which direction leaves the loss unchanged to first order?"
          choices={[
            { t: '(1, 0)', why: 'That is along the gradient: the loss increases at rate 4.' },
            { t: '(0, 1)', ok: true, why: '(4,0)·(0,1) = 0. Moving perpendicular to the gradient follows the contour line, so the loss is unchanged to first order.' },
            { t: '(−1, 0)', why: 'That is the steepest descent direction: the loss decreases at rate 4.' },
          ]}
        />
        <MCQ
          id="lengrad"
          prompt="What does the length of the gradient tell you?"
          choices={[
            { t: 'How far you are from the minimum', why: 'Not in general. A flat region far from the minimum can have a tiny gradient.' },
            { t: 'The rate of increase in the steepest direction', ok: true, why: 'From D_u f = ‖∇f‖ cos θ, the maximum rate is ‖∇f‖, achieved when u points along the gradient.' },
            { t: 'The value of the function', why: 'The gradient describes how f changes, not what f equals.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">The gradient tells us how a function responds to its inputs. Linear regression gives you a function worth differentiating: the loss of a model fitted to data.</Callout>
    </>
  )
}
