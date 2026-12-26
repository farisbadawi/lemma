import { useMemo, useState } from 'react'
import { analyticGrad, centralDiff, errorModel, forwardDiff, lossFn, relErr, sharedDigits, sweep, verdict, type Bug, type Prec } from '../math/gradcheck'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath, pathOf } from '../ui/Plot'
import { useGlide } from '../ui/motion'
import { M, MB, fmt, tex } from '../ui/Tex'

const BUGS: { v: Bug; l: string }[] = [
  { v: 'none', l: 'Correct' },
  { v: 'half', l: 'Forgot the ½' },
  { v: 'sigma', l: 'σ instead of σ′' },
  { v: 'chain', l: 'Dropped dz/dw' },
  { v: 'approx', l: 'Approximate σ′' },
]
const BUG_TEX: Record<Bug, string> = {
  none: '(\\sigma - y)\\,\\sigma(1-\\sigma)\\,x',
  half: '2(\\sigma - y)\\,\\sigma(1-\\sigma)\\,x',
  sigma: '(\\sigma - y)\\,\\sigma\\,x',
  chain: '(\\sigma - y)\\,\\sigma(1-\\sigma)',
  approx: '(\\sigma - y)\\,(\\tfrac14 - \\tfrac{z^2}{16})\\,x',
}
/** Number in TeX: plain when moderate, a × 10^k otherwise. */
const sci = (x: number, d = 2) => {
  if (x === 0 || !Number.isFinite(x)) return fmt(x)
  const k = Math.floor(Math.log10(Math.abs(x)))
  return k < -2 || k > 3 ? `${(x / 10 ** k).toFixed(d)}\\times10^{${k}}` : x.toPrecision(d + 2)
}
const VERDICT = { pass: { c: 'ok', t: 'pass' }, warn: { c: '', t: 'suspicious' }, fail: { c: 'warn', t: 'fail' } } as const

/** Two numbers printed digit by digit; the digits they share are greyed out, because subtraction cancels them. */
function Digits({ a, b, n }: { a: number; b: number; n: number }) {
  const k = sharedDigits(a, b, n)
  const row = (v: number, label: string) => {
    const s = v.toPrecision(n)
    let seen = 0
    let started = false
    return (
      <div style={{ display: 'flex', gap: 8 }}>
        <span style={{ width: 62, color: 'var(--ink-3)', fontFamily: 'var(--sans)' }}>{label}</span>
        <span>
          {[...s].map((ch, i) => {
            const digit = ch >= '0' && ch <= '9'
            if (digit && (ch !== '0' || started)) started = true
            const sig = digit && started
            if (sig) seen++
            const shared = sig && seen <= k
            return (
              <span key={i} style={{ color: shared ? 'var(--ink-4)' : sig ? 'var(--ca)' : 'var(--ink-3)' }}>
                {ch}
              </span>
            )
          })}
        </span>
      </div>
    )
  }
  return (
    <div style={{ font: '500 12px/1.7 var(--mono)' }}>
      {row(a, 'L(w + h)')}
      {row(b, 'L(w − h)')}
      <div className="hint" style={{ marginTop: 2 }}>
        {k} of {n} digits are shared and cancel in the subtraction; only <b className="c-a">{n - k}</b> carry information.
      </div>
    </div>
  )
}

export function GradCheckFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('gradcheck-fig1', { w: 0.5, lh: -1, bug: 'none' as Bug, prec: 'f64' as Prec })
  const [playing, setPlaying] = useState(false)
  useLoop(() => set((s) => (s.lh <= -12 ? (setPlaying(false), s) : { ...s, lh: +Math.max(-12, s.lh - 0.1).toFixed(2) })), playing, 14)
  const h = 10 ** st.lh
  const f = lossFn(st.prec)
  const f64 = lossFn('f64')
  const ga = analyticGrad(st.w, st.bug)
  const ctr = centralDiff(f, st.w, h, st.prec)
  const fwd = forwardDiff(f, st.w, h, st.prec)
  const e = relErr(ctr, ga)
  const v = verdict(e)
  const curve = useMemo(() => sweep(st.w, ga, st.prec), [st.w, ga, st.prec])
  const model = errorModel(st.w, st.prec)
  const L = (x: number) => Math.log10(Math.max(x, 1e-17))
  const here = { fwd: L(relErr(fwd, ga)), ctr: L(e) }
  const [mF, mC] = useGlide([here.fwd, here.ctr], 1.5, 300)
  const n = st.prec === 'f64' ? 17 : 9
  return (
    <Figure
      no={no}
      title="Checking a gradient with finite differences: error against step size"
      actions={
        <button className="btn ghost" onClick={() => (setPlaying(false), reset())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.prec} label="Precision" options={[{ v: 'f64', l: 'float64' }, { v: 'f32', l: 'float32' }]} onChange={(p) => set((s) => ({ ...s, prec: p }))} />
          <div>
            <div className="hint" style={{ marginBottom: 4 }}>
              Hand-derived gradient:
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4 }}>
              {BUGS.map((b) => (
                <button key={b.v} className={b.v === st.bug ? 'btn' : 'btn ghost'} aria-pressed={b.v === st.bug} style={{ fontSize: 12, padding: '0 8px', justifyContent: 'flex-start' }} onClick={() => set((s) => ({ ...s, bug: b.v }))}>
                  {b.l}
                </button>
              ))}
            </div>
          </div>
          <Slider label="\log_{10} h" hint="Sets the step h to 10 raised to this power. Further left means a smaller step." value={st.lh} min={-12} max={0} step={0.05} digits={2} color="var(--ca)" onChange={(x) => set((s) => ({ ...s, lh: x }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}\\cc{g_{\\text{hand}}} &= ${BUG_TEX[st.bug]} = \\cc{${ga.toFixed(6)}}\\\\ \\cd{g_{\\text{num}}} &= \\tfrac{L(w+h) - L(w-h)}{2h} = \\cd{${ctr.toFixed(6)}}\\\\ \\text{rel. err} &= \\tfrac{|\\cc{g_{\\text{hand}}} - \\cd{g_{\\text{num}}}|}{\\max(|\\cc{g_{\\text{hand}}}|, |\\cd{g_{\\text{num}}}|)} = ${sci(e)}\\end{aligned}`,
                true,
              ),
            }}
          />
          <div>
            <span className={'badge ' + VERDICT[v].c}>{VERDICT[v].t}</span>
            <span className="hint" style={{ marginLeft: 8 }}>
              pass below 10⁻⁷, fail above 10⁻⁴
            </span>
          </div>
          <Digits a={f(st.w + h)} b={f(st.w - h)} n={n} />
        </>
      }
      foot={<PlayBar playing={playing} onPlay={(p) => (p && st.lh <= -11.9 && set((s) => ({ ...s, lh: 0 })), setPlaying(p))} onReset={() => (setPlaying(false), set((s) => ({ ...s, lh: 0 })))} counter={`h = ${h.toExponential(1)}`} />}
    >
      <Plot dom={[-1.5, 2.5, -0.06, 0.56]} aspect={2.6} maxH={200} label="The loss L(w) with the analytic tangent and the numerical secant" xlabel="weight w" ylabel="loss L(w)">
        {(s) => {
          const y0 = f64(st.w)
          const ends = [-1.5, 2.5]
          return (
            <>
              <path d={fnPath(s, f64)} fill="none" stroke="var(--ink)" strokeWidth={1.6} />
              <path d={pathOf(s, ends.map((x) => [x, y0 + ga * (x - st.w)]))} fill="none" stroke="var(--cc)" strokeWidth={1.5} />
              {h > 0.02 && (
                <>
                  <path d={pathOf(s, ends.map((x) => [x, y0 + ctr * (x - st.w)]))} fill="none" stroke="var(--cd)" strokeWidth={1.3} strokeDasharray="5 4" />
                  <circle cx={s.x(st.w - h)} cy={s.y(f64(st.w - h))} r={3.5} fill="var(--cd)" />
                  <circle cx={s.x(st.w + h)} cy={s.y(f64(st.w + h))} r={3.5} fill="var(--cd)" />
                </>
              )}
              <text x={s.x(Math.min(2.2, st.w + 0.9))} y={s.y(y0 + ga * (Math.min(2.2, st.w + 0.9) - st.w)) - 8} style={{ font: '12px var(--sans)', fill: 'var(--cc)' }}>
                hand slope
              </text>
              <Handle s={s} x={st.w} y={y0} label="Weight w" onMove={(x) => set((q) => ({ ...q, w: +Math.max(-1.2, Math.min(2.2, x)).toFixed(3) }))} />
            </>
          )
        }}
      </Plot>
      <Plot dom={[-12, 0, -16, 1]} aspect={1.45} maxH={380} label="Relative error of forward and central differences against step size, log-log" xlabel="log₁₀ h" ylabel="log₁₀ relative error">
        {(s) => (
          <>
            <rect x={s.x(-12)} y={s.y(-7)} width={s.x(0) - s.x(-12)} height={s.y(-16) - s.y(-7)} fill="var(--pos)" fillOpacity={0.05} />
            <rect x={s.x(-12)} y={s.y(1)} width={s.x(0) - s.x(-12)} height={s.y(-4) - s.y(1)} fill="var(--neg)" fillOpacity={0.05} />
            <text x={s.x(-0.15)} y={s.y(-15.3)} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--pos)' }}>
              pass
            </text>
            <text x={s.x(-0.15)} y={s.y(0.2)} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--neg)' }}>
              fail
            </text>
            {st.bug === 'none' && (
              <g stroke="var(--ink-4)" strokeDasharray="2 4" fill="none" strokeWidth={1}>
                <path d={pathOf(s, [-12, -6, 0].map((x) => [x, L(model.fwdTrunc(10 ** x))]))} />
                <path d={pathOf(s, [-12, -6, 0].map((x) => [x, L(model.ctrTrunc(10 ** x))]))} />
                <path d={pathOf(s, [-12, -6, 0].map((x) => [x, L(model.round(10 ** x))]))} />
              </g>
            )}
            {st.bug === 'none' && (
              <g style={{ font: 'italic 11px var(--serif)', fill: 'var(--ink-3)' }}>
                <text x={s.x(-11.8)} y={s.y(L(model.round(1e-12))) + 14}>rounding ∝ 1/h</text>
                <text x={s.x(-2.6)} y={s.y(L(model.fwdTrunc(10 ** -2.6))) - 6}>∝ h</text>
                <text x={s.x(-3.4)} y={s.y(L(model.ctrTrunc(10 ** -3.4))) + 14}>∝ h²</text>
              </g>
            )}
            <path d={pathOf(s, curve.map((p) => [p.lh, L(p.fwd)]))} fill="none" stroke="var(--cb)" strokeWidth={1.5} strokeLinejoin="round" />
            <path d={pathOf(s, curve.map((p) => [p.lh, L(p.ctr)]))} fill="none" stroke="var(--cd)" strokeWidth={1.7} strokeLinejoin="round" />
            <line x1={s.x(st.lh)} x2={s.x(st.lh)} y1={s.y(-16)} y2={s.y(1)} stroke="var(--ca)" strokeWidth={1} />
            <circle cx={s.x(st.lh)} cy={s.y(mF)} r={4} fill="var(--cb)" stroke="var(--sheet)" strokeWidth={1.5} />
            <circle cx={s.x(st.lh)} cy={s.y(mC)} r={4.5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.5} />
            <text x={s.x(-0.3)} y={s.y(L(curve[curve.length - 4].fwd)) - 8} textAnchor="end" style={{ font: '600 12px var(--sans)', fill: 'var(--cb)' }}>
              forward
            </text>
            <text x={s.x(-0.3)} y={s.y(L(curve[curve.length - 4].ctr)) + 16} textAnchor="end" style={{ font: '600 12px var(--sans)', fill: 'var(--cd)' }}>
              central
            </text>
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => <GradCheckFigure />

export default function GradCheck() {
  return (
    <>
      <Question>You derived a gradient by hand, or wrote a custom backward pass. How can you be sure it is right before you spend a week training with it?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A <Term t="derivative">derivative</Term> is a slope: rise over run for a tiny run. A computer can measure that slope directly, by nudging the input a small step <M>{'\\ca{h}'}</M>{' '}
          and dividing the change in output by <M>{'\\ca{h}'}</M>. If that measured slope matches your formula, the formula is almost certainly right.
        </p>
        <p>
          The catch is choosing <M>{'\\ca{h}'}</M>. Too big and the straight line through two points misses the curve (<strong>truncation error</strong>). Too small and the two outputs are so
          close that the computer, which keeps only about 16 significant digits, cannot tell them apart (<strong>rounding error</strong>). The best step sits between the two.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Press Play in Figure 1 to shrink <M>{'\\ca{h}'}</M> from 1 to <M>{'10^{-12}'}</M>. What will the green error curve do?
          </>
        }
        answer={1}
        why="At first a smaller h helps, because a curve looks straighter up close. Then h gets so small that the computer's rounding errors take over, and the error climbs again."
        options={['Keep falling all the way', 'Fall, then rise again', 'Stay flat']}
        reveal="Watch the green dot. The shape it traces is why gradient-checking tools use a moderate h, such as 10⁻⁴ in JAX or 10⁻⁶ in PyTorch, rather than one as small as possible."
      />
      <GradCheckFigure no="1" />

      <Section id="setup" no="§2" title="The function being checked">
        <p>
          The figure checks one neuron. Input <M>{'\\cb{x} = 3'}</M>, bias <M>{'b = -1'}</M>, target <M>{'y = 1'}</M>, a <Term t="sigmoid">sigmoid</Term> output and half squared error as the{' '}
          <Term t="loss">loss</Term>. The only <Term t="parameter">parameter</Term> is the weight <M>{'\\ca{w}'}</M>:
        </p>
        <MB>{'z = \\ca{w}\\cb{x} + b, \\qquad \\sigma = \\frac{1}{1 + e^{-z}}, \\qquad L(\\ca{w}) = \\tfrac12(\\sigma - y)^2'}</MB>
        <p>
          The <Term t="chain">chain rule</Term> multiplies three local slopes: how <M>L</M> changes with <M>{'\\sigma'}</M>, how <M>{'\\sigma'}</M> changes with <M>z</M>, and how <M>z</M>{' '}
          changes with <M>{'\\ca{w}'}</M>:
        </p>
        <MB>{'\\cc{\\frac{dL}{dw}} = \\underbrace{(\\sigma - y)}_{dL/d\\sigma}\\;\\underbrace{\\sigma(1-\\sigma)}_{d\\sigma/dz}\\;\\underbrace{\\cb{x}}_{dz/dw}'}</MB>
        <p>
          One of the five buttons in the figure is this formula. The other four each contain a classic mistake. In the top plot the gold line uses the hand formula as its slope: when the formula is wrong, the line
          cuts across the curve instead of just touching it. Some mistakes are too small to see, which is why we measure.
        </p>
      </Section>

      <Section id="math" no="§3" title="Two difference formulas and their errors">
        <p>The forward difference steps one way; the central difference steps both ways and divides by the full width <M>{'2\\ca{h}'}</M>:</p>
        <MB>{'D_+ = \\frac{L(w + \\ca{h}) - L(w)}{\\ca{h}}, \\qquad D_0 = \\frac{L(w + \\ca{h}) - L(w - \\ca{h})}{2\\ca{h}}'}</MB>
        <p>
          To see how wrong each is, write <M>{'L(w \\pm h)'}</M> as a Taylor expansion: the value at <M>w</M> plus a correction for each derivative, with growing powers of <M>h</M>. Here{' '}
          <M>{"L', L'', L'''"}</M> are the first, second and third derivatives at <M>w</M>.
        </p>
        <Steps
          rows={[
            ["L(w \\pm h) = L \\pm hL' + \\tfrac{h^2}{2}L'' \\pm \\tfrac{h^3}{6}L''' + \\dots", 'Taylor expansion. Odd powers flip sign when the step is −h.'],
            ["D_+ = L' + \\tfrac{h}{2}L'' + \\dots", 'Subtract L(w), divide by h. The leftover error is proportional to h.'],
            ["L(w+h) - L(w-h) = 2hL' + \\tfrac{h^3}{3}L''' + \\dots", 'Subtract the two expansions. The even terms (L and h²L″) cancel exactly.'],
            ["D_0 = L' + \\tfrac{h^2}{6}L''' + \\dots", 'Divide by 2h. The error is now proportional to h², so shrinking h tenfold shrinks it a hundredfold.'],
          ]}
        />
        <p>
          Those are the two dashed lines labelled <M>{'\\propto h'}</M> and <M>{'\\propto h^2'}</M> in Figure 1: slopes 1 and 2 on a log-log plot. Now rounding. A float64 number carries a
          relative error up to the machine epsilon <M>{'\\varepsilon = 2^{-52} \\approx 2.2\\times10^{-16}'}</M>, so the difference of two outputs is off by about{' '}
          <M>{'\\varepsilon |L|'}</M>, and dividing by <M>h</M> inflates that:
        </p>
        <MB>{'\\text{error}(D_0) \\approx \\underbrace{\\tfrac{h^2}{6}|L\'\'\'|}_{\\text{truncation}} + \\underbrace{\\frac{\\varepsilon |L|}{h}}_{\\text{rounding}}'}</MB>
        <p>
          In words: one term shrinks as <M>h</M> shrinks, the other grows. The total is smallest where they meet, near <M>{'h \\approx \\varepsilon^{1/3} \\approx 10^{-5}'}</M> for the central
          difference and <M>{'h \\approx \\sqrt{\\varepsilon} \\approx 10^{-8}'}</M> for the forward one. That is the bottom of each V.
        </p>
        <p>
          The comparison uses <strong>relative error</strong>, the gap divided by the size of the gradients, so that one threshold works whether gradients are 1000 or 0.001:
        </p>
        <MB>{'\\text{rel. err} = \\frac{|\\cc{g_{\\text{hand}}} - \\cd{g_{\\text{num}}}|}{\\max(|\\cc{g_{\\text{hand}}}|, |\\cd{g_{\\text{num}}}|)}'}</MB>
        <p>
          A common rule for float64 checks: below <M>{'10^{-7}'}</M> passes; above <M>{'10^{-4}'}</M> fails and usually means a bug, provided <M>h</M> is well chosen; in between deserves a closer look (or the function has a kink
          nearby).
        </p>
      </Section>

      <Section id="worked" no="§4" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>Reset Figure 1: <M>{'w = 0.5'}</M>, <M>{'h = 10^{-1}'}</M>, correct formula, float64.</p>
          <ol>
            <li>
              Forward pass: <M>{'z = 0.5\\cdot3 - 1 = 0.5'}</M>, <M>{'\\sigma(0.5) = 0.6225'}</M>, <M>{'L = \\tfrac12(0.6225 - 1)^2 = 0.07127'}</M>.
            </li>
            <li>
              Hand gradient: <M>{'(0.6225-1)(0.6225)(0.3775)(3) = -0.26617'}</M>.
            </li>
            <li>
              Central difference: <M>{'L(0.6) = 0.04806'}</M>, <M>{'L(0.4) = 0.10132'}</M>, so <M>{'D_0 = (0.04806 - 0.10132)/0.2 \\approx -0.26633'}</M>. Relative error{' '}
              <M>{'0.0001635/0.26633 \\approx 6.1\\times10^{-4}'}</M>: a fail, but only because <M>h</M> is too big.
            </li>
            <li>
              Forward difference: <M>{'(0.04806 - 0.07127)/0.1 = -0.2321'}</M>, relative error 0.13. Much worse at the same <M>h</M>.
            </li>
            <li>
              Drag <M>{'\\log_{10}h'}</M> to <M>-5</M>: the central error drops to about <M>{'10^{-11}'}</M>, a clear pass. Now pick “Forgot the ½”: the error stays close to 0.5 however small you make{' '}
              <M>h</M>, because <M>{'|2g - g|/|2g| = 1/2'}</M>.
            </li>
          </ol>
        </Worked>
        <p>
          At very small <M>h</M> the digit panel shows the problem directly. At <M>{'h = 10^{-10}'}</M>, <M>{'L(w+h)'}</M> and <M>{'L(w-h)'}</M> agree in their first 8 significant digits.
          Subtraction throws those away, so the difference keeps only the last 9 digits, and the last few of those are already rounding noise. Switch to float32 (about 7 digits in total) and the
          whole V rises: no step size passes.
        </p>
        <Deeper title="Checking a model with many parameters">
          <p>
            For a parameter vector <M>{'\\boldsymbol\\theta'}</M>, nudge one coordinate at a time: <M>{'(L(\\boldsymbol\\theta + h\\mathbf e_i) - L(\\boldsymbol\\theta - h\\mathbf e_i))/2h'}</M>, where{' '}
            <M>{'\\mathbf e_i'}</M> is 1 in position <M>i</M> and 0 elsewhere. That costs two loss evaluations per parameter, so for large models check a random sample of coordinates, or
            compare along one random direction <M>{'\\mathbf u'}</M>: <M>{'(L(\\boldsymbol\\theta + h\\mathbf u) - L(\\boldsymbol\\theta - h\\mathbf u))/2h \\approx \\nabla L\\cdot\\mathbf u'}</M>.
          </p>
          <p>
            Before checking, switch off anything random (dropout, data augmentation) and use float64. Avoid points where the function has a kink, such as ReLU at exactly 0: the two sides
            of the central difference then straddle two different slopes.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Testing custom layers.</strong> PyTorch’s <code>torch.autograd.gradcheck</code> compares a layer’s backward pass with central differences. It expects float64 inputs for
            exactly the reason the float32 toggle shows.
          </p>
          <p>
            <strong>Debugging backprop from scratch.</strong> When you write <Term t="backprop">backpropagation</Term> by hand (as in the backprop lesson), a gradient check on a tiny network is the
            fastest way to find which layer’s formula is wrong: check each layer’s parameters separately.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Floating-point awareness.</strong> The right-hand side of the V is cancellation: subtracting two nearly equal losses wipes out most of the correct digits. That is why gradient checks are run in
            float64. In float16 or bfloat16 even the best step leaves only a couple of correct digits.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Making h as small as possible.</strong> With central differences, rounding error takes over below about <M>{'10^{-5}'}</M> and the check gets worse, not better. Use <M>{'h \\approx 10^{-5}'}</M> to{' '}
              <M>{'10^{-6}'}</M> with central differences.
            </>,
            <>
              <strong>Checking in float32.</strong> With about 7 significant digits, even a correct gradient shows relative errors near <M>{'10^{-5}'}</M> or worse. Cast to float64 for the check.
            </>,
            <>
              <strong>Using absolute error.</strong> A gap of <M>{'10^{-6}'}</M> is negligible for a gradient of 100 and enormous for a gradient of <M>{'10^{-7}'}</M>. Divide by the size.
            </>,
            <>
              <strong>Trusting the forward difference.</strong> Its error shrinks only in proportion to <M>h</M>, so at any sensible <M>h</M> it is thousands of times less accurate than the central
              difference.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="fwd"
          prompt={
            <>
              Estimate the derivative of <M>{'f(x) = x^2'}</M> at <M>{'x = 3'}</M> with the forward difference and <M>{'h = 0.1'}</M>.
            </>
          }
          answer={6.1}
          tol={0.001}
          hint="Compute f(3.1) = 9.61 and f(3) = 9, subtract, divide by 0.1."
          solution={
            <>
              <M>{'(9.61 - 9)/0.1 = 6.1'}</M>. The true derivative is 6; the error 0.1 equals <M>{"\\tfrac{h}{2}f'' = \\tfrac{0.1}{2}\\cdot 2"}</M>, as the derivation predicts.
            </>
          }
        />
        <NumQ
          id="ctr"
          prompt={
            <>
              Now use the central difference for the same <M>{'f(x) = x^2'}</M>, <M>{'x = 3'}</M>, <M>{'h = 0.1'}</M>.
            </>
          }
          answer={6}
          tol={0.001}
          hint="You need f(3.1) = 9.61 and f(2.9) = 8.41. Divide their difference by 2h = 0.2."
          solution={
            <>
              <M>{'(9.61 - 8.41)/0.2 = 6'}</M>, exactly right. The error term is <M>{"\\tfrac{h^2}{6}f'''"}</M>, and <M>{"f''' = 0"}</M> for a parabola.
            </>
          }
        />
        <MCQ
          id="tiny"
          prompt={
            <>
              A gradient check gives relative error <M>{'10^{-11}'}</M> at <M>{'h = 10^{-5}'}</M> but <M>{'10^{-5}'}</M> at <M>{'h = 10^{-11}'}</M>. What is the most likely explanation?
            </>
          }
          choices={[
            { t: 'The gradient formula has a bug', why: 'A bug would give a large error at every h, including 10⁻⁵, where this check passes.' },
            { t: 'Rounding error in the two loss values', ok: true, why: 'This is the right arm of the V. Subtracting nearly equal numbers keeps only a few correct digits, and dividing by a tiny h magnifies the noise.' },
            { t: 'Truncation error from the Taylor expansion', why: 'Truncation error shrinks as h shrinks, so it cannot explain an error that grows at small h.' },
          ]}
        />
        <MCQ
          id="half"
          prompt="Your check reports a relative error of 0.5 at every step size. What kind of bug fits best?"
          choices={[
            { t: 'The hand gradient is off by a factor of 2', ok: true, why: 'If g_hand = 2g, the relative error is |2g − g|/|2g| = 1/2 for every h. Try “Forgot the ½” in the figure.' },
            { t: 'The step size is too large', why: 'A step-size problem changes with h. A constant error that ignores h points to the formula.' },
            { t: 'The sign of the gradient is flipped', why: 'A sign flip gives |−g − g|/|g| = 2, not 0.5.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        The rounding arm of the V is one face of floating-point arithmetic. The rest of the numerical track looks at overflow in softmax, the log-sum-exp trick and what low-precision training changes.
      </Callout>
    </>
  )
}
