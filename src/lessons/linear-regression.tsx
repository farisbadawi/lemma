import { useMemo } from 'react'
import { fitLine, fitPoly, lineGrad, lineMSE, type Pt } from '../math/ml'
import { mulberry32, randn } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, Toggle } from '../ui/controls'
import { contours, geoLevels, segPath } from '../ui/contour'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

function makeData(seed: number, n = 9): Pt[] {
  const r = mulberry32(seed)
  return Array.from({ length: n }, (_, i) => {
    const x = 0.8 + (i * 8.4) / (n - 1) + (r() - 0.5) * 0.6
    return { x: +x.toFixed(2), y: +(1.5 + 0.7 * x + randn(r) * 0.9).toFixed(2) }
  })
}

export function RegressionFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('linreg', { pts: makeData(3), w: 0.3, b: 3, squares: true, deg: 1, seed: 3 })
  const pts: Pt[] = st.pts
  const L = lineMSE(pts, st.w, st.b)
  const best = fitLine(pts)
  const Lbest = best ? lineMSE(pts, best.w, best.b) : NaN
  const g = lineGrad(pts, st.w, st.b)
  const poly = st.deg > 1 ? fitPoly(pts, st.deg) : null
  const lossDom: [number, number, number, number] = best ? [best.w - 1.5, best.w + 1.5, best.b - 6, best.b + 6] : [-1, 2, -4, 8]
  const { iso } = useMemo(() => {
    if (!best) return { iso: [] }
    const f = (w: number, b: number) => lineMSE(pts, w, b)
    const hi = f(lossDom[1], lossDom[3])
    return { iso: contours(f, lossDom, geoLevels(Lbest, Math.max(hi, Lbest + 1), 12), 50) }
  }, [JSON.stringify(pts)]) // eslint-disable-line react-hooks/exhaustive-deps
  const setP = (i: number, x: number, y: number) => set((s) => ({ ...s, pts: s.pts.map((p: Pt, j: number) => (j === i ? { x: +x.toFixed(2), y: +y.toFixed(2) } : p)) }))
  return (
    <Figure
      no={no}
      title="Least squares: the loss is the average area of the squares"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\hat y = \\ca{${fmt(st.w)}}\\,x + \\ca{${fmt(st.b)}}`, true) }} />
          <Slider label="w\ \text{(slope)}" value={st.w} min={-1} max={2.5} color="var(--ca)" onChange={(w) => set((s) => ({ ...s, w }))} />
          <Slider label="b\ \text{(intercept)}" value={st.b} min={-3} max={8} color="var(--ca)" onChange={(b) => set((s) => ({ ...s, b }))} />
          <Readout
            rows={[
              [<Key c="ca">{'L(w,b)\\text{ (MSE)}'}</Key>, fmt(L, 3)],
              [<Key c="cd">{'L^\\star\\text{ (best line)}'}</Key>, fmt(Lbest, 3)],
              [<>Loss slope for w <M>{'\\partial L/\\partial w'}</M></>, fmt(g.gw, 3)],
              [<>Loss slope for b <M>{'\\partial L/\\partial b'}</M></>, fmt(g.gb, 3)],
            ]}
          />
          <button className="btn" disabled={!best} onClick={() => best && set((s) => ({ ...s, w: +best.w.toFixed(3), b: +best.b.toFixed(3) }))}>
            Jump to least-squares solution
          </button>
          <div>
            <div className="eyebrow" style={{ marginBottom: 6 }}>Loss surface over (w, b)</div>
            <Plot dom={lossDom} aspect={1.15} maxH={230} label="Contours of the loss as a function of w and b" xlabel="slope w" ylabel="intercept b">
              {(s) => (
                <>
                  {iso.map((c, i) => (
                    <path key={i} d={segPath(s, c.segs)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.5} />
                  ))}
                  {best && <circle cx={s.x(best.w)} cy={s.y(best.b)} r={4} fill="var(--cd)" />}
                  <Handle s={s} x={st.w} y={st.b} r={6} label="Parameters (w, b)" onMove={(w, b) => set((q) => ({ ...q, w: +w.toFixed(3), b: +b.toFixed(3) }))} />
                </>
              )}
            </Plot>
          </div>
        </>
      }
      foot={
        <>
          <Toggle checked={st.squares} onChange={(squares) => set((s) => ({ ...s, squares }))}>
            Show squared residuals
          </Toggle>
          <span>Polynomial fit</span>
          <Seg value={st.deg} label="Polynomial degree" options={[1, 2, 3, 6].map((d) => ({ v: d, l: d === 1 ? 'Off' : `Degree ${d}` }))} onChange={(deg) => set((s) => ({ ...s, deg }))} />
          <button className="btn ghost" onClick={() => set((s) => ({ ...s, seed: s.seed + 1, pts: makeData(s.seed + 1) }))}>
            <Icon name="shuffle" size={13} /> New data
          </button>
          <button className="btn ghost" onClick={() => set((s) => ({ ...s, pts: [...s.pts, { x: 8.5, y: 1 }] }))}>
            <Icon name="plus" size={13} /> Add outlier
          </button>
          <span className="muted">Click empty space to add a point. Drag points to move them.</span>
        </>
      }
    >
      <Plot dom={[0, 10, 0, 10]} equal maxH={470} label="Data points with a fitted line" xlabel="x" ylabel="y" onBackground={(x, y) => set((s) => ({ ...s, pts: [...s.pts, { x: +x.toFixed(2), y: +y.toFixed(2) }] }))}>
        {(s) => (
          <>
            {st.squares &&
              pts.map((p, i) => {
                const r = st.w * p.x + st.b - p.y
                const side = Math.abs(s.y(p.y) - s.y(p.y + r))
                return <rect key={'q' + i} x={s.x(p.x)} y={Math.min(s.y(p.y), s.y(p.y + r))} width={side} height={side} fill="var(--ca)" fillOpacity={0.1} stroke="var(--ca)" strokeOpacity={0.35} />
              })}
            {pts.map((p, i) => (
              <line key={'r' + i} x1={s.x(p.x)} x2={s.x(p.x)} y1={s.y(p.y)} y2={s.y(st.w * p.x + st.b)} stroke="var(--ca)" strokeWidth={1.5} />
            ))}
            {best && <path d={fnPath(s, (x) => best.w * x + best.b)} stroke="var(--cd)" strokeDasharray="5 5" strokeWidth={1.5} fill="none" />}
            {poly && <path d={fnPath(s, (x) => poly.reduce((a, c, k) => a + c * x ** k, 0))} stroke="var(--ce)" strokeWidth={2} fill="none" />}
            <path d={fnPath(s, (x) => st.w * x + st.b)} stroke="var(--ca)" strokeWidth={2.5} fill="none" />
            {pts.map((p, i) => (
              <Handle key={i} s={s} x={p.x} y={p.y} r={5.5} color="var(--cb)" label={`Data point ${i + 1}`} onMove={(x, y) => setP(i, x, y)} />
            ))}
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => <RegressionFigure />

export default function LinearRegression() {
  return (
    <>
      <Question>Given scattered data, which straight line fits it best, and what does “best” even mean?</Question>
      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A line <M>{'\\hat y = wx + b'}</M> has two knobs: the slope <M>w</M> (the weight) and the intercept <M>b</M> (the bias). For each data point the line makes a prediction{' '}
          <M>{'\\hat y'}</M>, and the vertical gap between prediction and truth is the <Term t="residual">residual</Term>.
        </p>
        <p>
          To compare lines we need one number that summarizes all the residuals. Squaring each residual makes every error count as positive, punishes big misses much more than small ones,
          and, crucially, gives a smooth function we can differentiate. Averaging the squares gives the <Term t="mse">mean squared error</Term>. In the figure, each square's area is one
          squared residual, so the loss is literally the average shaded area.
        </p>
      </Section>
      <Predict prompt="Drag the red point in the loss panel (bottom right) to the green dot. What happens to the line on the left?" answer={0} options={['It becomes the dashed green line', 'Nothing visible', 'It passes through every point']} reveal="Each point on the loss surface is a whole line. The lowest point of that surface is the least-squares line." />
      <RegressionFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          With <M>n</M> data points <M>{'(x_i, y_i)'}</M>, the model's prediction for point <M>i</M> is <M>{'\\hat y_i = \\ca{w}x_i + \\ca{b}'}</M>, and the <Term t="loss">loss</Term> is a
          function of the <Term t="parameter">parameters</Term> only, since the data are fixed:
        </p>
        <MB>{'L(\\ca{w},\\ca{b}) = \\frac{1}{n}\\sum_{i=1}^{n}\\big(\\ca{w}\\cb{x_i}+\\ca{b}-\\cb{y_i}\\big)^2'}</MB>
        <p>
          Training means finding the <M>{'(w, b)'}</M> that minimizes <M>L</M>. The right-hand panel of the figure plots <M>L</M> over the <M>{'(w,b)'}</M> plane as contour lines: a bowl
          with one lowest point. Its partial derivatives follow from the chain rule (derivation below):
        </p>
        <MB>{'\\frac{\\partial L}{\\partial w} = \\frac{2}{n}\\sum_i(\\hat y_i-y_i)\\,x_i,\\qquad \\frac{\\partial L}{\\partial b} = \\frac{2}{n}\\sum_i(\\hat y_i-y_i)'}</MB>
        <p>
          At the minimum both are zero. Check this in the figure: press “Jump to least-squares solution” and both gradient readouts drop almost to zero. (The button rounds the slope and intercept to three decimals, so a tiny remainder is left.)
        </p>
      </Section>

      <Section id="derivation" no="§3" title="Derivation: the gradient and the closed-form solution">
        <Steps
          rows={[
            ['\\frac{\\partial}{\\partial b}(wx_i+b-y_i)^2 = 2(wx_i+b-y_i)\\cdot 1', 'Chain rule: derivative of (·)² is 2(·), times the derivative of the inside with respect to b, which is 1.'],
            ['\\frac{\\partial}{\\partial w}(wx_i+b-y_i)^2 = 2(wx_i+b-y_i)\\cdot x_i', 'Same, but the inside changes at rate xᵢ when w changes.'],
            ['\\frac{\\partial L}{\\partial b} = 0 \\Rightarrow \\sum_i (wx_i + b - y_i) = 0 \\Rightarrow b = \\bar y - w\\bar x', 'Average over i, set to zero, divide by n. x̄ and ȳ are the means. The best line passes through (x̄, ȳ).'],
            ['\\frac{\\partial L}{\\partial w} = 0 \\Rightarrow \\sum_i (w(x_i-\\bar x) - (y_i - \\bar y))\\,x_i = 0', 'Substitute b = ȳ − w x̄ into the w-equation.'],
            ['w = \\frac{\\sum_i (x_i-\\bar x)(y_i-\\bar y)}{\\sum_i (x_i-\\bar x)^2}', 'Solve for w. Replacing xᵢ by (xᵢ − x̄) in the last factor is allowed because Σ(…)·x̄ = 0. The ratio is covariance over variance. It needs at least two different x values, otherwise the bottom is zero.'],
          ]}
        />
        <Deeper title="The matrix form: the normal equation">
          <p>
            Stack the inputs into a matrix <M>X</M> whose row <M>i</M> is <M>{'(1, x_i)'}</M> and the parameters into <M>{'\\theta = (b, w)'}</M>. Predictions are <M>{'X\\theta'}</M>, the loss
            is <M>{'\\frac1n\\|X\\theta - y\\|^2'}</M>, and setting its gradient <M>{'\\frac2n X^\\top(X\\theta - y)'}</M> to zero gives the <em>normal equation</em>
          </p>
          <MB>{'X^\\top X\\,\\theta = X^\\top y'}</MB>
          <p>
            Geometry gives an easy way to remember the name (its true origin is uncertain): the residual <M>{'y - X\\theta'}</M> ends up orthogonal (normal) to every column of <M>X</M>, exactly like the projection in the vectors lesson. The
            polynomial fits in the figure solve this same equation with columns <M>{'1, x, x^2, \\dots'}</M>.
          </p>
        </Deeper>
        <Worked>
          <p>
            Points <M>{'(0,1), (1,3), (2,4)'}</M>. Means: <M>{'\\bar x = 1'}</M>, <M>{'\\bar y = 8/3'}</M>.
          </p>
          <p>
            Numerator: <M>{'(-1)(1-\\tfrac83) + 0 + (1)(4-\\tfrac83) = \\tfrac53 + \\tfrac43 = 3'}</M>. Denominator: <M>{'1 + 0 + 1 = 2'}</M>. So <M>{'w = 1.5'}</M> and{' '}
            <M>{'b = \\tfrac83 - 1.5 \\approx 1.167'}</M>.
          </p>
          <p style={{ margin: 0 }}>
            Residuals are <M>{'0.167, -0.333, 0.167'}</M>, so <M>{'L = (0.0278 + 0.1111 + 0.0278)/3 \\approx 0.056'}</M>. No other line does better.
          </p>
        </Worked>
      </Section>

      <Section id="ml" no="§4" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Every dense layer is this model with more inputs.</strong> <M>{'\\hat y = \\vw\\cdot\\vx + b'}</M> is linear regression; a neural network stacks many of them with
            nonlinearities between.
          </p>
          <p>
            <strong>MSE is the default regression loss</strong>, and it is not arbitrary: if the noise around the true line is Gaussian, independent for each point and equally spread everywhere, minimizing MSE is the same as maximizing the likelihood
            of the data.
          </p>
          <p style={{ margin: 0 }}>
            <strong>The loss surface is what optimizers explore.</strong> Here it is a perfect bowl. In deep learning it is a far stranger landscape, which is where gradient descent comes in.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§5" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Measuring perpendicular distance.</strong> Least squares uses vertical gaps, because the error is in predicting <M>y</M> from <M>x</M>.
            </>,
            <>
              <strong>Ignoring outliers.</strong> Squaring makes one far point dominate. Press “Add outlier” and watch the best line swing toward it.
            </>,
            <>
              <strong>Reading lower training loss as a better model.</strong> A degree-6 polynomial fits these points more closely than a line, but it bends to chase the noise and shoots off just outside the data. That is{' '}
              <Term t="overfit">overfitting</Term>.
            </>,
            <>
              <strong>Reading the slope as cause and effect.</strong> A fitted <M>w</M> describes association in this data, not what would happen if you intervened on <M>x</M>.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§6" title="Check your understanding">
        <NumQ id="mse" prompt={<>Predictions <M>{'(2, 4)'}</M>, targets <M>{'(1, 5)'}</M>. What is the MSE?</>} answer={1} tol={0} hint="Residuals are 1 and −1. Square each, then average." solution={<M>{'\\frac{1^2 + (-1)^2}{2} = 1'}</M>} />
        <NumQ id="slope" prompt={<>For points <M>{'(1, 2), (2, 2), (3, 5)'}</M>, what is the least-squares slope <M>w</M>?</>} answer={1.5} tol={0.005} hint="x̄ = 2 and ȳ = 3. Compute Σ(x−x̄)(y−ȳ) and Σ(x−x̄)²." solution={<M>{'\\frac{(-1)(-1) + 0 + (1)(2)}{1 + 0 + 1} = \\frac32 = 1.5'}</M>} />
        <MCQ
          id="gb"
          prompt={<>At the current line, <M>{'\\partial L/\\partial b'}</M> is positive. What does that tell you?</>}
          choices={[
            { t: 'The line is too low on average; increase b', why: 'A positive ∂L/∂b means increasing b would increase the loss, so the predictions are too high on average, not too low.' },
            { t: 'The line is too high on average; decrease b', ok: true, why: '∂L/∂b = (2/n)Σ(ŷᵢ − yᵢ) > 0 means predictions are too high on average. Lowering b reduces the loss.' },
            { t: 'The slope is wrong', why: 'This partial is about the intercept. The slope is diagnosed by ∂L/∂w.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">Here we could solve for the minimum in closed form. Most models do not allow that. Gradient descent is the way out: finding the bottom of a loss surface by walking downhill.</Callout>
    </>
  )
}
