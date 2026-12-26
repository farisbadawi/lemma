import { useMemo, useState } from 'react'
import { boost, lossCurve, mse, predict, stumpAt, waveData, waveTruth } from '../math/boosting'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath, pathOf, type Dom } from '../ui/Plot'
import { useGlide } from '../ui/motion'
import { M, MB, fmt, tex } from '../ui/Tex'

type P = { x: number; y: number }
const TINY: P[] = [
  { x: 1, y: 1 },
  { x: 2, y: 1 },
  { x: 3, y: 3 },
  { x: 4, y: 5 },
]
const dataOf = (kind: string, seed: number) => (kind === 'tiny' ? TINY : waveData(30, seed))
const MAXR = 200

/* ---------- Main figure: residuals, the stump fitted to them, and the growing sum ---------- */
export function BoostFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('boosting-main', { kind: 'wave', seed: 4, pts: waveData(30, 4) as P[], m: 0, lr: 0.5, truth: false })
  const [playing, setPlaying] = useState(false)
  const pts = st.pts
  const xs = pts.map((p) => p.x)
  const ys = pts.map((p) => p.y)
  const tiny = st.kind === 'tiny'
  const m = st.m
  // Fit m + 1 stumps: the first m form F_m, the last is the next stump, already fitted to F_m's residuals.
  const { model, loss } = useMemo(() => boost(xs, ys, m + 1, st.lr), [pts, m, st.lr]) // eslint-disable-line react-hooks/exhaustive-deps
  const next = model.stumps[m]
  const Fm = xs.map((x) => predict(model, x, m))
  const res = ys.map((y, i) => y - Fm[i])
  const dom: Dom = tiny ? [0, 5, 0, 6] : [0, 6, -2.2, 3.6]
  const NS = 240
  const gx = Array.from({ length: NS + 1 }, (_, i) => dom[0] + ((dom[1] - dom[0]) * i) / NS)
  const shown = useGlide([...gx.map((x) => predict(model, x, m)), ...res], 0.06, 420)
  const curve = shown.slice(0, NS + 1)
  const rShown = shown.slice(NS + 1)
  const R = Math.max(0.5, ...ys.map((y) => Math.abs(y - model.f0))) * 1.12
  const after = mse(ys, xs.map((x) => predict(model, x, m + 1)))
  const add = () => {
    if (st.m >= MAXR) return setPlaying(false)
    set((s) => ({ ...s, m: Math.min(MAXR, s.m + 1) }))
  }
  useLoop(add, playing, 3)
  const hist = loss.slice(0, m + 1)
  const barW = Math.max(3, Math.min(26, 220 / pts.length))
  return (
    <Figure
      no={no}
      title="Boosting: fit a stump to the residuals, add a fraction of it, repeat"
      actions={
        <button className="btn ghost" onClick={() => (setPlaying(false), reset())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned}\\cd{F_{${m + 1}}(x)} &= \\cd{F_{${m}}(x)} + \\ca{${fmt(st.lr)}}\\,\\ce{h_{${m + 1}}(x)}\\\\ \\ce{h_{${m + 1}}(x)} &= \\begin{cases} ${fmt(next.a)} & x < ${fmt(next.t)} \\\\ ${fmt(next.b)} & x \\ge ${fmt(next.t)}\\end{cases}\\end{aligned}`,
                true,
              ),
            }}
          />
          <Slider label="\eta\text{ (learning rate)}" value={st.lr} min={0.05} max={1} step={0.05} color="var(--ca)" onChange={(lr) => set((s) => ({ ...s, lr }))} />
          <Readout
            rows={[
              ['Stumps so far', String(m)],
              [<span className="c-d">Training MSE now</span>, fmt(loss[m], 4)],
              [<span className="c-e">After the next stump</span>, fmt(after, 4)],
            ]}
          />
          <svg viewBox="0 0 260 64" width="100%" role="img" aria-label="Training MSE after each round so far">
            <text x={0} y={10} style={{ font: '10.5px var(--sans)', fill: 'var(--ink-3)' }}>
              training MSE per round
            </text>
            <path
              d={hist.map((v, i) => `${i ? 'L' : 'M'}${(4 + (252 * i) / Math.max(10, m)).toFixed(1)} ${(60 - (44 * v) / Math.max(1e-9, loss[0])).toFixed(1)}`).join('')}
              fill="none"
              stroke="var(--cd)"
              strokeWidth={1.6}
            />
            <line x1={4} x2={256} y1={60} y2={60} stroke="var(--rule)" />
          </svg>
          <div className="hint">
            Changing <M>{'\\eta'}</M> replays all {m} rounds with the new step size. Drag any data point up or down and the whole sequence of stumps refits.
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={add} onReset={() => (setPlaying(false), set((s) => ({ ...s, m: 0 })))} counter={`round ${m}`} stepLabel="Add stump" />
          <Seg value={st.kind} label="Data" options={[{ v: 'wave', l: 'Wave (30 points)' }, { v: 'tiny', l: 'Tiny (4 points)' }]} onChange={(kind) => (setPlaying(false), set((s) => ({ ...s, kind, m: 0, pts: dataOf(kind, s.seed) })))} />
          {!tiny && (
            <>
              <Toggle checked={st.truth} onChange={(truth) => set((s) => ({ ...s, truth }))}>
                True curve
              </Toggle>
              <button className="btn ghost" onClick={() => set((s) => ({ ...s, seed: s.seed + 1, m: 0, pts: waveData(30, s.seed + 1) }))}>
                <Icon name="shuffle" size={13} /> New noise
              </button>
            </>
          )}
        </>
      }
    >
      <Plot dom={dom} aspect={2} maxH={300} label="Data, the current boosted prediction and its residuals" xlabel="x" ylabel="y">
        {(s) => (
          <>
            {st.truth && !tiny && <path d={fnPath(s, waveTruth)} stroke="var(--ink-3)" strokeDasharray="5 5" strokeWidth={1.2} fill="none" />}
            {pts.map((p, i) => (
              <line key={'r' + i} x1={s.x(p.x)} x2={s.x(p.x)} y1={s.y(p.y)} y2={s.y(p.y - rShown[i])} stroke="var(--cc)" strokeWidth={1.4} />
            ))}
            <path d={pathOf(s, gx.map((x) => [x, predict(model, x, m) + st.lr * stumpAt(next, x)]))} stroke="var(--cd)" strokeOpacity={0.45} strokeDasharray="3 4" strokeWidth={1.4} fill="none" />
            <path d={pathOf(s, gx.map((x, i) => [x, curve[i]]))} stroke="var(--cd)" strokeWidth={2.4} fill="none" strokeLinejoin="round" />
            <text x={s.x(dom[1]) - 6} y={s.y(curve[NS]) - 8} textAnchor="end" style={{ font: 'italic 600 14px var(--serif)', fill: 'var(--cd)' }}>
              F
              <tspan dy={4} style={{ fontSize: 10 }}>
                {m}
              </tspan>
            </text>
            {pts.map((p, i) => (
              <Handle key={i} s={s} x={p.x} y={p.y} r={tiny ? 6 : 4.5} color="var(--cb)" label={`Data point ${i + 1}`} onMove={(_, y) => set((o) => ({ ...o, pts: o.pts.map((q: P, j: number) => (j === i ? { ...q, y: +y.toFixed(2) } : q)) }))} />
            ))}
          </>
        )}
      </Plot>
      <Plot dom={[dom[0], dom[1], -R, R]} aspect={3.2} maxH={200} label="Residuals as bars, with the stump fitted to them" xlabel="x" ylabel="residual r">
        {(s) => (
          <>
            {pts.map((p, i) => (
              <rect key={i} x={s.x(p.x) - barW / 2} width={barW} y={Math.min(s.y(0), s.y(rShown[i]))} height={Math.abs(s.y(rShown[i]) - s.y(0))} fill="var(--cc)" fillOpacity={0.55} rx={1.5} />
            ))}
            {isFinite(next.t) && <line x1={s.x(next.t)} x2={s.x(next.t)} y1={s.y(-R)} y2={s.y(R)} stroke="var(--ce)" strokeDasharray="2 4" />}
            <path d={pathOf(s, gx.map((x) => [x, stumpAt(next, x)]))} stroke="var(--ce)" strokeDasharray="5 4" strokeWidth={1.3} fill="none" />
            <path d={pathOf(s, gx.map((x) => [x, st.lr * stumpAt(next, x)]))} stroke="var(--ce)" strokeWidth={2.4} fill="none" />
            <text x={s.x(dom[1]) - 6} y={s.y(next.b) + (next.b > 0 ? -6 : 14)} textAnchor="end" style={{ font: 'italic 13px var(--serif)', fill: 'var(--ce)' }}>
              h (fitted to the bars)
            </text>
            <text x={s.x(dom[0]) + 6} y={s.y(st.lr * next.a) + (next.a > 0 ? -6 : 14)} style={{ font: 'italic 600 13px var(--serif)', fill: 'var(--ce)' }}>
              η·h (what gets added)
            </text>
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure: training and test loss per round, for any learning rate ---------- */
export function LossFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('boosting-loss', { lr: 0.1, M: 200 })
  const tr = useMemo(() => waveData(30, 4), [])
  const te = useMemo(() => waveData(300, 77), [])
  const run = (lr: number) => {
    const { model, loss } = boost(tr.map((p) => p.x), tr.map((p) => p.y), st.M, lr)
    return { train: loss, test: lossCurve(model, te.map((p) => p.x), te.map((p) => p.y)) }
  }
  const cur = useMemo(() => run(st.lr), [st.lr, st.M]) // eslint-disable-line react-hooks/exhaustive-deps
  const one = useMemo(() => run(1), [st.M]) // eslint-disable-line react-hooks/exhaustive-deps
  const best = cur.test.indexOf(Math.min(...cur.test))
  const best1 = one.test.indexOf(Math.min(...one.test))
  const ymax = Math.max(cur.test[0], cur.train[0]) * 1.08
  const line = (v: number[]) => v.map((y, i) => [i, y])
  return (
    <Figure
      no={no}
      title="Loss per round: training keeps falling, test loss bottoms out"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\eta\text{ (learning rate)}" value={st.lr} min={0.02} max={1} log digits={2} color="var(--ca)" onChange={(lr) => set((s) => ({ ...s, lr }))} />
          <Slider label="\text{rounds}" value={st.M} min={20} max={400} step={10} digits={0} onChange={(M) => set((s) => ({ ...s, M: Math.round(M) }))} />
          <Readout
            rows={[
              [<span className="c-e">Best test MSE</span>, `${fmt(cur.test[best], 3)} at round ${best}`],
              [<span className="c-d">Training MSE at the end</span>, fmt(cur.train[st.M], 3)],
              ['Best test MSE with η = 1', `${fmt(one.test[best1], 3)} at round ${best1}`],
            ]}
          />
          <div className="hint">
            Same 30 training points as the wave in Figure 1, plus 300 fresh test points from the same curve. The grey lines are <M>{'\\eta = 1'}</M> for comparison. The dashed floor is the
            noise variance: no model can beat it on test data.
          </div>
        </>
      }
    >
      <Plot dom={[0, st.M, 0, ymax]} aspect={1.8} maxH={380} label="Training and test MSE against boosting round" xlabel="round m" ylabel="MSE">
        {(s) => (
          <>
            <line x1={s.x(0)} x2={s.x(st.M)} y1={s.y(0.35 ** 2)} y2={s.y(0.35 ** 2)} stroke="var(--ink-3)" strokeDasharray="2 4" />
            <text x={s.x(st.M) - 4} y={s.y(0.35 ** 2) + 14} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
              noise floor σ² = 0.12
            </text>
            <path d={pathOf(s, line(one.train))} stroke="var(--ink-4)" strokeWidth={1.2} fill="none" />
            <path d={pathOf(s, line(one.test))} stroke="var(--ink-4)" strokeWidth={1.2} strokeDasharray="4 3" fill="none" />
            <path d={pathOf(s, line(cur.train))} stroke="var(--cd)" strokeWidth={2.2} fill="none" />
            <path d={pathOf(s, line(cur.test))} stroke="var(--ce)" strokeWidth={2.2} fill="none" />
            <text x={s.x(st.M) - 4} y={s.y(cur.train[st.M]) - 7} textAnchor="end" style={{ font: '600 12px var(--sans)', fill: 'var(--cd)' }}>
              training
            </text>
            <text x={s.x(st.M) - 4} y={s.y(cur.test[st.M]) - 7} textAnchor="end" style={{ font: '600 12px var(--sans)', fill: 'var(--ce)' }}>
              test
            </text>
            <line x1={s.x(best)} x2={s.x(best)} y1={s.y(0)} y2={s.y(cur.test[best])} stroke="var(--ce)" strokeDasharray="2 3" />
            <circle cx={s.x(best)} cy={s.y(cur.test[best])} r={5} fill="var(--ce)" stroke="var(--sheet)" strokeWidth={2} />
            <text x={s.x(best) + 8} y={s.y(cur.test[best]) + 18} style={{ font: '11px var(--sans)', fill: 'var(--ce)' }}>
              stop here (round {best})
            </text>
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <BoostFigure />
    <LossFigure />
  </>
)

export default function Boosting() {
  return (
    <>
      <Question>A stump (one split, two flat pieces) is a terrible model on its own. How can adding hundreds of them, one at a time, fit a complex curve, and what does that have to do with gradient descent?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Start with the laziest prediction: the average of all the <M>y</M> values, a flat line. Then look at what it gets wrong. The <Term t="residual">residuals</Term>, the gaps{' '}
          <M>{'y - \\text{prediction}'}</M>, are positive where the line is too low and negative where it is too high.
        </p>
        <p>
          Now fit a tiny model, a stump, to those residuals instead of to <M>y</M>. It learns roughly where the current model is too low and where too high. Add a fraction of it to the
          prediction and the residuals shrink. Repeat. Each new stump works on whatever the stumps so far have not yet explained.
        </p>
        <p>
          Bagging (the ensembles lesson) trained independent trees and averaged them to cut variance. Boosting trains them in sequence and <em>adds</em> them, which cuts bias: a sum of many
          crude pieces can bend into almost any shape.
        </p>
      </Section>

      <Predict
        prompt="In Figure 1, press Add stump a few times, then Play. Watch the gold residual bars in the lower panel. What happens to them?"
        answer={1}
        options={['They all shrink at the same rate', 'The biggest block of error is attacked first, and what remains looks more and more like noise', 'They grow, because each stump overshoots']}
        reveal="Each stump is the best single split of the current residuals, so it takes out the largest systematic block of error first. After many rounds the bars are small and patternless: the structure has moved into the green curve and only noise is left."
      />
      <BoostFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          We have <M>n</M> data points <M>{'(\\cb{x_i}, \\cb{y_i})'}</M>. Write <M>{'\\cd{F_m(x)}'}</M> for the model after <M>m</M> rounds. It starts as the mean,{' '}
          <M>{'F_0(x) = \\bar y'}</M>. The residual of point <M>i</M> after round <M>m</M> is <M>{'\\cc{r_i} = y_i - F_m(x_i)'}</M>.
        </p>
        <p>
          A stump has a threshold <M>t</M> and two values: <M>{'h(x) = a'}</M> if <M>{'x < t'}</M>, otherwise <M>b</M>. It is fitted to the residuals by least squares: for each candidate{' '}
          <M>t</M>, the best <M>a</M> is the mean residual on the left and the best <M>b</M> the mean on the right, and we keep the <M>t</M> with the smallest squared error.
        </p>
        <MB>{'\\cd{F_{m+1}(x)} = \\cd{F_m(x)} + \\ca{\\eta}\\,\\ce{h_{m+1}(x)}, \\qquad \\ce{h_{m+1}} = \\arg\\min_{h \\in \\text{stumps}} \\sum_{i=1}^{n} \\big(\\cc{r_i} - h(x_i)\\big)^2'}</MB>
        <p>
          In words: the new model is the old model plus <M>{'\\ca{\\eta}'}</M> times the stump that best matches the current residuals. <M>{'\\ca{\\eta}'}</M> (between 0 and 1) is the{' '}
          <Term t="lr">learning rate</Term>, also called <em>shrinkage</em>. After <M>M</M> rounds the model is a sum, <M>{'F_M = \\bar y + \\eta\\sum_{m=1}^{M} h_m'}</M>.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Four points: <M>{'x = 1, 2, 3, 4'}</M> with <M>{'y = 1, 1, 3, 5'}</M>, and <M>{'\\eta = 0.5'}</M>.
          </p>
          <ol>
            <li>
              Start: <M>{'F_0 = (1+1+3+5)/4 = 2.5'}</M>. Residuals <M>{'r = (-1.5, -1.5, 0.5, 2.5)'}</M>. Training MSE <M>{'= (2.25 + 2.25 + 0.25 + 6.25)/4 = 2.75'}</M>.
            </li>
            <li>
              Split at <M>{'t = 2.5'}</M>: left mean <M>{'-1.5'}</M>, right mean <M>{'1.5'}</M>, squared error <M>{'0 + (0.5-1.5)^2 + (2.5-1.5)^2 = 2'}</M>. The splits at 1.5 and 3.5 give 8 and
              2.67, so <M>{'t = 2.5'}</M> wins.
            </li>
            <li>
              Update: <M>{'F_1 = 2.5 + 0.5(-1.5) = 1.75'}</M> on the left and <M>{'2.5 + 0.5(1.5) = 3.25'}</M> on the right.
            </li>
            <li>
              New residuals <M>{'(-0.75, -0.75, -0.25, 1.75)'}</M>, MSE <M>{'(0.5625 + 0.5625 + 0.0625 + 3.0625)/4 = 1.0625'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            In Figure 1 choose <em>Tiny</em>, set <M>{'\\eta = 0.5'}</M>: the live equation shows the stump of step 2 before you press anything. Press Add stump once and check step 4.
          </p>
        </Worked>
      </Section>

      <Section id="gradient" no="§4" title="Why residuals are negative gradients">
        <p>
          The name <em>gradient</em> boosting comes from one observation. Treat the model's prediction at each training point as a number we are free to adjust, and ask which way each
          should move to lower the loss.
        </p>
        <Steps
          rows={[
            ['\\ell(y, F) = \\tfrac12 (y - F)^2', 'Squared loss for one point. The ½ only tidies the derivative.'],
            ['\\frac{\\partial \\ell}{\\partial F} = -(y - F)', 'Chain rule: the square gives 2(y − F), the inner part y − F has derivative −1 with respect to F, and ½ cancels the 2.'],
            ['\\cc{r_i} = y_i - F(x_i) = -\\frac{\\partial \\ell_i}{\\partial F(x_i)}', 'So each residual is exactly the negative gradient of the loss with respect to that prediction.'],
            ['F(x_i) \\leftarrow F(x_i) + \\eta\\,\\cc{r_i}', 'A gradient descent step on the predictions would add η times the residual at every training point.'],
            ['F \\leftarrow F + \\eta\\,\\ce{h}, \\quad \\ce{h} \\approx \\cc{r}', 'That step only moves the n training predictions and says nothing about new x. So we fit a stump to the residuals (a function defined for every x) and step along it instead.'],
          ]}
        />
        <p>
          So boosting is <Term t="gradient">gradient</Term> descent where the thing being optimized is the prediction function itself, and each step direction is forced to be a simple tree.
          The gold bars in Figure 1 are the negative gradient; the violet stump is its best one-split approximation.
        </p>
        <Deeper title="Other losses: pseudo-residuals">
          <p>
            Nothing above needs the loss to be squared error. For any differentiable loss, fit the next tree to the <em>pseudo-residuals</em> <M>{'-\\partial \\ell_i / \\partial F(x_i)'}</M>. For
            binary classification with the logistic loss on a logit <M>F</M>, they are <M>{'y_i - \\sigma(F(x_i))'}</M>: label minus predicted probability, the same <M>{'y - p'}</M> as in
            logistic regression. For absolute error they are <M>{'\\operatorname{sign}(y_i - F(x_i))'}</M>, which ignores how far away outliers are.
          </p>
        </Deeper>
        <Deeper title="Why the training loss can never go up (for 0 < η ≤ 1)">
          <p>
            Let <M>{'\\mathbf r'}</M> be the residual vector and <M>{'\\mathbf h'}</M> the stump's values at the training points. Because <M>{'\\mathbf h'}</M> is a least-squares fit (means on
            each side), <M>{'\\mathbf r\\cdot\\mathbf h = \\|\\mathbf h\\|^2'}</M>. Then the new squared error is
          </p>
          <MB>{'\\|\\mathbf r - \\eta\\mathbf h\\|^2 = \\|\\mathbf r\\|^2 - 2\\eta\\,\\mathbf r\\cdot\\mathbf h + \\eta^2\\|\\mathbf h\\|^2 = \\|\\mathbf r\\|^2 - (2\\eta - \\eta^2)\\|\\mathbf h\\|^2'}</MB>
          <p style={{ margin: 0 }}>
            and <M>{'2\\eta - \\eta^2 > 0'}</M> for <M>{'0 < \\eta < 2'}</M>. That is why the sparkline in Figure 1 only ever goes down. Test loss has no such guarantee.
          </p>
        </Deeper>
      </Section>

      <Section id="shrinkage" no="§5" title="Shrinkage and when to stop">
        <p>
          With <M>{'\\eta = 1'}</M> each stump removes its whole share of the residuals, so the training loss drops fastest. But a large step also commits fully to whatever noise the stump
          caught. A small <M>{'\\eta'}</M> takes many more rounds and lets later stumps correct earlier ones, which usually ends at a lower test error.
        </p>
        <p>
          Unlike bagging, boosting can <Term t="overfit">overfit</Term> as rounds pile up: the training loss marches toward zero while the test loss turns back up. The fix is{' '}
          <em>early stopping</em>: watch the loss on held-out data and keep the round where it was lowest.
        </p>
        <LossFigure no="2" />
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>XGBoost, LightGBM and CatBoost</strong> are gradient boosting with deeper trees instead of stumps (XGBoost grows to depth 6 by default, LightGBM limits each tree to 31 leaves instead), plus regularization and second-derivative information. They
            remain among the strongest methods for tabular data.
          </p>
          <p>
            <strong>The knobs are the ones in this lesson.</strong> <code>learning_rate</code> is <M>{'\\eta'}</M>, <code>n_estimators</code> is the number of rounds, and{' '}
            <code>early_stopping_rounds</code> picks the stopping point from validation loss.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Two-class classification uses pseudo-residuals.</strong> Each tree is fitted to <M>{'y - p'}</M> on the logit scale, so a boosted classifier is a sum of trees passed through a sigmoid.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Fitting the new tree to y instead of the residuals.</strong> Every tree would then learn the same thing, and the sum would just multiply one tree.
            </>,
            <>
              <strong>Assuming more rounds is always safer.</strong> That is true for bagging, not boosting. Past the best round the test loss in Figure 2 rises; stop early.
            </>,
            <>
              <strong>Setting <M>{'\\eta = 1'}</M> to save time.</strong> Training loss falls fastest, but the best test loss is usually worse than with <M>{'\\eta \\approx 0.1'}</M> and more
              rounds.
            </>,
            <>
              <strong>Getting the gradient's sign backwards.</strong> The residual <M>{'y - F'}</M> is the <em>negative</em> gradient. Adding it moves predictions toward the targets.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="pred"
          prompt={<>The model starts at <M>{'F_0 = 2'}</M>. The first stump predicts <M>{'-1'}</M> left of its threshold and <M>{'2'}</M> right of it, and <M>{'\\eta = 0.1'}</M>. What is <M>{'F_1'}</M> for a point right of the threshold?</>}
          answer={2.2}
          tol={0}
          hint="Add η times the stump's value on that side."
          solution={<M>{'2 + 0.1\\cdot 2 = 2.2'}</M>}
        />
        <NumQ
          id="grad"
          prompt={<>For <M>{'\\ell = \\tfrac12(y - F)^2'}</M> with <M>{'y = 3'}</M> and <M>{'F = 4.5'}</M>, what is <M>{'\\partial\\ell/\\partial F'}</M>?</>}
          answer={1.5}
          tol={0}
          hint="∂ℓ/∂F = −(y − F)."
          solution={<><M>{'-(3 - 4.5) = 1.5'}</M>. Positive: the prediction is too high, so the next stump (fitted to the residual −1.5) pushes it down.</>}
        />
        <MCQ
          id="target"
          prompt="In round m + 1, what does the new stump try to predict?"
          choices={[
            { t: 'The original targets y', why: 'Then every stump would learn the same pattern. Boosting fits what is still unexplained.' },
            { t: 'The residuals y − F_m(x) of the current model', ok: true, why: 'These are the negative gradients of the squared loss. The stump approximates them and a fraction η of it is added.' },
            { t: 'Only the points the previous stump got wrong', why: 'That is closer to AdaBoost’s reweighting idea. Gradient boosting uses every point’s residual, large or small.' },
            { t: 'The average of all previous stumps', why: 'Averaging is bagging. Boosting adds each new stump to a running sum.' },
          ]}
        />
        <MCQ
          id="shrink"
          prompt="You lower the learning rate from 1 to 0.1 and keep everything else fixed. What typically happens?"
          choices={[
            { t: 'Training loss falls faster', why: 'Each stump is added at a tenth of its size, so training loss falls more slowly per round.' },
            { t: 'It needs more rounds, and the best test loss is usually lower', ok: true, why: 'Small steps let later stumps correct earlier ones instead of committing fully to noise. Figure 2 shows the best round moving right and down.' },
            { t: 'Nothing, because the stumps are refitted anyway', why: 'The residuals each stump sees depend on η, so the whole sequence changes.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Early stopping needed loss on data the model never trained on. The cross-validation lesson shows how to split data into training, validation and test sets, and how cross-validation squeezes more out of a small dataset.
      </Callout>
    </>
  )
}
