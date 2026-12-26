import { useMemo, useState } from 'react'
import { GRID, decompose, experiment, probe, sweep, truth } from '../math/bias-variance'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'
import { useGlide } from '../ui/motion'

/* Colour key for this lesson: gold = bias (and the average fit), violet = variance (and the individual fits),
   grey = noise, green = total test error, blue = training data and training error, red = what you control. */
const N = 15
const SIGMA = 0.3
const MAXSETS = 60
const DEGS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
const lbl = (fill: string, weight = 600) => ({ font: `${weight} 11.5px var(--sans)`, fill })

export function FanFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('bias-variance-fig1', { deg: 1, xp: 0.2 })
  const [k, setK] = useState(20)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(6)
  const e = useMemo(() => experiment(st.deg, MAXSETS, N, SIGMA, 1), [st.deg])
  const dec = useMemo(() => decompose(e.preds.slice(0, k)), [e, k])
  const avgShown = useGlide(dec.avg, 0.08, 500)
  const pr = probe(e.fits.slice(0, k), st.xp)
  const sd = Math.sqrt(pr.variance)
  const step = () => setK((v) => (v >= MAXSETS ? (setPlaying(false), v) : v + 1))
  useLoop(step, playing, speed)
  const latest = e.sets[k - 1]
  const total = dec.bias2 + dec.variance + SIGMA ** 2
  const kind = dec.bias2 > 2 * dec.variance ? 'bias' : dec.variance > 2 * dec.bias2 ? 'variance' : 'balanced'
  return (
    <Figure
      no={no}
      title="Many training sets, one fit each: the average and the spread"
      actions={<Seg value={st.deg} label="Degree presets" options={[{ v: 1, l: 'Too simple' }, { v: 4, l: 'About right' }, { v: 9, l: 'Too flexible' }]} onChange={(d) => set((q) => ({ ...q, deg: d }))} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned} &\\text{at } x = ${fmt(st.xp)}: \\\\ &\\cc{\\text{bias}} = \\cc{${fmt(pr.mean)}} - ${fmt(pr.truth)} = \\cc{${fmt(pr.bias)}} \\\\ &\\ce{\\text{variance}} = \\ce{${fmt(pr.variance, 3)}} \\end{aligned}`, true) }} />
          <Slider label="\text{degree } \ca{d}" value={st.deg} min={0} max={10} step={1} digits={0} color="var(--ca)" onChange={(v) => set((q) => ({ ...q, deg: Math.round(v) }))} />
          <Readout
            rows={[
              [<Key c="cc">{'\\text{bias}^2'}</Key>, fmt(dec.bias2, 3)],
              [<Key c="ce">{'\\text{variance}'}</Key>, fmt(dec.variance, 3)],
              [<M>{'\\text{noise } \\sigma^2'}</M>, fmt(SIGMA ** 2, 3)],
              [<Key c="cd">{'\\text{expected test error}'}</Key>, fmt(total, 3)],
            ]}
          />
          <div className="hint">
            Averaged over all x, from {k} training set{k > 1 ? 's' : ''} of {N} points.{' '}
            {kind === 'bias' ? 'Bias dominates: the model is too rigid to follow the curve.' : kind === 'variance' ? 'Variance dominates: each fit chases its own noise.' : 'Bias and variance are comparable.'}
          </div>
        </>
      }
      foot={<PlayBar playing={playing} onPlay={(p) => (p && k >= MAXSETS && setK(1), setPlaying(p))} onStep={step} onReset={() => (setPlaying(false), setK(1), reset())} speed={speed} onSpeed={setSpeed} counter={`${k} training set${k > 1 ? 's' : ''}`} stepLabel="Draw a set" />}
    >
      <Plot dom={[-1, 1, -2.2, 2.2]} aspect={1.7} maxH={420} label="Fits from many training sets with their average and the true curve" xlabel="x" ylabel="y">
        {(s) => (
          <>
            {e.preds.slice(0, k).map((p, i) => <path key={i} d={pathOf(s, GRID.map((x, g) => [x, p[g]]))} fill="none" stroke="var(--ce)" strokeWidth={1} opacity={i === k - 1 ? 0.9 : 0.22} />)}
            <path d={fnPath(s, truth)} fill="none" stroke="var(--ink)" strokeWidth={1.6} strokeDasharray="6 5" />
            <path d={pathOf(s, GRID.map((x, g) => [x, avgShown[g]]))} fill="none" stroke="var(--cc)" strokeWidth={2.8} strokeLinejoin="round" />
            {latest.map((p, i) => <circle key={i} cx={s.x(p.x)} cy={s.y(p.y)} r={4} fill="var(--cb)" stroke="var(--sheet)" strokeWidth={1.2} />)}
            <text x={s.x(-0.97)} y={s.y(truth(-0.97)) - 10} style={lbl('var(--ink)')}>true curve</text>
            <text x={s.x(0.97)} y={s.y(avgShown[GRID.length - 1]) + 20} textAnchor="end" style={lbl('var(--cc)')}>average of the fits</text>
            {/* Probe: every fit's prediction at one x, the bias as a length and the spread as a bracket */}
            <line x1={s.x(st.xp)} x2={s.x(st.xp)} y1={s.y(2.2)} y2={s.y(-2.2)} stroke="var(--ink-4)" strokeDasharray="2 4" />
            {pr.p.map((v, i) => <circle key={'p' + i} cx={s.x(st.xp)} cy={s.y(v)} r={2.4} fill="var(--ce)" opacity={0.55} />)}
            <rect x={s.x(st.xp) + 9} y={s.y(pr.mean + sd)} width={5} height={Math.max(1, s.y(pr.mean - sd) - s.y(pr.mean + sd))} rx={2} fill="var(--ce)" opacity={0.85} />
            <text x={s.x(st.xp) + 19} y={s.y(pr.mean) + 4} style={lbl('var(--ce)', 500)}>spread ±{fmt(sd)}</text>
            <line x1={s.x(st.xp) - 11} x2={s.x(st.xp) - 11} y1={s.y(pr.truth)} y2={s.y(pr.mean)} stroke="var(--cc)" strokeWidth={4} strokeLinecap="round" />
            <text x={s.x(st.xp) - 18} y={s.y((pr.truth + pr.mean) / 2) + 4} textAnchor="end" style={lbl('var(--cc)', 500)}>bias {fmt(pr.bias)}</text>
            <circle cx={s.x(st.xp)} cy={s.y(pr.truth)} r={5} fill="var(--sheet)" stroke="var(--ink)" strokeWidth={1.8} />
            <circle cx={s.x(st.xp)} cy={s.y(pr.mean)} r={5} fill="var(--cc)" stroke="var(--sheet)" strokeWidth={1.5} />
            <Handle s={s} x={st.xp} y={-1.95} shape="diamond" r={6} color="var(--ca)" label="Probe position" onMove={(x) => set((q) => ({ ...q, xp: +Math.max(-0.97, Math.min(0.97, x)).toFixed(2) }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export function DecompFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('bias-variance-fig2', { n: 15, sigma: 0.3, deg: 4 })
  const sw = useMemo(() => sweep(DEGS, 120, st.n, st.sigma, 1), [st.n, st.sigma])
  const best = sw.reduce((b, r) => (r.total < b.total ? r : b))
  const ymax = Math.min(1.5, Math.max(0.5, sw[0].total * 1.25))
  const sel = sw[st.deg]
  const bw = 0.62
  return (
    <Figure
      no={no}
      title="Test error, split into its three parts, for every degree"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\text{training-set size } \cb{n}" value={st.n} min={12} max={60} step={1} digits={0} color="var(--cb)" onChange={(v) => set((q) => ({ ...q, n: Math.round(v) }))} />
          <Slider label="\text{noise } \sigma" value={st.sigma} min={0.05} max={0.6} step={0.01} onChange={(v) => set((q) => ({ ...q, sigma: v }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\ca{d = ${st.deg}}:\\ \\cc{${fmt(sel.bias2, 3)}} + \\ce{${fmt(sel.variance, 3)}} + ${fmt(sel.noise, 3)} = \\cd{${fmt(sel.total, 3)}}`, true) }} />
          <Readout
            rows={[
              [<Key c="cd">{'\\text{measured test error}'}</Key>, fmt(sel.test, 3)],
              [<Key c="cb">{'\\text{training error}'}</Key>, fmt(sel.train, 3)],
              ['Best degree', best.deg],
            ]}
          />
          <div className="hint">Click a bar to inspect a degree. Bars stack noise (grey), bias² (gold) and variance (violet); the green line is error measured on fresh test data.</div>
        </>
      }
    >
      <Plot dom={[-0.6, 10.6, 0, ymax]} aspect={1.8} maxH={380} label="Stacked bias squared, variance and noise per degree with measured test and training error" xlabel="polynomial degree" ylabel="error">
        {(s) => (
          <>
            {sw.map((r) => {
              const x0 = s.x(r.deg - bw / 2)
              const w = s.x(r.deg + bw / 2) - x0
              const seg = (lo: number, hi: number, fill: string) => <rect x={x0} y={s.y(Math.min(hi, ymax * 1.02))} width={w} height={Math.max(0, s.y(Math.min(lo, ymax * 1.02)) - s.y(Math.min(hi, ymax * 1.02)))} fill={fill} style={{ transition: 'y .3s, height .3s' }} />
              return (
                <g key={r.deg} onClick={() => set((q) => ({ ...q, deg: r.deg }))} style={{ cursor: 'pointer' }}>
                  <rect x={s.x(r.deg - 0.5)} y={s.y(ymax)} width={s.x(1) - s.x(0)} height={s.y(0) - s.y(ymax)} fill="transparent" />
                  {seg(0, r.noise, 'color-mix(in oklab, var(--ink-3) 35%, transparent)')}
                  {seg(r.noise, r.noise + r.bias2, 'color-mix(in oklab, var(--cc) 75%, transparent)')}
                  {seg(r.noise + r.bias2, r.total, 'color-mix(in oklab, var(--ce) 70%, transparent)')}
                  {r.total > ymax && <text x={s.x(r.deg)} y={s.y(ymax) + 13} textAnchor="middle" style={lbl('var(--sheet)')}>↑{fmt(r.total, 1)}</text>}
                  {r.deg === st.deg && <rect x={x0 - 3} y={s.y(Math.min(r.total, ymax)) - 3} width={w + 6} height={s.y(0) - s.y(Math.min(r.total, ymax)) + 3} fill="none" stroke="var(--ca)" strokeWidth={1.8} rx={3} />}
                </g>
              )
            })}
            <path d={pathOf(s, sw.map((r) => [r.deg, r.train]))} fill="none" stroke="var(--cb)" strokeWidth={1.6} />
            {sw.map((r) => <circle key={'tr' + r.deg} cx={s.x(r.deg)} cy={s.y(r.train)} r={3} fill="var(--cb)" />)}
            <path d={pathOf(s, sw.map((r) => [r.deg, Math.min(r.test, ymax * 1.5)]))} fill="none" stroke="var(--cd)" strokeWidth={2} />
            {sw.map((r) => r.test <= ymax && <circle key={'te' + r.deg} cx={s.x(r.deg)} cy={s.y(r.test)} r={3.5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.2} />)}
            <text x={s.x(best.deg)} y={s.y(best.test) - 12} textAnchor="middle" style={lbl('var(--cd)')}>test error (lowest at {best.deg})</text>
            <text x={s.x(10.4)} y={s.y(sw[10].train) - 8} textAnchor="end" style={lbl('var(--cb)')}>training error</text>
            {s.y(0) - s.y(sw[0].noise) > 15 && <text x={s.x(0)} y={s.y(sw[0].noise / 2) + 4} textAnchor="middle" style={lbl('var(--ink-2)', 500)}>noise</text>}
            {s.y(0) - s.y(sw[0].bias2) > 15 && <text x={s.x(0)} y={s.y(Math.min(ymax, sw[0].noise + sw[0].bias2 / 2)) + 4} textAnchor="middle" style={lbl('var(--ink)', 500)}>bias²</text>}
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <FanFigure />
    <DecompFigure />
  </>
)

function WorkedNumbers() {
  const v = useMemo(() => {
    const e = experiment(1, MAXSETS, N, SIGMA, 1)
    return probe(e.fits.slice(0, 20), 0.2)
  }, [])
  return (
    <p style={{ margin: 0 }}>
      Now the figure. Press Reset on Figure 1 (degree 1, 20 sets, probe at <M>{'x = 0.2'}</M>). The 20 straight lines predict an average of <M>{`\\cc{${fmt(v.mean)}}`}</M> there,
      while the true value is <M>{fmt(v.truth)}</M>: bias <M>{`\\cc{${fmt(v.bias)}}`}</M>, so bias² <M>{`= ${fmt(v.bias ** 2, 3)}`}</M>. Their variance is only{' '}
      <M>{`\\ce{${fmt(v.variance, 3)}}`}</M>. At this <M>x</M>, a straight line is wrong in a consistent way, not a random one.
    </p>
  )
}

export default function BiasVariance() {
  return (
    <>
      <Question>Test error tells you how wrong a model is on new data. Can we split that error into its causes, and see which one to fix?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Imagine you could collect your training data again and again: same process, fresh noise each time. Fit the same kind of model to each copy. Two different things can go wrong.
        </p>
        <p>
          <strong>Bias</strong>: even the <em>average</em> of all those fits misses the true curve, because the model is too rigid (a straight line cannot bend).{' '}
          <strong>Variance</strong>: the fits disagree with each other, because each one chases the noise in its own sample (<Term t="overfit">overfitting</Term>). On top of both sits{' '}
          <strong>noise</strong>: the random part of each new point, which no model can predict.
        </p>
      </Section>

      <Predict
        prompt={<>Before moving the slider: with degree 9, will the gold <em>average</em> of many fits be close to the true curve?</>}
        answer={1}
        options={['No: high-degree fits are wiggly, so their average is wiggly too', 'Yes: the average is close, but each single fit scatters widely', 'Yes, and every single fit is close as well']}
        reveal="The average lands almost on the true curve (low bias), while individual violet fits swing wildly (high variance). Their wiggles go in different directions for different datasets, so they cancel in the average. Press Too flexible and watch the probe's violet bracket grow while the gold bias bar shrinks."
      />
      <FanFigure no="1" />
      <p>
        At the probe, the <span className="c-c">gold bar</span> is the bias, the gap between the average prediction and the truth. The <span className="c-e">violet bracket</span> spans one
        standard deviation either side of the average; the variance is its square. Press Play to draw training sets one at a time: the newest fit is highlighted and its 15 points shown in blue. Drag the probe toward an edge at degree 9 to see variance at its worst.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>
          The data come from a true function <M>f</M> plus noise: <M>{'\\cb{y} = f(x) + \\varepsilon'}</M>, where the noise <M>{'\\varepsilon'}</M> averages to zero and has variance{' '}
          <M>{'\\sigma^2'}</M>. A training set <M>D</M> is random, so the fitted model <M>{'\\hat f_D'}</M> is random too. Write <M>{'\\E_D[\\,\\cdot\\,]'}</M> for "average over all the training
          sets you might have drawn", and let <M>{'\\cc{\\bar f(x)} = \\E_D[\\hat f_D(x)]'}</M> be the average prediction.
        </p>
        <MB>{'\\E\\big[(\\hat f_D(x) - \\cb{y})^2\\big] = \\underbrace{\\big(\\cc{\\bar f(x)} - f(x)\\big)^2}_{\\cc{\\text{bias}^2}} + \\underbrace{\\E_D\\big[(\\hat f_D(x) - \\cc{\\bar f(x)})^2\\big]}_{\\ce{\\text{variance}}} + \\underbrace{\\sigma^2}_{\\text{noise}}'}</MB>
        <p>
          In words: the expected squared error on a new point at <M>x</M> is the squared gap between the average fit and the truth, plus how much individual fits scatter around their
          average, plus the noise. The readouts in both figures average each term over all <M>x</M>.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Five models trained on five datasets predict <M>{'0.9,\\ 1.1,\\ 0.7,\\ 1.3,\\ 1.0'}</M> at some <M>x</M>. The true value is <M>{'f(x) = 1.2'}</M> and <M>{'\\sigma^2 = 0.09'}</M>.
          </p>
          <ol>
            <li>
              Average prediction: <M>{'\\cc{\\bar f} = (0.9 + 1.1 + 0.7 + 1.3 + 1.0)/5 = 1.0'}</M>.
            </li>
            <li>
              Bias: <M>{'1.0 - 1.2 = -0.2'}</M>, so <M>{'\\cc{\\text{bias}^2} = 0.04'}</M>.
            </li>
            <li>
              Variance: deviations <M>{'-0.1, 0.1, -0.3, 0.3, 0'}</M>; their squares average to <M>{'(0.01 + 0.01 + 0.09 + 0.09 + 0)/5 = \\ce{0.04}'}</M>.
            </li>
            <li>
              Expected squared error on a new point: <M>{'0.04 + 0.04 + 0.09 = \\cd{0.17}'}</M>.
            </li>
          </ol>
          <WorkedNumbers />
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Where the three terms come from">
        <p>
          Fix one input <M>x</M> and shorten <M>{'\\hat f_D(x)'}</M> to <M>{'\\hat y'}</M> and <M>{'\\bar f(x)'}</M> to <M>{'\\bar y'}</M>. The trick is to add and subtract the average prediction.
        </p>
        <Steps
          rows={[
            ['\\hat y - y = \\underbrace{(\\hat y - \\bar y)}_{A} + \\underbrace{(\\bar y - f)}_{B} - \\varepsilon', 'Since y = f + ε. Adding and subtracting ȳ changes nothing, but splits the error into three pieces.'],
            ['(\\hat y - y)^2 = A^2 + B^2 + \\varepsilon^2 + 2AB - 2A\\varepsilon - 2B\\varepsilon', 'Square a sum of three terms: each term squared, plus twice every pair.'],
            ['\\E[A] = 0,\\quad \\E[\\varepsilon] = 0', 'A averages to zero because ȳ is the average of ŷ. The new point’s noise averages to zero and is independent of the training set.'],
            ['\\E[2AB] = \\E[2A\\varepsilon] = \\E[2B\\varepsilon] = 0', 'B is a fixed number, so E[AB] = B·E[A] = 0. Independence gives E[Aε] = E[A]·E[ε] = 0, and E[Bε] = B·E[ε] = 0.'],
            ['\\E[(\\hat y - y)^2] = \\ce{\\E[A^2]} + \\cc{B^2} + \\sigma^2', 'What is left: variance, plus bias squared, plus noise variance.'],
          ]}
        />
        <Deeper title="Why variance explodes at high degree">
          <p>
            For least squares with the training inputs held fixed, the variance at <M>x</M> works out to <M>{'\\sigma^2\\,\\vx^\\top (X^\\top X)^{-1}\\vx'}</M>, where <M>{'\\vx = (1, x, \\dots, x^d)'}</M> and <M>X</M> is the
            design matrix. Two things follow. It does not depend on the true function at all, only on where the inputs are and how noisy they are. And it grows with the degree, especially
            near the edges of the data where high powers of <M>x</M> are large and few points pin the curve down. More points make <M>{'X^\\top X'}</M> larger, which shrinks the variance.
          </p>
        </Deeper>
      </Section>

      <Section id="test" no="§5" title="What test error measures">
        <p>
          In practice you get one dataset, not sixty, so bias and variance are never seen directly. What you can measure is error on held-out test data, which estimates their sum plus
          noise. Figure 2 runs the full experiment (120 training sets per degree) and also measures test error on fresh data, so you can check that the bars really add up to it.
        </p>
        <DecompFigure no="2" />
        <p>
          Training error (blue) falls with every extra degree, because more flexibility always fits the training points better. Test error (green) traces a U: bias falls, variance rises,
          and the best degree balances them. Raise <M>{'\\cb{n}'}</M> and the violet towers on the right collapse: more data tames variance, so flexible models become affordable. The gap
          between the blue and green lines is the <strong>generalization gap</strong>.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Every complexity knob trades bias for variance.</strong> Polynomial degree, the regularization strength λ, tree depth, the number of training epochs: each moves a model
            along the U of Figure 2, and each is tuned on held-out data.
          </p>
          <p>
            <strong>Ensembles attack variance.</strong> The gold curve is an average of many fits, and it is much steadier than any one of them. Averaging <M>k</M> independent fits
            divides the variance by <M>k</M> without adding bias. Bagging and random forests approximate this by training on resampled copies of one dataset.
          </p>
          <p style={{ margin: 0 }}>
            <strong>The U is not the whole story for huge models.</strong> Very large neural networks can fit their training data perfectly and still generalize, and test error can fall a
            second time past the point of exact fit ("double descent"). The decomposition itself still holds; what changes is how variance behaves.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading low training error as low bias.</strong> Training error mixes real fit with memorized noise. Degree 10 has the lowest training error and the worst test error.
            </>,
            <>
              <strong>Expecting test error to reach zero.</strong> The noise term <M>{'\\sigma^2'}</M> is a floor that no model can get under: the grey band in every bar.
            </>,
            <>
              <strong>Thinking bias and variance can be read off one dataset.</strong> They are defined over many possible training sets. With one dataset you estimate their sum (test error),
              or approximate the rest by resampling.
            </>,
            <>
              <strong>Treating the best complexity as fixed.</strong> It depends on how much data you have and how noisy it is. Move the sliders in Figure 2 and the bottom of the U moves.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="decomp"
          prompt={
            <>
              Four fits predict <M>{'2, 4, 3, 3'}</M> at some <M>x</M>. The true value is <M>{'3.5'}</M> and the noise variance is <M>{'0.1'}</M>. What is the expected squared error on a new point there?
            </>
          }
          answer={0.85}
          tol={0.001}
          hint="Average the predictions first. Bias² is (average − truth)². Variance is the average squared deviation from the average. Then add the noise."
          solution={<M>{'\\bar f = 3,\\ \\text{bias}^2 = 0.25,\\ \\text{variance} = \\tfrac{1 + 1 + 0 + 0}{4} = 0.5,\\ \\text{total} = 0.25 + 0.5 + 0.1 = 0.85'}</M>}
        />
        <NumQ
          id="ensemble"
          prompt={
            <>
              A model has bias² <M>0.02</M>, variance <M>0.10</M> and noise <M>0.09</M>. You average the predictions of 5 copies trained on 5 independent datasets. What is the expected test error now?
            </>
          }
          answer={0.13}
          tol={0.001}
          hint="Averaging k independent fits leaves the average prediction (and so the bias) unchanged and divides the variance by k. Noise is untouched."
          solution={<M>{'0.02 + 0.10/5 + 0.09 = 0.02 + 0.02 + 0.09 = 0.13'}</M>}
        />
        <MCQ
          id="degree"
          prompt={<>With the training-set size fixed, you raise the polynomial degree from 1 to 10. What typically happens?</>}
          choices={[
            { t: 'Bias falls and variance rises', ok: true, why: 'A more flexible model can follow the true curve (bias falls) but has more freedom to chase noise (variance rises). Figure 2 shows both.' },
            { t: 'Bias rises and variance falls', why: 'That is the effect of making the model simpler, for example a larger λ.' },
            { t: 'Both fall, so higher degree is always better', why: 'Variance rises with degree; the violet towers on the right of Figure 2 are the evidence.' },
            { t: 'Noise falls because the fit is closer to the data', why: 'Noise belongs to the data, not the model. No choice of model changes σ².' },
          ]}
        />
        <MCQ
          id="moredata"
          prompt={<>You collect four times as much training data. Which term shrinks, and what happens to the best degree?</>}
          choices={[
            { t: 'Bias shrinks; the best degree drops', why: 'Bias comes from the model family. With least squares on more data, the average fit hardly moves.' },
            { t: 'Variance shrinks; the best degree may rise', ok: true, why: 'More points pin each fit down, so variance falls, most for flexible models. Their cost drops, so the bottom of the U can move right. Try n = 60 in Figure 2.' },
            { t: 'Noise shrinks; nothing else changes', why: 'σ² is a property of each measurement and stays the same however many you take.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        You never see bias and variance directly in practice: you see error on data held out from training. The cross-validation lesson is about doing that holding-out properly, with validation sets,
        cross-validation and a test set you touch only once.
      </Callout>
    </>
  )
}
