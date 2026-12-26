import { useState } from 'react'
import { logisticGrad, logisticLoss, logit, sigmoid, softmax, type LPt, type LParams } from '../math/ml'
import { mulberry32, randn } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

function blobs(seed: number, overlap = 1): LPt[] {
  const r = mulberry32(seed)
  return Array.from({ length: 28 }, (_, i) => {
    const c = (i % 2) as 0 | 1
    const cx = c ? 0.9 : -0.9
    const cy = c ? 0.6 : -0.6
    return { x: +(cx + randn(r) * 0.75 * overlap).toFixed(2), y: +(cy + randn(r) * 0.75 * overlap).toFixed(2), label: c }
  })
}

export function LogisticFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('logistic', { pts: blobs(4), p: { w1: 0.5, w2: -1.2, b: 0.3 } as LParams, lr: 0.5, seed: 4, cls: 1 as 0 | 1 })
  const [playing, setPlaying] = useState(false)
  const [steps, setSteps] = useState(0)
  const pts: LPt[] = st.pts
  const P = st.p
  const L = logisticLoss(pts, P)
  const g = logisticGrad(pts, P)
  const acc = pts.filter((q) => (sigmoid(logit(P, q.x, q.y)) > 0.5 ? 1 : 0) === q.label).length / Math.max(1, pts.length)
  const step = () => {
    set((s) => {
      const gr = logisticGrad(s.pts, s.p)
      return { ...s, p: { w1: s.p.w1 - s.lr * gr.w1, w2: s.p.w2 - s.lr * gr.w2, b: s.p.b - s.lr * gr.b } }
    })
    setSteps((n) => n + 1)
  }
  useLoop(step, playing, 20)
  const wn = Math.hypot(P.w1, P.w2)
  // Boundary w1 x + w2 y + b = 0; closest point to origin is −b w / |w|².
  const foot = wn > 1e-6 ? [(-P.b * P.w1) / wn ** 2, (-P.b * P.w2) / wn ** 2] : [0, 0]
  const pClamp = (v: number) => Math.max(-3, Math.min(3, v))
  return (
    <Figure
      no={no}
      title="Logistic regression: weights, logits, probabilities"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setSteps(0), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`p = \\sigma(\\ca{${fmt(P.w1)}}x_1 + \\ca{${fmt(P.w2)}}x_2 + \\ca{${fmt(P.b)}})`, true) }} />
          <Slider label="w_1\ \text{(weight on } x_1)" value={P.w1} min={-6} max={6} color="var(--ca)" onChange={(w1) => set((s) => ({ ...s, p: { ...s.p, w1 } }))} />
          <Slider label="w_2\ \text{(weight on } x_2)" value={P.w2} min={-6} max={6} color="var(--ca)" onChange={(w2) => set((s) => ({ ...s, p: { ...s.p, w2 } }))} />
          <Slider label="b\ \text{(bias)}" value={P.b} min={-6} max={6} color="var(--ca)" onChange={(b) => set((s) => ({ ...s, p: { ...s.p, b } }))} />
          <Readout
            rows={[
              [<M>{'L\\text{ (mean BCE)}'}</M>, fmt(L, 4)],
              ['Accuracy', `${Math.round(acc * 100)}%`],
              [<>Gradient of the loss <M>{'\\nabla L'}</M></>, `(${fmt(g.w1, 3)}, ${fmt(g.w2, 3)}, ${fmt(g.b, 3)})`],
              [<>Size of the weights <M>{'\\|\\vw\\|'}</M></>, fmt(wn, 3)],
            ]}
          />
          <Slider label="\eta\ \text{(learning rate)}" value={st.lr} min={0.01} max={5} log digits={3} color="var(--ce)" onChange={(lr) => set((s) => ({ ...s, lr }))} />
          <div className="hint">The arrow is <M>{'\\vw'}</M>: it is perpendicular to the boundary and points toward higher probability. Doubling every weight keeps the boundary but sharpens the transition.</div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={step} onReset={() => (setPlaying(false), setSteps(0), set((s) => ({ ...s, p: { w1: 0.5, w2: -1.2, b: 0.3 } })))} counter={`step ${steps}`} stepLabel="Train step" />
          <span>Click adds class</span>
          <Seg value={st.cls} label="Class to add" options={[{ v: 0, l: 'Blue (0)' }, { v: 1, l: 'Red (1)' }]} onChange={(cls) => set((s) => ({ ...s, cls }))} />
          <button className="btn ghost" onClick={() => set((s) => ({ ...s, seed: s.seed + 1, pts: blobs(s.seed + 1) }))}>
            <Icon name="shuffle" size={13} /> New data
          </button>
        </>
      }
    >
      <Plot
        dom={[-3, 3, -3, 3]}
        equal
        maxH={470}
        label="Two-class data with probability shading and decision boundary"
        xlabel="x₁"
        ylabel="x₂"
        heat={{ key: `${P.w1.toFixed(3)},${P.w2.toFixed(3)},${P.b.toFixed(3)}`, f: (x, y) => sigmoid(P.w1 * x + P.w2 * y + P.b), colors: ['--cb', '--ca', '--paper'], alpha: 0.32 }}
        onBackground={(x, y) => set((s) => ({ ...s, pts: [...s.pts, { x: +x.toFixed(2), y: +y.toFixed(2), label: s.cls }] }))}
      >
        {(s) => (
          <>
            {wn > 1e-6 && (
              <>
                <line x1={s.x(foot[0] - P.w2 * 10)} y1={s.y(foot[1] + P.w1 * 10)} x2={s.x(foot[0] + P.w2 * 10)} y2={s.y(foot[1] - P.w1 * 10)} stroke="var(--ink)" strokeWidth={2} />
                {[0.1, 0.9].map((pp) => {
                  const z = Math.log(pp / (1 - pp))
                  const f2 = [((z - P.b) * P.w1) / wn ** 2, ((z - P.b) * P.w2) / wn ** 2]
                  return <line key={pp} x1={s.x(f2[0] - P.w2 * 10)} y1={s.y(f2[1] + P.w1 * 10)} x2={s.x(f2[0] + P.w2 * 10)} y2={s.y(f2[1] - P.w1 * 10)} stroke="var(--ink-3)" strokeDasharray="4 5" />
                })}
                <Arrow s={s} from={[pClamp(foot[0]), pClamp(foot[1])]} to={[pClamp(foot[0]) + (P.w1 / wn) * 0.9, pClamp(foot[1]) + (P.w2 / wn) * 0.9]} color="var(--ink)" width={2} />
              </>
            )}
            {pts.map((q, i) => (
              <Handle key={i} s={s} x={q.x} y={q.y} r={5} color={q.label ? 'var(--ca)' : 'var(--cb)'} shape={q.label ? 'circle' : 'square'} label={`Point ${i + 1}, class ${q.label}`} onMove={(x, y) => set((o) => ({ ...o, pts: o.pts.map((p: LPt, j: number) => (j === i ? { ...p, x: +x.toFixed(2), y: +y.toFixed(2) } : p)) }))} />
            ))}
          </>
        )}
      </Plot>
    </Figure>
  )
}

export function SoftmaxFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('softmax', { z: [2, 1, 0.1, -1], T: 1 })
  const p = softmax(st.z, st.T)
  const names = ['cat', 'dog', 'fox', 'owl']
  const colors = ['var(--ca)', 'var(--cb)', 'var(--cc)', 'var(--cd)']
  const W = 520
  const H = 190
  return (
    <Figure
      no={no}
      title="Softmax and temperature"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          {st.z.map((z, i) => (
            <Slider key={i} label={`z_{\\text{${names[i]}}}\\ \\text{(score)}`} value={z} min={-5} max={5} color={colors[i]} onChange={(v) => set((s) => ({ ...s, z: s.z.map((q, j) => (j === i ? v : q)) }))} />
          ))}
          <Slider label="T\ \text{(temperature)}" value={st.T} min={0.05} max={10} log digits={2} color="var(--ce)" onChange={(T) => set((s) => ({ ...s, T }))} />
          <Readout rows={[[<>Probabilities add up to <M>{'\\sum_k p_k'}</M></>, fmt(p.reduce((a, b) => a + b, 0), 6)], ['Largest', `${names[p.indexOf(Math.max(...p))]} (${fmt(Math.max(...p) * 100, 1)}%)`]]} />
        </>
      }
    >
      <div style={{ padding: '8px 6px' }}>
        <svg viewBox={`0 0 ${W} ${H + 40}`} width="100%" role="img" aria-label="Bar chart of softmax probabilities">
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <g key={t}>
              <line x1={40} x2={W - 10} y1={10 + H * (1 - t)} y2={10 + H * (1 - t)} stroke="var(--grid)" />
              <text x={32} y={14 + H * (1 - t)} textAnchor="end" style={{ font: '10.5px var(--mono)', fill: 'var(--ink-3)' }}>
                {t}
              </text>
            </g>
          ))}
          {p.map((pk, i) => {
            const bw = (W - 60) / 4
            const x = 50 + i * bw
            return (
              <g key={i}>
                <rect x={x + 8} y={10 + H * (1 - pk)} width={bw - 16} height={H * pk} fill={colors[i]} rx={3} style={{ transition: 'y 120ms, height 120ms' }} />
                <text x={x + bw / 2} y={4 + H * (1 - pk)} textAnchor="middle" style={{ font: '500 11px var(--mono)', fill: 'var(--ink)' }}>
                  {fmt(pk, 3)}
                </text>
                <text x={x + bw / 2} y={H + 30} textAnchor="middle" style={{ font: '12px var(--sans)', fill: 'var(--ink-2)' }}>
                  {names[i]} · z = {fmt(st.z[i], 1)}
                </text>
              </g>
            )
          })}
        </svg>
        <div className="live" style={{ margin: 8 }} dangerouslySetInnerHTML={{ __html: tex(`p_k = \\frac{e^{z_k/\\ce{${fmt(st.T)}}}}{\\sum_j e^{z_j/\\ce{${fmt(st.T)}}}}`, true) }} />
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <LogisticFigure />
    <SoftmaxFigure />
  </>
)

export default function Logistic() {
  return (
    <>
      <Question>How can a model output a probability, such as “87% chance this email is spam”, and how do we train it when the labels are just 0 and 1?</Question>
      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Start with the linear score from the regression lesson, <M>{'z = \\vw\\cdot\\vx + b'}</M>. It can be any real number, but a probability must lie between 0 and 1. The{' '}
          <Term t="sigmoid">sigmoid</Term> function squashes the score: very negative scores map near 0, very positive near 1, and a score of exactly 0 maps to 0.5. The raw score <M>z</M>{' '}
          is called the <Term t="logit">logit</Term>.
        </p>
        <p>
          The set of inputs where <M>z = 0</M> is where the model is undecided. Because <M>z</M> is a dot product plus a constant, that set is a straight line perpendicular to{' '}
          <M>{'\\vw'}</M>: the <Term t="boundary">decision boundary</Term>.
        </p>
      </Section>
      <Predict prompt="Press Play to train. Afterwards, double w₁, w₂ and b by hand. What happens to the boundary line?" answer={1} options={['It moves', 'It stays put but the shading sharpens', 'It rotates']} reveal="Scaling every parameter by the same factor leaves the set z = 0 unchanged but makes probabilities more extreme. That is why unregularized logistic regression on separable data drives weights to infinity." />
      <LogisticFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <MB>{'z = \\ca{\\vw}\\cdot\\cb{\\vx} + \\ca{b}, \\qquad \\sigma(z) = \\frac{1}{1+e^{-z}}, \\qquad p = P(y=1\\mid\\vx) = \\sigma(z)'}</MB>
        <p>
          Inverting the sigmoid shows what the logit means: <M>{'z = \\ln\\frac{p}{1-p}'}</M>, the log of the <Term t="odds">odds</Term>. So each unit increase of a feature <M>{'x_j'}</M>{' '}
          multiplies the odds by <M>{'e^{w_j}'}</M>.
        </p>
        <p>
          For training, we ask: what parameters make the observed labels most probable? The model assigns probability <M>p</M> to a label 1 and <M>1 - p</M> to a label 0. Taking the negative
          log and averaging gives binary cross-entropy:
        </p>
        <MB>{'L = -\\frac1n\\sum_{i=1}^n \\Big[y_i\\ln p_i + (1-y_i)\\ln(1-p_i)\\Big]'}</MB>
        <p>
          For a positive example only the first term survives: the loss is <M>{'-\\ln p_i'}</M>, near 0 when the model is confident and right, enormous when confident and wrong.
        </p>
        <h3>The gradient is beautifully simple</h3>
        <Steps
          rows={[
            ["\\sigma'(z) = \\sigma(z)(1-\\sigma(z))", 'Differentiate (1 + e^{−z})^{−1} with the chain rule, then rewrite e^{−z}/(1+e^{−z})² as σ(1 − σ).'],
            ['\\frac{\\partial}{\\partial z}\\big[-y\\ln\\sigma - (1-y)\\ln(1-\\sigma)\\big] = -y(1-\\sigma) + (1-y)\\sigma', 'Chain rule on each log: d ln σ/dz = σ′/σ = 1 − σ, and d ln(1−σ)/dz = −σ.'],
            ['= \\sigma(z) - y = p - y', 'Expand and cancel the yσ terms. The prediction error, nothing more.'],
            ['\\frac{\\partial L}{\\partial w_j} = \\frac1n\\sum_i (p_i - y_i)\\,x_{ij}, \\quad \\frac{\\partial L}{\\partial b} = \\frac1n\\sum_i (p_i - y_i)', 'Chain rule once more: ∂z/∂w_j = x_j and ∂z/∂b = 1. Same shape as the linear regression gradient.'],
          ]}
        />
        <Worked>
          <p style={{ margin: 0 }}>
            With <M>{'\\vw = (2, -1)'}</M>, <M>{'b = 0.5'}</M> and <M>{'\\vx = (1, 2)'}</M>: <M>{'z = 2 - 2 + 0.5 = 0.5'}</M>, so <M>{'p = \\sigma(0.5) = 1/(1+e^{-0.5}) \\approx 0.622'}</M>. If
            the true label is 1, the loss is <M>{'-\\ln 0.622 \\approx 0.474'}</M> and the gradient with respect to <M>{'w_1'}</M> is <M>{'(0.622 - 1)\\cdot 1 = -0.378'}</M>: increasing{' '}
            <M>{'w_1'}</M> would lower the loss.
          </p>
        </Worked>
      </Section>

      <Section id="softmax" no="§3" title="More than two classes: softmax">
        <p>
          With <M>K</M> classes the model produces one logit per class, <M>{'z_1, \\dots, z_K'}</M>. The <Term t="softmax">softmax</Term> exponentiates each (making them positive) and divides
          by the total (making them sum to 1):
        </p>
        <MB>{'p_k = \\frac{e^{z_k/T}}{\\sum_{j=1}^{K} e^{z_j/T}}'}</MB>
        <p>
          The outputs sum to one by construction: the denominator is the sum of the numerators. Adding the same constant to every logit changes nothing, since <M>{'e^{z_k + c} = e^c e^{z_k}'}</M>{' '}
          and <M>{'e^c'}</M> cancels. The <Term t="temperature">temperature</Term> <M>T</M> divides the logits first: small <M>T</M> exaggerates differences (approaching a hard argmax), large{' '}
          <M>T</M> flattens toward uniform. With two classes, softmax reduces exactly to the sigmoid of <M>{'(z_1 - z_2)/T'}</M>, which is <M>{'z_1 - z_2'}</M> at the usual <M>{'T = 1'}</M>.
        </p>
        <SoftmaxFigure no="2" />
        <Deeper title="Computing softmax without overflow (the log-sum-exp trick)">
          <p>
            <M>{'e^{1000}'}</M> overflows a 64-bit float to infinity, and <M>{'\\infty/\\infty'}</M> is undefined. Because softmax is unchanged by subtracting a constant, implementations subtract{' '}
            <M>{'m = \\max_j z_j'}</M> first, so the largest exponent is <M>{'e^0 = 1'}</M>. The same idea gives a stable cross-entropy:{' '}
            <M>{'-\\ln p_k = \\log\\sum_j e^{z_j} - z_k'}</M>, computed as <M>{'m + \\log\\sum_j e^{z_j - m} - z_k'}</M>. Lemma's tests check that the naive version returns NaN for logits of
            1000 while the stable one returns the right answer.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§4" title="Where this appears in ML">
        <InML>
          <p>
            <strong>The last layer of nearly every classifier is softmax plus cross-entropy</strong>, from image models to the next-token prediction of language models, where <M>K</M> is the
            vocabulary size.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Temperature is a sampling knob.</strong> When a language model generates text, dividing its logits by <M>T</M> trades predictability (low <M>T</M>) for variety (high{' '}
            <M>T</M>).
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§5" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Using MSE for classification.</strong> With a sigmoid output, MSE's gradient contains <M>{"\\sigma'(z)"}</M>, which vanishes when the model is confidently wrong. Cross-entropy's
              gradient <M>{'p - y'}</M> does not.
            </>,
            <>
              <strong>Reading 0.5 as the only threshold.</strong> The threshold is a choice. Lower it when missing a positive is costly.
            </>,
            <>
              <strong>Treating softmax outputs as calibrated confidences.</strong> They sum to 1, but a network can be 99% sure and wrong. Calibration must be measured.
            </>,
            <>
              <strong>Applying softmax twice, or before a loss that expects logits.</strong> PyTorch's cross-entropy takes raw logits and applies a stable log-softmax inside. Keras expects probabilities unless you set <code>from_logits=True</code>. Check before you connect the two.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§6" title="Check your understanding">
        <NumQ id="sig" prompt={<>What is <M>{'\\sigma(0)'}</M>?</>} answer={0.5} tol={0} hint="Substitute z = 0: e⁰ = 1." solution={<M>{'1/(1+1) = 0.5'}</M>} />
        <NumQ id="sm" prompt={<>Logits <M>{'(\\ln 3, 0)'}</M>. What probability does softmax give the first class?</>} answer={0.75} tol={0.002} hint="e^{ln 3} = 3 and e⁰ = 1." solution={<M>{'3/(3+1) = 0.75'}</M>} />
        <MCQ
          id="grad"
          prompt={<>A training example has <M>y = 1</M> and the model predicts <M>p = 0.2</M>. What is <M>{'\\partial L/\\partial z'}</M> for this example?</>}
          choices={[
            { t: '−0.8', ok: true, why: 'p − y = 0.2 − 1 = −0.8. Negative means increasing z lowers the loss, so the update raises this example’s logit.' },
            { t: '0.8', why: 'The sign is p − y, not y − p.' },
            { t: '−ln 0.2', why: 'That is the loss itself (≈ 1.61), not its derivative.' },
          ]}
        />
        <MCQ
          id="temp"
          prompt="What happens to softmax probabilities as the temperature T grows very large?"
          choices={[
            { t: 'They approach a one-hot vector on the largest logit', why: 'That happens as T → 0.' },
            { t: 'They approach uniform, 1/K each', ok: true, why: 'All zₖ/T approach 0, so every exponential approaches 1.' },
            { t: 'They no longer sum to 1', why: 'They always sum to 1, at any temperature.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">Logistic regression can only draw straight boundaries. Stack several of them with nonlinearities in between and you get a neural network.</Callout>
    </>
  )
}
