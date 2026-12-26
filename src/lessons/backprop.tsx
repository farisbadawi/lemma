import { useMemo, useState } from 'react'
import { ACT, accuracy, backward, dataset, forward, initNet, loss, trainStep, type Act, type Net } from '../math/nn'
import { usePersistent } from '../lib/store'
import { PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Plot, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

type DS = 'xor' | 'circle' | 'moons' | 'linear'
const vec = (v: number[], d = 2) => `\\begin{pmatrix}${v.map((x) => fmt(x, d)).join('\\\\')}\\end{pmatrix}`
const heatColor = (v: number, max: number) => {
  const t = Math.max(-1, Math.min(1, v / (max || 1)))
  return t >= 0 ? `color-mix(in oklab, var(--ca) ${Math.round(t * 70)}%, var(--sheet))` : `color-mix(in oklab, var(--cb) ${Math.round(-t * 70)}%, var(--sheet))`
}

function NetDiagram({ net, x, y, mode }: { net: Net; x: number[]; y: number; mode: 'forward' | 'backward' }) {
  const f = forward(net, x)
  const g = backward(net, f, y)
  const H = net.W2.length
  const W = 380
  const Ht = Math.max(250, (H + 1) * 62)
  const yIn = [Ht * 0.35, Ht * 0.65]
  const yH = Array.from({ length: H }, (_, j) => (Ht * (j + 1)) / (H + 1))
  const X = [46, 190, 334]
  const edgeVals1 = mode === 'forward' ? net.W1 : g.W1
  const edgeVals2 = mode === 'forward' ? net.W2 : g.W2
  const mx = Math.max(1e-9, ...edgeVals1.flat().map(Math.abs), ...edgeVals2.map(Math.abs))
  const nodeIn = mode === 'forward' ? x : [NaN, NaN]
  const nodeH = mode === 'forward' ? f.a1 : g.dz1
  const nodeOut = mode === 'forward' ? f.p : g.dz2
  const nmax = mode === 'forward' ? 1 : Math.max(1e-9, ...g.dz1.map(Math.abs), Math.abs(g.dz2))
  const edge = (x1: number, y1: number, x2: number, y2: number, v: number, key: string, title: string) => (
    <line key={key} x1={x1} y1={y1} x2={x2} y2={y2} stroke={v >= 0 ? 'var(--ca)' : 'var(--cb)'} strokeOpacity={0.25 + 0.75 * Math.min(1, Math.abs(v) / mx)} strokeWidth={0.8 + 4 * Math.min(1, Math.abs(v) / mx)}>
      <title>{title}</title>
    </line>
  )
  const node = (cx: number, cy: number, v: number, label: string, key: string) => (
    <g key={key}>
      <circle cx={cx} cy={cy} r={21} fill={isNaN(v) ? 'var(--paper-2)' : heatColor(v, nmax)} stroke="var(--ink-3)" strokeWidth={1} />
      <text x={cx} y={cy + 4} textAnchor="middle" style={{ font: '500 10.5px var(--mono)', fill: 'var(--ink)' }}>
        {isNaN(v) ? '' : fmt(v, 2)}
      </text>
      <text x={cx} y={cy - 27} textAnchor="middle" style={{ font: 'italic 12px var(--serif)', fill: 'var(--ink-3)' }}>
        {label}
      </text>
    </g>
  )
  return (
    <svg viewBox={`0 0 ${W} ${Ht}`} width="100%" role="img" aria-label={`Network diagram showing ${mode} values`} style={{ maxWidth: 520, display: 'block', margin: '0 auto' }}>
      {net.W1.map((_, j) => [0, 1].map((k) => edge(X[0] + 21, yIn[k], X[1] - 21, yH[j], edgeVals1[j][k], `a${j}${k}`, `${mode === 'forward' ? 'W1' : '∂L/∂W1'}[${j + 1},${k + 1}] = ${fmt(edgeVals1[j][k], 4)}`)))}
      {net.W2.map((_, j) => edge(X[1] + 21, yH[j], X[2] - 21, Ht / 2, edgeVals2[j], `b${j}`, `${mode === 'forward' ? 'w2' : '∂L/∂w2'}[${j + 1}] = ${fmt(edgeVals2[j], 4)}`))}
      {[0, 1].map((k) => node(X[0], yIn[k], nodeIn[k], `x${'₁₂'[k]}`, 'i' + k))}
      {yH.map((yy, j) => node(X[1], yy, nodeH[j], mode === 'forward' ? `a${'₁₂₃₄₅₆'[j]}` : `δ${'₁₂₃₄₅₆'[j]}`, 'h' + j))}
      {node(X[2], Ht / 2, nodeOut, mode === 'forward' ? 'p' : 'δ out', 'o')}
    </svg>
  )
}

export function NetFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('backprop', { ds: 'xor' as DS, act: 'tanh' as Act, H: 4, lr: 0.5, seed: 2, sel: 0, mode: 'forward' as 'forward' | 'backward' })
  const data = useMemo(() => dataset(st.ds, 80), [st.ds])
  const fresh = () => initNet(st.H, st.act, st.seed)
  const [net, setNet] = useState<Net>(fresh)
  const [hist, setHist] = useState<number[]>(() => [loss(net, data.X, data.Y)])
  const [playing, setPlaying] = useState(false)
  const restart = (H = st.H, act = st.act, seed = st.seed, ds = st.ds) => {
    setPlaying(false)
    const n = initNet(H, act, seed)
    setNet(n)
    const d = dataset(ds, 80)
    setHist([loss(n, d.X, d.Y)])
  }
  const step = () => {
    setNet((n) => {
      const nn = trainStep(n, data.X, data.Y, st.lr)
      setHist((h) => [...h.slice(-399), loss(nn, data.X, data.Y)])
      return nn
    })
  }
  useLoop(step, playing, 15)
  const sel = Math.min(st.sel, data.X.length - 1)
  const x = data.X[sel]
  const y = data.Y[sel]
  const f = forward(net, x)
  const g = backward(net, f, y)
  const key = JSON.stringify(net).slice(0, 400) + net.b2
  const trace =
    st.mode === 'forward'
      ? [
          `\\mathbf z_1 = W_1\\mathbf x + \\mathbf b_1 = ${vec(f.z1)}`,
          `\\mathbf a_1 = ${ACT[net.act].tex.replace('(z)', '(\\mathbf z_1)')} = ${vec(f.a1)}`,
          `z_2 = \\mathbf w_2\\cdot\\mathbf a_1 + b_2 = ${fmt(f.z2, 3)}`,
          `p = \\sigma(z_2) = ${fmt(f.p, 3)},\\; y = ${y}`,
          `L = ${fmt(y ? -Math.log(f.p) : -Math.log(1 - f.p), 3)}`,
        ]
      : [
          `\\delta_2 = p - y = ${fmt(g.dz2, 3)}`,
          `\\tfrac{\\partial L}{\\partial \\mathbf w_2} = \\delta_2\\,\\mathbf a_1 = ${vec(g.W2)}`,
          `\\tfrac{\\partial L}{\\partial \\mathbf a_1} = \\delta_2\\,\\mathbf w_2 = ${vec(g.da1)}`,
          `\\boldsymbol\\delta_1 = \\tfrac{\\partial L}{\\partial \\mathbf a_1}\\odot\\varphi'(\\mathbf z_1) = ${vec(g.dz1)}`,
          `\\tfrac{\\partial L}{\\partial W_1} = \\boldsymbol\\delta_1\\mathbf x^\\top`,
        ]
  return (
    <Figure
      no={no}
      title="Network inspector: forward values and backward gradients"
      side={
        <>
          <Seg value={st.mode} label="Pass" options={[{ v: 'forward', l: 'Forward pass' }, { v: 'backward', l: 'Backward pass' }]} onChange={(mode) => set((s) => ({ ...s, mode }))} />
          <div className="live" style={{ display: 'grid', gap: 2 }}>
            {trace.map((t, i) => (
              <div key={i} dangerouslySetInnerHTML={{ __html: tex(t) }} style={{ padding: '3px 0' }} />
            ))}
          </div>
          <div className="hint">
            Tracing example #{sel + 1}: <M>{`\\mathbf x = (${fmt(x[0])}, ${fmt(x[1])})`}</M>, label <M>{String(y)}</M>. Click any point in the data plot to trace it.
          </div>
          <Readout
            rows={[
              ['Loss (all data)', fmt(hist[hist.length - 1], 4)],
              ['Accuracy', `${Math.round(accuracy(net, data.X, data.Y) * 100)}%`],
              ['Parameters', String(st.H * 3 + st.H + 1)],
            ]}
          />
          <Plot dom={[0, Math.max(10, hist.length - 1), 0, Math.max(0.8, ...hist.slice(0, 1))]} aspect={1.8} maxH={150} label="Training loss" xlabel="epoch" ylabel="loss">
            {(s) => <path d={pathOf(s, hist.map((v, i) => [i, v]))} fill="none" stroke="var(--ca)" strokeWidth={1.8} />}
          </Plot>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={step} onReset={() => restart()} counter={`epoch ${hist.length - 1}`} stepLabel="Train step" />
          <Seg value={st.ds} label="Dataset" options={(['xor', 'circle', 'moons', 'linear'] as DS[]).map((d) => ({ v: d, l: d === 'xor' ? 'XOR' : d[0].toUpperCase() + d.slice(1) }))} onChange={(ds) => (set((s) => ({ ...s, ds, sel: 0 })), restart(st.H, st.act, st.seed, ds))} />
          <Seg value={st.act} label="Activation" options={(['tanh', 'relu', 'sigmoid'] as Act[]).map((a) => ({ v: a, l: a === 'relu' ? 'ReLU' : a }))} onChange={(act) => (set((s) => ({ ...s, act })), restart(st.H, act))} />
          <Seg value={st.H} label="Hidden units" options={[2, 3, 4, 6].map((h) => ({ v: h, l: `${h} hidden` }))} onChange={(H) => (set((s) => ({ ...s, H })), restart(H))} />
          <div style={{ width: 180 }}>
            <Slider label="\eta\ \text{(learning rate)}" value={st.lr} min={0.01} max={3} log digits={3} color="var(--ce)" onChange={(lr) => set((s) => ({ ...s, lr }))} />
          </div>
          <button className="btn ghost" onClick={() => (set((s) => ({ ...s, seed: s.seed + 1 })), restart(st.H, st.act, st.seed + 1))}>
            New initialization
          </button>
          <button className="btn ghost" onClick={() => (reset(), restart(4, 'tanh', 2, 'xor'))}>
            Defaults
          </button>
        </>
      }
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(270px, 1fr))', gap: 12, alignItems: 'center' }}>
        <div>
          <NetDiagram net={net} x={x} y={y} mode={st.mode} />
          <div className="hint" style={{ textAlign: 'center', marginTop: 4 }}>
            Edge colour: <span className="c-a">positive</span> / <span className="c-b">negative</span>; width: {st.mode === 'forward' ? 'weight' : 'gradient'} magnitude.
          </div>
        </div>
        <Plot dom={[-2.6, 2.6, -2.6, 2.6]} equal maxH={420} label="Data with the network's predicted probability" xlabel="x₁" ylabel="x₂" heat={{ key, f: (a, b) => forward(net, [a, b]).p, colors: ['--cb', '--ca', '--paper'], alpha: 0.34 }}>
          {(s) => (
            <>
              {data.X.map((p, i) => (
                <g key={i} role="button" tabIndex={0} aria-label={`Example ${i + 1}, class ${data.Y[i]}`} onClick={() => set((q) => ({ ...q, sel: i }))} onKeyDown={(e) => e.key === 'Enter' && set((q) => ({ ...q, sel: i }))} style={{ cursor: 'pointer' }}>
                  {data.Y[i] ? <circle cx={s.x(p[0])} cy={s.y(p[1])} r={4.5} fill="var(--ca)" stroke="var(--sheet)" strokeWidth={1.5} /> : <rect x={s.x(p[0]) - 4} y={s.y(p[1]) - 4} width={8} height={8} fill="var(--cb)" stroke="var(--sheet)" strokeWidth={1.5} />}
                </g>
              ))}
              <circle cx={s.x(x[0])} cy={s.y(x[1])} r={11} fill="none" stroke="var(--ink)" strokeWidth={2} />
            </>
          )}
        </Plot>
      </div>
    </Figure>
  )
}

export const Lab = () => <NetFigure />

export default function Backprop() {
  return (
    <>
      <Question>Logistic regression can only draw straight boundaries. How does stacking simple units learn curved ones, and how do we get the gradient for every weight without differentiating by hand?</Question>
      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A <Term t="neuron">neuron</Term> is the logistic regression unit you already know: a weighted sum plus a bias, passed through a nonlinear function. A hidden layer runs several of
          these in parallel on the input, producing new features. The output unit then does logistic regression on <em>those</em> features instead of the raw inputs.
        </p>
        <p>
          On XOR (top-right and bottom-left are one class) no single line works. But one hidden unit can learn “is <M>{'x_1 + x_2'}</M> large?” and another “is <M>{'x_1 + x_2'}</M> very negative?”.
          Each corner of the first class switches on one of these units, and the other two corners switch on neither, so in that new coordinate system the four corners are separable. Training discovers such features automatically.
        </p>
        <p>
          Training needs the gradient of the loss with respect to every weight. <Term t="backprop">Backpropagation</Term> computes all of them in one backward sweep using the{' '}
          <Term t="chain">chain rule</Term>, reusing each intermediate result instead of recomputing it.
        </p>
      </Section>
      <Predict prompt="On XOR with 4 tanh hidden units, press Play. Will the network reach 100% accuracy?" answer={0} why="One straight line cannot separate XOR, but this network is not limited to one. Four hidden units give it four bends, which is enough to fence off the opposite corners." options={['Yes, within about a thousand epochs', 'No, XOR is not linearly separable', 'Only with ReLU']} reveal="Then switch to 2 hidden units and try several initializations: it stalls short of 100% every time. Two units are too few to carve out four whole quadrants, so the limit here is capacity, not bad luck." />
      <NetFigure no="1" />

      <Section id="forward" no="§2" title="The forward pass">
        <p>
          With input <M>{'\\mathbf x \\in \\R^2'}</M> and <M>H</M> hidden units, the parameters are a weight matrix <M>{'W_1 \\in \\R^{H\\times 2}'}</M>, a bias vector{' '}
          <M>{'\\mathbf b_1 \\in \\R^H'}</M>, output weights <M>{'\\mathbf w_2 \\in \\R^H'}</M> and an output bias <M>{'b_2'}</M>. The <Term t="activation">activation</Term> <M>\varphi</M>{' '}
          (tanh, ReLU or sigmoid) acts on each component separately.
        </p>
        <MB>{'\\mathbf z_1 = W_1\\mathbf x + \\mathbf b_1,\\quad \\mathbf a_1 = \\varphi(\\mathbf z_1),\\quad z_2 = \\mathbf w_2\\cdot\\mathbf a_1 + b_2,\\quad p = \\sigma(z_2),\\quad L = -[y\\ln p + (1-y)\\ln(1-p)]'}</MB>
        <p>
          Row <M>j</M> of <M>{'W_1'}</M> holds hidden unit <M>j</M>'s weights, so <M>{'z_{1,j}'}</M> is a dot product, exactly as in the vectors lesson. Switch the figure to the forward pass
          to see these numbers for any example.
        </p>
        <h3>Why the nonlinearity is essential</h3>
        <Steps
          rows={[
            ['z_2 = \\mathbf w_2\\cdot(W_1\\mathbf x + \\mathbf b_1) + b_2', 'Remove φ (use the identity) and substitute.'],
            ['= (\\mathbf w_2^\\top W_1)\\,\\mathbf x + (\\mathbf w_2\\cdot\\mathbf b_1 + b_2)', 'Distribute. Matrix products are associative.'],
            ['= \\mathbf w\'\\cdot\\mathbf x + b\'', 'One weight vector and one bias: plain logistic regression. Without φ, depth adds nothing.'],
          ]}
        />
      </Section>

      <Section id="backward" no="§3" title="The backward pass">
        <p>
          The loss depends on <M>{'W_1'}</M> only through a chain: <M>{'W_1 \\to \\mathbf z_1 \\to \\mathbf a_1 \\to z_2 \\to p \\to L'}</M>. The chain rule says the sensitivity of{' '}
          <M>L</M> to an early quantity is the product of the sensitivities along the way. Backpropagation evaluates these products from the end backwards, storing each one, so the shared
          prefix is computed once.
        </p>
        <Steps
          rows={[
            ['\\delta_2 \\equiv \\frac{\\partial L}{\\partial z_2} = p - y', 'Sigmoid plus cross-entropy collapses to the prediction error (derived in the logistic regression lesson).'],
            ['\\frac{\\partial L}{\\partial \\mathbf w_2} = \\delta_2\\,\\mathbf a_1, \\quad \\frac{\\partial L}{\\partial b_2} = \\delta_2', 'z₂ = w₂·a₁ + b₂, so ∂z₂/∂w₂ = a₁ and ∂z₂/∂b₂ = 1. Multiply by δ₂.'],
            ['\\frac{\\partial L}{\\partial \\mathbf a_1} = \\delta_2\\,\\mathbf w_2', 'Each hidden activation affects z₂ with weight w₂ⱼ. This is the error sent backwards along each edge.'],
            ["\\boldsymbol\\delta_1 \\equiv \\frac{\\partial L}{\\partial \\mathbf z_1} = \\frac{\\partial L}{\\partial \\mathbf a_1}\\odot\\varphi'(\\mathbf z_1)", 'aⱼ = φ(zⱼ) componentwise, so multiply each component by the local slope φ′(zⱼ). ⊙ is the elementwise product.'],
            ['\\frac{\\partial L}{\\partial W_1} = \\boldsymbol\\delta_1\\,\\mathbf x^\\top, \\quad \\frac{\\partial L}{\\partial \\mathbf b_1} = \\boldsymbol\\delta_1', 'z₁ⱼ = Σₖ W₁ⱼₖ xₖ + b₁ⱼ, so ∂z₁ⱼ/∂W₁ⱼₖ = xₖ. The outer product δ₁xᵀ lists every such term.'],
          ]}
        />
        <p>
          Every gradient is “error arriving at a node” times “value flowing into the edge”. Switch the figure to the backward pass: edge widths now show <M>{'\\partial L/\\partial W'}</M>, and
          each hidden node shows its <M>\delta</M>. Training is then gradient descent: <M>{'W \\leftarrow W - \\eta\\,\\partial L/\\partial W'}</M>, averaged over all examples.
        </p>
        <Worked title="Worked example: one hidden unit, by hand">
          <p>
            Take <M>x = 1</M>, <M>{'w_1 = 0.5'}</M>, <M>{'b_1 = 0'}</M>, tanh, <M>{'w_2 = 2'}</M>, <M>{'b_2 = 0'}</M>, label <M>y = 1</M>.
          </p>
          <p>
            Forward: <M>{'z_1 = 0.5'}</M>, <M>{'a_1 = \\tanh 0.5 = 0.4621'}</M>, <M>{'z_2 = 0.9242'}</M>, <M>{'p = \\sigma(0.9242) = 0.7159'}</M>, <M>{'L = -\\ln 0.7159 = 0.3342'}</M>.
          </p>
          <p style={{ margin: 0 }}>
            Backward: <M>{'\\delta_2 = -0.2841'}</M>; <M>{'\\partial L/\\partial w_2 = \\delta_2 a_1 = -0.1313'}</M>; <M>{'\\partial L/\\partial a_1 = \\delta_2 w_2 = -0.5682'}</M>;{' '}
            <M>{'\\delta_1 = -0.5682\\,(1 - 0.4621^2) = -0.4469'}</M>; <M>{'\\partial L/\\partial w_1 = \\delta_1 x = -0.4469'}</M>. Both weight gradients are negative, so gradient descent
            increases both weights, pushing <M>p</M> toward 1.
          </p>
        </Worked>
        <Deeper title="Batches in matrix form, and the cost of backprop">
          <p>
            Stack <M>B</M> examples as rows of <M>{'X \\in \\R^{B\\times 2}'}</M>. Then <M>{'Z_1 = XW_1^\\top + \\mathbf 1\\mathbf b_1^\\top'}</M> has shape <M>{'B\\times H'}</M>, and the
            backward pass becomes <M>{'\\partial L/\\partial W_1 = \\frac1B\\Delta_1^\\top X'}</M> with <M>{'\\Delta_1 \\in \\R^{B\\times H}'}</M>. Checking that shapes match is the fastest
            way to catch bugs.
          </p>
          <p>
            The backward pass costs about the same as the forward pass (roughly 2×): each edge is touched once in each direction. Computing each partial derivative separately by finite
            differences would need one extra forward pass per parameter, millions of times more work for a real network.
          </p>
        </Deeper>
        <Deeper title="Vanishing gradients">
          <p>
            Each layer multiplies the backward signal by <M>{"\\varphi'(z)"}</M>. For the sigmoid, <M>{"\\sigma'(z) = \\sigma(1-\\sigma) \\le 0.25"}</M>, so after 10 sigmoid layers the
            signal can shrink by <M>{'0.25^{10} \\approx 10^{-6}'}</M>. Early layers then barely learn. ReLU (slope 1 where active), careful initialization, normalization and residual
            connections are the standard remedies.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§4" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Every deep learning framework is a backpropagation engine.</strong> PyTorch and JAX record the forward computation as a graph and run exactly these steps in reverse
            (reverse-mode automatic differentiation). Convolutions, attention and normalization layers each just supply their own local derivative.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Gradient checking is how you trust it.</strong> Lemma's test suite compares this backward pass to finite differences for every weight and all three activations.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§5" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Confusing backpropagation with gradient descent.</strong> Backprop computes gradients. The optimizer (gradient descent, Adam) uses them to update weights.
            </>,
            <>
              <strong>Initializing every weight to the same value.</strong> All hidden units then compute the same thing and receive identical gradients, so they stay identical forever.
              Random initialization breaks the symmetry.
            </>,
            <>
              <strong>Forgetting the activation derivative.</strong> The <M>{"\\varphi'(\\mathbf z_1)"}</M> factor is what makes hidden-layer gradients depend on whether a unit was active.
            </>,
            <>
              <strong>Dead ReLUs.</strong> A ReLU unit whose input is negative for every example has zero gradient and never recovers. Switch the figure to the Circle data and ReLU with 2 units, train from several initializations, and look for
              hidden nodes stuck at 0.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§6" title="Check your understanding">
        <NumQ id="d2" prompt={<>The network outputs <M>p = 0.3</M> for an example with label <M>y = 1</M>. What is <M>{'\\delta_2 = \\partial L/\\partial z_2'}</M>?</>} answer={-0.7} tol={0.001} hint="For sigmoid with cross-entropy, δ₂ = p − y." solution={<M>{'0.3 - 1 = -0.7'}</M>} />
        <NumQ id="sp" prompt={<>What is the largest possible value of <M>{"\\sigma'(z)"}</M>?</>} answer={0.25} tol={0.001} hint="σ′ = σ(1 − σ). When is a product s(1 − s) largest?" solution={<>At <M>{'\\sigma = 0.5'}</M> (that is, <M>z = 0</M>): <M>{'0.5\\cdot0.5 = 0.25'}</M>.</>} />
        <MCQ
          id="nonlin"
          prompt="Remove every activation function from a 10-layer network. What can it represent?"
          choices={[
            { t: 'Anything a 10-layer network can', why: 'Without nonlinearities, the composition of affine maps is a single affine map.' },
            { t: 'No more than a single linear layer can', ok: true, why: 'Products of matrices are one matrix and the biases combine into one bias. Depth adds nothing without φ.' },
            { t: 'Nothing: it cannot be trained', why: 'It can be trained; it just cannot represent curved boundaries.' },
          ]}
        />
        <MCQ
          id="reuse"
          prompt="Why is backpropagation far cheaper than estimating each gradient with finite differences?"
          choices={[
            { t: 'It skips some weights', why: 'It computes the exact gradient for every weight.' },
            { t: 'It reuses each node’s error signal', ok: true, why: 'δ for a node is computed once and multiplied by each incoming value. The whole gradient costs about one extra pass instead of one pass per parameter.' },
            { t: 'It approximates the chain rule', why: 'It applies the chain rule exactly, up to floating-point rounding.' },
          ]}
        />
      </Section>
      <Callout label="Where to go next">You have completed the core path. PCA and k-means show the same linear algebra in unsupervised learning; entropy explains the loss you have been minimizing; attention shows how transformers use dot products and softmax at scale.</Callout>
    </>
  )
}
