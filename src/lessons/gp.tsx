import { useMemo } from 'react'
import { type Hyp, type Obs, normals, posterior, rbf, sampleFns, weightsAt } from '../math/gp'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, Toggle } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, pathOf, type Scale } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'
import { MatrixView } from '../ui/viz'
import { useGlide } from '../ui/motion'

/* Colours: red = hyperparameters and x* (you control), blue = observations, green = posterior mean and band, violet = sample functions. */
const N = 121
const GRID = Array.from({ length: N }, (_, i) => -5 + (10 * i) / (N - 1))
const NS = 3
const r2 = (v: number) => +v.toFixed(2)

function Band({ s, xs, mean, sd, opacity = 0.14 }: { s: Scale; xs: number[]; mean: number[]; sd: number[]; opacity?: number }) {
  const up = xs.map((x, i) => [x, mean[i] + 2 * sd[i]])
  const lo = xs.map((x, i) => [x, mean[i] - 2 * sd[i]]).reverse()
  return (
    <g pointerEvents="none">
      <path d={pathOf(s, [...up, ...lo]) + 'Z'} fill="var(--cd)" fillOpacity={opacity} />
      <path d={pathOf(s, up)} fill="none" stroke="var(--cd)" strokeOpacity={0.45} strokeWidth={1} />
      <path d={pathOf(s, lo)} fill="none" stroke="var(--cd)" strokeOpacity={0.45} strokeWidth={1} />
      <path d={pathOf(s, xs.map((x, i) => [x, mean[i]]))} fill="none" stroke="var(--cd)" strokeWidth={2.2} />
    </g>
  )
}

type S1 = { obs: Obs[]; ell: number; sf2: number; sn: number; mode: 'prior' | 'post'; seed: number; samples: boolean }
const DEF1: S1 = { obs: [{ x: -3.2, y: -0.6 }, { x: -1.4, y: 0.9 }, { x: 0.3, y: 0.4 }, { x: 2.6, y: -1.1 }], ell: 1, sf2: 1, sn: 0.1, mode: 'post', seed: 1, samples: true }

export function GpFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<S1>('gp-fig1', DEF1)
  const h: Hyp = { ell: st.ell, sf2: st.sf2, sn: st.sn }
  const obs = st.mode === 'post' ? st.obs : []
  const post = useMemo(() => posterior(obs, GRID, h, true), [JSON.stringify(obs), st.ell, st.sf2, st.sn]) // eslint-disable-line react-hooks/exhaustive-deps
  const Z = useMemo(() => normals(st.seed, NS, N), [st.seed])
  const fns = useMemo(() => sampleFns(post.mean, post.cov!, Z, 1e-5 * st.sf2), [post, Z, st.sf2])
  // Glide on jumps (prior ⇄ posterior, resample, presets); follow exactly while dragging.
  const band = useGlide([...post.mean, ...post.sd], 0.12, 650)
  const samp = useGlide(fns.flat(), 0.25, 650)
  const logml = posterior(st.obs, [0], h).logml
  const maxSd = Math.max(...post.sd)
  return (
    <Figure
      no={no}
      title="A Gaussian process: prior, data and posterior over functions"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`k(x,x') = \\ca{${fmt(st.sf2, 2)}}\\,\\exp\\!\\Big(-\\frac{(x-x')^2}{2\\cdot \\ca{${fmt(st.ell, 2)}}^2}\\Big)`, true) }} />
          <Slider label="\ell \text{ (length-scale)}" value={st.ell} min={0.15} max={4} log digits={2} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, ell: v }))} />
          <Slider label="\sigma_f^2 \text{ (signal variance)}" value={st.sf2} min={0.1} max={4} step={0.05} digits={2} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, sf2: v }))} />
          <Slider label="\sigma_n \text{ (noise)}" value={st.sn} min={0.01} max={1} log digits={2} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, sn: v }))} />
          <Readout
            rows={[
              ['Observations', st.obs.length],
              [<>Widest band, <M>{'\\pm2\\sigma'}</M></>, fmt(2 * maxSd, 2)],
              [<>Fit score <M>{'\\log p(\\mathbf y)'}</M></>, st.obs.length ? fmt(logml, 2) : 'no data'],
            ]}
          />
          <div className="hint">
            The fit score (the log marginal likelihood, Section 4) is higher when the hyperparameters explain the points well. Try to raise it with <M>\ell</M>.
          </div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className="btn" onClick={() => set((s) => ({ ...s, seed: s.seed + 1 }))}>
              <Icon name="shuffle" size={13} /> Resample
            </button>
            <button className="btn ghost" disabled={!st.obs.length} onClick={() => set((s) => ({ ...s, obs: s.obs.slice(0, -1) }))}>
              Remove last
            </button>
            <button className="btn ghost" disabled={!st.obs.length} onClick={() => set((s) => ({ ...s, obs: [] }))}>
              <Icon name="trash" size={13} /> Clear
            </button>
          </div>
        </>
      }
      foot={
        <>
          <Seg value={st.mode} label="Show prior or posterior" options={[{ v: 'prior' as const, l: 'Prior (ignore data)' }, { v: 'post' as const, l: 'Posterior (use data)' }]} onChange={(m) => set((s) => ({ ...s, mode: m }))} />
          <Toggle checked={st.samples} onChange={(b) => set((s) => ({ ...s, samples: b }))}>
            Sample functions
          </Toggle>
          <span>Click empty space to add a point. Drag points to move them.</span>
        </>
      }
    >
      <Plot
        dom={[-5, 5, -3.2, 3.2]}
        aspect={1.7}
        maxH={430}
        label="Posterior mean, two-standard-deviation band, sample functions and observations"
        xlabel="x"
        ylabel="f(x)"
        onBackground={(x, y) => st.obs.length < 14 && set((s) => ({ ...s, mode: 'post', obs: [...s.obs, { x: r2(x), y: r2(y) }] }))}
      >
        {(s) => (
          <>
            <Band s={s} xs={GRID} mean={band.slice(0, N)} sd={band.slice(N)} />
            {st.samples &&
              Array.from({ length: NS }, (_, j) => (
                <path key={j} d={pathOf(s, GRID.map((x, i) => [x, samp[j * N + i]]))} fill="none" stroke="var(--ce)" strokeWidth={1.2} strokeOpacity={0.8} pointerEvents="none" />
              ))}
            <g pointerEvents="none" opacity={st.mode === 'post' ? 1 : 0.35} style={{ transition: 'opacity 300ms ease-out' }}>
              {st.obs.map((o, i) => (
                <line key={i} x1={s.x(o.x)} x2={s.x(o.x)} y1={s.y(o.y - 2 * st.sn)} y2={s.y(o.y + 2 * st.sn)} stroke="var(--cb)" strokeWidth={1.2} />
              ))}
            </g>
            {st.obs.map((o, i) => (
              <Handle key={i} s={s} x={o.x} y={o.y} r={5.5} color="var(--cb)" label={`Observation ${i + 1}`} onMove={(x, y) => set((q) => ({ ...q, obs: q.obs.map((p, j) => (j === i ? { x: r2(x), y: r2(y) } : p)) }))} />
            ))}
            <text x={s.x(4.85)} y={s.y(2.85)} textAnchor="end" style={{ font: '500 11.5px var(--sans)', fill: 'var(--cd)' }}>
              {st.mode === 'post' ? 'posterior mean ± 2σ' : 'prior mean 0 ± 2σ_f'}
            </text>
          </>
        )}
      </Plot>
    </Figure>
  )
}

type S2 = { three: boolean; xs: number; ell: number }
const P2: Obs[] = [{ x: -1, y: 1 }, { x: 1, y: -0.5 }, { x: 2.5, y: 0.8 }]
const H2 = { sf2: 1, sn: 0.1 }

function InsideFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<S2>('gp-fig2', { three: false, xs: 0, ell: 1 })
  const obs = st.three ? P2 : P2.slice(0, 2)
  const h: Hyp = { ...H2, ell: st.ell }
  const { K, ks, w, mean, v } = weightsAt(obs, st.xs, h)
  const post = useMemo(() => posterior(obs, GRID, h), [st.three, st.ell]) // eslint-disable-line react-hooks/exhaustive-deps
  const SUB = ['₁', '₂', '₃']
  const base = -2.1
  const bump = (x: number) => base + 1.3 * (rbf(st.xs, x, h) / h.sf2)
  const meanTex = `\\cd{\\mu_*} = \\textstyle\\sum_i w_i\\,\\cb{y_i} = ${w.map((wi, i) => `(${fmt(wi, 3)})(\\cb{${fmt(obs[i].y, 1)}})`).join(' + ')} = \\cd{${fmt(mean, 3)}}`
  const varTex = `\\cd{\\sigma_*^2} = k_{**} - \\textstyle\\sum_i w_i\\,k_{*i} = 1 - ${fmt(w.reduce((a, wi, i) => a + wi * ks[i], 0), 3)} = \\cd{${fmt(v, 3)}}`
  return (
    <Figure
      no={no}
      title="One prediction, opened up: similarities, weights and the result"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="x_* \text{ (where to predict)}" value={st.xs} min={-4} max={4} step={0.05} digits={2} color="var(--ca)" onChange={(x) => set((s) => ({ ...s, xs: x }))} />
          <Slider label="\ell \text{ (length-scale)}" value={st.ell} min={0.2} max={3} log digits={2} color="var(--ca)" onChange={(x) => set((s) => ({ ...s, ell: x }))} />
          <MatrixView A={K} color="var(--cb)" digits={3} cell={50} rows={obs.map((_, i) => 'x' + SUB[i])} cols={obs.map((_, i) => 'x' + SUB[i])} label={<M>{'K + \\sigma_n^2 I'}</M>} />
          <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap' }}>
            <MatrixView A={[ks]} color="var(--ca)" digits={3} cell={50} label={<M>{'\\mathbf k_*^{\\top}\\text{ (similarity)}'}</M>} />
            <MatrixView A={[w]} color="var(--ce)" digits={3} cell={50} label={<M>{'\\mathbf w^{\\top}\\text{ (weights)}'}</M>} />
          </div>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}&${meanTex}\\\\ &${varTex}\\end{aligned}`, true) }} />
        </>
      }
      foot={
        <>
          <Seg value={st.three ? 3 : 2} label="Number of observations" options={[{ v: 2, l: '2 observations' }, { v: 3, l: '3 observations' }]} onChange={(k) => set((s) => ({ ...s, three: k === 3 }))} />
          <span>
            σ_f² = 1, σ_n = 0.1. Drag the red marker along the curve to move <M>{'x_*'}</M>.
          </span>
        </>
      }
    >
      <Plot dom={[-4, 4, -2.2, 2.2]} aspect={1.8} maxH={380} label="The kernel bump centred on x star and the resulting prediction" xlabel="x">
        {(s) => (
          <>
            <Band s={s} xs={GRID} mean={post.mean} sd={post.sd} opacity={0.08} />
            <path d={pathOf(s, [[-4, base], ...GRID.filter((x) => x >= -4 && x <= 4).map((x) => [x, bump(x)]), [4, base]]) + 'Z'} fill="var(--ca)" fillOpacity={0.1} stroke="var(--ca)" strokeWidth={1.2} pointerEvents="none" />
            <text x={s.x(-3.9)} y={s.y(base + 0.12)} style={{ font: '500 11px var(--sans)', fill: 'var(--ca)' }}>
              k(x*, x): similarity to x*
            </text>
            <line x1={s.x(st.xs)} x2={s.x(st.xs)} y1={s.y(base)} y2={s.y(2.2)} stroke="var(--ca)" strokeDasharray="3 4" strokeWidth={1} />
            {obs.map((o, i) => (
              <g key={i} pointerEvents="none">
                <line x1={s.x(o.x)} x2={s.x(o.x)} y1={s.y(bump(o.x))} y2={s.y(o.y)} stroke="var(--ink-4)" strokeDasharray="2 3" />
                <circle cx={s.x(o.x)} cy={s.y(bump(o.x))} r={3.5} fill="var(--ca)" />
                <circle cx={s.x(o.x)} cy={s.y(o.y)} r={5.5} fill="var(--cb)" stroke="var(--sheet)" strokeWidth={2} />
                <text x={s.x(o.x) + 9} y={s.y(o.y) - 8} style={{ font: '500 11px var(--mono)', fill: 'var(--ce)', paintOrder: 'stroke', stroke: 'var(--paper)', strokeWidth: 3 }}>
                  w{SUB[i]} = {fmt(w[i], 2)}
                </text>
                <text x={s.x(o.x) + 7} y={s.y(bump(o.x)) - 6} style={{ font: '500 10.5px var(--mono)', fill: 'var(--ca)' }}>
                  {fmt(ks[i], 2)}
                </text>
              </g>
            ))}
            <circle cx={s.x(st.xs)} cy={s.y(mean)} r={4} fill="none" stroke="var(--cd)" strokeWidth={2} pointerEvents="none" />
            <line x1={s.x(st.xs)} x2={s.x(st.xs)} y1={s.y(mean - 2 * Math.sqrt(v))} y2={s.y(mean + 2 * Math.sqrt(v))} stroke="var(--cd)" strokeWidth={3} strokeOpacity={0.5} pointerEvents="none" />
            <Handle s={s} x={st.xs} y={base} r={6} color="var(--ca)" label="Prediction point x star" onMove={(x) => set((q) => ({ ...q, xs: Math.max(-4, Math.min(4, r2(x))) }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => <GpFigure />

export default function Gp() {
  return (
    <>
      <Question>A model has seen five measurements. Can it predict between them and also say honestly how unsure it is, more unsure the further it gets from the data?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Most regression models commit to one curve. A Gaussian process (GP) keeps a whole cloud of plausible curves. Before any data, the cloud is every smooth wiggle you can imagine (the{' '}
          <Term t="prior">prior</Term>). Each observation discards the curves that miss it. What survives is the <Term t="posterior">posterior</Term>: where the surviving curves agree, the model is
          confident; where they fan out, it is not.
        </p>
        <p>
          What counts as “plausible” is set by a <strong>kernel</strong>, a similarity rule between inputs. It says how strongly the function’s values at two inputs move together. With the common RBF
          kernel, nearby inputs get nearly equal values and distant inputs are unrelated. The length-scale <M>\ell</M> says how far “nearby” reaches.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            In Figure 1, the green band is the posterior mean ± 2 standard deviations. Drag <M>\ell</M> from 1 down to 0.3. What happens to the band in the gaps between points?
          </>
        }
        answer={1}
        options={['It narrows everywhere', 'It balloons out between the points', 'Nothing changes']}
        reveal="With a short length-scale, each point only informs its immediate neighbourhood, so the gaps fall back to the prior. Then switch Prior ⇄ Posterior and watch the violet curves get pinned through the points."
      />
      <GpFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          A Gaussian process is written <M>{'f \\sim \\mathcal{GP}(0, k)'}</M>. It means: pick any finite list of inputs <M>{'x_1, \\dots, x_m'}</M>, and the values <M>{'f(x_1), \\dots, f(x_m)'}</M> are
          jointly Gaussian, with mean 0 and <Term t="covariance">covariance</Term> <M>{'\\operatorname{Cov}(f(x_i), f(x_j)) = k(x_i, x_j)'}</M>. A function is treated as a very long vector, one entry
          per input.
        </p>
        <MB>{'k(x, x\') = \\ca{\\sigma_f^2}\\,\\exp\\!\\Big(-\\frac{(x-x\')^2}{2\\,\\ca{\\ell}^2}\\Big)'}</MB>
        <p>
          Read it as “similarity decays like a bell curve with distance”. At zero distance it equals <M>{'\\ca{\\sigma_f^2}'}</M>, the signal variance. Its square root <M>{'\\sigma_f'}</M> says how far the function typically strays from 0. At a
          distance of one <M>{'\\ca{\\ell}'}</M> it has dropped to <M>{'e^{-1/2} \\approx 0.61'}</M> of that, and by <M>{'3\\ca{\\ell}'}</M> it is about 1%.
        </p>
        <p>
          We observe <M>{'\\cb{y_i} = f(\\cb{x_i}) + \\varepsilon_i'}</M> at <M>n</M> inputs, where the noise <M>{'\\varepsilon_i'}</M> is Gaussian with standard deviation <M>{'\\ca{\\sigma_n}'}</M>. To
          predict at a new input <M>{'x_*'}</M>, collect three things: the <M>{'n\\times n'}</M> matrix <M>K</M> with <M>{'K_{ij} = k(\\cb{x_i}, \\cb{x_j})'}</M>, the vector <M>{'\\mathbf k_*'}</M> of
          similarities <M>{'k(x_*, \\cb{x_i})'}</M>, and <M>{'k_{**} = k(x_*, x_*) = \\sigma_f^2'}</M>. Then the prediction is a Gaussian with
        </p>
        <MB>{'\\cd{\\mu_*} = \\mathbf k_*^{\\top}\\,(K + \\ca{\\sigma_n^2} I)^{-1}\\,\\cb{\\mathbf y}, \\qquad \\cd{\\sigma_*^2} = k_{**} - \\mathbf k_*^{\\top}\\,(K + \\ca{\\sigma_n^2} I)^{-1}\\,\\mathbf k_*'}</MB>
        <p>
          Read the mean as a weighted sum of the observed <M>{'\\cb{y_i}'}</M>, with weights <M>{'\\mathbf w = (K + \\sigma_n^2 I)^{-1}\\mathbf k_*'}</M>: similar inputs get large weights, and the inverse
          stops two nearby points from being counted twice. Read the variance as “prior uncertainty minus what the data explain”. For fixed kernel settings and noise, it never depends on the <M>{'\\cb{y}'}</M> values, only on where the
          inputs are.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <p>Figure 2 opens up a single prediction. Its default has two observations and predicts at the midpoint.</p>
        <InsideFigure no="2" />
        <Worked>
          <p style={{ margin: 0 }}>
            Observations <M>{'(\\cb{-1}, \\cb{1})'}</M> and <M>{'(\\cb{1}, \\cb{-0.5})'}</M>; <M>{'\\ell = 1'}</M>, <M>{'\\sigma_f^2 = 1'}</M>, <M>{'\\sigma_n = 0.1'}</M>; predict at <M>{'x_* = 0'}</M>.
          </p>
          <ol>
            <li>
              Similarities: both points are at distance 1, so <M>{'\\mathbf k_* = (e^{-1/2}, e^{-1/2}) = (0.607, 0.607)'}</M>.
            </li>
            <li>
              <M>{'K + \\sigma_n^2 I'}</M>: diagonal <M>{'1 + 0.01 = 1.01'}</M>; off-diagonal <M>{'e^{-2^2/2} = e^{-2} = 0.135'}</M>.
            </li>
            <li>
              Weights: by symmetry both are equal, <M>{'w = 0.607 / (1.01 + 0.135) = 0.530'}</M>.
            </li>
            <li>
              Mean: <M>{'\\cd{\\mu_*} = 0.530 \\times 1 + 0.530 \\times (-0.5) = 0.265'}</M>.
            </li>
            <li>
              Variance: <M>{'\\cd{\\sigma_*^2} = 1 - 2 \\times 0.530 \\times 0.607 = 0.358'}</M>, so <M>{'\\sigma_* = 0.598'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            Now drag <M>{'x_*'}</M> far to the left. Both similarities fall toward 0, the weights follow, and the prediction returns to the prior: mean 0, variance 1.
          </p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Where the formulas come from">
        <p>
          Everything rests on one fact about Gaussians: conditioning on part of a Gaussian vector leaves a Gaussian, with a formula you can derive in a few lines. Start with two numbers. Let{' '}
          <M>a</M> (observed) and <M>b</M> (wanted) be jointly Gaussian with mean 0, variances <M>A</M> and <M>B</M>, and covariance <M>C</M>.
        </p>
        <Steps
          rows={[
            ['b = \\tfrac{C}{A}\\,a + e, \\quad e \\equiv b - \\tfrac{C}{A}\\,a', 'Just a definition: split b into a part proportional to a and a leftover e.'],
            ['\\operatorname{Cov}(a, e) = C - \\tfrac{C}{A}\\,A = 0', 'Covariance is linear in each argument. The factor C/A was chosen to make this zero.'],
            ['e \\text{ is independent of } a', 'e is a linear combination of Gaussians, so a and e are jointly Gaussian. For jointly Gaussian variables, zero covariance means independence.'],
            ['\\E[b \\mid a] = \\tfrac{C}{A}\\,a', 'Knowing a tells us nothing about e, and e has mean 0.'],
            ['\\operatorname{Var}[b \\mid a] = \\operatorname{Var}[e] = B - 2\\tfrac{C}{A}C + \\tfrac{C^2}{A^2}A = B - \\tfrac{C^2}{A}', 'Expand Var(b − (C/A)a) = Var b − 2(C/A)Cov(a,b) + (C/A)² Var a.'],
            ['a \\to \\mathbf y,\\; A \\to K + \\sigma_n^2 I,\\; C \\to \\mathbf k_*,\\; B \\to k_{**}', 'The vector version is the same argument with matrices: division by A becomes multiplication by the inverse matrix.'],
            ['\\cd{\\mu_*} = \\mathbf k_*^{\\top}(K+\\sigma_n^2 I)^{-1}\\mathbf y, \\quad \\cd{\\sigma_*^2} = k_{**} - \\mathbf k_*^{\\top}(K+\\sigma_n^2 I)^{-1}\\mathbf k_*', 'Substitute. The covariance of the noisy y’s is K plus noise variance on the diagonal; the noise is independent of f(x*), so C is just k*.'],
          ]}
        />
        <Deeper title="How the figure draws whole functions">
          <p>
            The violet curves are values on 121 grid points, drawn jointly from a 121-dimensional Gaussian with mean <M>{'\\boldsymbol\\mu'}</M> and covariance <M>{'\\Sigma'}</M>. Factor{' '}
            <M>{'\\Sigma = LL^{\\top}'}</M> (the Cholesky factorization, a “matrix square root”), draw a vector <M>{'\\mathbf z'}</M> of independent standard normals, and return{' '}
            <M>{'\\boldsymbol\\mu + L\\mathbf z'}</M>. Its covariance is <M>{'L\\,I\\,L^{\\top} = \\Sigma'}</M>, as required.
          </p>
          <p>
            The figure reuses the same <M>{'\\mathbf z'}</M> for the prior and the posterior. That is why switching between them looks like each curve being pulled through the points rather than replaced.
          </p>
        </Deeper>
        <Deeper title="Choosing ℓ, σ_f and σ_n: the fit score">
          <p>The readout in Figure 1 is the log marginal likelihood, the probability of the observed y’s with f averaged out:</p>
          <MB>{'\\log p(\\mathbf y) = -\\tfrac12\\,\\mathbf y^{\\top}(K+\\sigma_n^2I)^{-1}\\mathbf y \\;-\\; \\tfrac12\\log|K+\\sigma_n^2I| \\;-\\; \\tfrac n2\\log 2\\pi'}</MB>
          <p>
            The first term rewards fitting the data; the second penalizes models flexible enough to fit anything. A tiny <M>\ell</M> fits every point but pays in the second term. Libraries maximize this
            score by gradient ascent to set the hyperparameters automatically.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Bayesian optimization.</strong> Tuning hyperparameters of an expensive model is done by fitting a GP to the scores seen so far, then trying next where the mean is high or the band is
            wide. The uncertainty is what makes the search efficient.
          </p>
          <p>
            <strong>Small data with error bars.</strong> Geostatistics (where GP regression is called kriging), sensor calibration and scientific experiments use GPs because the band tells you where to
            measure next.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Kernels and wide networks.</strong> The kernel idea reappears in support vector machines. And a randomly initialized neural network becomes exactly a GP as its layers grow infinitely
            wide, which is one way theorists study deep learning.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading the band as the spread of the data.</strong> The band is uncertainty about the function <M>f</M>. The measurement noise is separate (the short blue bars, ±2<M>{'\\sigma_n'}</M>).
            </>,
            <>
              <strong>Forgetting the prior mean.</strong> Far from the data every prediction returns to 0. If your targets average 50, subtract the mean first (or use a mean function), or the model will
              drag predictions toward 0.
            </>,
            <>
              <strong>Setting the noise to zero.</strong> Two nearby points with different <M>y</M> then force a wild curve, and <M>{'K'}</M> becomes nearly impossible to invert accurately. A little noise
              (or “jitter”) keeps both the model and the arithmetic sane.
            </>,
            <>
              <strong>Using it on big data unchanged.</strong> Solving with the <M>{'n\\times n'}</M> matrix costs about <M>{'n^3'}</M> operations. Beyond roughly ten thousand points you need sparse or
              approximate GPs.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="k"
          prompt={
            <>
              RBF kernel with <M>{'\\ell = 2'}</M> and <M>{'\\sigma_f^2 = 1'}</M>. What is <M>{'k(1, 3)'}</M>? Give three decimals.
            </>
          }
          answer={0.6065}
          tol={0.002}
          hint="The distance is 2, which is exactly one length-scale. Plug into exp(−d²/(2ℓ²))."
          solution={<M>{'k = \\exp(-2^2/(2\\cdot 2^2)) = e^{-1/2} \\approx 0.607'}</M>}
        />
        <NumQ
          id="one"
          prompt={
            <>
              One observation <M>{'(x, y) = (0, 1)'}</M>, with <M>{'\\sigma_f^2 = 1'}</M> and <M>{'\\sigma_n = 0.5'}</M>. What is the posterior mean at <M>{'x_* = 0'}</M>?
            </>
          }
          answer={0.8}
          tol={0.002}
          hint="Here k* = k** = 1 and K + σ_n²I is the single number 1 + 0.25."
          solution={
            <>
              <M>{'\\mu_* = \\frac{1}{1 + 0.25}\\times 1 = 0.8'}</M>. Not 1: the model believes part of the observed value is noise, so it shrinks toward the prior mean.
            </>
          }
        />
        <MCQ
          id="far"
          prompt="What does the posterior predict at an input far from every observation?"
          choices={[
            { t: 'The value of the nearest observation', why: 'Far away, every similarity k(x*, xᵢ) is essentially 0, so every weight is 0 and no observation contributes.' },
            { t: 'Mean 0 and variance σ_f², the prior', ok: true, why: 'With k* ≈ 0, the mean formula gives 0 and the variance formula gives k** = σ_f². The data are simply irrelevant there.' },
            { t: 'Mean 0 and variance 0', why: 'Zero variance would mean certainty. Far from data the model is as uncertain as before it saw anything.' },
          ]}
        />
        <MCQ
          id="ell"
          prompt="You increase the length-scale ℓ. What happens to the sample functions?"
          choices={[
            { t: 'They become smoother, varying over longer distances', ok: true, why: 'A larger ℓ keeps k(x, x′) near σ_f² over longer distances, so values far apart stay correlated and the curve cannot wiggle quickly.' },
            { t: 'They become larger in amplitude', why: 'Amplitude is controlled by σ_f². The length-scale changes how quickly the function varies, not how far it strays.' },
            { t: 'They pass exactly through the points', why: 'Whether curves pass through the points depends on the noise σ_n, not on ℓ.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Every formula here ends in solving a linear system on a computer, where a 32-bit number keeps only about seven significant digits. The numerical foundations track starts with how those floating-point numbers
        actually work.
      </Callout>
    </>
  )
}
