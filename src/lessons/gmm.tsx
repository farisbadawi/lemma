import { useMemo, useState } from 'react'
import type { Vec } from '../math/linalg'
import { assign } from '../math/ml'
import { type Comp, type TwoId, agreement2, bestEM, bestKmeans, eStep, ellipse, gauss, initComps, logLik, mStep, pickPoints, resp, threeClusters, twoClusters } from '../math/gmm'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, pathOf, type Scale } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'
import { useGlide } from '../ui/motion'

/* Component k is drawn in COLS[k] everywhere: points, ellipses, equations (\ca, \cb, \cd, \cc). Violet is the probe and responsibilities. */
const COLS = ['var(--ca)', 'var(--cb)', 'var(--cd)', 'var(--cc)']
const TC = ['ca', 'cb', 'cd', 'cc']
const START = [[-2, 0], [2, 0], [0, 2.5], [0, -3]]
const DATA = threeClusters()
const r2 = (v: number) => +v.toFixed(2)

/** Blend component colours by responsibility with nested CSS color-mix, so a 50/50 point is literally half one colour, half the other. */
function blend(r: number[]): string {
  const go = (i: number): string => {
    if (i === r.length - 1) return COLS[i]
    const rest = r.slice(i).reduce((a, b) => a + b, 0)
    return `color-mix(in oklab, ${COLS[i]} ${(rest > 0 ? (100 * r[i]) / rest : 0).toFixed(1)}%, ${go(i + 1)})`
  }
  return go(0)
}

/** Ellipses morph between M steps: the parameters glide, so a circle visibly stretches and tilts into the cluster's shape. */
function useGlidedComps(comps: Comp[]): Comp[] {
  const g = useGlide(comps.flatMap((c) => [c.mu[0], c.mu[1], c.S[0][0], c.S[0][1], c.S[1][1], c.pi]), 0.3)
  return comps.map((_, k) => ({ mu: [g[6 * k], g[6 * k + 1]], S: [[g[6 * k + 2], g[6 * k + 3]], [g[6 * k + 3], g[6 * k + 4]]], pi: g[6 * k + 5] }))
}

function EllipseSet({ s, comps, two, weights }: { s: Scale; comps: Comp[]; two: boolean; weights?: boolean }) {
  return (
    <g pointerEvents="none">
      {comps.map((c, k) => (
        <g key={k}>
          <path d={pathOf(s, ellipse(c.mu, c.S, 1))} fill={`color-mix(in oklab, ${COLS[k]} 9%, transparent)`} stroke={COLS[k]} strokeWidth={1.4} />
          {two && <path d={pathOf(s, ellipse(c.mu, c.S, 2))} fill="none" stroke={COLS[k]} strokeOpacity={0.7} strokeWidth={1} strokeDasharray="3 4" />}
          {weights && (
            <text x={s.x(c.mu[0]) + 11} y={s.y(c.mu[1]) - 9} style={{ font: '500 11px var(--mono)', fill: COLS[k], paintOrder: 'stroke', stroke: 'var(--sheet)', strokeWidth: 3 }}>
              π={c.pi.toFixed(2)}
            </text>
          )}
        </g>
      ))}
    </g>
  )
}

type S = { K: number; seed: number; comps: Comp[]; R: number[][] | null; last: '' | 'E' | 'M'; hist: number[]; prev: Vec[] | null; probe: Vec; two: boolean; dens: boolean; done: boolean }
const fresh = (comps: Comp[]) => ({ comps, R: null, last: '' as const, hist: [logLik(DATA.X, comps)], prev: null, done: false })
const DEF: S = { K: 3, seed: 0, probe: [0, 0], two: true, dens: false, ...fresh(initComps(START.slice(0, 3))) }

function doE(s: S): S {
  return { ...s, R: eStep(DATA.X, s.comps).R, last: 'E', prev: null }
}
function doM(s: S): S {
  if (!s.R) return s
  const comps = mStep(DATA.X, s.R, s.comps)
  const ll = logLik(DATA.X, comps)
  const done = Math.abs(ll - s.hist[s.hist.length - 1]) < 1e-3
  return { ...s, comps, last: 'M', prev: s.comps.map((c) => c.mu), hist: [...s.hist, ll].slice(-200), done }
}

function LLChart({ hist }: { hist: number[] }) {
  const lo = Math.min(...hist)
  const hi = Math.max(...hist)
  const pad = Math.max(1, (hi - lo) * 0.08)
  return (
    <Plot dom={[0, Math.max(4, hist.length - 1), lo - pad, hi + pad]} aspect={2.1} maxH={140} label="Log-likelihood after each iteration" xlabel="iteration" ylabel="log-likelihood">
      {(s) => (
        <>
          <path d={pathOf(s, hist.map((h, i) => [i, h]))} fill="none" stroke="var(--ink-2)" strokeWidth={1.6} />
          {hist.map((h, i) => (
            <circle key={i} cx={s.x(i)} cy={s.y(h)} r={2.6} fill="var(--ink-2)" />
          ))}
        </>
      )}
    </Plot>
  )
}

export function GmmFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<S>('gmm-fig1', DEF)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(3)
  const X = DATA.X
  const comps = st.comps
  const R = st.R && st.R.length === X.length && st.R[0].length === comps.length ? st.R : null
  const next = st.last === 'E' ? 'M' : 'E'
  const step = () => (st.done ? setPlaying(false) : set((s) => (s.done ? s : s.last === 'E' ? doM(s) : doE(s))))
  useLoop(step, playing, speed)
  const restart = (c: Comp[], patch: Partial<S> = {}) => (setPlaying(false), set((s) => ({ ...s, ...patch, ...fresh(c) })))
  const shown = useGlidedComps(comps)
  const pn = comps.map((c) => c.pi * gauss(st.probe, c.mu, c.S))
  const rp = resp(st.probe, comps)
  const rpShown = useGlide(rp, 0.04)
  const Nk = R ? comps.map((_, k) => R.reduce((a, r) => a + r[k], 0)) : null
  const unsure = R ? R.filter((r) => Math.max(...r) < 0.9).length : null
  const col = (v: string, k: number) => `\\${TC[k]}{${v}}`
  const live =
    next === 'E'
      ? `\\begin{aligned}\\pi_k\\,\\mathcal N(\\ce{\\mathbf p}\\mid k) &= ${pn.map((v, k) => col(fmt(v, 4), k)).join(',\\,')}\\\\ \\ce{r_k} = \\tfrac{\\pi_k\\,\\mathcal N(\\ce{\\mathbf p}\\mid k)}{\\sum_j \\pi_j\\,\\mathcal N(\\ce{\\mathbf p}\\mid j)} &= ${rp.map((v, k) => col(fmt(v, 2), k)).join(',\\,')}\\end{aligned}`
      : `\\begin{aligned}N_k = \\textstyle\\sum_i \\ce{r_{ik}} &= ${(Nk ?? []).map((v, k) => col(fmt(v, 1), k)).join(',\\,')}\\\\ \\pi_k \\leftarrow N_k / ${X.length} &= ${(Nk ?? []).map((v, k) => col(fmt(v / X.length, 2), k)).join(',\\,')}\\\\ \\boldsymbol\\mu_k \\leftarrow \\tfrac{1}{N_k}\\textstyle\\sum_i \\ce{r_{ik}}\\,\\vx_i&\\end{aligned}`
  const densKey = comps.map((c) => [c.mu, c.S, c.pi].flat(2).map((v) => v.toFixed(3)).join(',')).join('|')
  const pmax = Math.max(...comps.map((c) => c.pi * gauss(c.mu, c.mu, c.S)))
  return (
    <Figure
      no={no}
      title="EM on three clusters: soft assignments and covariance ellipses"
      side={
        <>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className={next === 'E' ? 'btn primary' : 'btn'} disabled={playing} onClick={() => set(doE)}>
              E step
            </button>
            <button className={next === 'M' ? 'btn primary' : 'btn'} disabled={playing || !R} onClick={() => set(doM)}>
              M step
            </button>
          </div>
          <div className="hint">
            Next: <b>{next === 'E' ? 'E step' : 'M step'}</b>. {next === 'E' ? 'Every point gets a probability for each ellipse; its colour becomes that mix.' : 'Every ellipse is refitted to the points, weighted by how much each point belongs to it.'}
          </div>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(live, true) }} />
          <div>
            <div className="hint" style={{ marginBottom: 4 }}>
              Probe <span className="c-e">p</span> = ({fmt(st.probe[0], 2)}, {fmt(st.probe[1], 2)}): its responsibilities
            </div>
            <svg viewBox="0 0 250 16" width="100%" role="img" aria-label={`Probe responsibilities ${rp.map((v) => v.toFixed(2)).join(', ')}`}>
              {rpShown.map((v, k) => {
                const x0 = rpShown.slice(0, k).reduce((a, b) => a + b, 0) * 250
                return <rect key={k} x={x0} y={0} width={Math.max(0, v * 250)} height={16} fill={COLS[k]} />
              })}
            </svg>
          </div>
          <Readout
            rows={[
              [<>Log-likelihood <M>\ell</M></>, fmt(st.hist[st.hist.length - 1], 2)],
              ['Iterations (M steps)', st.hist.length - 1],
              ['Points with no clear owner (max r < 0.9)', unsure ?? 'after an E step'],
            ]}
          />
          <LLChart hist={st.hist} />
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className="btn ghost" onClick={() => restart(initComps(pickPoints(X, st.K, st.seed + 1)), { seed: st.seed + 1 })}>
              <Icon name="shuffle" size={13} /> Random start
            </button>
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onReset={() => (reset(), setPlaying(false))} speed={speed} onSpeed={setSpeed} counter={st.done ? <span className="badge ok">Converged</span> : `iteration ${st.hist.length - 1}`} />
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <M>K</M>
            <Seg value={st.K} label="Number of components K" options={[2, 3, 4].map((v) => ({ v, l: String(v) }))} onChange={(K) => restart(initComps(START.slice(0, K)), { K })} />
          </span>
          <Toggle checked={st.two} onChange={(b) => set((s) => ({ ...s, two: b }))}>
            2σ ellipses
          </Toggle>
          <Toggle checked={st.dens} onChange={(b) => set((s) => ({ ...s, dens: b }))}>
            Density p(x)
          </Toggle>
          <span>Drag a centre to restart from there.</span>
        </>
      }
    >
      <Plot
        dom={[-4.5, 4.5, -3.5, 3.5]}
        equal
        maxH={460}
        label="Data points coloured by responsibilities, with one ellipse per Gaussian component"
        xlabel="x₁"
        ylabel="x₂"
        heat={st.dens ? { key: densKey, f: (x, y) => Math.sqrt(comps.reduce((a, c) => a + c.pi * gauss([x, y], c.mu, c.S), 0) / pmax), colors: ['--sheet', '--ce'], alpha: 0.55 } : undefined}
      >
        {(s) => (
          <>
            <EllipseSet s={s} comps={shown} two={st.two} weights />
            <g pointerEvents="none">
              {X.map((p, i) => (
                <circle key={i} cx={s.x(p[0])} cy={s.y(p[1])} r={4} style={{ fill: R ? blend(R[i]) : 'var(--ink-4)', transition: 'fill 420ms ease-out' }} stroke="var(--sheet)" strokeWidth={1} />
              ))}
              {st.last === 'M' && st.prev?.map((p, k) => <Arrow key={k} s={s} from={p} to={comps[k].mu} color={COLS[k]} width={1.8} head={7} />)}
            </g>
            {comps.map((c, k) => (
              <Handle key={k} s={s} x={c.mu[0]} y={c.mu[1]} r={6} color={COLS[k]} shape="diamond" label={`Centre of component ${k + 1}`} onMove={(x, y) => restart(comps.map((q, j) => (j === k ? { ...q, mu: [r2(x), r2(y)] } : q)))} />
            ))}
            <Handle s={s} x={st.probe[0]} y={st.probe[1]} r={6} color="var(--ce)" shape="square" label="Probe point p" onMove={(x, y) => set((q) => ({ ...q, probe: [r2(x), r2(y)] }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

function align<T>(lab: number[], y: number[], pair: [T, T]): { lab: number[]; pair: [T, T]; swap: boolean } {
  const same = lab.filter((v, i) => v === y[i]).length / lab.length
  return same >= 0.5 ? { lab, pair, swap: false } : { lab: lab.map((v) => 1 - v), pair: [pair[1], pair[0]], swap: true }
}

function CompareFigure({ no }: { no?: string }) {
  const [st, set] = usePersistent('gmm-fig2', { data: 'stretched' as TwoId })
  const res = useMemo(() => {
    const { X, y } = twoClusters(st.data)
    const km = bestKmeans(X, 2)
    const k = align(km.a, y, [km.C[0], km.C[1]])
    const g = bestEM(X, 2)
    const gl = g.R.map((r) => (r[0] >= r[1] ? 0 : 1))
    const a = align(gl, y, [g.C[0], g.C[1]])
    const R = a.swap ? g.R.map((r) => [r[1], r[0]]) : g.R
    return { X, y, kl: k.lab, C: k.pair as Vec[], gl: a.lab, comps: a.pair as Comp[], R, kAcc: agreement2(km.a, y), gAcc: agreement2(gl, y) }
  }, [st.data])
  const differ = res.kl.map((v, i) => v !== res.gl[i])
  const nd = differ.filter(Boolean).length
  const dom: [number, number, number, number] = [-4.5, 4.5, -3.5, 3.5]
  const ring = (s: Scale, p: Vec, i: number) => differ[i] && <circle key={'d' + i} cx={s.x(p[0])} cy={s.y(p[1])} r={7.5} fill="none" stroke="var(--ink)" strokeWidth={1.2} />
  return (
    <Figure
      no={no}
      title="Same data, hard versus soft: k-means (left) and a two-component GMM (right)"
      side={
        <>
          <Readout
            rows={[
              ['k-means: points in their true cluster', `${fmt(res.kAcc * 100, 0)}%`],
              ['GMM: points in their true cluster', `${fmt(res.gAcc * 100, 0)}%`],
              ['Points the two methods label differently (ringed)', nd],
              [<>GMM weights <M>{'\\pi_1, \\pi_2'}</M></>, <span><span className="c-a">{fmt(res.comps[0].pi, 2)}</span> <span className="c-b">{fmt(res.comps[1].pi, 2)}</span></span>],
            ]}
          />
          <div className="hint">
            Background shading shows who would claim a new point at that spot. k-means: whichever centroid is nearer, so the border is a straight line halfway between them. GMM: the responsibility{' '}
            <M>{'r_2'}</M>, so the border is soft and bends around each cloud’s shape.
          </div>
          <div className="hint">
            {st.data === 'round' && 'Round, equal clusters: the two methods agree. k-means is a GMM whose clouds are all identical circles.'}
            {st.data === 'stretched' && 'Two long bands. Cutting them into left and right halves gives k-means a smaller total squared distance, so it prefers that wrong answer. The GMM fits two flat ellipses.'}
            {st.data === 'unequal' && 'A wide cluster beside a tight one. The halfway border hands the wide cluster’s right edge to the small one; the GMM knows the wide cloud reaches further.'}
          </div>
        </>
      }
      foot={<Seg value={st.data} label="Dataset" options={[{ v: 'round' as TwoId, l: 'Round, equal' }, { v: 'stretched' as TwoId, l: 'Stretched' }, { v: 'unequal' as TwoId, l: 'Unequal sizes' }]} onChange={(d) => set({ data: d })} />}
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1fr)', gap: 10 }}>
        <Plot dom={dom} equal maxH={300} label="k-means hard assignments" heat={{ key: 'km' + st.data, f: (x, y) => assign([[x, y]], res.C)[0], colors: ['--ca', '--cb'], alpha: 0.22 }}>
          {(s) => (
            <>
              <text x={s.pad.l + 8} y={s.pad.t + 16} style={{ font: '600 12px var(--sans)', fill: 'var(--ink-2)' }}>
                k-means: hard labels
              </text>
              {res.X.map((p, i) => ring(s, p, i))}
              {res.X.map((p, i) => (
                <circle key={i} cx={s.x(p[0])} cy={s.y(p[1])} r={3.6} style={{ fill: COLS[res.kl[i]], transition: 'fill 420ms ease-out' }} stroke="var(--sheet)" strokeWidth={1} />
              ))}
              {res.C.map((c, k) => (
                <path key={k} d={`M${s.x(c[0])} ${s.y(c[1]) - 8}l8 8l-8 8l-8 -8Z`} fill={COLS[k]} stroke="var(--sheet)" strokeWidth={2} />
              ))}
            </>
          )}
        </Plot>
        <Plot dom={dom} equal maxH={300} label="Gaussian mixture soft assignments" heat={{ key: 'gm' + st.data, f: (x, y) => resp([x, y], res.comps)[1], colors: ['--ca', '--cb'], alpha: 0.22 }}>
          {(s) => (
            <>
              <text x={s.pad.l + 8} y={s.pad.t + 16} style={{ font: '600 12px var(--sans)', fill: 'var(--ink-2)' }}>
                GMM: soft responsibilities
              </text>
              <EllipseSet s={s} comps={res.comps} two />
              {res.X.map((p, i) => ring(s, p, i))}
              {res.X.map((p, i) => (
                <circle key={i} cx={s.x(p[0])} cy={s.y(p[1])} r={3.6} fill={blend(res.R[i])} stroke="var(--sheet)" strokeWidth={1} />
              ))}
            </>
          )}
        </Plot>
      </div>
    </Figure>
  )
}

export const Lab = () => <GmmFigure />

export default function Gmm() {
  return (
    <>
      <Question>k-means forces every point into exactly one round cluster. What if the groups are stretched, unequal in size, and a point honestly sits between two of them?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          k-means gives each point one hard label and splits space halfway between <Term t="centroid">centroids</Term>, as if every cluster were the same round blob. Real clusters are often tilted, stretched or
          much wider than their neighbours, and points in the overlap really are ambiguous.
        </p>
        <p>
          A <strong>Gaussian mixture model</strong> (GMM) says: the data came from <M>K</M> bell-shaped clouds. Each cloud has its own centre, its own shape and tilt (its{' '}
          <Term t="covariance">covariance</Term>), and its own share of the points (its weight). Instead of a label, each point gets a probability for each cloud, called its <em>responsibility</em>.
          In the figure, a point that is 70% red and 30% blue is drawn in exactly that blend of colours.
        </p>
        <p>
          The fitting method, <strong>expectation maximization</strong> (EM), alternates two steps like k-means does. <strong>E step</strong>: with the clouds fixed, compute every point’s
          responsibilities. <strong>M step</strong>: with the responsibilities fixed, refit each cloud to the points, weighting each point by how much it belongs.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Every component starts as a unit circle (the solid ellipse marks one standard deviation). The red one sits near the tilted cluster on the left. After EM converges, what will its
            ellipse look like?
          </>
        }
        answer={1}
        options={['The same circle, just moved', 'Stretched and tilted along the cluster', 'Shrunk to a dot on one point']}
        reveal="Press Play. Each M step refits the covariance from the points the component is responsible for, so the ellipse takes on the cluster’s shape. Try Random start a few times too, and watch the ℓ chart."
      />
      <GmmFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          One Gaussian in 2D is a hill of probability. Its centre is the mean <M>{'\\boldsymbol\\mu'}</M> (a 2-vector) and its shape is the covariance <M>{'\\boldsymbol\\Sigma'}</M>, a symmetric
          2×2 matrix: the diagonal holds the spread along each axis, the off-diagonal the tilt. The density at a point <M>{'\\vx'}</M> is
        </p>
        <MB>{'\\mathcal N(\\vx\\mid\\boldsymbol\\mu,\\boldsymbol\\Sigma) = \\frac{1}{2\\pi\\sqrt{|\\boldsymbol\\Sigma|}}\\exp\\!\\Big(-\\tfrac12\\,(\\vx-\\boldsymbol\\mu)^{\\top}\\boldsymbol\\Sigma^{-1}(\\vx-\\boldsymbol\\mu)\\Big)'}</MB>
        <p>
          Read it as “e to the minus half a squared distance, scaled so the hill has volume 1”. The quantity <M>{'(\\vx-\\boldsymbol\\mu)^{\\top}\\boldsymbol\\Sigma^{-1}(\\vx-\\boldsymbol\\mu)'}</M> is the
          squared distance from the centre measured in units of the cloud’s own spread (the Mahalanobis distance). With <M>{'\\boldsymbol\\Sigma = I'}</M> it is the ordinary <M>{'\\|\\vx-\\boldsymbol\\mu\\|^2'}</M>.{' '}
          <M>{'|\\boldsymbol\\Sigma|'}</M> is the determinant; its square root is proportional to the cloud’s area. The solid ellipses in the figure are the points at distance 1, the dashed ones at distance 2.
        </p>
        <p>A mixture adds <M>K</M> such hills, each scaled by its weight <M>{'\\pi_k'}</M>:</p>
        <MB>{'p(\\vx) = \\sum_{k=1}^{K} \\pi_k\\,\\mathcal N(\\vx\\mid\\boldsymbol\\mu_k,\\boldsymbol\\Sigma_k), \\qquad \\pi_k \\ge 0,\\;\\; \\sum_k \\pi_k = 1'}</MB>
        <p>
          In words: to make a point, pick cloud <M>k</M> with probability <M>{'\\pi_k'}</M>, then draw from that cloud. Turn on “Density p(x)” in Figure 1 to see this sum of hills. The{' '}
          <Term t="parameter">parameters</Term> are every <M>{'\\pi_k, \\boldsymbol\\mu_k, \\boldsymbol\\Sigma_k'}</M>.
        </p>
        <p>
          <strong>E step.</strong> The responsibility of cloud <M>k</M> for point <M>{'\\vx_i'}</M> is the <Term t="posterior">posterior</Term> probability that the point came from that cloud, by Bayes’ rule:
        </p>
        <MB>{'\\ce{r_{ik}} = \\frac{\\pi_k\\,\\mathcal N(\\vx_i\\mid\\boldsymbol\\mu_k,\\boldsymbol\\Sigma_k)}{\\sum_{j=1}^{K}\\pi_j\\,\\mathcal N(\\vx_i\\mid\\boldsymbol\\mu_j,\\boldsymbol\\Sigma_j)}'}</MB>
        <p>
          In words: the <Term t="prior">prior</Term> share of cloud <M>k</M> times how well it explains the point, divided by the same thing summed over all clouds. The division makes each point’s
          responsibilities add up to 1.
        </p>
        <p>
          <strong>M step.</strong> Each point counts as <M>{'\\ce{r_{ik}}'}</M> of a point for cloud <M>k</M>. So <M>{'N_k = \\sum_i \\ce{r_{ik}}'}</M> is the cloud’s effective number of points, and
          the updates are weighted versions of the familiar mean and covariance:
        </p>
        <MB>{'\\pi_k = \\frac{N_k}{n}, \\qquad \\boldsymbol\\mu_k = \\frac{1}{N_k}\\sum_{i=1}^{n} \\ce{r_{ik}}\\,\\vx_i, \\qquad \\boldsymbol\\Sigma_k = \\frac{1}{N_k}\\sum_{i=1}^{n} \\ce{r_{ik}}\\,(\\vx_i-\\boldsymbol\\mu_k)(\\vx_i-\\boldsymbol\\mu_k)^{\\top}'}</MB>
        <p>
          Here <M>n</M> is the number of points. EM is climbing the <Term t="likelihood">log-likelihood</Term> <M>{'\\ell = \\sum_i \\log p(\\vx_i)'}</M>, the chart in Figure 1: how probable the whole
          dataset is under the current clouds, on a log scale.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Reset Figure 1. The centres are <M>{'\\ca{(-2,0)}'}</M>, <M>{'\\cb{(2,0)}'}</M>, <M>{'\\cd{(0,2.5)}'}</M>, every <M>{'\\boldsymbol\\Sigma_k = I'}</M>, every <M>{'\\pi_k = \\tfrac13'}</M>, and the violet
            probe sits at <M>{'\\ce{\\mathbf p} = (0, 0)'}</M>.
          </p>
          <ol>
            <li>
              Squared distances from the probe: <M>{'\\ca{4}'}</M>, <M>{'\\cb{4}'}</M> and <M>{'\\cd{2.5^2 = 6.25}'}</M>. With <M>{'\\boldsymbol\\Sigma = I'}</M>, <M>{'|\\boldsymbol\\Sigma| = 1'}</M>.
            </li>
            <li>
              Densities: <M>{'\\tfrac{1}{2\\pi}e^{-4/2} = 0.159 \\times 0.135 = 0.0215'}</M> for red and blue, <M>{'\\tfrac{1}{2\\pi}e^{-6.25/2} = 0.159 \\times 0.0439 = 0.0070'}</M> for green.
            </li>
            <li>
              Times <M>{'\\pi_k = \\tfrac13'}</M>: <M>{'\\ca{0.0072}, \\cb{0.0072}, \\cd{0.0023}'}</M>, which sum to <M>{'0.0167'}</M>. This is the first line of the live box.
            </li>
            <li>
              Divide by the sum: <M>{'\\ce{r} = (\\ca{0.43}, \\cb{0.43}, \\cd{0.14})'}</M>. The probe is shared equally by the two equidistant clouds, and the green cloud still gets 14%.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            Notice that <M>{'\\tfrac{1}{2\\pi}'}</M> and <M>{'\\tfrac13'}</M> cancel in the division because they are the same for every cloud. Only the exponents matter here. Once the clouds have different
            shapes and weights, <M>{'\\tfrac{1}{2\\pi}'}</M> still cancels, but the weights and the factors <M>{'1/\\sqrt{|\\boldsymbol\\Sigma_k|}'}</M> do not.
          </p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Where the M step comes from">
        <p>
          We want the <M>{'\\boldsymbol\\mu_k'}</M> that maximizes <M>\ell</M>, so we set its <Term t="gradient">gradient</Term> to zero. Write <M>{'\\mathcal N_{ik}'}</M> as shorthand for{' '}
          <M>{'\\mathcal N(\\vx_i\\mid\\boldsymbol\\mu_k,\\boldsymbol\\Sigma_k)'}</M>.
        </p>
        <Steps
          rows={[
            ['\\ell = \\sum_i \\log \\sum_j \\pi_j\\,\\mathcal N_{ij}', 'The log-likelihood: the log of each point’s mixture density, summed over points.'],
            ['\\frac{\\partial \\ell}{\\partial \\boldsymbol\\mu_k} = \\sum_i \\frac{\\pi_k}{\\sum_j \\pi_j\\,\\mathcal N_{ij}}\\,\\frac{\\partial \\mathcal N_{ik}}{\\partial \\boldsymbol\\mu_k}', 'Chain rule: the derivative of log s is (1/s) times the derivative of s, and only the j = k term of the sum contains μₖ.'],
            ['\\frac{\\partial \\mathcal N_{ik}}{\\partial \\boldsymbol\\mu_k} = \\mathcal N_{ik}\\,\\boldsymbol\\Sigma_k^{-1}(\\vx_i - \\boldsymbol\\mu_k)', 'The derivative of e^(stuff) is e^(stuff) times the derivative of the stuff. In 1D, d/dμ of −(x − μ)²/(2σ²) is (x − μ)/σ²; this is the matrix version.'],
            ['\\frac{\\partial \\ell}{\\partial \\boldsymbol\\mu_k} = \\sum_i \\ce{r_{ik}}\\,\\boldsymbol\\Sigma_k^{-1}(\\vx_i - \\boldsymbol\\mu_k)', 'Substitute. The fraction πₖ𝒩ᵢₖ / Σⱼ πⱼ𝒩ᵢⱼ is exactly the responsibility.'],
            ['\\sum_i \\ce{r_{ik}}\\,(\\vx_i - \\boldsymbol\\mu_k) = \\mathbf 0', 'Set the gradient to zero and multiply both sides by Σₖ (it is invertible, so nothing is lost).'],
            ['\\boldsymbol\\mu_k = \\frac{\\sum_i \\ce{r_{ik}}\\,\\vx_i}{\\sum_i \\ce{r_{ik}}}', 'Split the sum and solve: a weighted average of the points, weights rᵢₖ.'],
          ]}
        />
        <p>
          The catch: <M>{'\\ce{r_{ik}}'}</M> itself depends on <M>{'\\boldsymbol\\mu_k'}</M>, so the last line is not a closed-form answer. EM breaks the circle the way k-means does. Freeze{' '}
          <M>{'\\ce{r}'}</M> (E step), solve for the parameters (M step), recompute <M>{'\\ce{r}'}</M>, repeat. The same calculation for <M>{'\\boldsymbol\\Sigma_k'}</M> gives the weighted covariance.
        </p>
        <Deeper title="Why ℓ can never go down">
          <p>
            For any probabilities <M>{'q_{ik}'}</M> over <M>k</M> (non-negative, summing to 1 for each point), multiply and divide inside the log, then use the fact that the log of an average is at least
            the average of the logs (Jensen’s inequality, true because log curves downward):
          </p>
          <Steps
            rows={[
              ['\\ell = \\sum_i \\log \\sum_k q_{ik}\\,\\frac{\\pi_k\\,\\mathcal N_{ik}}{q_{ik}}', 'Multiply and divide by q. Nothing changes.'],
              ['\\ell \\ge \\sum_i \\sum_k q_{ik}\\,\\log \\frac{\\pi_k\\,\\mathcal N_{ik}}{q_{ik}} \\equiv B(q, \\theta)', 'Jensen: log(average) ≥ average(log). B is a lower bound on ℓ for every q and parameters θ.'],
              ['q_{ik} = \\ce{r_{ik}} \\;\\Rightarrow\\; B = \\ell', 'With q equal to the responsibilities, every ratio πₖ𝒩ᵢₖ/rᵢₖ equals p(xᵢ), so the bound touches ℓ. That is the E step.'],
              ['\\ell(\\theta_{\\text{new}}) \\ge B(\\ce{r}, \\theta_{\\text{new}}) \\ge B(\\ce{r}, \\theta_{\\text{old}}) = \\ell(\\theta_{\\text{old}})', 'The M step maximizes B over θ with r frozen, so B cannot drop, and ℓ sits above B.'],
            ]}
          />
          <p>So each full iteration moves ℓ up or leaves it unchanged, which is what the chart in Figure 1 shows. It usually settles at a local peak, not necessarily the best one. (In rare cases, such as two identical starting clouds, it can also stall at a flat point that is no peak.)</p>
        </Deeper>
        <Deeper title="Why the weight update is N_k / n">
          <p>
            Only the term <M>{'\\sum_i\\sum_k \\ce{r_{ik}}\\log\\pi_k'}</M> of <M>B</M> involves the weights, and they must sum to 1. Adding a Lagrange multiplier <M>\lambda</M> and setting the derivative
            to zero gives <M>{'N_k/\\pi_k = \\lambda'}</M>, so <M>{'\\pi_k \\propto N_k'}</M>. Summing over <M>k</M> forces <M>{'\\lambda = n'}</M>, hence <M>{'\\pi_k = N_k/n'}</M>: each cloud’s
            weight is its share of the (fractional) points.
          </p>
        </Deeper>
      </Section>

      <Section id="kmeans" no="§5" title="Hard versus soft">
        <p>
          k-means is a special case. Give every cloud the same round covariance <M>{'\\sigma^2 I'}</M> and equal weight. Then <M>{'\\ce{r_{ik}} \\propto e^{-\\|\\vx_i-\\boldsymbol\\mu_k\\|^2/(2\\sigma^2)}'}</M>. As{' '}
          <M>\sigma</M> shrinks, the nearest centre’s term dwarfs the rest, responsibilities become 0 or 1, and the M step’s weighted mean becomes the plain cluster mean. That is k-means exactly.
        </p>
        <p>
          A full GMM drops those restrictions. Figure 2 runs both methods to convergence on the same data (best of 8 starting points each) and rings every point they disagree on.
        </p>
        <CompareFigure no="2" />
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Soft clustering and density estimation.</strong> A fitted GMM gives <M>{'p(\\vx)'}</M> for any new point. A very low value flags an anomaly, such as a fraudulent transaction or a faulty
            sensor reading.
          </p>
          <p>
            <strong>Latent variables everywhere.</strong> The hidden “which cloud” choice is a latent variable. The same EM pattern (guess the hidden part softly, then refit) trains hidden Markov models for
            speech, handles missing data, and is the ancestor of the variational methods behind VAEs.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Mixtures as outputs.</strong> Mixture density networks predict <M>{'\\pi_k, \\boldsymbol\\mu_k, \\boldsymbol\\Sigma_k'}</M> with a neural network, so the model can say “the answer is
            either here or there” instead of averaging two good answers into one bad one.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Throwing the responsibilities away.</strong> Taking only the largest <M>{'\\ce{r_{ik}}'}</M> turns a GMM back into hard clustering and discards the information that a point is 55/45.
            </>,
            <>
              <strong>Expecting the global best.</strong> EM climbs to some local peak of <M>\ell</M>. Different starts can give different answers (try Random start). Run several and keep the highest{' '}
              <M>\ell</M>.
            </>,
            <>
              <strong>Ignoring collapse.</strong> If one cloud sits on a single point, its covariance can shrink toward zero and its density, and <M>\ell</M>, toward infinity. Implementations add a small
              ridge to the diagonal of <M>{'\\boldsymbol\\Sigma_k'}</M> (this one adds 0.001).
            </>,
            <>
              <strong>Choosing K by the largest <M>\ell</M>.</strong> More components can always fit the training points at least as well. Compare <M>K</M> values on held-out data or with a penalty such as
              BIC.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="r1"
          prompt={
            <>
              Two clouds with equal weights and <M>{'\\boldsymbol\\Sigma = I'}</M>. A point is at squared distance 1 from <M>{'\\boldsymbol\\mu_1'}</M> and 3 from <M>{'\\boldsymbol\\mu_2'}</M>. What is{' '}
              <M>{'r_1'}</M>? Give three decimals.
            </>
          }
          answer={0.7311}
          tol={0.002}
          hint="Everything except the exponent cancels. Compare e^(−1/2) with e^(−3/2)."
          solution={<M>{'r_1 = \\frac{e^{-0.5}}{e^{-0.5}+e^{-1.5}} = \\frac{1}{1+e^{-1}} \\approx 0.731'}</M>}
        />
        <NumQ
          id="mu"
          prompt={
            <>
              In 1D, three points <M>{'x = 0, 2, 4'}</M> have responsibilities <M>{'1, 0.5, 0'}</M> for cloud <M>k</M>. What is the M-step mean <M>{'\\mu_k'}</M>? Give three decimals.
            </>
          }
          answer={0.6667}
          tol={0.002}
          hint="Weighted average: Σ r x divided by Σ r. The point at 4 contributes nothing."
          solution={<M>{'\\mu_k = \\frac{1\\cdot0 + 0.5\\cdot2 + 0\\cdot4}{1 + 0.5 + 0} = \\frac{1}{1.5} \\approx 0.667'}</M>}
        />
        <MCQ
          id="sum"
          prompt="After an E step, which statement is always true?"
          choices={[
            { t: 'Each point’s responsibilities add up to 1', ok: true, why: 'Each rᵢₖ is divided by the sum over all clouds, so for a fixed point they form a probability distribution over clouds.' },
            { t: 'Each cloud’s responsibilities add up to 1', why: 'Summing over points gives Nₖ, the cloud’s effective number of points, which can be anything from 0 to n.' },
            { t: 'Every responsibility is either 0 or 1', why: 'That is k-means. GMM responsibilities are fractions, which is the whole point.' },
            { t: 'The log-likelihood has reached its maximum', why: 'One E step does not change the parameters at all, so ℓ is unchanged. Convergence takes many iterations.' },
          ]}
        />
        <MCQ
          id="k"
          prompt="On the same data, K = 5 reaches ℓ = −210 and K = 3 reaches ℓ = −228. What can you conclude?"
          choices={[
            { t: 'There are 5 real clusters', why: 'Extra clouds can always cover the same points at least as well, so a higher training ℓ is expected even when only 3 clusters exist.' },
            { t: 'Nothing about the true K yet', ok: true, why: 'Compare on held-out data, or penalize the number of parameters (as BIC does), before choosing K.' },
            { t: 'K = 3 is better because its ℓ is closer to 0', why: '−210 is closer to 0 than −228, and higher ℓ means a better fit to these points, not a better model.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        A GMM is a distribution over points built from a few Gaussians. A Gaussian process goes one level up: a Gaussian distribution over whole functions, with a kernel deciding which functions are
        likely.
      </Callout>
    </>
  )
}
