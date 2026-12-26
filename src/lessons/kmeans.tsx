import { useMemo, useState } from 'react'
import { dist, type Vec } from '../math/linalg'
import { assign, inertia, updateCentroids } from '../math/ml'
import { mulberry32, randn } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

type P = Vec[]
const COLS = ['var(--ca)', 'var(--cb)', 'var(--cd)', 'var(--ce)', 'var(--cc)', 'var(--ink-2)']
const PRESETS = { three: { l: '3 blobs', k: 3, seed: 38 }, four: { l: '4 blobs', k: 4, seed: 31 }, long: { l: 'Elongated', k: 2, seed: 31 }, uniform: { l: 'Uniform', k: 3, seed: 52 } }
type PresetId = keyof typeof PRESETS
const r2 = (v: number) => +v.toFixed(2)
const blob = (r: () => number, cs: P, n: number, sd: number) => cs.flatMap((c) => Array.from({ length: n }, () => [r2(c[0] + sd * randn(r)), r2(c[1] + sd * randn(r))]))

function makeData(id: PresetId): P {
  const r = mulberry32(PRESETS[id].seed)
  if (id === 'three') return blob(r, [[-2, -1.3], [2, -1.1], [0, 2.1]], 18, 0.55)
  if (id === 'four') return blob(r, [[-2, 2], [2, 2.1], [-1.9, -2], [2.1, -1.9]], 14, 0.5)
  if (id === 'long') return Array.from({ length: 44 }, (_, i) => [r2(-3.3 + 6.6 * r()), r2((i % 2 ? 0.85 : -0.85) + 0.18 * randn(r))])
  return Array.from({ length: 60 }, () => [r2(-3.5 + 7 * r()), r2(-3.5 + 7 * r())])
}

/** Random init: k distinct data points chosen uniformly (Forgy). */
function forgy(X: P, k: number, r: () => number): P {
  const idx = X.map((_, i) => i)
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1))
    ;[idx[i], idx[j]] = [idx[j], idx[i]]
  }
  return Array.from({ length: k }, (_, i) => (i < X.length ? [...X[idx[i]]] : [r2(-3.5 + 7 * r()), r2(-3.5 + 7 * r())]))
}

/** k-means++: first centroid uniform; each next one is a data point picked with probability ∝ D(x)², its squared distance to the nearest chosen centroid. */
function kpp(X: P, k: number, r: () => number): P {
  if (X.length < k) return forgy(X, k, r)
  const C = [[...X[Math.floor(r() * X.length)]]]
  while (C.length < k) {
    const d2 = X.map((x) => Math.min(...C.map((c) => dist(x, c) ** 2)))
    let u = r() * d2.reduce((s, v) => s + v, 0)
    let i = 0
    while (i < X.length - 1 && u >= d2[i]) u -= d2[i++]
    C.push([...X[i]])
  }
  return C
}

/** Alternate assign and update until the labels stop changing; return the final inertia. */
function runToEnd(X: P, C0: P) {
  let C = C0
  let a = assign(X, C)
  for (let t = 0; t < 100; t++) {
    C = updateCentroids(X, a, C)
    const a2 = assign(X, C)
    const same = a2.every((v, i) => v === a[i])
    a = a2
    if (same) break
  }
  return inertia(X, a, C)
}

type Half = { j: number; s: 'A' | 'U' }
type S = { preset: PresetId; k: number; seed: number; pts: P; C: P; a: number[] | null; last: '' | 'A' | 'U'; hist: Half[]; prev: P | null; done: boolean }
const CLEAR = { a: null, last: '' as const, hist: [] as Half[], prev: null, done: false }
const DEF: S = { preset: 'three', k: 3, seed: 1, pts: makeData('three'), C: [[-3.3, -0.2], [-0.6, -2.8], [3.2, 1]], ...CLEAR }

function assignStep(s: S): S {
  const a = assign(s.pts, s.C)
  const same = s.last === 'U' && !!s.a && a.every((v, i) => v === s.a![i])
  return { ...s, a, last: 'A', prev: null, done: same, hist: [...s.hist, { j: inertia(s.pts, a, s.C), s: 'A' as const }].slice(-200) }
}
function updateStep(s: S): S {
  if (!s.a) return s
  const C = updateCentroids(s.pts, s.a, s.C)
  return { ...s, C, prev: s.C, last: 'U', hist: [...s.hist, { j: inertia(s.pts, s.a, C), s: 'U' as const }].slice(-200) }
}

function History({ hist }: { hist: Half[] }) {
  const hi = Math.max(1, ...hist.map((h) => h.j))
  return (
    <Plot dom={[1, Math.max(2, hist.length), 0, hi * 1.1]} aspect={2.2} maxH={140} label="Inertia after each half-step" xlabel="half-step" ylabel="inertia J">
      {(s) => (
        <>
          <path d={pathOf(s, hist.map((h, i) => [i + 1, h.j]))} fill="none" stroke="var(--ink-2)" strokeWidth={1.6} />
          {hist.map((h, i) => (
            <circle key={i} cx={s.x(i + 1)} cy={s.y(h.j)} r={3} fill={h.s === 'A' ? 'var(--ink-2)' : 'var(--sheet)'} stroke="var(--ink-2)" strokeWidth={1.4} />
          ))}
        </>
      )}
    </Plot>
  )
}

export function KMeansFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<S>('kmeans', DEF)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(2)
  const [multi, setMulti] = useState<{ r: number[]; p: number[] } | null>(null)
  const X = st.pts
  const C = st.C
  const a = st.a && st.a.length === X.length && Math.max(...st.a) < C.length ? st.a : null
  const next = st.last === 'A' ? 'U' : 'A'
  const J = a ? inertia(X, a, C) : NaN
  const fresh = (patch: (s: S) => Partial<S>) => (setPlaying(false), setMulti(null), set((s) => ({ ...s, ...CLEAR, ...patch(s) })))
  const init = (kind: 'rand' | 'pp', k = st.k, pts = st.pts) => fresh((s) => ({ seed: s.seed + 1, k, pts, C: (kind === 'pp' ? kpp : forgy)(pts, k, mulberry32(s.seed + 1)) }))
  const step = () => (st.done ? setPlaying(false) : set((s) => (s.done ? s : s.last === 'A' ? updateStep(s) : assignStep(s))))
  useLoop(step, playing, speed)
  const runTen = () => {
    const go = (f: typeof forgy) => Array.from({ length: 10 }, (_, i) => runToEnd(X, f(X, st.k, mulberry32(1000 + i))))
    setMulti({ r: go(forgy), p: go(kpp) })
  }
  const mm = (v: number[]) => `${fmt(Math.min(...v), 1)} / ${fmt(Math.max(...v), 1)}`
  const rising = st.hist.some((h, i) => i > 0 && h.j > st.hist[i - 1].j + 1e-9)
  return (
    <Figure
      no={no}
      title="k-means, one half-step at a time"
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(next === 'A' ? 'c_i \\leftarrow \\arg\\min_j \\|\\vx_i - \\boldsymbol\\mu_j\\|^2' : '\\boldsymbol\\mu_j \\leftarrow \\tfrac{1}{n_j}\\textstyle\\sum_{i:\\,c_i = j} \\vx_i', true) }} />
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className={next === 'A' ? 'btn primary' : 'btn'} disabled={playing} onClick={() => set(assignStep)}>
              Assign step
            </button>
            <button className={next === 'U' ? 'btn primary' : 'btn'} disabled={playing || !a} onClick={() => set(updateStep)}>
              Update step
            </button>
          </div>
          <div className="hint">
            Next: <b>{next === 'A' ? 'assign' : 'update'}</b>. {next === 'A' ? 'Each point joins its nearest centroid (lines show the result).' : 'Each centroid moves to the mean of its points (arrows show the move).'}
          </div>
          <Readout rows={[[<>Inertia <M>J</M></>, a ? fmt(J, 2) : 'not assigned yet'], ['Update steps', st.hist.filter((h) => h.s === 'U').length], ['Points', X.length]]} />
          {st.hist.length > 0 && <History hist={st.hist} />}
          <div className="hint">
            {st.hist.length ? 'Filled dots follow an assign step, hollow dots an update step. ' : 'The J chart starts with the first assign step.'}
            {st.hist.length > 1 && (rising ? 'J rose!' : `J has not increased once in ${st.hist.length} half-steps.`)}
          </div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className="btn ghost" onClick={() => init('rand')}>
              <Icon name="shuffle" size={13} /> Random init
            </button>
            <button className="btn ghost" onClick={() => init('pp')}>
              k-means++ init
            </button>
            <button className="btn" onClick={runTen}>
              Run from 10 random inits
            </button>
          </div>
          {multi && <Readout rows={[['Random: min / max final J', mm(multi.r)], ['k-means++: min / max', mm(multi.p)]]} />}
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onReset={() => (reset(), setPlaying(false), setMulti(null))} speed={speed} onSpeed={setSpeed} counter={st.done ? <span className="badge ok">Converged</span> : `half-step ${st.hist.length}`} />
          <Seg value={st.preset} label="Data preset" options={(Object.keys(PRESETS) as PresetId[]).map((v) => ({ v, l: PRESETS[v].l }))} onChange={(p) => (set((s) => ({ ...s, preset: p })), init('rand', PRESETS[p].k, makeData(p)))} />
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <M>k</M>
            <Seg value={st.k} label="Number of clusters k" options={[2, 3, 4, 5, 6].map((v) => ({ v, l: String(v) }))} onChange={(k) => init('rand', k)} />
          </span>
          <span>Click empty space to add a point.</span>
        </>
      }
    >
      <Plot
        dom={[-4, 4, -4, 4]}
        equal
        maxH={460}
        label="Data points coloured by cluster, with draggable centroids"
        xlabel="x₁"
        ylabel="x₂"
        onBackground={(x, y) => {
          if (X.length >= 150) return
          setMulti(null)
          set((s) => ({ ...s, pts: [...s.pts, [r2(x), r2(y)]], a: s.a && [...s.a, assign([[x, y]], s.C)[0]], hist: [], done: false }))
        }}
      >
        {(s) => (
          <>
            <g pointerEvents="none">
              {a && st.last === 'A' && X.map((p, i) => <line key={'l' + i} x1={s.x(p[0])} y1={s.y(p[1])} x2={s.x(C[a[i]][0])} y2={s.y(C[a[i]][1])} stroke={COLS[a[i]]} strokeOpacity={0.4} />)}
              {X.map((p, i) => (
                <circle key={i} cx={s.x(p[0])} cy={s.y(p[1])} r={4} fill={a ? COLS[a[i]] : 'var(--ink-3)'} fillOpacity={0.85} stroke="var(--sheet)" strokeWidth={1} />
              ))}
              {st.last === 'U' &&
                st.prev?.map((p, k) => (
                  <g key={'m' + k}>
                    <path d={`M${s.x(p[0])} ${s.y(p[1]) - 8}l8 8l-8 8l-8 -8Z`} fill="none" stroke={COLS[k]} strokeDasharray="3 2" />
                    <Arrow s={s} from={p} to={C[k]} color={COLS[k]} width={2} />
                  </g>
                ))}
            </g>
            {C.map((c, k) => (
              <Handle key={k} s={s} x={c[0]} y={c[1]} color={COLS[k]} shape="diamond" label={`Centroid ${k + 1}`} onMove={(x, y) => set((q) => ({ ...q, C: q.C.map((v, j) => (j === k ? [r2(x), r2(y)] : v)), last: q.a ? 'U' : '', prev: null, hist: [], done: false }))} />
            ))}
          </>
        )}
      </Plot>
    </Figure>
  )
}

function ElbowFigure({ no }: { no?: string }) {
  const J = useMemo(() => {
    const X = makeData('four')
    return [1, 2, 3, 4, 5, 6].map((k) => Math.min(...Array.from({ length: 5 }, (_, i) => runToEnd(X, kpp(X, k, mulberry32(i + 1))))))
  }, [])
  return (
    <Figure no={no} title="Best inertia found for each k on the 4-blob data">
      <Plot dom={[0.5, 6.5, 0, J[0] * 1.12]} aspect={2} maxH={260} label="Elbow plot of inertia against k" xlabel="clusters k" ylabel="inertia J">
        {(s) => (
          <>
            <path d={pathOf(s, J.map((j, i) => [i + 1, j]))} fill="none" stroke="var(--ink-2)" strokeWidth={1.8} />
            {J.map((j, i) => (
              <g key={i}>
                <circle cx={s.x(i + 1)} cy={s.y(j)} r={i === 3 ? 6 : 4} fill={i === 3 ? 'var(--ca)' : 'var(--ink-2)'} />
                <text x={s.x(i + 1) + 8} y={s.y(j) - 8}>
                  {fmt(j, 0)}
                </text>
              </g>
            ))}
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => <KMeansFigure />

export default function KMeans() {
  return (
    <>
      <Question>You have thousands of points and no labels. How can arithmetic alone discover the groups hiding in them?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Suppose the points form <M>k</M> groups. If you knew each group's centre, grouping would be easy: send every point to its nearest centre. If you knew the groups, the centres would
          be easy: average each group. Each answer needs the other.
        </p>
        <p>
          k-means breaks the loop by guessing <M>k</M> centres, called <Term t="centroid">centroids</Term>, and then alternating the two easy steps. <strong>Assign</strong>: each point joins its
          nearest centroid. <strong>Update</strong>: each centroid moves to the mean of its points. Repeat until nothing changes.
        </p>
      </Section>

      <Predict prompt={<>Press Play in Figure 1 and watch the inertia chart (the total squared distance from points to their centroids). Will it ever go up?</>} answer={2} why="Both steps can only help. Joining a nearer centroid never makes a point's distance bigger, and the middle of a group is the spot with the smallest total squared distance to its points." options={['Yes, when a centroid jumps far', 'Yes, but only on assign steps', 'Never']} reveal="Try every preset, both inits and several values of k. Section 3 proves what you see. (Dragging or adding points starts a fresh chart, because that is you moving things, not the algorithm.)" />
      <KMeansFigure no="1" />

      <Section id="objective" no="§2" title="The objective">
        <p>k-means defines a good clustering as one where every point sits close to its own centroid. It adds up the squared distances:</p>
        <MB>{'J = \\sum_{i=1}^{n} \\big\\|\\vx_i - \\boldsymbol\\mu_{c_i}\\big\\|^2'}</MB>
        <ul>
          <li>
            <M>n</M> is the number of points and <M>{'\\vx_i \\in \\R^d'}</M> is point <M>i</M>, a vector of <M>d</M> features (here <M>d = 2</M>).
          </li>
          <li>
            <M>k</M> is the number of clusters, chosen by you. <M>{'\\boldsymbol\\mu_j \\in \\R^d'}</M> is the centroid of cluster <M>j</M>, for <M>{'j = 1, \\dots, k'}</M>.
          </li>
          <li>
            <M>{'c_i \\in \\{1, \\dots, k\\}'}</M> is the label of point <M>i</M>, so <M>{'\\boldsymbol\\mu_{c_i}'}</M> is the centroid that point <M>i</M> belongs to.
          </li>
          <li>
            <M>{'\\|\\cdot\\|^2'}</M> is the squared Euclidean distance. <M>J</M> is called the <Term t="inertia">inertia</Term>.
          </li>
        </ul>
        <p>
          <M>J</M> depends on two sets of unknowns: the labels <M>c</M> and the centroids <M>{'\\boldsymbol\\mu'}</M>. Each k-means step minimizes <M>J</M> over one set while freezing the other.
          In the figure, centroid 1 is <Key c="ca">{'\\boldsymbol\\mu_1'}</Key>, centroid 2 is <Key c="cb">{'\\boldsymbol\\mu_2'}</Key>, and so on; points take their centroid's colour.
        </p>
      </Section>

      <Section id="why" no="§3" title="Why J can never increase">
        <h3>The assign step</h3>
        <p>
          Freeze the centroids. <M>J</M> is a sum of <M>n</M> terms, and term <M>i</M> depends only on point <M>i</M>'s own label. The assign step gives each point the label with the smallest
          term. The old label was one of the options, so no term can grow:
        </p>
        <MB>{'\\|\\vx_i - \\boldsymbol\\mu_{c_i^{\\text{new}}}\\|^2 = \\min_j \\|\\vx_i - \\boldsymbol\\mu_j\\|^2 \\le \\|\\vx_i - \\boldsymbol\\mu_{c_i^{\\text{old}}}\\|^2'}</MB>
        <h3>The update step</h3>
        <p>
          Freeze the labels. Group the terms of <M>J</M> by cluster. Cluster <M>j</M>'s terms involve only <M>{'\\boldsymbol\\mu_j'}</M>, so each centroid can be optimized on its own. Let{' '}
          <M>{'S_j'}</M> be the set of points in cluster <M>j</M> and <M>{'n_j'}</M> their count. Which <M>{'\\boldsymbol\\mu'}</M> minimizes <M>{'f(\\boldsymbol\\mu) = \\sum_{i\\in S_j}\\|\\vx_i - \\boldsymbol\\mu\\|^2'}</M>?
        </p>
        <Steps
          rows={[
            ['f(\\boldsymbol\\mu) = \\sum_{i \\in S_j} (\\vx_i - \\boldsymbol\\mu)\\cdot(\\vx_i - \\boldsymbol\\mu)', 'A squared length is the vector dotted with itself.'],
            ['= \\sum_{i \\in S_j} \\big(\\vx_i\\cdot\\vx_i - 2\\,\\vx_i\\cdot\\boldsymbol\\mu + \\boldsymbol\\mu\\cdot\\boldsymbol\\mu\\big)', 'Expand like (a − b)², using x·μ = μ·x.'],
            ['\\nabla f(\\boldsymbol\\mu) = \\sum_{i \\in S_j} \\big(-2\\vx_i + 2\\boldsymbol\\mu\\big)', 'Differentiate each term: x·x has no μ (gradient 0); the gradient of −2x·μ is −2x; μ·μ, the sum of μ’s squared coordinates, has gradient 2μ.'],
            ['= 2 n_j \\boldsymbol\\mu - 2\\sum_{i \\in S_j} \\vx_i', 'The term 2μ appears once per point, so n_j times.'],
            ['\\nabla f = \\mathbf 0 \\iff \\boldsymbol\\mu = \\frac{1}{n_j}\\sum_{i \\in S_j} \\vx_i', 'Set the gradient to zero and solve. The only flat point is the mean of the cluster.'],
            ['\\tfrac{d^2}{dt^2} f(\\boldsymbol\\mu + t\\mathbf v) = 2 n_j \\|\\mathbf v\\|^2 > 0', 'Along any direction v, each term contributes t²‖v‖², so f curves upward everywhere. A flat point of an upward bowl is its bottom: the mean is the minimum.'],
          ]}
        />
        <p>
          So moving each centroid to its cluster's mean gives the smallest possible <M>J</M> for the current labels; in particular it is no larger than before. (An empty cluster has no terms,
          so its centroid simply stays put.)
        </p>
        <h3>Therefore k-means stops</h3>
        <p>
          <M>J</M> never increases. Better: if an assign step changes any label, that point found a strictly closer centroid (ties keep the current label), so <M>J</M> drops strictly. A
          labelling can therefore never come back. There are at most <M>{'k^n'}</M> ways to label <M>n</M> points, a finite number, so the labels must eventually stop changing. Then the update
          step recomputes the same means and nothing moves: the figure shows <span className="badge ok">Converged</span>.
        </p>
      </Section>

      <Section id="worked" no="§4" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Six points on a line, <M>{'1, 2, 3, 8, 9, 13'}</M>, with <M>k = 2</M> and a poor start <M>{'\\ca{\\mu_1} = 1'}</M>, <M>{'\\cb{\\mu_2} = 2'}</M>.
          </p>
          <ol>
            <li>
              <b>Assign.</b> The boundary is the midpoint 1.5. Cluster 1 is <M>{'\\ca{\\{1\\}}'}</M>; cluster 2 is <M>{'\\cb{\\{2, 3, 8, 9, 13\\}}'}</M>. <M>{'J = \\ca{0} + \\cb{(0 + 1 + 36 + 49 + 121)} = 207'}</M>.
            </li>
            <li>
              <b>Update.</b> <M>{'\\ca{\\mu_1} = 1'}</M>, <M>{'\\cb{\\mu_2} = 35/5 = 7'}</M>. <M>{'J = \\ca{0} + \\cb{(25 + 16 + 1 + 4 + 36)} = 82'}</M>.
            </li>
            <li>
              <b>Assign.</b> The boundary moves to <M>{'(1+7)/2 = 4'}</M>, so 2 and 3 switch: <M>{'\\ca{\\{1, 2, 3\\}}'}</M> and <M>{'\\cb{\\{8, 9, 13\\}}'}</M>. <M>{'J = \\ca{(0 + 1 + 4)} + \\cb{(1 + 4 + 36)} = 46'}</M>.
            </li>
            <li>
              <b>Update.</b> <M>{'\\ca{\\mu_1} = 6/3 = 2'}</M>, <M>{'\\cb{\\mu_2} = 30/3 = 10'}</M>. <M>{'J = \\ca{(1 + 0 + 1)} + \\cb{(4 + 1 + 9)} = 16'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            A third assign step puts the boundary at 6: no label changes, so k-means has converged. The sequence <M>{'207 \\to 82 \\to 46 \\to 16'}</M> never rose.
          </p>
        </Worked>
      </Section>

      <Section id="init" no="§5" title="Local optima and initialization">
        <p>
          Converged means no single step can help. It does not mean <M>J</M> is as small as possible. On 3 blobs, drag two diamonds into the bottom-left blob and the third between the other
          two, then press Play: the first two split one blob while the third straddles two, and k-means stops there for good. Press <b>Run from 10 random inits</b> to see how far apart the
          final <M>J</M> values of different starts can be.
        </p>
        <p>
          <strong>k-means++</strong> makes bad starts much rarer. Pick the first centroid uniformly from the data. Then, for each point, let <M>{'D(\\vx_i)'}</M> be its distance to the nearest
          centroid chosen so far, and pick the next centroid at random with
        </p>
        <MB>{'P(\\text{pick } \\vx_i) = \\frac{D(\\vx_i)^2}{\\sum_{l=1}^{n} D(\\vx_l)^2}'}</MB>
        <p>
          Points far from every existing centroid are the likely picks, so the starting centroids spread out across the groups. Arthur and Vassilvitskii (2007) proved that the expected{' '}
          <M>J</M> straight after this seeding is within a factor <M>{'8(\\ln k + 2)'}</M> of the best possible. It is still random, so in practice you also run several starts and keep the
          lowest <M>J</M>.
        </p>
        <p>
          Some failures are not about the start at all. On <b>Elongated</b> with <M>k = 2</M>, the two true strips have <M>{'J \\approx 167'}</M>, while cutting the plane into left and right halves
          gives <M>{'J \\approx 67'}</M>. k-means correctly finds the lower <M>J</M>; the objective itself is wrong for long, thin clusters.
        </p>
        <Deeper title="Choosing k: the elbow">
          <p>
            The best achievable <M>J</M> can only fall as <M>k</M> grows: put one extra centroid exactly on any point and keep the rest, and that point's term drops to 0 while no other term
            rises. At <M>k = n</M>, <M>J = 0</M>. So “lowest <M>J</M>” always picks the largest <M>k</M>. Look instead for the <em>elbow</em>, where an extra centroid stops buying much:
          </p>
          <ElbowFigure no="2" />
          <p>
            The drops are large up to <M>k = 4</M> and small after it, matching the four blobs. Real data often has no sharp elbow; silhouette scores, or the likelihood of a Gaussian
            mixture on held-out data, are common alternatives.
          </p>
        </Deeper>
        <Deeper title="k-means as the hard limit of a Gaussian mixture">
          <p>
            A Gaussian mixture says each point was drawn from one of <M>k</M> bell-shaped clusters. Give them equal weights and the same round shape (variance <M>{'\\sigma^2'}</M> in every
            direction). The EM algorithm (expectation-maximization) then alternates a soft assign step and a weighted update step:
          </p>
          <MB>{'r_{ij} = \\frac{e^{-\\|\\vx_i - \\boldsymbol\\mu_j\\|^2 / 2\\sigma^2}}{\\sum_{l=1}^{k} e^{-\\|\\vx_i - \\boldsymbol\\mu_l\\|^2 / 2\\sigma^2}}, \\qquad \\boldsymbol\\mu_j = \\frac{\\sum_i r_{ij}\\,\\vx_i}{\\sum_i r_{ij}}'}</MB>
          <p>
            <M>{'r_{ij}'}</M> is the responsibility: the probability that point <M>i</M> came from cluster <M>j</M>. Divide top and bottom by the nearest centroid's term. Every other term
            becomes <M>{'e^{-(d_l^2 - d_{\\min}^2)/2\\sigma^2}'}</M>, where <M>{'d_l^2 - d_{\\min}^2 > 0'}</M>, so as <M>{'\\sigma \\to 0'}</M> it goes to 0. The nearest centroid gets{' '}
            <M>{'r_{ij} = 1'}</M> and the rest get 0: that is the assign step. With 0/1 weights the weighted mean is the plain mean: the update step. k-means is EM with infinitely sharp,
            identical, round clusters, which is exactly why it struggles with stretched or unequal ones.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Vector quantization.</strong> Replace each vector by the index of its nearest centroid: a codebook of <M>k</M> entries. Product quantization in vector databases runs
            k-means on chunks of each embedding to compress it many times over.
          </p>
          <p>
            <strong>Image colour compression.</strong> Each pixel is a point in RGB space. With <M>k = 16</M>, k-means finds 16 representative colours; storing a 4-bit index per pixel plus
            the palette shrinks a 24-bit image about sixfold.
          </p>
          <p>
            <strong>Clustering embeddings.</strong> Group documents or images by topic. Normalize embeddings to unit length first: then <M>{'\\|\\vu - \\vv\\|^2 = 2 - 2\\cos\\theta'}</M>,
            so nearest in distance means most similar in cosine.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Initializing Gaussian mixtures.</strong> EM for a Gaussian mixture also gets stuck in local optima, so it is usually started from a k-means solution (scikit-learn's
            default).
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Clustering unscaled features.</strong> With income in dollars and age in years, distance is almost entirely income. Standardize each feature (subtract its mean, divide
              by its standard deviation) first.
            </>,
            <>
              <strong>Assuming any cluster shape works.</strong> The boundary between two centroids is the straight line halfway between them, so k-means favours round clusters of similar
              size. It slices elongated clusters and hands the edge of a wide cluster to a tight neighbour.
            </>,
            <>
              <strong>Trusting a single run.</strong> The answer depends on the start. Run many starts (with k-means++) and keep the lowest <M>J</M>.
            </>,
            <>
              <strong>Choosing k by inertia alone.</strong> The best achievable <M>J</M> never rises as <M>k</M> grows, and it reaches 0 at <M>k = n</M>. Use the elbow, a silhouette score, or what the clusters are
              for.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="km-assign"
          prompt={<>Points on a line: <M>{'0, 2, 10'}</M>. Centroids <M>{'\\ca{\\mu_1} = 1'}</M> and <M>{'\\cb{\\mu_2} = 7'}</M>. After the assign step, what is <M>J</M>?</>}
          answer={11}
          tol={0}
          hint="0 and 2 are nearest μ₁ = 1, each at distance 1. 10 is nearest μ₂ = 7, at distance 3. Square each distance and add."
          solution={<M>{'J = 1^2 + 1^2 + 3^2 = 11'}</M>}
        />
        <NumQ
          id="km-update"
          prompt={<>Continue from the previous question: apply the update step. What is <M>J</M> now?</>}
          answer={2}
          tol={0}
          hint="μ₁ becomes the mean of {0, 2}; μ₂ becomes the mean of {10}. Then recompute the squared distances."
          solution={<><M>{'\\mu_1 = 1,\\ \\mu_2 = 10'}</M>, so <M>{'J = 1 + 1 + 0 = 2'}</M>. It fell from 11, as the update step guarantees.</>}
        />
        <MCQ
          id="km-conv"
          prompt="Which statement about k-means is true?"
          choices={[
            { t: 'It always finds the clustering with the lowest possible J', why: 'It only reaches a point where neither step helps. Run from 10 random inits to see different starts end at different J.' },
            { t: 'J never increases, and it stops after finitely many steps, possibly at a local optimum', ok: true, why: 'Each step minimizes J over labels or centroids, any label change lowers J strictly, and there are finitely many labellings. Nothing guarantees the global minimum.' },
            { t: 'It can cycle forever between two clusterings', why: 'Every label change lowers J strictly, so a clustering can never repeat.' },
            { t: 'It only converges with k-means++ initialization', why: 'The convergence argument works from any start. k-means++ improves where it ends up, not whether it stops.' },
          ]}
        />
        <MCQ
          id="km-long"
          prompt="On Elongated data with k = 2, even the best of many runs cuts the two strips into left and right halves. Why?"
          choices={[
            { t: 'Every initialization was unlucky', why: 'Some starts do end at the true strips. But that clustering has J ≈ 167, far above the left/right split at J ≈ 67, so keeping the lowest J throws it away.' },
            { t: 'The left/right split has the lower J', ok: true, why: 'J rewards compact, round groups. Long, thin clusters need a method that models shape, such as a Gaussian mixture with full covariances.' },
            { t: 'k-means did not converge', why: 'It converges on any data; the figure shows Converged. It converges to the wrong answer for this shape.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        k-means gives every point one hard label. A Gaussian mixture says “70% cluster A, 30% cluster B” instead, and those probabilities come from Bayes’ theorem.
      </Callout>
    </>
  )
}
