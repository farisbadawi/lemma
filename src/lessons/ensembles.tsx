import { useMemo, useState } from 'react'
import { accuracy, avgVariance, bootstrap, forestVote, growForest, leaves, makeData, multiplicity, pOutOfBag, testGrid, varianceStudy, vote, waveBoundary } from '../math/ensembles'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath, pathOf, type Dom } from '../ui/Plot'
import { contours, segPath } from '../ui/contour'
import { M, MB, fmt, tex } from '../ui/Tex'

const pct = (v: number) => `${fmt(v * 100, 1)}%`
const resetBtn = (onClick: () => void) => (
  <button className="btn ghost" onClick={onClick}>
    <Icon name="reset" size={13} /> Reset
  </button>
)

/* ---------- Figure: one bootstrap sample, drawn ball by ball ---------- */
const drawOf = (n: number, k: number) => bootstrap(n, mulberry32(k * 7919 + n))

export function BootstrapFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('ensembles-boot', { n: 10, draws: 1 })
  const n = st.n
  const sample = useMemo(() => drawOf(n, st.draws), [n, st.draws])
  const mult = multiplicity(sample, n)
  const sorted = [...sample].sort((a, b) => a - b)
  const oob = mult.filter((c) => c === 0).length
  const avgOob = useMemo(() => {
    let s = 0
    for (let k = 1; k <= st.draws; k++) s += multiplicity(drawOf(n, k), n).filter((c) => c === 0).length / n
    return s / st.draws
  }, [n, st.draws])
  const W = 640
  const sp = (W - 60) / n
  const r = Math.min(15, sp * 0.36)
  const X = (i: number) => 30 + (i + 0.5) * sp
  const top = 56
  const bot = 186
  return (
    <Figure
      no={no}
      title="A bootstrap sample: n draws with replacement"
      actions={resetBtn(reset)}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`P(\\text{left out}) = \\Big(1-\\tfrac{1}{\\ca{${n}}}\\Big)^{\\ca{${n}}} = \\cd{${fmt(pOutOfBag(n), 3)}}`, true) }} />
          <Slider label="n\text{ (points)}" value={n} min={4} max={20} step={1} digits={0} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, n: Math.round(v) }))} />
          <Readout
            rows={[
              ['Distinct points drawn', `${n - oob} of ${n}`],
              ['Left out, this draw', pct(oob / n)],
              [`Left out, average of ${st.draws} draw${st.draws > 1 ? 's' : ''}`, pct(avgOob)],
              ['Theory', pct(pOutOfBag(n))],
            ]}
          />
          <div className="hint">
            <span className="c-b">Blue</span>: drawn once. <span className="c-e">Violet</span>: drawn two or more times. Hollow grey: never drawn, so this tree never sees it (its{' '}
            <em>out-of-bag</em> points).
          </div>
        </>
      }
      foot={
        <>
          <button className="btn" onClick={() => set((s) => ({ ...s, draws: s.draws + 1 }))}>
            <Icon name="shuffle" size={13} /> Draw again
          </button>
          <button className="btn ghost" onClick={() => set((s) => ({ ...s, draws: s.draws + 50 }))}>
            <Icon name="plus" size={13} /> Draw 50 times
          </button>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} 230`} width="100%" role="img" aria-label={`Original ${n} points above, the bootstrap sample of ${n} draws below`}>
        <text x={30} y={18} style={{ font: '12px var(--sans)', fill: 'var(--ink-2)' }}>
          Original data: {n} points
        </text>
        <text x={30} y={224} style={{ font: '12px var(--sans)', fill: 'var(--ink-2)' }}>
          Bootstrap sample: {n} draws, sorted (repeats allowed)
        </text>
        {sorted.map((i, j) => (
          <line key={'l' + j} x1={X(i)} y1={top + r} x2={X(j)} y2={bot - r} stroke={mult[i] > 1 ? 'var(--ce)' : 'var(--cb)'} strokeOpacity={0.45} />
        ))}
        {mult.map((c, i) => (
          <g key={'t' + i}>
            <circle cx={X(i)} cy={top} r={r} fill={c === 0 ? 'none' : c > 1 ? 'var(--ce)' : 'var(--cb)'} stroke={c === 0 ? 'var(--ink-4)' : 'none'} strokeDasharray={c === 0 ? '3 3' : undefined} strokeWidth={1.5} />
            <text x={X(i)} y={top + 4} textAnchor="middle" style={{ font: '600 11px var(--mono)', fill: c === 0 ? 'var(--ink-3)' : 'var(--sheet)' }}>
              {i + 1}
            </text>
            <text x={X(i)} y={top - r - 6} textAnchor="middle" style={{ font: '11px var(--mono)', fill: c === 0 ? 'var(--ink-3)' : c > 1 ? 'var(--ce)' : 'var(--ink-2)' }}>
              {c === 0 ? 'out' : `×${c}`}
            </text>
          </g>
        ))}
        {sorted.map((i, j) => (
          <g key={'b' + j}>
            <circle cx={X(j)} cy={bot} r={r} fill={mult[i] > 1 ? 'var(--ce)' : 'var(--cb)'} />
            <text x={X(j)} y={bot + 4} textAnchor="middle" style={{ font: '600 11px var(--mono)', fill: 'var(--sheet)' }}>
              {i + 1}
            </text>
          </g>
        ))}
      </svg>
    </Figure>
  )
}

/* ---------- Main figure: many trees, their boundaries, and the averaged vote ---------- */
const DOM: Dom = [-3, 3, -2.2, 2.2]

export function ForestFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('ensembles-forest', { B: 10, depth: 6, rf: false, pick: 1, seed: 3, all: true, truth: false, probe: [0.6, 0.9] })
  const train = useMemo(() => makeData(60, st.seed), [st.seed])
  const test = useMemo(() => makeData(400, st.seed + 96), [st.seed])
  const forest = useMemo(() => growForest(train, 50, st.depth, st.rf ? 1 : 2, st.seed * 13 + 1), [train, st.depth, st.rf, st.seed])
  const treeSegs = useMemo(() => forest.trees.map((t) => contours((x, y) => vote(t, x, y), DOM, [0.5], 110)[0].segs), [forest])
  const singles = useMemo(() => forest.trees.map((t) => accuracy((x, y) => vote(t, x, y), test)), [forest, test])
  const B = st.B
  const accF = useMemo(() => accuracy((x, y) => forestVote(forest.trees, x, y, B), test), [forest, test, B])
  const forestSegs = useMemo(() => contours((x, y) => forestVote(forest.trees, x, y, B), DOM, [0.5], 110)[0].segs, [forest, B])
  const pick = Math.min(st.pick, B) - 1
  const mult = multiplicity(forest.boots[pick], train.length)
  const meanSingle = singles.slice(0, B).reduce((a, b) => a + b, 0) / B
  const [px, py] = st.probe
  const k = forest.trees.slice(0, B).reduce((a, t) => a + vote(t, px, py), 0)
  const [playing, setPlaying] = useState(false)
  const grow = () => {
    if (st.B >= 50) return setPlaying(false)
    set((s) => ({ ...s, B: Math.min(50, s.B + 1) }))
  }
  useLoop(grow, playing, 4)
  return (
    <Figure
      no={no}
      title="A forest: every tree's boundary, and their averaged vote"
      actions={resetBtn(() => (setPlaying(false), reset()))}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\cd{\\hat p(\\ce{\\vx})} = \\frac{1}{\\ca{${B}}}\\sum_{b=1}^{\\ca{${B}}} h_b(\\ce{\\vx}) = \\frac{${fmt(k, k % 1 ? 1 : 0)}}{${B}} = \\cd{${fmt(k / B)}}`, true) }} />
          <Slider label="B\text{ (trees)}" value={B} min={1} max={50} step={1} digits={0} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, B: Math.round(v) }))} />
          <Slider label="\text{max depth}" value={st.depth} min={1} max={8} step={1} digits={0} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, depth: Math.round(v) }))} />
          <Slider label="b\text{ (highlighted tree)}" value={pick + 1} min={1} max={Math.max(2, B)} step={1} digits={0} onChange={(v) => set((s) => ({ ...s, pick: Math.min(B, Math.round(v)) }))} />
          <Toggle checked={st.rf} onChange={(rf) => set((s) => ({ ...s, rf }))}>
            Random feature subsets
          </Toggle>
          <Readout
            rows={[
              [<span className="c-d">Forest test accuracy</span>, pct(accF)],
              [`Tree ${pick + 1} test accuracy`, pct(singles[pick])],
              ['Average single tree', pct(meanSingle)],
              [`Tree ${pick + 1}: leaves, distinct points`, `${leaves(forest.trees[pick])}, ${mult.filter((c) => c > 0).length} of 60`],
            ]}
          />
          <div className="hint">
            Bold line: tree {pick + 1}. Point size shows how often its bootstrap drew each point; hollow points are its out-of-bag points. The <span className="c-d">green</span> line is the
            forest's boundary, where half the trees vote each way. Drag the <span className="c-e">violet diamond</span> to read the vote anywhere.
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(p) => (p && st.B >= 50 && set((s) => ({ ...s, B: 1 })), setPlaying(p))} onStep={grow} onReset={() => (setPlaying(false), set((s) => ({ ...s, B: 1, pick: 1 })))} counter={`B = ${B}`} stepLabel="Add a tree" />
          <Toggle checked={st.all} onChange={(all) => set((s) => ({ ...s, all }))}>
            Every tree's boundary
          </Toggle>
          <Toggle checked={st.truth} onChange={(truth) => set((s) => ({ ...s, truth }))}>
            True boundary
          </Toggle>
          <button className="btn ghost" onClick={() => set((s) => ({ ...s, seed: s.seed + 1 }))}>
            <Icon name="shuffle" size={13} /> New data
          </button>
        </>
      }
    >
      <Plot
        dom={DOM}
        equal
        maxH={460}
        label="Training points with the forest's vote shaded and each tree's boundary drawn faintly"
        xlabel="x₁"
        ylabel="x₂"
        heat={{ key: `${st.seed}-${st.depth}-${st.rf}-${B}`, f: (x, y) => forestVote(forest.trees, x, y, B), colors: ['--cb', '--ca', '--paper'], alpha: 0.34 }}
      >
        {(s) => (
          <>
            {st.all && treeSegs.slice(0, B).map((sg, b) => (b === pick ? null : <path key={b} d={segPath(s, sg)} stroke="var(--ink)" strokeOpacity={Math.max(0.1, 0.5 / Math.sqrt(B))} strokeWidth={1} fill="none" />))}
            {st.truth && <path d={fnPath(s, waveBoundary)} stroke="var(--ink-2)" strokeDasharray="6 5" strokeWidth={1.5} fill="none" />}
            {B > 1 && <path d={segPath(s, forestSegs)} stroke="var(--cd)" strokeWidth={3} fill="none" strokeLinecap="round" />}
            <path d={segPath(s, treeSegs[pick])} stroke="var(--ink)" strokeWidth={2.2} fill="none" strokeLinecap="round" />
            {train.map((q, i) => {
              const c = q.label ? 'var(--ca)' : 'var(--cb)'
              const rr = mult[i] ? 2.5 + 2 * mult[i] : 4
              return (
                <g key={i}>
                  {q.label ? (
                    <circle cx={s.x(q.x)} cy={s.y(q.y)} r={rr} fill={mult[i] ? c : 'none'} stroke={c} strokeWidth={1.5} />
                  ) : (
                    <rect x={s.x(q.x) - rr} y={s.y(q.y) - rr} width={2 * rr} height={2 * rr} fill={mult[i] ? c : 'none'} stroke={c} strokeWidth={1.5} />
                  )}
                  {mult[i] > 1 && (
                    <text x={s.x(q.x) + rr + 2} y={s.y(q.y) - rr} style={{ font: '10px var(--mono)', fill: 'var(--ink-2)' }}>
                      ×{mult[i]}
                    </text>
                  )}
                </g>
              )
            })}
            <Handle s={s} x={px} y={py} color="var(--ce)" shape="diamond" r={6} label="Probe point" onMove={(x, y) => set((o) => ({ ...o, probe: [+x.toFixed(2), +y.toFixed(2)] }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure: variance of the averaged vote against the number of trees ---------- */
export function VarianceFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('ensembles-var', { depth: 6, rf: false, B: 10 })
  const grid = useMemo(() => testGrid(14), [])
  const run = (mtry: 1 | 2) => varianceStudy({ R: 16, B: 50, n: 60, depth: st.depth, mtry, seed: 3, test: grid })
  const cur = useMemo(() => run(st.rf ? 1 : 2), [st.depth, st.rf, grid]) // eslint-disable-line react-hooks/exhaustive-deps
  const other = useMemo(() => run(st.rf ? 2 : 1), [st.depth, st.rf, grid]) // eslint-disable-line react-hooks/exhaustive-deps
  const { sigma2, rho, curve } = cur
  const B = st.B
  const pred = avgVariance(sigma2, rho, B)
  const ymax = Math.max(curve[0], other.curve[0], sigma2, other.sigma2) * 1.12
  const fpts = (s2: number, r: number) => Array.from({ length: 197 }, (_, i) => [1 + i / 4, avgVariance(s2, r, 1 + i / 4)])
  return (
    <Figure
      no={no}
      title="Variance of the forest's vote as trees are added"
      actions={resetBtn(reset)}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}V(\\ca{${B}}) &= \\ce{${fmt(rho)}}\\cdot ${fmt(sigma2, 3)} + \\frac{(1-\\ce{${fmt(rho)}})\\cdot ${fmt(sigma2, 3)}}{\\ca{${B}}}\\\\ &= \\cd{${fmt(pred, 4)}}\\end{aligned}`, true) }} />
          <Slider label="B\text{ (trees)}" value={B} min={1} max={50} step={1} digits={0} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, B: Math.round(v) }))} />
          <Slider label="\text{max depth}" value={st.depth} min={1} max={8} step={1} digits={0} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, depth: Math.round(v) }))} />
          <Seg value={st.rf ? 'rf' : 'bag'} label="Split rule" options={[{ v: 'bag', l: 'Bagging' }, { v: 'rf', l: 'Random forest' }]} onChange={(v) => set((s) => ({ ...s, rf: v === 'rf' }))} />
          <Readout
            rows={[
              [<M>{'\\sigma^2\\text{ (one tree)}'}</M>, fmt(sigma2, 4)],
              [<Key c="ce">{'\\rho\\text{ (tree correlation)}'}</Key>, fmt(rho, 3)],
              [<M>{'\\text{floor }\\rho\\sigma^2'}</M>, fmt(rho * sigma2, 4)],
              [<span className="c-b">Measured at B = {B}</span>, fmt(curve[B - 1], 4)],
              [`ρ with ${st.rf ? 'bagging' : 'random forest'}`, fmt(other.rho, 3)],
            ]}
          />
          <div className="hint">
            Each <span className="c-b">blue dot</span> is measured: 16 forests trained on 16 fresh datasets, and the spread of their votes at 196 fixed points. The{' '}
            <span className="c-d">green curve</span> is the formula. The grey dashed curve is the other split rule, for comparison.
          </div>
        </>
      }
    >
      <Plot dom={[0, 51, 0, ymax]} aspect={1.7} maxH={380} label="Variance of the averaged vote against the number of trees" xlabel="B (trees)" ylabel="variance of the vote">
        {(s) => (
          <>
            <path d={pathOf(s, fpts(other.sigma2, other.rho))} stroke="var(--ink-3)" strokeDasharray="5 5" strokeWidth={1.5} fill="none" />
            <line x1={s.x(0)} x2={s.x(51)} y1={s.y(rho * sigma2)} y2={s.y(rho * sigma2)} stroke="var(--ce)" strokeDasharray="4 4" />
            <text x={s.x(50)} y={s.y(rho * sigma2) - 6} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ce)' }}>
              floor ρσ²
            </text>
            <path d={pathOf(s, fpts(sigma2, rho))} stroke="var(--cd)" strokeWidth={2.2} fill="none" />
            <line x1={s.x(B)} x2={s.x(B)} y1={s.y(0)} y2={s.y(ymax)} stroke="var(--ca)" strokeOpacity={0.5} />
            {curve.map((v, i) => (
              <circle key={i} cx={s.x(i + 1)} cy={s.y(v)} r={i + 1 === B ? 5.5 : 3} fill="var(--cb)" stroke={i + 1 === B ? 'var(--sheet)' : 'none'} strokeWidth={2} />
            ))}
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <ForestFigure />
    <VarianceFigure />
  </>
)

export default function Ensembles() {
  return (
    <>
      <Question>A deep decision tree changes completely when a few training points change. How can averaging many of these unreliable trees produce one reliable model?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A deep decision tree keeps splitting until its regions are pure, so it memorizes noise: it <Term t="overfit">overfits</Term>. Statisticians call this <em>high variance</em>: retrain on a
          slightly different sample and the predictions jump around. Its <em>bias</em> (systematic error) is low, because a deep tree can follow almost any shape.
        </p>
        <p>
          Averaging is the classic cure for jumpy estimates. Ask 50 people to guess a weight and their errors partly cancel. The snag: we have one dataset, not 50. The trick, called the{' '}
          <em>bootstrap</em>, is to fake new datasets by drawing <M>n</M> points from our <M>n</M> points <em>with replacement</em>. Some points get drawn twice, some not at all.
        </p>
        <BootstrapFigure no="1" />
        <p>
          <strong>Bagging</strong> (bootstrap aggregating) trains one tree per bootstrap sample and lets them vote. Each tree overfits its own sample in its own way, so their mistakes land in
          different places, and the vote smooths them out.
        </p>
      </Section>

      <Predict
        prompt="In Figure 2, press Reset on the play bar (one tree), note the test accuracy, then press Play to grow the forest one tree at a time up to 50. What happens?"
        answer={1}
        options={['The boundary gets more jagged and accuracy drops', 'The boundary smooths out and accuracy rises, then levels off', 'Nothing: every tree learns the same thing']}
        reveal="Each faint staircase is one tree fitted to its own bootstrap sample. Their wiggles disagree, so the averaged boundary (green) smooths toward the true wave and test accuracy climbs several points before flattening. Individual additions can still lower test accuracy."
      />
      <ForestFigure no="2" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          The training set is <M>{'D = \\{(\\cb{\\vx_i}, \\cb{y_i})\\}_{i=1}^{n}'}</M>: <M>n</M> inputs <M>{'\\vx_i'}</M> with labels <M>{'y_i \\in \\{0, 1\\}'}</M>. For{' '}
          <M>{'b = 1, \\dots, \\ca{B}'}</M> we draw a bootstrap sample <M>{'D_b'}</M> (n draws with replacement) and grow a tree <M>{'h_b'}</M> on it. A tree's output{' '}
          <M>{'h_b(\\vx)'}</M> is its vote, 0 or 1. The forest averages the votes:
        </p>
        <MB>{'\\cd{\\hat p(\\vx)} = \\frac{1}{\\ca{B}}\\sum_{b=1}^{\\ca{B}} h_b(\\vx), \\qquad \\text{predict class 1 if } \\cd{\\hat p(\\vx)} > \\tfrac12'}</MB>
        <p>
          In words: the forest's score at <M>{'\\vx'}</M> is the fraction of trees voting class 1, and the prediction is the majority. That fraction is the shading in Figure 2. For regression,
          the trees output numbers and the forest outputs their mean.
        </p>
        <p>How much of the data does each tree see? A single point is missed by one draw with probability <M>{'1 - 1/n'}</M>, and the draws are independent:</p>
        <Steps
          rows={[
            ['P(\\text{one draw misses point } i) = 1 - \\tfrac1n', 'Each draw picks one of the n points, all equally likely.'],
            ['P(\\text{all } n \\text{ draws miss it}) = \\big(1 - \\tfrac1n\\big)^n', 'Independent events: multiply their probabilities.'],
            ['\\big(1 - \\tfrac1n\\big)^n \\to e^{-1} \\approx 0.368', 'A standard limit as n grows (it is one way to define e). Already 0.349 at n = 10.'],
            ['\\text{distinct points seen} \\approx 1 - 0.368 = 63.2\\%', 'So each tree trains on about two thirds of the data, with some points repeated, and the other third is its out-of-bag set.'],
          ]}
        />
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <ol style={{ marginTop: 0 }}>
            <li>
              Bootstrap with <M>{'n = 10'}</M>: a point is left out with probability <M>{'0.9^{10} = 0.349'}</M>, so a typical sample has about <M>{'10(1 - 0.349) \\approx 6.5'}</M> distinct
              points. Set <M>n = 10</M> in Figure 1 and press <em>Draw 50 times</em>: the average left-out rate settles near 34.9%.
            </li>
            <li>
              A probe point where 7 of <M>{'B = 10'}</M> trees vote class 1 gets <M>{'\\hat p = 7/10 = 0.7'}</M>, so the forest predicts class 1. Drag the violet diamond in Figure 2 to a spot
              near the boundary and read the same fraction from the live equation.
            </li>
            <li>
              Suppose one tree's vote has variance <M>{'\\sigma^2 = 0.1'}</M> and two trees correlate with <M>{'\\rho = 0.25'}</M> (roughly what Figure 3 measures for deep bagged trees). The
              formula derived below gives <M>{'V(1) = 0.1'}</M>, <M>{'V(10) = 0.025 + 0.075/10 = 0.0325'}</M>, and never less than <M>{'\\rho\\sigma^2 = 0.025'}</M>.
            </li>
          </ol>
        </Worked>
      </Section>

      <Section id="why" no="§4" title="Why averaging works, and where it stops">
        <p>
          Fix a point <M>{'\\vx'}</M>. Over the randomness of the data and the bootstrap, each tree's vote varies with variance <M>{'\\sigma^2'}</M> (the typical squared distance from its
          average). Two trees in the same forest are not independent: they were grown from the same original data, so they tend to err together. Their <em>covariance</em> (how much two
          quantities move together) is <M>{'\\ce{\\rho}\\sigma^2'}</M>, where the correlation <M>{'\\ce{\\rho}'}</M> runs from 0 (unrelated) to 1 (identical).
        </p>
        <Steps
          rows={[
            ['\\mathrm{Var}\\Big(\\frac1B\\sum_b h_b\\Big) = \\frac{1}{B^2}\\,\\mathrm{Var}\\Big(\\sum_b h_b\\Big)', 'A constant factor comes out of a variance squared.'],
            ["= \\frac{1}{B^2}\\Big(\\sum_b \\mathrm{Var}(h_b) + \\sum_{b \\ne b'} \\mathrm{Cov}(h_b, h_{b'})\\Big)", 'The variance of a sum is every variance plus every covariance between two different terms.'],
            ['= \\frac{1}{B^2}\\Big(B\\sigma^2 + B(B-1)\\,\\rho\\sigma^2\\Big)', 'B variances of σ² each, and B(B − 1) ordered pairs of different trees, each with covariance ρσ².'],
            ['= \\ce{\\rho}\\sigma^2 + \\frac{(1-\\ce{\\rho})\\,\\sigma^2}{\\ca{B}}', 'Divide by B² and regroup: σ²/B + ρσ² − ρσ²/B.'],
          ]}
        />
        <p>
          Read it aloud: the variance of the forest is a floor, <M>{'\\rho\\sigma^2'}</M>, that no number of trees removes, plus a part that shrinks like <M>{'1/B'}</M>. More trees push you
          toward the floor; only less correlated trees lower the floor itself. Averaging leaves bias alone: a forest of shallow, underfitting trees stays underfit.
        </p>
        <VarianceFigure no="3" />
        <h3>Random feature subsets</h3>
        <p>
          If one feature is very strong, every bagged tree splits on it first, the trees look alike, and <M>{'\\rho'}</M> stays high. A <strong>random forest</strong> adds a second source of
          randomness: at every split, a tree may only search a random subset of <M>m</M> of the <M>p</M> features (a common default for classification is <M>{'m \\approx \\sqrt p'}</M>).
          Here <M>p = 2</M>, so each split gets one feature chosen by a coin flip.
        </p>
        <p>
          Each tree gets slightly worse, so <M>{'\\sigma^2'}</M> rises a little, but the trees disagree more and <M>{'\\rho'}</M> drops further. Switch Figure 3 to <em>Random forest</em>:{' '}
          <M>{'\\rho'}</M> falls from about 0.27 to about 0.18 and the floor drops with it.
        </p>
        <Deeper title="Out-of-bag error: a free test set">
          <p>
            Every training point is out of bag for about 37% of the trees. Predict each point using only those trees and compare with its label: the resulting <em>out-of-bag error</em>{' '}
            estimates test error without holding any data back, much like cross-validation but at no extra training cost.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Random forests are a strong default for tabular data.</strong> In scikit-learn, <code>RandomForestClassifier(n_estimators=…, max_features='sqrt')</code> sets <M>B</M> and{' '}
            <M>m</M>; the trees are grown deep and the averaging controls their variance.
          </p>
          <p>
            <strong>Bagging works for any unstable learner.</strong> Averaging several neural networks trained from different random starts (a deep ensemble) is the same idea, and it also gives
            better uncertainty estimates.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Trees can be trained in parallel.</strong> They never look at each other, unlike boosting, where each tree depends on the previous ones.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Fearing that more trees overfit.</strong> Adding trees only moves the variance down the curve toward its floor. Past a point it stops helping, but it does not hurt. Depth,
              not <M>B</M>, controls how much each tree overfits.
            </>,
            <>
              <strong>Bagging a model that is too simple.</strong> At max depth 1 in Figure 2 the forest barely beats one tree: a vote of single cuts still cannot follow the wave. Averaging removes variance, not bias.
            </>,
            <>
              <strong>Thinking each tree sees all the data, or a clean subset.</strong> A bootstrap sample has the full size <M>n</M>, about 63% of the distinct points, and repeats.
            </>,
            <>
              <strong>Expecting variance to reach zero.</strong> The trees share one dataset, so they are correlated and <M>{'\\rho\\sigma^2'}</M> remains however large <M>B</M> gets.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="oob5"
          prompt={<>A dataset has <M>n = 5</M> points. What is the probability that a given point is left out of one bootstrap sample? Give three decimals.</>}
          answer={0.32768}
          tol={0.003}
          hint="Each of the 5 draws misses it with probability 4/5. All five must miss."
          solution={<M>{'(4/5)^5 = 0.328'}</M>}
        />
        <NumQ
          id="var20"
          prompt={<>Trees with <M>{'\\sigma^2 = 0.1'}</M> and <M>{'\\rho = 0.25'}</M>. What is the variance of a forest of <M>B = 20</M> trees? Give four decimals.</>}
          answer={0.02875}
          tol={0.01}
          hint="Floor ρσ² plus (1 − ρ)σ²/B."
          solution={<M>{'0.25\\cdot0.1 + 0.75\\cdot0.1/20 = 0.025 + 0.00375 = 0.02875'}</M>}
        />
        <MCQ
          id="whyrf"
          prompt="Why does a random forest restrict each split to a random subset of features?"
          choices={[
            { t: 'To make each tree more accurate', why: 'Each tree usually gets slightly less accurate, since it cannot always use the best feature.' },
            { t: 'To make the trees less correlated, lowering the floor ρσ²', ok: true, why: 'More B shrinks only the (1 − ρ)σ²/B part. Decorrelating the trees lowers ρ, which lowers the part that extra trees cannot remove.' },
            { t: 'To train faster, with no effect on accuracy', why: 'It does speed up each split, but the main point is decorrelation, which does change accuracy.' },
            { t: 'To reduce the bias of each tree', why: 'Restricting the features can only raise each tree’s bias a little; the gain is in variance.' },
          ]}
        />
        <MCQ
          id="whichbag"
          prompt="Which model gains the most from bagging?"
          choices={[
            { t: 'A depth-1 tree (a stump)', why: 'A stump is held back mostly by bias: one cut is too simple for most data. Averaging steadies it but leaves that bias in place.' },
            { t: 'Ordinary least-squares linear regression', why: 'A linear fit is stable; the average of bagged linear fits is close to the original fit.' },
            { t: 'A fully grown decision tree', ok: true, why: 'Deep trees have low bias and high variance, exactly the error that averaging removes.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Bagging grows trees independently and averages away their variance. Boosting grows them one after another, each fitted to the errors the previous trees left, which attacks bias instead.
      </Callout>
    </>
  )
}
