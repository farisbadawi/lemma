import { useMemo, useState } from 'react'
import { WORLDS, bestActions, evaluatePolicy, greedy, isActive, isTerminal, outcomes, parseWorld, qValues, valueIteration, viSweep, zerosV, type Cell, type World, type WorldId } from '../math/rl'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Chart, GridView } from '../ui/rlgrid'
import { M, MB, fmt, fmtPlain, tex } from '../ui/Tex'

const DIR = ['\\uparrow', '\\rightarrow', '\\downarrow', '\\leftarrow']
const GLYPH = ['↑', '→', '↓', '←']
const CYCLE: Cell[] = ['empty', 'wall', 'goal', 'pit']
const cellsOf = (id: WorldId) => {
  const W = parseWorld(WORLDS[id].rows)
  return { cells: W.cells, start: W.start }
}
const mkWorld = (cells: Cell[], start: number, slip: number, stepR = -0.04): World => ({ w: 6, h: 4, cells, start, slip, stepR, goalR: 1, pitR: -1 })
const worldSeg = (v: WorldId, on: (w: WorldId) => void) => <Seg value={v} label="World" options={(Object.keys(WORLDS) as WorldId[]).map((k) => ({ v: k, l: WORLDS[k].l }))} onChange={on} />

/** The four one-step lookaheads Q(s,a) as bars; the winner (the max) is red. */
function QBars({ q }: { q: number[] }) {
  const g = useGlide(q, 1e-4, 300)
  const best = bestActions(q, 1e-6)
  const m = Math.max(0.1, ...q.map(Math.abs))
  const W = 260
  const x0 = 34 + (W - 90) / 2
  const sx = (v: number) => x0 + (v / m) * ((W - 90) / 2)
  return (
    <svg viewBox={`0 0 ${W} 104`} width="100%" role="img" aria-label="Q values of the four actions">
      <line x1={x0} x2={x0} y1={2} y2={100} stroke="var(--rule)" />
      {g.map((v, a) => (
        <g key={a}>
          <text x={8} y={18 + a * 25} style={{ font: '13px var(--sans)', fill: best.includes(a) ? 'var(--ca)' : 'var(--ink-3)' }}>
            {GLYPH[a]}
          </text>
          <rect x={Math.min(x0, sx(v))} y={6 + a * 25} width={Math.abs(sx(v) - x0)} height={16} rx={2} fill={best.includes(a) ? 'var(--ca)' : 'var(--ink-4)'} opacity={best.includes(a) ? 0.9 : 0.55} />
          <text x={W - 4} y={18 + a * 25} textAnchor="end" style={{ font: '500 11.5px var(--mono)', fill: best.includes(a) ? 'var(--ca)' : 'var(--ink-3)' }}>
            {fmtPlain(v, 3)}
          </text>
        </g>
      ))}
    </svg>
  )
}

function backupTex(W: World, V: number[], s: number, g: number, k: number) {
  const q = qValues(W, V, s, g)
  const a = bestActions(q, 1e-6)[0]
  const terms = outcomes(W, s, a)
    .map((o, i) => `${i ? '+' : ''}\\cb{${fmt(o.p)}}(\\cb{${fmt(o.r)}}+\\ce{${fmt(g)}}\\cdot\\cd{${fmt(isTerminal(W, o.s2) ? 0 : V[o.s2])}})`)
    .join('')
  return `\\begin{aligned}V_{${k + 1}}(s) &= \\max_{\\ca{a}} Q_{${k}}(s,\\ca{a}) = Q_{${k}}(s, \\ca{${DIR[a]}})\\\\ &= ${terms}\\\\ &= \\cd{\\mathbf{${fmt(q[a], 3)}}}\\end{aligned}`
}

/* ---------------- Figure 1: value iteration ---------------- */
type VIS = { world: WorldId; cells: Cell[]; start: number; gamma: number; slip: number; mode: 'inspect' | 'edit'; pin: number }
const VIDEF: VIS = { world: 'classic', ...cellsOf('classic'), gamma: 0.9, slip: 0.2, mode: 'inspect', pin: 4 }

export function ValueIterationFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<VIS>('value-iter', VIDEF)
  const W = mkWorld(st.cells, st.start, st.slip)
  const sig = JSON.stringify([st.cells, st.gamma, st.slip])
  const fresh = { sig, V: zerosV(W), hist: [] as number[] }
  const [run0, setRun] = useState(fresh)
  const run = run0.sig === sig ? run0 : fresh
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(3)
  const [hover, setHover] = useState<number | null>(null)
  const k = run.hist.length
  const delta = k ? run.hist[k - 1] : NaN
  const done = k > 0 && delta < 1e-6
  const step = () =>
    setRun((r0) => {
      const r = r0.sig === sig ? r0 : fresh
      if (r.hist.length && r.hist[r.hist.length - 1] < 1e-6) return (setPlaying(false), r)
      const nx = viSweep(W, r.V, st.gamma)
      return { sig, V: nx.V, hist: [...r.hist, nx.delta] }
    })
  useLoop(step, playing, speed)
  const toEnd = () => {
    setPlaying(false)
    let r = run
    for (let i = 0; i < 2000 && !(r.hist.length && r.hist[r.hist.length - 1] < 1e-6); i++) {
      const nx = viSweep(W, r.V, st.gamma)
      r = { sig, V: nx.V, hist: [...r.hist, nx.delta] }
    }
    setRun(r)
  }
  const act = (s: number | null): s is number => s !== null && s >= 0 && s < W.cells.length && isActive(W, s)
  const focus = act(hover) ? hover : act(st.pin) ? st.pin : null
  const arrows = k ? W.cells.map((_, s) => (isActive(W, s) ? bestActions(qValues(W, run.V, s, st.gamma), 1e-6) : null)) : undefined
  const fa = focus !== null ? bestActions(qValues(W, run.V, focus, st.gamma), 1e-6)[0] : 0
  const lg = (d: number) => Math.log10(Math.max(d, 1e-9))
  const top = k ? Math.max(0.3, lg(run.hist[0]) + 0.3) : 0.3
  return (
    <Figure
      no={no}
      title="Value iteration, one sweep at a time"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setPlaying(false))}>
          <Icon name="reset" size={13} /> Defaults
        </button>
      }
      side={
        <>
          {focus !== null ? (
            <>
              <div className="hint">
                Backup for the outlined cell. Each bar is one arrow’s lookahead <M>{'Q_k(s,a)'}</M>; the new value is the largest, in red.
              </div>
              <QBars q={qValues(W, run.V, focus, st.gamma)} />
              <div className="live" dangerouslySetInnerHTML={{ __html: tex(backupTex(W, run.V, focus, st.gamma, k), true) }} />
            </>
          ) : (
            <div className="hint">Hover a cell to see its Bellman optimality backup.</div>
          )}
          <Slider label="\gamma\ \text{(discount factor)}" hint="How much a reward one step later is worth, compared with one now." value={st.gamma} min={0.1} max={0.99} step={0.01} color="var(--ce)" onChange={(gamma) => (setPlaying(false), set((q) => ({ ...q, gamma })))} />
          <Slider label="\text{slip}" value={st.slip} min={0} max={0.6} step={0.05} color="var(--cb)" onChange={(slip) => (setPlaying(false), set((q) => ({ ...q, slip })))} />
          <Readout
            rows={[
              [<>Sweep <M>k</M></>, k],
              [<>Largest change <M>{'\\Delta_k'}</M></>, k ? fmt(delta, 4) : '…'],
              [<Key c="cd">{'V_k(\\text{start})'}</Key>, fmt(run.V[W.start], 3)],
            ]}
          />
          {k > 0 && (
            <Chart
              series={[
                { pts: run.hist.map((d, i) => [i + 1, lg(d)]), color: 'var(--ink-2)', dots: true },
                { pts: [1, Math.max(10, k)].map((x) => [x, lg(run.hist[0]) + (x - 1) * Math.log10(st.gamma)]), color: 'var(--ce)', dash: '4 4', width: 1.2, label: 'γᵏ' },
              ]}
              dom={[1, Math.max(10, k), -6.3, top]}
              label="Largest change per sweep, on a log scale"
              xlabel="sweep"
              ylabel="log₁₀ Δ"
              maxH={140}
            />
          )}
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={step} stepLabel="Sweep" onReset={() => (setPlaying(false), setRun(fresh))} speed={speed} onSpeed={setSpeed} counter={done ? <span className="badge ok">Converged</span> : `sweep ${k}`} />
          <button className="btn" onClick={toEnd} disabled={done}>
            Run to convergence
          </button>
          {worldSeg(st.world, (w) => (setPlaying(false), set((q) => ({ ...q, world: w, ...cellsOf(w) }))))}
          <Seg value={st.mode} label="Click mode" options={[{ v: 'inspect', l: 'Pin cell' }, { v: 'edit', l: 'Edit cells' }]} onChange={(mode) => set((q) => ({ ...q, mode }))} />
        </>
      }
    >
      <GridView
        W={W}
        V={run.V}
        arrows={arrows}
        focus={focus}
        links={focus !== null && k ? outcomes(W, focus, fa).map((o) => ({ s2: o.s2, p: o.p })) : undefined}
        onHover={setHover}
        onCell={(s) => (st.mode === 'edit' ? s !== st.start && (setPlaying(false), set((q) => ({ ...q, cells: q.cells.map((c, i) => (i === s ? CYCLE[(CYCLE.indexOf(c) + 1) % 4] : c)) }))) : set((q) => ({ ...q, pin: s })))}
        label="Value iteration on the gridworld: values and greedy arrows"
      />
    </Figure>
  )
}

/* ---------------- Figure 2: policy iteration ---------------- */
type PIS = { pi: number[]; V: number[] | null; phase: 'eval' | 'improve'; iter: number; changed: number[]; vs: number[]; sweeps: number; stable: boolean }
const W2 = mkWorld(cellsOf('classic').cells, cellsOf('classic').start, 0.2)
const G2 = 0.9
const piStart = (pi: number[]): PIS => ({ pi, V: null, phase: 'eval', iter: 0, changed: [], vs: [], sweeps: 0, stable: false })

export function PolicyIterationFigure({ no }: { no?: string }) {
  const [st, setSt] = useState<PIS>(() => piStart(W2.cells.map(() => 3)))
  const [seed, setSeed] = useState(1)
  const [playing, setPlaying] = useState(false)
  const evaluate = (s: PIS): PIS => {
    const r = evaluatePolicy(W2, s.pi, G2, 1e-9)
    return { ...s, V: r.V, sweeps: r.iters, phase: 'improve', changed: [], vs: [...s.vs, r.V[W2.start]] }
  }
  const improve = (s: PIS): PIS => {
    if (!s.V) return s
    const next = greedy(W2, s.V, G2, s.pi)
    const changed = next.map((a, i) => (isActive(W2, i) && a !== s.pi[i] ? i : -1)).filter((i) => i >= 0)
    return { ...s, pi: next, changed, phase: 'eval', iter: s.iter + 1, stable: changed.length === 0 }
  }
  const step = () => setSt((s) => (s.stable ? (setPlaying(false), s) : s.phase === 'eval' ? evaluate(s) : improve(s)))
  useLoop(step, playing, 1.2)
  const marks = Object.fromEntries(st.changed.map((i) => [i, 'var(--ce)']))
  return (
    <Figure
      no={no}
      title="Policy iteration: evaluate, then improve"
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(st.phase === 'eval' ? "\\text{Evaluate: solve } \\cd{V_\\pi(s)} = \\textstyle\\sum_{s'} \\cb{P}\\,[\\cb{R} + \\ce{\\gamma}\\cd{V_\\pi(s')}]" : '\\text{Improve: } \\ca{\\pi(s)} \\leftarrow \\arg\\max_{a}\\; Q_\\pi(s, a)', true) }} />
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className={st.phase === 'eval' ? 'btn primary' : 'btn'} disabled={playing || st.stable} onClick={() => setSt(evaluate)}>
              Evaluate
            </button>
            <button className={st.phase === 'improve' ? 'btn primary' : 'btn'} disabled={playing || !st.V || st.phase !== 'improve'} onClick={() => setSt(improve)}>
              Improve
            </button>
          </div>
          <Readout
            rows={[
              ['Improvements made', st.iter],
              ['Arrows changed last time', st.iter ? st.changed.length : '…'],
              ['Sweeps inside last evaluation', st.V ? st.sweeps : '…'],
              [<Key c="cd">{'V_\\pi(\\text{start})'}</Key>, st.V ? fmt(st.V[W2.start], 3) : '…'],
            ]}
          />
          {st.vs.length > 0 && (
            <Chart
              series={[{ pts: st.vs.map((v, i) => [i + 1, v]), color: 'var(--cd)', dots: true, width: 1.8 }]}
              dom={[1, Math.max(4, st.vs.length), Math.min(-0.5, ...st.vs) - 0.05, 0.4]}
              label="Value of the start cell after each evaluation"
              xlabel="evaluation"
              ylabel="V(start)"
              maxH={130}
            />
          )}
          <div className="hint">
            {st.stable
              ? 'Improvement changed nothing, so no arrow can do better against these values: the policy is optimal.'
              : st.phase === 'eval'
                ? 'Next: compute the exact values of the current arrows.'
                : 'Next: point every arrow at its best one-step lookahead. Changed arrows get a violet outline.'}
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onReset={() => (setPlaying(false), setSt(piStart(W2.cells.map(() => 3))))} counter={st.stable ? <span className="badge ok">Stable: optimal</span> : `${st.phase === 'eval' ? 'evaluate' : 'improve'} next`} />
          <button
            className="btn ghost"
            onClick={() => {
              const r = mulberry32(seed + 100)
              setSeed((k) => k + 1)
              setPlaying(false)
              setSt(piStart(W2.cells.map(() => Math.floor(r() * 4))))
            }}
          >
            <Icon name="shuffle" size={13} /> Random start policy
          </button>
          <span>Classic world, γ = 0.9, slip 0.2. Starts with every arrow pointing left.</span>
        </>
      }
    >
      <GridView W={W2} V={st.V ?? undefined} arrows={st.pi.map((a) => [a])} marks={marks} label="Policy iteration: current arrows and their values" />
    </Figure>
  )
}

/* ---------------- Figure 3: effect of γ and the step reward ---------------- */
const PRESETS = [
  { l: 'Short-sighted', gamma: 0.3, stepR: -0.04 },
  { l: 'Far-sighted', gamma: 0.99, stepR: -0.04 },
  { l: 'Costly floor', gamma: 0.9, stepR: -0.6 },
  { l: 'Pleasant floor', gamma: 0.9, stepR: 0.2 },
]
const GRID_G = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99]

export function GammaFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('value-iter-gamma', { world: 'classic' as WorldId, gamma: 0.9, stepR: -0.04 })
  const base = cellsOf(st.world)
  const W = mkWorld(base.cells, base.start, 0.2, st.stepR)
  const vi = useMemo(() => valueIteration(W, st.gamma, 1e-6, 3000), [st.world, st.gamma, st.stepR]) // eslint-disable-line react-hooks/exhaustive-deps
  const curve = useMemo(() => GRID_G.map((g) => [g, valueIteration(W, g, 1e-6, 3000).sweeps]), [st.world, st.stepR]) // eslint-disable-line react-hooks/exhaustive-deps
  const arrows = W.cells.map((_, s) => (isActive(W, s) ? bestActions(qValues(W, vi.V, s, st.gamma), 1e-6) : null))
  const vmax = Math.max(1, ...vi.V.map(Math.abs))
  return (
    <Figure
      no={no}
      title="How the discount and the step reward shape the best policy"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\gamma\ \text{(discount factor)}" value={st.gamma} min={0.1} max={0.99} step={0.01} color="var(--ce)" onChange={(gamma) => set((q) => ({ ...q, gamma }))} />
          <Slider label="\text{step reward}" value={st.stepR} min={-0.8} max={0.3} step={0.01} color="var(--cb)" onChange={(stepR) => set((q) => ({ ...q, stepR }))} />
          <Readout
            rows={[
              [<>Horizon <M>{'1/(1-\\gamma)'}</M></>, `${fmt(1 / (1 - st.gamma), 1)} steps`],
              ['Sweeps to converge', vi.sweeps],
              [<Key c="cd">{'V^*(\\text{start})'}</Key>, fmt(vi.V[W.start], 3)],
            ]}
          />
          <Chart series={[{ pts: curve, color: 'var(--ink-2)', width: 1.6 }]} dom={[0.1, 1, 0, Math.max(...curve.map((p) => p[1])) * 1.1]} label="Sweeps needed against gamma" xlabel="γ" ylabel="sweeps" maxH={130}>
            {(s) => <circle cx={s.x(st.gamma)} cy={s.y(vi.sweeps)} r={4.5} fill="var(--ce)" stroke="var(--sheet)" strokeWidth={1.5} />}
          </Chart>
          <div className="hint">Each sweep shrinks the error by a factor γ, so sweeps grow like 1/(1 − γ) as γ approaches 1.</div>
        </>
      }
      foot={
        <>
          <Seg value="" label="Presets" options={PRESETS.map((p) => ({ v: p.l, l: p.l }))} onChange={(l) => set((q) => ({ ...q, ...PRESETS.find((p) => p.l === l)! }))} />
          {worldSeg(st.world, (w) => set((q) => ({ ...q, world: w })))}
        </>
      }
    >
      <GridView W={W} V={vi.V} vmax={vmax} arrows={arrows} label="Optimal values and arrows for the chosen discount and step reward" />
    </Figure>
  )
}

export const Lab = () => (
  <>
    <ValueIterationFigure />
    <PolicyIterationFigure />
    <GammaFigure />
  </>
)

export default function ValueIter() {
  return (
    <>
      <Question>
        The classic gridworld has 18 tiles where the robot must choose and 4 arrows per tile, so about 69 billion policies. If you know exactly how the world works, how do you find the best one without
        trying them all?
      </Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          In the lesson on Markov decision processes the arrows were fixed and each tile’s value was an <em>average</em> over where its one arrow might land. To find the best behaviour, let every tile ask a
          sharper question: <em>which of my four arrows gives the best one-step lookahead?</em> Then keep the best answer as the tile’s new value.
        </p>
        <p>
          Start with every value at 0 and repeat that question for all tiles at once. After one sweep only the tiles touching the goal know about it. After two sweeps, their
          neighbours know. Good news spreads outward from the goal one ring per sweep, like a ripple, until nothing changes.
        </p>
      </Section>

      <Predict
        prompt={<>All values start at 0. Press Sweep once. Which tiles turn green (positive)?</>}
        answer={0}
        why="One sweep looks only one step ahead. So only tiles that can reach the goal in one move see its reward. The others still see zeros and the small cost of a step."
        options={['Only the tiles next to the goal', 'Every tile on the best route', 'All tiles equally']}
        reveal="Then keep pressing Sweep and watch the green front advance one tile per sweep."
      />
      <ValueIterationFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Write <M>{'Q(s, \\ca{a})'}</M> for the value of taking action <M>{'\\ca{a}'}</M> in state <M>s</M> and then behaving well. It is the one-step lookahead you saw as a bar:
        </p>
        <MB>{"Q(s, \\ca{a}) = \\sum_{s'} \\cb{P(s' \\mid s, \\ca{a})}\\,\\big[\\cb{R(s')} + \\ce{\\gamma}\\,\\cd{V(s')}\\big]"}</MB>
        <p>
          The best possible values <M>{'\\cd{V^*}'}</M> satisfy the <strong>Bellman optimality equation</strong>: the value of a state is its best lookahead.
        </p>
        <MB>{"\\cd{V^*(s)} = \\max_{\\ca{a}} \\sum_{s'} \\cb{P(s' \\mid s, \\ca{a})}\\,\\big[\\cb{R(s')} + \\ce{\\gamma}\\,\\cd{V^*(s')}\\big]"}</MB>
        <p>
          Compared with that lesson’s equation, the fixed action <M>{'\\pi(s)'}</M> became <M>{'\\max_a'}</M>: “take whichever arrow is best”. <strong>Value iteration</strong> turns
          the equation into an update, applied to every state each sweep (<M>k</M> counts sweeps):
        </p>
        <MB>{"\\cd{V_{k+1}(s)} \\leftarrow \\max_{\\ca{a}} \\sum_{s'} \\cb{P(s' \\mid s, \\ca{a})}\\,\\big[\\cb{R(s')} + \\ce{\\gamma}\\,\\cd{V_k(s')}\\big]"}</MB>
        <p>
          Once values settle, the best policy is to point each arrow at the largest lookahead, <M>{'\\ca{\\pi^*(s)} = \\arg\\max_a Q(s,a)'}</M> (“arg max” means the action that wins, not
          its score). The red arrows in Figure 1 are exactly this, recomputed after every sweep.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>Defaults of Figure 1: Classic world, γ = 0.9, slip 0.2, step reward −0.04. Hover the tile left of the goal.</p>
          <ol>
            <li>
              Sweep 1, arrow →: 0.8 lands on the goal (+1, then 0), 0.1 bumps the top edge, 0.1 slides down:{' '}
              <M>{'0.8(1) + 0.1(-0.04) + 0.1(-0.04) = 0.792'}</M>.
            </li>
            <li>
              Arrow ↑: 0.8 bumps the edge, 0.1 slides left, 0.1 slides right onto the goal: <M>{'0.8(-0.04) + 0.1(-0.04) + 0.1(1) = 0.064'}</M>. Arrow ← scores{' '}
              <M>{'-0.04'}</M>. The max is 0.792, so <M>{'V_1 = 0.792'}</M>.
            </li>
            <li>
              Sweep 2, the next tile left, arrow →. After sweep 1 it had <M>{'V_1 = -0.04'}</M> (no arrow reaches the goal in one move). Now:{' '}
              <M>{'0.8(-0.04 + 0.9\\cdot0.792) + 0.2(-0.04 + 0.9\\cdot(-0.04)) = 0.523'}</M>, because both slips bump into something and stay put.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Press Sweep once, read the bars for the first tile, press again and hover the second.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why value iteration always converges">
        <p>
          The chart in Figure 1 falls at every sweep on a log scale: the largest change is multiplied by a factor that varies from sweep to sweep but is never more than <M>{'\\gamma'}</M>. Call the
          update <M>T</M>, so <M>{'V_{k+1} = T V_k'}</M>, and measure the gap between two value tables by their largest difference,{' '}
          <M>{'\\|U - V\\|_\\infty = \\max_s |U(s) - V(s)|'}</M>.
        </p>
        <Steps
          rows={[
            ['|\\max_a f(a) - \\max_a g(a)| \\le \\max_a |f(a) - g(a)|', 'Two lists of numbers: their maxima differ by no more than their biggest gap.'],
            ["|TU(s) - TV(s)| \\le \\max_a \\sum_{s'} P(s'\\mid s,a)\\,\\gamma\\,|U(s') - V(s')|", 'Apply that with f, g the lookaheads of U and V. The rewards are identical and cancel.'],
            ['\\le \\gamma\\,\\|U - V\\|_\\infty', 'Each |U(s′) − V(s′)| is at most the largest gap, and the probabilities add up to 1.'],
            ['\\|TU - TV\\|_\\infty \\le \\gamma\\,\\|U - V\\|_\\infty', 'True for every s, so for the worst s. T pulls any two tables closer by a factor γ (a “contraction”).'],
            ['\\|V_k - V^*\\|_\\infty \\le \\gamma^k\\,\\|V_0 - V^*\\|_\\infty', 'Take U = V_k and V = V* (which T leaves unchanged) and repeat k times.'],
          ]}
        />
        <p>
          With <M>{'\\gamma = 0.9'}</M>, each sweep removes at least 10% of the error; with <M>{'\\gamma = 0.99'}</M> only 1%, which is why far-sighted agents need many more sweeps.
        </p>
      </Section>

      <Section id="pi" no="§5" title="Policy iteration">
        <p>
          Value iteration takes a tiny step on the values each sweep. <strong>Policy iteration</strong> takes big steps on the policy instead. It alternates two moves: <em>evaluate</em>{' '}
          the current arrows exactly (with the Bellman expectation equation), then <em>improve</em> by pointing each arrow at its best lookahead under those values. When improving
          changes nothing, the values satisfy the optimality equation, so the policy is optimal.
        </p>
        <PolicyIterationFigure no="2" />
        <Deeper title="Why improving never makes things worse">
          <p>
            Let <M>{"\\pi'"}</M> be the improved policy. By construction, in every state <M>{"Q_\\pi(s, \\pi'(s)) \\ge Q_\\pi(s, \\pi(s)) = V_\\pi(s)"}</M>: taking the new action once and
            then following the old policy is at least as good as the old policy. Apply the same argument at the next state, and the next, and the gain only accumulates, so{' '}
            <M>{"V_{\\pi'}(s) \\ge V_\\pi(s)"}</M> everywhere. The chart in Figure 2 never goes down. With finitely many policies and no repeats, the process must stop, typically after a
            handful of rounds.
          </p>
        </Deeper>
      </Section>

      <Section id="gamma" no="§6" title="What γ and the rewards decide">
        <p>
          The best policy is only best for the rewards and discount you chose. Small <M>{'\\gamma'}</M> makes the agent short-sighted: distant goals barely register. A harsh step cost
          can make jumping into the pit the best move, because ending the pain early beats a long walk. A step reward that is positive and large enough makes the agent avoid finishing at all: at <M>{'\\gamma = 0.9'}</M>, walking forever beats the goal's +1 once each step pays more than 0.1.
        </p>
        <GammaFigure no="3" />
      </Section>

      <Section id="ml" no="§7" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Planning with a known model.</strong> Inventory control, routing and robot motion planning often have known or estimated transition probabilities; value and policy
            iteration solve them directly.
          </p>
          <p>
            <strong>Model-based reinforcement learning.</strong> Agents such as MuZero learn a model of the world and then plan with Bellman-style backups inside that model.
          </p>
          <p style={{ margin: 0 }}>
            <strong>The seed of Q-learning.</strong> The optimality backup, “reward plus discounted best next value”, is the same target that Q-learning and deep Q-networks chase from
            samples when the probabilities are unknown.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§8" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading <M>{'V_k'}</M> as the true values.</strong> After <M>k</M> sweeps each tile only accounts for the next <M>k</M> moves. Far tiles stay wrong until the ripple
              reaches them.
            </>,
            <>
              <strong>Waiting for values to converge to get the policy.</strong> The greedy arrows often stop changing long before <M>{'\\Delta'}</M> is tiny. The policy can be optimal
              while the numbers are still settling.
            </>,
            <>
              <strong>Forgetting that both methods need the model.</strong> Every backup uses <M>{"P(s'\\mid s,a)"}</M> and <M>R</M>. Without them you must learn from experience (next
              lesson).
            </>,
            <>
              <strong>Blaming the algorithm for odd behaviour.</strong> A suicidal or lazy optimal policy is the correct answer to the rewards you wrote down. Fix the rewards, not the
              solver.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§9" title="Check your understanding">
        <NumQ
          id="ripple"
          prompt={
            <>
              Slip 0, <M>{'\\gamma = 0.9'}</M>, step reward −0.04, all values start at 0. A tile is two moves from the goal along a straight line. What is its value after two sweeps?
            </>
          }
          answer={0.86}
          tol={0.002}
          hint="After sweep 1, its neighbour (one move from the goal) is worth 1. In sweep 2 the tile can step to that neighbour."
          solution={<M>{'V_2 = -0.04 + 0.9 \\cdot V_1(\\text{neighbour}) = -0.04 + 0.9\\cdot 1 = 0.86'}</M>}
        />
        <NumQ
          id="sweeps"
          prompt={
            <>
              The error shrinks by a factor <M>{'\\gamma = 0.9'}</M> per sweep. How many sweeps guarantee an initial error of 1 falls below 0.01?
            </>
          }
          answer={44}
          tol={0}
          hint="Solve 0.9^k < 0.01 by taking logarithms: k > log(0.01) / log(0.9)."
          solution={<M>{'k > \\frac{\\ln 0.01}{\\ln 0.9} = \\frac{-4.605}{-0.1054} \\approx 43.7, \\text{ so } 44 \\text{ sweeps}'}</M>}
        />
        <MCQ
          id="improve"
          prompt="What does one policy-improvement step guarantee?"
          choices={[
            { t: 'The new policy is at least as good as the old one in every state', ok: true, why: 'Each new action is at least as good as the old one under the old values, and that advantage compounds along the trajectory.' },
            { t: 'The new policy is optimal', why: 'Only when improvement changes nothing. Usually several rounds are needed; Figure 2 takes a few.' },
            { t: 'The values are now exact for the new policy', why: 'The values belong to the old policy. That is why the next step is another evaluation.' },
          ]}
        />
        <MCQ
          id="gammasweeps"
          prompt={
            <>
              You lower <M>{'\\gamma'}</M> from 0.99 to 0.5. What happens to the number of sweeps value iteration needs?
            </>
          }
          choices={[
            { t: 'It falls sharply', ok: true, why: 'Each sweep now removes at least half of the error instead of 1%, and the horizon 1/(1 − γ) drops from 100 to 2 steps.' },
            { t: 'It rises, because the agent must plan more carefully', why: 'Smaller γ means less of the future matters, so there is less to propagate.' },
            { t: 'It is unchanged; γ only affects the values', why: 'The contraction factor is γ itself, so it directly controls the speed.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Every backup here needed the map: the slip probability, where the pit is, what each tile pays. Q-learning drops that requirement and learns the same lookahead values from
        nothing but trial and error.
      </Callout>
    </>
  )
}
