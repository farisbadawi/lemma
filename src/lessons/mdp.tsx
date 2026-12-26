import { useMemo, useState } from 'react'
import { WORLDS, discountedReturn, evaluatePolicy, greedy, isActive, isTerminal, outcomes, parseWorld, rollout, valueIteration, type Cell, type World, type WorldId } from '../math/rl'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { Plot, pathOf } from '../ui/Plot'
import { Chart, GridView } from '../ui/rlgrid'
import { M, MB, fmt, tex } from '../ui/Tex'

/* ---------- state shared by both figures ---------- */
const POLICIES: Record<WorldId, string[]> = {
  classic: ['RRRRR.', 'U.U.U.', 'U.ULUL', 'ULUU.U'],
  cliff: ['RRRRRD', 'RRRRRD', 'RRRRRD', 'U.....'],
  maze: ['DL.RR.', 'D..U.U', 'RRRU.U', 'U.UURU'],
}
const polFrom = (rows: string[]) => rows.join('').split('').map((c) => Math.max(0, 'URDL'.indexOf(c)))
const cellsOf = (id: WorldId) => {
  const W = parseWorld(WORLDS[id].rows)
  return { cells: W.cells, start: W.start }
}
type S = { world: WorldId; cells: Cell[]; start: number; pi: number[]; gamma: number; slip: number; mode: 'arrows' | 'cells'; sel: number }
const DEF: S = { world: 'classic', ...cellsOf('classic'), pi: polFrom(POLICIES.classic), gamma: 0.9, slip: 0.2, mode: 'arrows', sel: 4 }
const CYCLE: Cell[] = ['empty', 'wall', 'goal', 'pit']
const DIR = ['\\uparrow', '\\rightarrow', '\\downarrow', '\\leftarrow']

function useMdp() {
  const [st, set, reset] = usePersistent<S>('mdp', DEF)
  const W: World = { w: 6, h: 4, cells: st.cells, start: st.start, slip: st.slip, stepR: -0.04, goalR: 1, pitR: -1 }
  const V = useMemo(() => evaluatePolicy(W, st.pi, st.gamma, 1e-9, 4000).V, [st.cells, st.pi, st.gamma, st.slip]) // eslint-disable-line react-hooks/exhaustive-deps
  return { st, set, reset, W, V }
}
type Mdp = ReturnType<typeof useMdp>

/** The Bellman expectation equation for one state, with every number filled in. */
function bellmanTex(W: World, V: number[], s: number, a: number, g: number) {
  const os = outcomes(W, s, a)
  const lines = os.map((o, i) => {
    const v = isTerminal(W, o.s2) ? 0 : V[o.s2]
    return `${i ? '&+' : 'V_\\pi(s) &='} \\cb{${fmt(o.p)}}\\,(\\cb{${fmt(o.r)}} + \\ce{${fmt(g)}}\\cdot\\cd{${fmt(v)}}) && ${DIR[o.dir]}\\,\\text{${o.slip ? 'slip' : 'intended'}}`
  })
  const total = os.reduce((t, o) => t + o.p * (o.r + g * (isTerminal(W, o.s2) ? 0 : V[o.s2])), 0)
  return `\\begin{aligned}${lines.join('\\\\')}\\\\ &= \\cd{\\mathbf{${fmt(total, 3)}}}\\end{aligned}`
}

export function PolicyFigure({ m, no }: { m: Mdp; no?: string }) {
  const { st, set, reset, W, V } = m
  const [hover, setHover] = useState<number | null>(null)
  const act = (s: number | null): s is number => s !== null && s >= 0 && s < W.cells.length && isActive(W, s)
  const focus = act(hover) ? hover : act(st.sel) ? st.sel : null
  const click = (s: number) => {
    if (st.mode === 'arrows') {
      if (!act(s)) return
      set((q) => ({ ...q, sel: s, pi: q.pi.map((a, i) => (i === s ? (a + 1) % 4 : a)) }))
    } else if (s !== st.start) set((q) => ({ ...q, cells: q.cells.map((c, i) => (i === s ? CYCLE[(CYCLE.indexOf(c) + 1) % 4] : c)) }))
  }
  const optimal = () => set((q) => ({ ...q, pi: greedy(W, valueIteration(W, q.gamma, 1e-9).V, q.gamma, q.pi) }))
  return (
    <Figure
      no={no}
      title="A hand-made policy and the values it earns"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.mode} label="Click mode" options={[{ v: 'arrows', l: 'Turn arrows' }, { v: 'cells', l: 'Edit cells' }]} onChange={(mode) => set((q) => ({ ...q, mode }))} />
          {focus !== null ? (
            <div className="live" dangerouslySetInnerHTML={{ __html: tex(bellmanTex(W, V, focus, st.pi[focus], st.gamma), true) }} />
          ) : (
            <div className="hint">Hover or click a cell to see its Bellman equation.</div>
          )}
          <Slider label="\gamma\ \text{(discount factor)}" hint="How much a reward one step later is worth, compared with one now." value={st.gamma} min={0} max={0.99} step={0.01} color="var(--ce)" onChange={(gamma) => set((q) => ({ ...q, gamma }))} />
          <Slider label="\text{slip}" value={st.slip} min={0} max={0.6} step={0.05} color="var(--cb)" onChange={(slip) => set((q) => ({ ...q, slip }))} />
          <Readout
            rows={[
              [<Key c="cd">{'V_\\pi(\\text{start})'}</Key>, fmt(V[W.start], 3)],
              ['Step reward', '−0.04'],
            ]}
          />
          <div className="hint">
            {st.mode === 'arrows' ? 'Click a cell to turn its arrow a quarter turn. ' : 'Click a cell to cycle empty, wall, goal, pit. '}
            Blue lines show where the chosen move can land; thicker means more likely.
          </div>
        </>
      }
      foot={
        <>
          <Seg value={st.world} label="World" options={(Object.keys(WORLDS) as WorldId[]).map((v) => ({ v, l: WORLDS[v].l }))} onChange={(w) => set((q) => ({ ...q, world: w, ...cellsOf(w), pi: polFrom(POLICIES[w]), sel: -1 }))} />
          <button className="btn" onClick={optimal}>
            Load the best policy
          </button>
          <span>Green cells are worth something; grey cells cost you.</span>
        </>
      }
    >
      <GridView
        W={W}
        V={V}
        arrows={st.pi.map((a) => [a])}
        focus={focus}
        links={focus !== null ? outcomes(W, focus, st.pi[focus]).map((o) => ({ s2: o.s2, p: o.p })) : undefined}
        onCell={click}
        onHover={setHover}
        label="Gridworld with policy arrows and a value heatmap"
      />
    </Figure>
  )
}

/** Each reward at face value (outline) and after discounting by γ^t (solid), under the γ^t envelope. */
function DiscountBars({ rs, g }: { rs: number[]; g: number }) {
  const T = Math.max(rs.length, 6)
  return (
    <Plot dom={[-0.7, T - 0.3, -1.15, 1.15]} aspect={2.6} maxH={190} label="Rewards at face value and after discounting" xlabel="step t" ylabel="reward">
      {(s) => {
        const bw = Math.max(2, (s.x(1) - s.x(0)) * 0.62)
        const env = Array.from({ length: 121 }, (_, i) => (i / 120) * (T - 0.3))
        return (
          <>
            <path d={pathOf(s, env.map((t) => [t, Math.pow(g, t)]))} fill="none" stroke="var(--ce)" strokeDasharray="4 4" strokeWidth={1.2} />
            <path d={pathOf(s, env.map((t) => [t, -Math.pow(g, t)]))} fill="none" stroke="var(--ce)" strokeDasharray="4 4" strokeWidth={1.2} />
            <text x={s.x(T - 0.3) - 4} y={s.y(Math.pow(g, T - 0.3)) - 6} textAnchor="end" style={{ fill: 'var(--ce)' }}>
              γᵗ
            </text>
            {rs.map((r, t) => {
              const d = Math.pow(g, t) * r
              return (
                <g key={t}>
                  <rect x={s.x(t) - bw / 2} y={s.y(Math.max(0, r))} width={bw} height={Math.abs(s.y(r) - s.y(0))} fill="none" stroke="var(--cb)" strokeOpacity={0.45} strokeDasharray="2 2" />
                  <rect x={s.x(t) - bw / 2} y={s.y(Math.max(0, d))} width={bw} height={Math.max(1, Math.abs(s.y(d) - s.y(0)))} fill="var(--cb)" rx={1} />
                </g>
              )
            })}
            {rs.length > 0 && Math.abs(rs[rs.length - 1]) > 0.5 && (
              <text x={s.x(rs.length - 1)} y={s.y(Math.pow(g, rs.length - 1) * rs[rs.length - 1]) + (rs[rs.length - 1] > 0 ? -6 : 14)} textAnchor="middle" style={{ fill: 'var(--cb)', fontWeight: 600 }}>
                {fmt(Math.pow(g, rs.length - 1) * rs[rs.length - 1], 2).replace('-', '−')}
              </text>
            )}
          </>
        )
      }}
    </Plot>
  )
}

export function ReturnFigure({ m, no }: { m: Mdp; no?: string }) {
  const { st, W, V } = m
  const [seed, setSeed] = useState(1)
  const [many, setMany] = useState(false)
  const run = useMemo(() => rollout(W, st.pi, mulberry32(seed), 60), [seed, st.cells, st.pi, st.slip]) // eslint-disable-line react-hooks/exhaustive-deps
  const rs = run.steps.map((x) => x.r)
  const endCell = run.steps.length ? W.cells[run.steps[run.steps.length - 1].s2] : 'empty'
  const G = discountedReturn(rs, st.gamma)
  const mc = useMemo(() => {
    if (!many) return null
    let sum = 0
    const pts: number[][] = []
    for (let i = 1; i <= 1000; i++) {
      sum += discountedReturn(rollout(W, st.pi, mulberry32(7919 * i), 300).steps.map((x) => x.r), st.gamma)
      if (i % 5 === 0 || i < 20) pts.push([i, sum / i])
    }
    return { pts, mean: sum / 1000 }
  }, [many, st.cells, st.pi, st.slip, st.gamma]) // eslint-disable-line react-hooks/exhaustive-deps
  const shown = rs.length <= 4 ? rs.map((_, t) => t) : [0, 1, rs.length - 1]
  const term = (t: number) => `${t ? '+' : ''}${t === 0 ? '' : `\\ce{${fmt(st.gamma)}}^{${t}}`}\\cb{(${fmt(rs[t])})}`
  const sum = rs.length ? shown.map((t, i) => (i === 2 && rs.length > 4 ? '+ \\dots ' : '') + term(t)).join(' ') : '0'
  const lo = mc ? Math.min(V[W.start], ...mc.pts.map((p) => p[1])) : 0
  const hi = mc ? Math.max(V[W.start], ...mc.pts.map((p) => p[1])) : 1
  const pad = Math.max(0.05, (hi - lo) * 0.25)
  return (
    <Figure
      no={no}
      title="One episode, its rewards, and its discounted return"
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`G = ${sum} = \\cd{\\mathbf{${fmt(G, 3)}}}`, true) }} />
          <Readout
            rows={[
              ['Moves taken', `${rs.length}${run.done ? '' : ' (cut off)'}`],
              ['Slips', run.steps.filter((x) => x.slip).length],
              ['Ended in', run.done ? endCell : 'no end'],
              [<Key c="cd" name="Discounted return">{'G'}</Key>, fmt(G, 3)],
              [<Key c="cd">{'V_\\pi(\\text{start})'}</Key>, fmt(V[W.start], 3)],
            ]}
          />
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className="btn primary" onClick={() => setSeed((k) => k + 1)}>
              <Icon name="shuffle" size={13} /> Sample an episode
            </button>
            <button className="btn" onClick={() => setMany(true)} disabled={many}>
              Average 1,000 episodes
            </button>
          </div>
          {mc && (
            <>
              <Chart
                series={[{ pts: mc.pts, color: 'var(--cb)', width: 1.6 }]}
                dom={[1, 1000, lo - pad, hi + pad]}
                hlines={[{ y: V[W.start], color: 'var(--cd)', label: 'V(start)' }]}
                label="Running average of the sampled returns"
                xlabel="episodes"
                maxH={130}
              />
              <div className="hint">
                The running average of <M>G</M> (blue) settles at <M>{'V_\\pi(\\text{start})'}</M> (green): {fmt(mc.mean, 3)} against {fmt(V[W.start], 3)}. A value is an average return.
              </div>
            </>
          )}
        </>
      }
      foot={<span>The episode follows the arrows of Figure {no ? '1' : 'above'}. Change γ, slip or the arrows there and sample again.</span>}
    >
      <GridView W={W} V={V} numbers={false} path={[W.start, ...run.steps.map((x) => x.s2)]} agent={run.steps.length ? run.steps[run.steps.length - 1].s2 : W.start} label="The sampled path drawn on the grid" maxW={520} />
      <div style={{ marginTop: 10 }}>
        <DiscountBars rs={rs} g={st.gamma} />
        <div className="hint" style={{ textAlign: 'center' }}>
          Dashed outline: each reward at face value. Solid bar: what it adds to <M>G</M> after shrinking by <M>{'\\gamma^t'}</M>.
        </div>
      </div>
    </Figure>
  )
}

export const Lab = () => {
  const m = useMdp()
  return (
    <>
      <PolicyFigure m={m} />
      <ReturnFigure m={m} />
    </>
  )
}

export default function MDP() {
  const m = useMdp()
  return (
    <>
      <Question>How do you tell a machine what “doing well” means when the payoff arrives many moves later, and the floor is slippery?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Picture a robot on a grid of tiles. Each turn it picks a direction (an <em>action</em>), and the world moves it to a new tile (a <em>state</em>) and pays it a number (a{' '}
          <em>reward</em>). Stepping onto the green goal pays +1 and ends the game; the dark pit pays −1 and also ends it. Every other move costs a little, −0.04, so dawdling is not free.
        </p>
        <p>
          The floor is slippery: with some probability the robot slides sideways instead of going where it aimed. So the robot cannot plan an exact route. It needs a{' '}
          <strong>policy</strong>, a rule that says which way to aim from each tile, and a way to score each tile: the average total reward it will collect from there on. That score is
          the tile’s <strong>value</strong>.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Find the tile just left of the pit. Its arrow points up, away from the pit. Raise <b>slip</b> from 0.2 to 0.5. What happens to that tile’s value?
          </>
        }
        answer={2}
        why="More slipping means a bigger chance of sliding into the pit, even though the arrow points away from it. The value is an average over everything that can happen, so it falls."
        options={['It goes up', 'It barely changes', 'It drops, maybe below zero']}
        reveal="Hover the tile: one of its blue outcome lines lands in the pit, and that line thickens as slip grows."
      />
      <PolicyFigure m={m} no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          A <strong>Markov decision process</strong> (MDP) is the bundle of ingredients you just played with. Each one gets a symbol:
        </p>
        <MB>{'(\\mathcal{S},\\ \\ca{\\mathcal{A}},\\ \\cb{P},\\ \\cb{R},\\ \\ce{\\gamma})'}</MB>
        <ul>
          <li>
            <M>{'\\mathcal{S}'}</M> is the set of states (the tiles) and <M>{'\\ca{\\mathcal{A}}'}</M> the actions (up, right, down, left).
          </li>
          <li>
            <M>{"\\cb{P(s' \\mid s, a)}"}</M> is the probability of landing in state <M>{"s'"}</M> after taking action <M>a</M> in state <M>s</M>. With slip 0.2: 0.8 for the aimed tile and 0.1
            for each sideways tile.
          </li>
          <li>
            <M>{"\\cb{R(s')}"}</M> is the reward for landing in <M>{"s'"}</M>, and <M>{'\\ce{\\gamma}'}</M> (gamma, between 0 and 1) is the <em>discount</em>: how much less a reward
            counts for each step it is delayed.
          </li>
        </ul>
        <p>
          “Markov” means the probabilities depend only on where you are now and what you do now, not on the path that got you here. A <strong>policy</strong>{' '}
          <M>{'\\ca{\\pi(s)}'}</M> picks the action in each state (the red arrows).
        </p>
        <p>An episode produces rewards <M>{'r_0, r_1, r_2, \\dots'}</M>, one per move. Their <strong>discounted return</strong> is</p>
        <MB>{'\\cd{G} = \\cb{r_0} + \\ce{\\gamma}\\,\\cb{r_1} + \\ce{\\gamma}^2\\cb{r_2} + \\dots = \\sum_{t \\ge 0} \\ce{\\gamma}^t\\,\\cb{r_t}'}</MB>
        <p>
          In words: add up the rewards, but shrink the one <M>t</M> moves away by <M>{'\\gamma^t'}</M>. With <M>{'\\gamma = 0.9'}</M> a reward 10 moves away counts for{' '}
          <M>{'0.9^{10} \\approx 0.35'}</M> of its face value. Figure 2 samples real episodes so you can watch the shrinking.
        </p>
      </Section>

      <Predict
        prompt={<>Sample several episodes in Figure 2. Will the return G be the same every time?</>}
        answer={1}
        options={['Yes, the policy is fixed', 'No, it varies from episode to episode']}
        reveal="Slips change the path, so G changes. Then press Average 1,000 episodes."
      />
      <ReturnFigure m={m} no="2" />

      <Section id="value" no="§3" title="Value and the Bellman equation">
        <p>
          Because <M>G</M> is random, we score a state by its <em>average</em>. The <strong>value</strong> of state <M>s</M> under policy <M>{'\\pi'}</M> is the expected return when you
          start in <M>s</M> and follow <M>{'\\pi'}</M>:
        </p>
        <MB>{'\\cd{V_\\pi(s)} = \\E\\big[\\,\\cd{G} \\;\\big|\\; \\text{start in } s,\\ \\text{follow } \\ca{\\pi}\\,\\big]'}</MB>
        <p>
          <M>{'\\E[\\cdot]'}</M> means “average over all the ways things could go”. The running average in Figure 2 is exactly this, estimated by brute force. There is a far cheaper way:
          values satisfy a one-step relation with their neighbours, the <strong>Bellman expectation equation</strong>.
        </p>
        <MB>{"\\cd{V_\\pi(s)} = \\sum_{s'} \\cb{P(s' \\mid s, \\ca{\\pi(s)})}\\,\\big[\\,\\cb{R(s')} + \\ce{\\gamma}\\,\\cd{V_\\pi(s')}\\,\\big]"}</MB>
        <p>
          Read it as: <em>the value here is the probability-weighted average, over where you might land, of the reward for landing there plus the discounted value of carrying on from
          there.</em> Terminal tiles have value 0 because nothing follows them. The side panel of Figure 1 writes this sum out for whichever tile you hover, and the blue lines on the
          grid are its terms.
        </p>
      </Section>

      <Section id="worked" no="§4" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Reset Figure 1 (Classic world, <M>{'\\gamma = 0.9'}</M>) and set slip to 0. The top row’s arrows all point right, so each move there is certain.
          </p>
          <ol>
            <li>
              Tile next to the goal: one move lands on the goal. <M>{'V = 1 + 0.9\\cdot 0 = 1'}</M>.
            </li>
            <li>
              One tile further left: <M>{'V = -0.04 + 0.9\\cdot 1 = 0.86'}</M>.
            </li>
            <li>
              Next: <M>{'V = -0.04 + 0.9\\cdot 0.86 = 0.734'}</M>. Each tile is worth a step cost plus 0.9 of its neighbour.
            </li>
            <li>
              Now set slip back to 0.2 and hover the tile next to the goal. Three terms appear: 0.8 of landing on the goal, 0.1 of bumping the top edge and staying put, 0.1 of sliding
              down. Its value falls below 1 because two of the three outcomes delay the prize.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Every number above is in the figure. Check them against the cells and the side panel.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§5" title="Where the Bellman equation comes from">
        <p>The whole equation rests on one observation: a return is the first reward plus the discounted return from the next state.</p>
        <Steps
          rows={[
            ['G_0 = r_0 + \\gamma r_1 + \\gamma^2 r_2 + \\dots', 'Definition of the return from step 0.'],
            ['G_0 = r_0 + \\gamma\\,(r_1 + \\gamma r_2 + \\dots) = r_0 + \\gamma\\,G_1', 'Factor γ out of every term after the first. What is left in brackets is the return from step 1.'],
            ["V_\\pi(s) = \\E[\\,r_0 + \\gamma G_1 \\mid s_0 = s\\,]", 'Take the average of both sides, starting from s.'],
            ["= \\sum_{s'} P(s' \\mid s, \\pi(s))\\,\\big[R(s') + \\gamma\\,\\E[G_1 \\mid s_1 = s']\\big]", 'Split the average by where the first move lands; each landing tile s′ has its own probability.'],
            ["= \\sum_{s'} P(s' \\mid s, \\pi(s))\\,\\big[R(s') + \\gamma\\,V_\\pi(s')\\big]", 'By the Markov property the future after s′ does not care how you got there, so that inner average is V(s′).'],
          ]}
        />
        <Deeper title="How the figure computes the values">
          <p>
            The Bellman equation is one linear equation per tile. The figure solves them all by repeating the right-hand side as an update: start every <M>V</M> at 0, replace each value by
            its weighted average of neighbours, and repeat until nothing changes. This is <em>iterative policy evaluation</em>. Each sweep shrinks the error by at least a factor{' '}
            <M>{'\\gamma'}</M>, so it always settles when <M>{'\\gamma < 1'}</M>.
          </p>
          <p>
            In matrix form, with <M>{'P_\\pi'}</M> the table of move probabilities under <M>{'\\pi'}</M> and <M>{'\\mathbf{r}_\\pi'}</M> the expected one-step rewards,{' '}
            <M>{'\\mathbf{v} = \\mathbf{r}_\\pi + \\gamma P_\\pi \\mathbf{v}'}</M>, so <M>{'\\mathbf{v} = (I - \\gamma P_\\pi)^{-1}\\mathbf{r}_\\pi'}</M>. For a few dozen states either
            method is instant.
          </p>
        </Deeper>
        <Deeper title="Why discount at all?">
          <p>
            Without discounting a policy that never ends (try pointing an arrow into a wall) would pile up an infinite cost, and values would not exist. With <M>{'\\gamma < 1'}</M> a reward
            of <M>r</M> every step forever sums to the finite <M>{'r/(1-\\gamma)'}</M>: a tile stuck bumping a wall in Figure 1 shows <M>{'-0.04/0.1 = -0.4'}</M>. You can also read{' '}
            <M>{'1-\\gamma'}</M> as the chance the game stops at each step, so <M>{'1/(1-\\gamma)'}</M> is roughly how many steps ahead the agent cares about.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Most reinforcement-learning problems are phrased as an MDP, or as an extension of one.</strong> Game-playing agents (states are board positions), robot controllers (states are joint angles and
            velocities) and recommendation systems (states are what the user has seen) all reduce to states, actions, rewards and a discount.
          </p>
          <p>
            <strong>Chat models are tuned this way.</strong> In reinforcement learning from human feedback, the policy is the language model, an action is the next token, and the reward
            is a learned score of how good the finished answer is.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Many agents learn values.</strong> The next two lessons are about computing or learning <M>{'V'}</M> (and its cousin <M>{'Q'}</M>) when the world is too big, or
            too unknown, to evaluate directly. The last lesson of the chapter learns the policy itself.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Confusing reward with value.</strong> A reward is the payment for one move. A value is the average discounted total of all future rewards from a state. A tile can pay
              −0.04 and still be worth +0.8.
            </>,
            <>
              <strong>Treating the arrow as the move.</strong> The policy chooses the action; the environment chooses the outcome. With slip the arrow is only the most likely direction.
            </>,
            <>
              <strong>Giving the goal a value of +1.</strong> The +1 is paid on the move <em>into</em> the goal. The goal’s own value is 0 because no rewards follow it. Counting both
              double-counts the prize.
            </>,
            <>
              <strong>Setting γ = 1 with a policy that can loop forever.</strong> The sum of step costs never stops, so the value is not a finite number.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="ret"
          prompt={
            <>
              An episode pays <M>{'-0.04, -0.04, +1'}</M> and then ends. With <M>{'\\gamma = 0.9'}</M>, what is its discounted return <M>G</M>?
            </>
          }
          answer={0.734}
          tol={0.002}
          hint="Multiply each reward by 0.9 raised to its step number (0, 1, 2), then add."
          solution={<M>{'-0.04 + 0.9(-0.04) + 0.81(1) = -0.04 - 0.036 + 0.81 = 0.734'}</M>}
        />
        <NumQ
          id="bell"
          prompt={
            <>
              A tile’s arrow points at the goal. With probability 0.8 it lands on the goal (reward +1); with 0.1 it bumps a wall and stays (value 0.70); with 0.1 it slides to a tile of
              value 0.50. Ordinary moves pay −0.04 and <M>{'\\gamma = 0.9'}</M>. What is the tile’s value?
            </>
          }
          answer={0.9}
          tol={0.002}
          hint="Each outcome contributes probability × (reward + 0.9 × value of where it lands). The goal itself has value 0."
          solution={<M>{'0.8(1 + 0) + 0.1(-0.04 + 0.63) + 0.1(-0.04 + 0.45) = 0.8 + 0.059 + 0.041 = 0.900'}</M>}
        />
        <MCQ
          id="g0"
          prompt={
            <>
              What does <M>{'\\gamma = 0'}</M> make the agent care about?
            </>
          }
          choices={[
            { t: 'Only the very next reward', ok: true, why: 'Every later reward is multiplied by 0^t = 0, so G = r₀. The agent is completely short-sighted.' },
            { t: 'All future rewards equally', why: 'That is γ = 1. With γ = 0 every term after the first vanishes.' },
            { t: 'Nothing: every value becomes 0', why: 'The first reward still counts in full: 0⁰ = 1. Values become the expected immediate reward.' },
          ]}
        />
        <MCQ
          id="markov"
          prompt="What does the Markov property say?"
          choices={[
            { t: 'The odds of the next state depend only on state and action', ok: true, why: 'That is what lets the Bellman equation replace the whole future after s′ by the single number V(s′).' },
            { t: 'The agent always moves where it aims', why: 'That would be a deterministic world. Markov worlds can be random, like the slippery grid.' },
            { t: 'Rewards never depend on the action', why: 'Rewards can depend on state, action and outcome. The property is about not needing the history.' },
            { t: 'The policy must be the same in every state', why: 'A policy can pick a different action in every state; the property concerns the environment, not the policy.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        You can now score any policy. But which policy is best? With four arrows on 18 tiles there are about 69 billion policies. Value iteration finds the best one by replacing the
        average over a fixed arrow with a maximum over all arrows.
      </Callout>
    </>
  )
}
