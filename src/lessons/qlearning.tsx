import { useMemo, useState } from 'react'
import { WORLDS, bestActions, isActive, parseWorld, qAgentStep, qInit, qValues, valueIteration, type QAgent, type Transition } from '../math/rl'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Chart, GridView } from '../ui/rlgrid'
import { M, MB, fmt, fmtPlain, tex } from '../ui/Tex'

const DIR = ['\\uparrow', '\\rightarrow', '\\downarrow', '\\leftarrow']
type WId = 'classic' | 'cliff'
type QS = { world: WId; alpha: number; eps: number; gamma: number; arrows: boolean }
const DEF: QS = { world: 'classic', alpha: 0.3, eps: 0.2, gamma: 0.9, arrows: true }
type Sim = { A: QAgent; buf: Transition[]; seed: number }
const BUF = 400

/** Pure simulation step: the random stream is carried in `seed`, so replays are exact (and StrictMode-safe). */
function advance(W: ReturnType<typeof parseWorld>, sim: Sim, p: { alpha: number; eps: number; gamma: number }, until: (A: QAgent, n: number) => boolean): Sim {
  const r = mulberry32(sim.seed)
  let A = sim.A
  const buf = [...sim.buf]
  for (let n = 0; n < 40000 && !until(A, n); n++) {
    A = qAgentStep(W, A, p, r)
    buf.push(A.last!)
  }
  return { A, buf: buf.slice(-BUF), seed: Math.floor(r() * 4294967296) }
}

function useQL() {
  const [st, set, reset] = usePersistent<QS>('qlearning', DEF)
  const W = useMemo(() => parseWorld(WORLDS[st.world].rows), [st.world])
  const fresh = (w = W): Sim => ({ A: qInit(w), buf: [], seed: 1 })
  const [sim, setSim] = useState<Sim>(() => fresh())
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(8)
  const p = { alpha: st.alpha, eps: st.eps, gamma: st.gamma }
  const step = () => setSim((s) => advance(W, s, p, (_, n) => n >= 1))
  useLoop(step, playing, speed)
  const ffwd = (k: number) => (setPlaying(false), setSim((s) => advance(W, s, p, (A) => A.episode >= s.A.episode + k)))
  const restart = (w = W) => (setPlaying(false), setSim(fresh(w)))
  const Vstar = useMemo(() => valueIteration(W, st.gamma, 1e-9).V, [W, st.gamma])
  return { st, set, reset, W, sim, playing, setPlaying, speed, setSpeed, step, ffwd, restart, Vstar }
}
type QL = ReturnType<typeof useQL>

/** The TD update on a number line: the new estimate sits a fraction α of the way from the old one to the target. */
function TDLine({ t, alpha }: { t: Transition; alpha: number }) {
  const [o, y, n] = useGlide([t.old, t.target, t.next], 1e-5, 320)
  const lo = Math.min(o, y)
  const hi = Math.max(o, y)
  const pad = Math.max(0.06, (hi - lo) * 0.3)
  const W = 260
  const x = (v: number) => 14 + ((v - (lo - pad)) / (hi - lo + 2 * pad)) * (W - 28)
  const lab = (v: number, txt: string, col: string, up: boolean) => (
    <g>
      <circle cx={x(v)} cy={44} r={5} fill={col} stroke="var(--sheet)" strokeWidth={1.5} />
      <text x={x(v)} y={up ? 26 : 68} textAnchor="middle" style={{ font: '11px var(--sans)', fill: col }}>
        {txt}
      </text>
      <text x={x(v)} y={up ? 14 : 80} textAnchor="middle" style={{ font: '500 10.5px var(--mono)', fill: col }}>
        {fmtPlain(v, 3)}
      </text>
    </g>
  )
  return (
    <svg viewBox={`0 0 ${W} 88`} width="100%" role="img" aria-label={`Old estimate ${fmt(t.old, 3)}, target ${fmt(t.target, 3)}, new estimate ${fmt(t.next, 3)}`}>
      <line x1={8} x2={W - 8} y1={44} y2={44} stroke="var(--rule)" />
      <line x1={x(o)} x2={x(y)} y1={44} y2={44} stroke="var(--cc)" strokeWidth={1.2} strokeDasharray="3 3" />
      {Math.abs(x(n) - x(o)) > 8 && (
        <path d={`M${x(o)} 44 L${x(n) - Math.sign(n - o) * 7} 44`} stroke="var(--cc)" strokeWidth={3} strokeLinecap="round" />
      )}
      {lab(o, 'old Q', 'var(--ink-3)', true)}
      {lab(y, 'target', 'var(--cb)', true)}
      {lab(n, `new = old + ${fmtPlain(alpha, 2)}·δ`, 'var(--cd)', false)}
    </svg>
  )
}

function tdTex(t: Transition, alpha: number, gamma: number) {
  const tgt = t.done ? `\\cb{${fmt(t.r)}} + 0` : `\\cb{${fmt(t.r)}} + \\ce{${fmt(gamma)}}\\cdot\\cd{${fmt(t.maxNext, 3)}}`
  return `\\begin{aligned}\\text{target} &= ${tgt} = \\cb{${fmt(t.target, 3)}}\\\\ \\cc{\\delta} &= \\cb{${fmt(t.target, 3)}} - \\cd{${fmt(t.old, 3)}} = \\cc{${fmt(t.td, 3)}}\\\\ Q(s,\\ca{${DIR[t.a]}}) &\\leftarrow \\cd{${fmt(t.old, 3)}} + \\ce{${fmt(alpha)}}\\cdot\\cc{${fmt(t.td, 3)}} = \\cd{\\mathbf{${fmt(t.next, 3)}}}\\end{aligned}`
}

export function QFigure({ q, no }: { q: QL; no?: string }) {
  const { st, set, reset, W, sim, playing, setPlaying, speed, setSpeed, step, ffwd, restart, Vstar } = q
  const A = sim.A
  const t = A.last
  const opt = W.cells.map((_, s) => (isActive(W, s) ? bestActions(qValues(W, Vstar, s, st.gamma), 1e-6) : []))
  const learned = W.cells.map((_, s) => (isActive(W, s) && A.Q[s].some((v) => v !== 0) ? bestActions(A.Q[s], 1e-9) : null))
  const active = W.cells.filter((_, s) => isActive(W, s)).length
  const match = learned.filter((b, s) => b && b.length === 1 && opt[s].includes(b[0])).length
  const rets = A.returns
  const ma = rets.map((_, i) => {
    const sl = rets.slice(Math.max(0, i - 19), i + 1)
    return [i + 1, sl.reduce((a, b) => a + b, 0) / sl.length]
  })
  const lo = Math.min(-1, ...rets)
  return (
    <Figure
      no={no}
      title="A Q-learning agent exploring the gridworld"
      side={
        <>
          {t ? (
            <>
              <div className="hint">
                Last move: aimed <b className="c-a">{['up', 'right', 'down', 'left'][t.a]}</b> {t.explored ? '(a random, exploring choice)' : '(its current best guess)'}
                {t.slip ? ', slipped sideways' : ''}
                {t.done ? (t.r > 0 ? ', reached the goal.' : ', fell in the pit.') : '.'}
              </div>
              <div className="live" dangerouslySetInnerHTML={{ __html: tex(tdTex(t, st.alpha, st.gamma), true) }} />
              <TDLine t={t} alpha={st.alpha} />
            </>
          ) : (
            <div className="hint">Press Step. The side panel will show the update for each move the agent makes.</div>
          )}
          <Slider label="\alpha\ \text{(learning rate)}" value={st.alpha} min={0.01} max={1} step={0.01} color="var(--ce)" onChange={(alpha) => set((s) => ({ ...s, alpha }))} />
          <Slider label="\varepsilon\ \text{(exploration rate)}" hint="The chance the agent tries a random move." value={st.eps} min={0} max={1} step={0.01} color="var(--ce)" onChange={(eps) => set((s) => ({ ...s, eps }))} />
          <Slider label="\gamma\ \text{(discount factor)}" hint="How much a reward one step later is worth, compared with one now." value={st.gamma} min={0.5} max={0.99} step={0.01} color="var(--ce)" onChange={(gamma) => set((s) => ({ ...s, gamma }))} />
          <Readout
            rows={[
              ['Episodes', A.episode],
              ['Moves', A.steps],
              [<Key c="cd" name="Discounted return">{'G'}</Key>, rets.length ? `${fmt(rets[rets.length - 1], 3)} (last episode)` : '…'],
              ['Arrows matching the optimal policy', `${match} of ${active}`],
            ]}
          />
          {rets.length > 1 && (
            <Chart
              series={[
                { pts: rets.map((g, i) => [i + 1, g]), color: 'var(--cb)', width: 0.8, opacity: 0.35 },
                { pts: ma, color: 'var(--cb)', width: 2 },
              ]}
              hlines={[{ y: Vstar[W.start], color: 'var(--cd)', label: 'V*(start)' }]}
              dom={[1, Math.max(10, rets.length), lo - 0.05, 1.05]}
              label="Return of each episode with a 20-episode moving average"
              xlabel="episode"
              ylabel="G"
              maxH={140}
            />
          )}
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={step} onReset={() => restart()} speed={speed} onSpeed={setSpeed} counter={`episode ${A.episode + 1}, move ${A.t + 1}`} />
          <button className="btn" onClick={() => ffwd(100)}>
            +100 episodes
          </button>
          <Seg value={st.world} label="World" options={(['classic', 'cliff'] as WId[]).map((v) => ({ v, l: WORLDS[v].l }))} onChange={(w) => (set((s) => ({ ...s, world: w })), restart(parseWorld(WORLDS[w].rows)))} />
          <Toggle checked={st.arrows} onChange={(arrows) => set((s) => ({ ...s, arrows }))}>
            Greedy arrows
          </Toggle>
          <button className="btn ghost" onClick={() => (reset(), restart(parseWorld(WORLDS.classic.rows)))}>
            Defaults
          </button>
        </>
      }
    >
      <GridView
        W={W}
        Q={A.Q}
        arrows={st.arrows ? learned.map((b) => (b ? [b[0]] : null)) : undefined}
        agent={A.s}
        path={A.trail}
        qMark={t ? [{ s: t.s, a: t.a, color: 'var(--ca)' }, ...(t.done ? [] : [{ s: t.s2, a: bestActions(A.Q[t.s2], 1e-12)[0], color: 'var(--cd)' }])] : undefined}
        label="Q-values as four triangles per cell, with the agent and its recent path"
      />
      <div className="hint" style={{ textAlign: 'center', marginTop: 6 }}>
        Each triangle is one <M>{'Q(s,a)'}</M>, on the side the action points to. Red outline: the value just updated. Green outline: the best next value its target used.
      </div>
    </Figure>
  )
}

/** Replay buffer: consecutive transitions cluster on one path; random draws cover the board. */
export function ReplayFigure({ q, no }: { q: QL; no?: string }) {
  const { W, sim } = q
  const [mode, setMode] = useState<'recent' | 'random'>('recent')
  const [draw, setDraw] = useState(1)
  const buf = sim.buf
  const batch = useMemo(() => {
    if (buf.length < 8) return []
    if (mode === 'recent') return buf.slice(-8)
    const r = mulberry32(draw * 7 + 3)
    return Array.from({ length: 8 }, () => buf[Math.floor(r() * buf.length)])
  }, [buf, mode, draw])
  const distinct = new Set(batch.map((b) => b.s)).size
  const arrow = (b: Transition, i: number, cx: (s: number) => number, cy: (s: number) => number, hot: boolean) => {
    const j = ((i * 37) % 23) - 11
    const x1 = cx(b.s) + j
    const y1 = cy(b.s) + (((i * 53) % 23) - 11)
    const x2 = cx(b.s2) + j
    const y2 = cy(b.s2) + (((i * 53) % 23) - 11)
    if (b.s === b.s2) return <circle key={(hot ? 'h' : 'b') + i} cx={x1} cy={y1} r={hot ? 5 : 2} fill={hot ? 'var(--cb)' : 'var(--ink-4)'} opacity={hot ? 1 : 0.5} />
    const L = Math.hypot(x2 - x1, y2 - y1)
    const ex = x2 - ((x2 - x1) / L) * 26
    const ey = y2 - ((y2 - y1) / L) * 26
    return <line key={(hot ? 'h' : 'b') + i} x1={x1} y1={y1} x2={ex} y2={ey} stroke={hot ? 'var(--cb)' : 'var(--ink-4)'} strokeWidth={hot ? 4 : 1} strokeOpacity={hot ? 0.9 : 0.35} strokeLinecap="round" />
  }
  return (
    <Figure
      no={no}
      title="Experience replay: which transitions go into a training batch?"
      side={
        <>
          <Seg value={mode} label="Batch" options={[{ v: 'recent', l: 'Last 8 in a row' }, { v: 'random', l: '8 at random' }]} onChange={setMode} />
          <button className="btn" disabled={mode === 'recent' || buf.length < 8} onClick={() => setDraw((d) => d + 1)}>
            Draw another batch
          </button>
          <Readout
            rows={[
              ['Transitions stored', `${buf.length} (last ${BUF} kept)`],
              ['Different starting cells in batch', batch.length ? `${distinct} of 8` : '…'],
            ]}
          />
          <div className="hint">
            {buf.length < 8
              ? 'Run the agent in Figure 1 first; every move it makes is stored here.'
              : mode === 'recent'
                ? 'Eight moves in a row trace one short stretch of path. A network trained on these would overfit to that corner of the grid.'
                : 'Random draws come from many episodes and many cells. Each batch is closer to a fair sample of everything the agent has seen.'}
          </div>
        </>
      }
    >
      <GridView W={W} label="Stored transitions (grey) and the current batch (blue)" maxW={560} extra={(cx, cy) => <>{buf.map((b, i) => arrow(b, i, cx, cy, false))}{batch.map((b, i) => arrow(b, i + 1000, cx, cy, true))}</>} />
    </Figure>
  )
}

function DQNDiagram() {
  const box = (x: number, y: number, w: number, h: number, col: string, title: string, sub: string) => (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={6} fill="var(--sheet)" stroke={col} strokeWidth={1.4} />
      <text x={x + w / 2} y={y + 22} textAnchor="middle" style={{ font: '600 13px var(--sans)', fill: 'var(--ink)' }}>
        {title}
      </text>
      <text x={x + w / 2} y={y + 40} textAnchor="middle" style={{ font: 'italic 12.5px var(--serif)', fill: col }}>
        {sub}
      </text>
    </g>
  )
  const lbl = { font: '11.5px var(--sans)', fill: 'var(--ink-3)' }
  return (
    <svg viewBox="0 0 660 216" width="100%" role="img" aria-label="Deep Q-network training loop: replay buffer, online network, target network and loss" style={{ display: 'block', maxWidth: 680, margin: '8px auto 4px' }}>
      <defs>
        <marker id="dqn-ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0 L10 5 L0 10 Z" fill="var(--ink-3)" />
        </marker>
      </defs>
      {box(10, 82, 130, 52, 'var(--cb)', 'Replay buffer', "(s, a, r, s′) from play")}
      {box(220, 14, 180, 52, 'var(--ca)', 'Online network', 'Q(s, a; w)')}
      {box(220, 150, 180, 52, 'var(--ce)', 'Target network', 'max Q(s′, a′; w⁻)')}
      {box(480, 82, 170, 52, 'var(--cc)', 'Loss', '(y − Q(s, a; w))²')}
      <path d="M140 100 C 180 100, 180 40, 218 40" fill="none" stroke="var(--ink-3)" markerEnd="url(#dqn-ah)" />
      <path d="M140 116 C 180 116, 180 176, 218 176" fill="none" stroke="var(--ink-3)" markerEnd="url(#dqn-ah)" />
      <text x={150} y={72} style={lbl}>
        random
      </text>
      <text x={150} y={86} style={lbl}>
        minibatch
      </text>
      <path d="M400 40 C 440 40, 440 100, 478 100" fill="none" stroke="var(--ink-3)" markerEnd="url(#dqn-ah)" />
      <path d="M400 176 C 440 176, 440 116, 478 116" fill="none" stroke="var(--ink-3)" markerEnd="url(#dqn-ah)" />
      <text x={410} y={208} style={lbl}>
        y = r + γ·max
      </text>
      <path d="M300 68 L300 148" fill="none" stroke="var(--ce)" strokeDasharray="4 4" markerEnd="url(#dqn-ah)" />
      <text x={308} y={106} style={{ ...lbl, fill: 'var(--ce)' }}>
        copy w → w⁻ every few
      </text>
      <text x={308} y={120} style={{ ...lbl, fill: 'var(--ce)' }}>
        thousand steps
      </text>
      <path d="M565 80 C 565 20, 480 8, 402 26" fill="none" stroke="var(--cc)" markerEnd="url(#dqn-ah)" />
      <text x={574} y={58} style={{ ...lbl, fill: 'var(--cc)' }}>
        gradient
      </text>
      <text x={574} y={72} style={{ ...lbl, fill: 'var(--cc)' }}>
        step on w
      </text>
    </svg>
  )
}

export const Lab = () => {
  const q = useQL()
  return (
    <>
      <QFigure q={q} />
      <ReplayFigure q={q} />
    </>
  )
}

export default function QLearning() {
  const q = useQL()
  return (
    <>
      <Question>The agent has no map. It does not know where the pit is or how slippery the floor is. Can it still learn to act well, just by trying things?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Value iteration needed the slip probabilities to compute each lookahead. Q-learning replaces that calculation with experience. It keeps a table of guesses, one number{' '}
          <M>{'Q(s,a)'}</M> for every tile and every arrow: “how good is it to aim this way from here, and then play well?”
        </p>
        <p>
          After each move the agent sees what actually happened: the reward and where it landed. It forms a better guess, a <em>target</em>, from that reward plus its own best guess
          at the new tile, then nudges the old number a little way toward the target. To keep discovering, it usually picks its best-looking arrow but sometimes picks at random.
        </p>
      </Section>

      <Predict
        prompt={<>The agent reaches the goal for the first time. How many Q-values learn about the +1 at that moment?</>}
        answer={1}
        why="Only the move just made gets updated. Earlier moves find out later, when the agent passes through again and sees that the next tile has become valuable."
        options={['Every one along its path', 'Only one: the move into the goal', 'None until the episode ends']}
        reveal="Press Step until the agent first reaches the goal and count the triangles that turned green. Then watch later episodes pull the green backwards, one tile at a time."
      />
      <QFigure q={q} no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          The optimal action values <M>{'Q^*(s,a)'}</M> obey the Bellman optimality equation from the value iteration lesson, written for actions instead of states:
        </p>
        <MB>{"Q^*(s,\\ca{a}) = \\E\\big[\\,\\cb{r} + \\ce{\\gamma}\\,\\max_{a'} Q^*(s', a')\\,\\big]"}</MB>
        <p>
          The average is over where the move lands. We cannot compute it without the probabilities, but every move hands us one sample of the quantity inside. That sample is the{' '}
          <strong>TD target</strong> (TD stands for temporal difference: the difference between guesses made one step apart):
        </p>
        <MB>{"y = \\cb{r} + \\ce{\\gamma}\\,\\max_{a'} \\cd{Q(s', a')}, \\qquad \\cc{\\delta} = y - \\cd{Q(s,\\ca{a})}, \\qquad \\cd{Q(s,\\ca{a})} \\leftarrow \\cd{Q(s,\\ca{a})} + \\ce{\\alpha}\\,\\cc{\\delta}"}</MB>
        <p>
          In words: the target is the reward you got plus the discounted best guess at where you landed; <M>{'\\cc{\\delta}'}</M> (the TD error) is how far the old guess was off; the
          update moves the guess a fraction <M>{'\\ce{\\alpha}'}</M> (the learning rate, between 0 and 1) of the way. If <M>{"s'"}</M> is terminal, the max term is 0.
        </p>
        <p>
          The agent chooses actions <strong>ε-greedily</strong>: with probability <M>{'\\ce{\\varepsilon}'}</M> a uniformly random arrow, otherwise the arrow with the largest{' '}
          <M>{'Q(s,a)'}</M>. Exploring is what lets it find out that an untried arrow might be better.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            A move from <M>s</M> aimed right, with <M>{'Q(s,\\rightarrow) = 0.5'}</M>. It pays <M>{'r = -0.04'}</M> and lands on <M>{"s'"}</M> whose four values are{' '}
            <M>{'0.2, 0.7, 0.1, 0'}</M>. Use <M>{'\\gamma = 0.9'}</M> and <M>{'\\alpha = 0.5'}</M>.
          </p>
          <ol>
            <li>
              Best next value: <M>{'\\max(0.2, 0.7, 0.1, 0) = 0.7'}</M>.
            </li>
            <li>
              Target: <M>{'y = -0.04 + 0.9 \\cdot 0.7 = 0.59'}</M>.
            </li>
            <li>
              TD error: <M>{'\\delta = 0.59 - 0.5 = 0.09'}</M>.
            </li>
            <li>
              Update: <M>{'0.5 + 0.5 \\cdot 0.09 = 0.545'}</M>, halfway from 0.5 to 0.59, as the number line in Figure 1 draws it.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            In Figure 1 (defaults: <M>{'\\alpha = 0.3'}</M>) step until the agent first enters the goal. The goal ends the episode, so the target is exactly <M>{'1 + 0 = 1'}</M> and the
            new value is <M>{'Q + 0.3\\,(1 - Q)'}</M>: about 0.3, since that triangle was still near 0.
          </p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why the update works">
        <Steps
          rows={[
            ["Q \\leftarrow Q + \\alpha\\,(y - Q) = (1 - \\alpha)\\,Q + \\alpha\\,y", 'Rearrange the update: the new value is a blend of the old value and the new sample.'],
            ['Q_n = \\tfrac{1}{n}\\,(y_1 + \\dots + y_n) \\text{ when } \\alpha = \\tfrac1n', 'With α = 1/n on the n-th visit, the blend is exactly the running average of all targets seen.'],
            ["\\text{average of } y \\;\\to\\; \\E[\\,r + \\gamma \\max_{a'} Q(s',a')\\,]", 'Averages of samples approach the expectation. That expectation is the right side of the Bellman optimality equation.'],
            ['Q \\to Q^* \\text{ if every } (s, a) \\text{ is tried infinitely often and } \\alpha \\text{ shrinks suitably, as } \\tfrac1n \\text{ does}', 'Repeatedly replacing Q by its Bellman target is value iteration done by sampling; exploration makes sure no pair is starved of samples. With a fixed α on a slippery floor, Q keeps jittering around the right values.'],
          ]}
        />
        <p>
          Notice that the target uses <M>{"\\max_{a'}"}</M> even when the agent’s next move will be a random exploration. Q-learning learns the values of acting <em>greedily</em>,
          whatever it actually does. That is called <strong>off-policy</strong> learning, and it is why the arrows can become optimal while the returns in the chart stay noisy.
        </p>
      </Section>

      <Section id="dqn" no="§5" title="From tables to networks: deep Q-networks">
        <p>
          A table needs one number per state and action. An Atari screen has more possible states than there are atoms in the universe, and most are never seen twice. A{' '}
          <strong>deep Q-network</strong> (DQN) replaces the table with a neural network <M>{'Q(s, a; \\mathbf{w})'}</M> that reads the state and outputs one value per action. Similar
          states share weights, so learning about one screen generalizes to similar ones. The update becomes a gradient step on a squared TD error:
        </p>
        <Steps
          rows={[
            ["L(\\mathbf{w}) = \\tfrac12\\big(y - Q(s,a;\\mathbf{w})\\big)^2,\\quad y = r + \\gamma\\max_{a'} Q(s',a';\\mathbf{w}^-)", 'Treat the target y as a fixed label and fit Q to it, like regression. Here w⁻ is a frozen copy of the weights, explained below.'],
            ['\\nabla_{\\mathbf{w}} L = -\\big(y - Q(s,a;\\mathbf{w})\\big)\\,\\nabla_{\\mathbf{w}} Q(s,a;\\mathbf{w})', 'Chain rule; y is held constant, so only Q contributes.'],
            ['\\mathbf{w} \\leftarrow \\mathbf{w} + \\alpha\\,\\delta\\,\\nabla_{\\mathbf{w}} Q(s,a;\\mathbf{w})', 'A gradient descent step. For a table (one weight per state and action) ∇Q is 1 for the visited entry and 0 elsewhere, which gives back the tabular update.'],
          ]}
        />
        <p>Naively this is unstable. Two fixes made DQN work:</p>
        <ul>
          <li>
            <strong>Experience replay.</strong> Store every transition in a buffer and train on random minibatches from it. Consecutive moves are nearly identical; random draws are
            varied, and each transition is reused many times. Figure 2 shows the difference on the agent above.
          </li>
          <li>
            <strong>Target network.</strong> Compute <M>y</M> with a frozen copy <M>{'\\mathbf{w}^-'}</M> of the weights, refreshed only every few thousand steps. Otherwise every update
            also moves the target, and the network chases its own tail.
          </li>
        </ul>
        <DQNDiagram />
        <ReplayFigure q={q} no="2" />
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Atari from pixels.</strong> In 2015 a single DQN design, with replay and a target network, was trained separately on each of 49 Atari games from raw screens and the score, often reaching human
            level.
          </p>
          <p>
            <strong>Temporal-difference learning everywhere.</strong> The idea of training a guess toward “reward plus the next guess” powers value networks in game-playing systems and
            the critics in actor-critic methods.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Exploration versus exploitation.</strong> ε-greedy is the simplest answer to a question every recommender, ad system and online experiment faces: show what seems best,
            or try something new to learn more?
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>A learning rate that ignores the noise.</strong> On a slippery floor each target is a lucky or unlucky sample. Large <M>{'\\alpha'}</M> makes Q jump with every slip;
              tiny <M>{'\\alpha'}</M> learns slowly. Try both in Figure 1.
            </>,
            <>
              <strong>Judging the policy by the episode returns.</strong> While <M>{'\\varepsilon > 0'}</M> the returns include random moves. On the Cliff world the greedy arrows can be
              optimal while the agent still falls in regularly.
            </>,
            <>
              <strong>Never exploring.</strong> With <M>{'\\varepsilon = 0'}</M> the agent only ever tries the arrow that currently looks best, so a better route it has never tried keeps a
              stale value forever.
            </>,
            <>
              <strong>Training a network on consecutive frames with a moving target.</strong> Without replay and a target network, deep Q-learning is often unstable. The original DQN relied on both fixes.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="td"
          prompt={
            <>
              <M>{'Q(s,a) = 0.2'}</M>. The move pays <M>{'r = -0.04'}</M> and the best value at the landing tile is 0.6. With <M>{'\\gamma = 0.9'}</M> and <M>{'\\alpha = 0.5'}</M>, what is the
              new <M>{'Q(s,a)'}</M>?
            </>
          }
          answer={0.35}
          tol={0.002}
          hint="Target first: r + γ × 0.6. Then move halfway from 0.2 toward it."
          solution={<M>{'y = -0.04 + 0.54 = 0.5,\\; \\delta = 0.3,\\; Q = 0.2 + 0.5\\cdot 0.3 = 0.35'}</M>}
        />
        <NumQ
          id="eps"
          prompt={
            <>
              With <M>{'\\varepsilon = 0.2'}</M> and 4 arrows, what is the probability that ε-greedy picks the current best arrow?
            </>
          }
          answer={0.85}
          tol={0.002}
          hint="It picks the best arrow when it does not explore (0.8), and also when a random pick happens to land on it."
          solution={<M>{'0.8 + 0.2 \\cdot \\tfrac14 = 0.85'}</M>}
        />
        <MCQ
          id="offpolicy"
          prompt="The agent explores randomly 20% of the time, yet Q-learning converges to the values of the greedy policy. Why?"
          choices={[
            { t: 'The target uses the best next action, not the one taken', ok: true, why: 'The target asks how good s′ is if you act as well as possible from there, so exploratory moves do not leak into the values.' },
            { t: 'Exploration moves are not used for updates', why: 'Every move is used. The update for an exploratory move is just as valid; the target still uses the max.' },
            { t: 'Because ε is small enough to ignore', why: 'Even with ε = 0.9 the max in the target keeps learning greedy values, as long as every pair keeps being tried.' },
          ]}
        />
        <MCQ
          id="target"
          prompt="What is the target network in DQN for?"
          choices={[
            { t: 'It keeps the regression target fixed for a while', ok: true, why: 'Without it, changing w changes y too, which can feed back into oscillation or divergence.' },
            { t: 'It explores while the online network exploits', why: 'Exploration is done by ε-greedy on the online network. The target network only computes y.' },
            { t: 'It stores old transitions', why: 'That is the replay buffer.' },
            { t: 'It is a second network averaged with the first to reduce variance', why: 'It is not averaged in; it is a frozen copy used only to compute targets.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Q-learning learns values and derives a policy by taking the max. Policy gradients skip the values and adjust the policy’s probabilities directly, which also works when actions
        are continuous or the best policy is random.
      </Callout>
    </>
  )
}
