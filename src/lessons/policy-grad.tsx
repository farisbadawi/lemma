import { useMemo, useState } from 'react'
import { BANDIT, CORRIDOR_BEST, banditRun, banditStep, corridorJ, corridorTrain, corridorV, gradStats, sampleIndex, type BanditStep, type CorridorEp, type PGMethod } from '../math/rl'
import { softmax } from '../math/ml'
import { mulberry32, randn } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Handle, Plot, fnPath, ticks } from '../ui/Plot'
import { Chart } from '../ui/rlgrid'
import { M, MB, fmt, fmtPlain, tex } from '../ui/Tex'

const ARMS = ['A', 'B', 'C']
const BEST = 1
const seedNext = (r: () => number) => Math.floor(r() * 4294967296)

/* ---------------- Figure 1: REINFORCE on a bandit ---------------- */
type BSim = { theta: number[]; mean: number; n: number; last: BanditStep | null; hist: number[]; seed: number }
const bInit = (): BSim => ({ theta: [0, 0, 0], mean: 0, n: 0, last: null, hist: [1 / 3], seed: 1 })
function bAdvance(s: BSim, alpha: number, baseline: boolean, offset: number, k: number): BSim {
  const r = mulberry32(s.seed)
  let { theta, mean, n, last } = s
  const hist = [...s.hist]
  for (let i = 0; i < k; i++) {
    last = banditStep(theta, BANDIT, alpha, baseline ? mean : 0, r, offset)
    theta = last.theta
    n++
    mean += (last.r - mean) / n
    hist.push(softmax(theta)[BEST])
  }
  return { theta, mean, n, last, hist: hist.slice(-3000), seed: seedNext(r) }
}

/** Three arms: preference bars θ (red) with the last push (gold), and the policy π as one bar split three ways (green). */
function BanditBoard({ theta, last, offset }: { theta: number[]; last: BanditStep | null; offset: number }) {
  const th = useGlide(theta, 1e-4, 260)
  const pi = useGlide(softmax(theta), 1e-4, 260)
  const zero = 128
  const k = 30
  const y = (v: number) => zero - Math.max(-2.6, Math.min(2.6, v)) * k
  let acc = 20
  return (
    <svg viewBox="0 0 600 300" width="100%" role="img" aria-label="Arm preferences, the last update and the policy probabilities" style={{ display: 'block', maxWidth: 640, margin: '0 auto' }}>
      {ARMS.map((name, i) => {
        const cx = 100 + i * 200
        const pulled = last?.a === i
        const g = last ? last.grad[i] : 0
        return (
          <g key={i}>
            {pulled && <rect x={cx - 92} y={4} width={184} height={222} rx={8} fill="var(--paper-2)" />}
            <text x={cx} y={24} textAnchor="middle" style={{ font: '600 14px var(--sans)', fill: 'var(--ink)' }}>
              Arm {name}
            </text>
            <text x={cx} y={42} textAnchor="middle" style={{ font: '12px var(--sans)', fill: 'var(--cb)' }}>
              pays {fmtPlain(BANDIT.means[i] + offset, 1)} on average
            </text>
            <line x1={cx - 70} x2={cx + 70} y1={zero} y2={zero} stroke="var(--rule)" />
            <rect x={cx - 26} y={Math.min(zero, y(th[i]))} width={52} height={Math.max(1, Math.abs(y(th[i]) - zero))} rx={2} fill="var(--ca)" opacity={0.85} />
            <text x={cx} y={th[i] >= 0 ? y(th[i]) - 6 : y(th[i]) + 15} textAnchor="middle" style={{ font: '500 11.5px var(--mono)', fill: 'var(--ca)' }}>
              θ {fmtPlain(th[i], 2)}
            </text>
            {last && Math.abs(g) > 0.01 && (
              <g>
                <line x1={cx + 44} x2={cx + 44} y1={zero} y2={zero - Math.max(-70, Math.min(70, g * k))} stroke="var(--cc)" strokeWidth={2.4} strokeLinecap="round" />
                <path d={`M${cx + 44} ${zero - Math.max(-70, Math.min(70, g * k)) - Math.sign(g) * 8} l-5 ${Math.sign(g) * 9} l10 0 Z`} fill="var(--cc)" />
                <text x={cx + 52} y={zero - Math.max(-70, Math.min(70, g * k)) / 2 + 4} style={{ font: '10.5px var(--sans)', fill: 'var(--cc)' }}>
                  push
                </text>
              </g>
            )}
            {pulled && last && (
              <text x={cx} y={218} textAnchor="middle" style={{ font: '600 12px var(--mono)', fill: 'var(--cb)' }}>
                pulled: r = {fmtPlain(last.r, 2)}
              </text>
            )}
          </g>
        )
      })}
      {pi.map((p, i) => {
        const x = acc
        acc += p * 560
        return (
          <g key={'p' + i}>
            <rect x={x} y={240} width={Math.max(0, p * 560 - 2)} height={26} rx={3} fill="var(--cd)" opacity={i === BEST ? 0.9 : 0.5} />
            {p > 0.08 && (
              <text x={x + (p * 560) / 2} y={258} textAnchor="middle" style={{ font: '600 12px var(--sans)', fill: 'var(--sheet)' }}>
                {ARMS[i]} {Math.round(p * 100)}%
              </text>
            )}
          </g>
        )
      })}
      <text x={20} y={286} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
        The policy π: how often each arm is pulled
      </text>
    </svg>
  )
}

function updateTex(st: BanditStep, alpha: number) {
  const rows = st.pi.map(
    (p, k) => `\\ca{\\theta_${ARMS[k]}} &\\mathrel{+}= \\ce{${fmt(alpha)}}\\cdot\\cc{${fmt(st.adv)}}\\cdot(${k === st.a ? 1 : 0} - \\cd{${fmt(p)}}) = ${fmt(alpha * st.grad[k], 3)}`,
  )
  return `\\begin{aligned}\\cb{r} - b &= \\cb{${fmt(st.r)}} - ${fmt(st.b)} = \\cc{${fmt(st.adv)}}\\\\ ${rows.join('\\\\')}\\end{aligned}`
}

export function BanditFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('policy-grad', { alpha: 0.1, baseline: false, offset: 0 })
  const [sim, setSim] = useState<BSim>(bInit)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(4)
  const step = (k = 1) => setSim((s) => bAdvance(s, st.alpha, st.baseline, st.offset, k))
  useLoop(() => step(1), playing, speed)
  const restart = () => (setPlaying(false), setSim(bInit()))
  const pB = softmax(sim.theta)[BEST]
  return (
    <Figure
      no={no}
      title="REINFORCE on a three-armed bandit"
      actions={
        <button className="btn ghost" onClick={() => (reset(), restart())}>
          <Icon name="reset" size={13} /> Defaults
        </button>
      }
      side={
        <>
          {sim.last ? (
            <>
              <div className="hint">
                Pulled arm <b>{ARMS[sim.last.a]}</b> (chance {Math.round(sim.last.pi[sim.last.a] * 100)}%). {sim.last.adv > 0 ? 'Better than the baseline, so it is pushed up and the others down.' : 'Worse than the baseline, so it is pushed down and the others up.'}
              </div>
              <div className="live" dangerouslySetInnerHTML={{ __html: tex(updateTex(sim.last, st.alpha), true) }} />
            </>
          ) : (
            <div className="hint">Press Step to pull one arm and apply one REINFORCE update.</div>
          )}
          <Toggle checked={st.baseline} onChange={(baseline) => (set((q) => ({ ...q, baseline })), restart())}>
            Subtract a baseline <M>b</M> (average reward so far)
          </Toggle>
          <Slider label="\alpha\ \text{(learning rate)}" value={st.alpha} min={0.01} max={0.5} step={0.01} color="var(--ce)" onChange={(alpha) => set((q) => ({ ...q, alpha }))} />
          <Slider label="\text{add to every reward}" value={st.offset} min={0} max={8} step={0.5} digits={1} color="var(--cb)" onChange={(offset) => (set((q) => ({ ...q, offset })), restart())} />
          <Readout
            rows={[
              ['Pulls', sim.n],
              [<>Baseline <M>b</M></>, st.baseline ? fmt(sim.mean, 2) : '0 (off)'],
              [<Key c="cd" name="Chance of choosing B">{'\\pi(B)'}</Key>, `${fmt(pB * 100, 1)}%`],
            ]}
          />
          {sim.hist.length > 1 && (
            <Chart series={[{ pts: sim.hist.map((p, i) => [i, p]), color: 'var(--cd)', width: 1.8 }]} dom={[0, Math.max(20, sim.hist.length - 1), 0, 1]} hlines={[{ y: 1 / 3, color: 'var(--ink-4)', label: 'uniform' }]} label="Probability of the best arm over time" xlabel="pull" ylabel="π(B)" maxH={130} />
          )}
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={() => step(1)} onReset={restart} speed={speed} onSpeed={setSpeed} counter={`pull ${sim.n}`} />
          <button className="btn" onClick={() => (setPlaying(false), step(100))}>
            +100 pulls
          </button>
          <span>Arm B is best. The agent only ever sees the rewards it draws.</span>
        </>
      }
    >
      <BanditBoard theta={sim.theta} last={sim.last} offset={st.offset} />
    </Figure>
  )
}

/* ---------------- Figure 2: variance of the gradient estimate ---------------- */
const N_SAMPLES = 240
const N_RUNS = 16

export function VarianceFigure({ no }: { no?: string }) {
  const [st, set] = usePersistent('policy-grad-var', { offset: 4 })
  const [seed, setSeed] = useState(1)
  const theta0 = [0, 0, 0]
  const pi = softmax(theta0)
  const Er = gradStats(theta0, BANDIT, 0, st.offset).expectedR
  const mean = gradStats(theta0, BANDIT, 0, st.offset).mean[BEST]
  const sets = useMemo(() => {
    const draw = (b: number) => {
      const r = mulberry32(seed * 101)
      return Array.from({ length: N_SAMPLES }, () => {
        const a = sampleIndex(pi, r)
        const rew = BANDIT.means[a] + st.offset + BANDIT.sd * randn(r)
        return (rew - b) * ((a === BEST ? 1 : 0) - pi[BEST])
      })
    }
    return [draw(0), draw(Er)]
  }, [seed, st.offset]) // eslint-disable-line react-hooks/exhaustive-deps
  const runs = useMemo(
    () => [false, true].map((b) => Array.from({ length: N_RUNS }, (_, i) => banditRun(BANDIT, { alpha: 0.1, steps: 300, baseline: b, offset: st.offset }, mulberry32(seed * 1000 + i)))),
    [seed, st.offset],
  )
  const sd = (v: number[]) => {
    const m = v.reduce((a, b) => a + b, 0) / v.length
    return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length)
  }
  const sds = sets.map(sd)
  const xmax = Math.max(1, ...sets.flat().map(Math.abs)) * 1.08
  const avgCurve = (rs: number[][]) => rs[0].map((_, t) => [t, rs.reduce((a, c) => a + c[t], 0) / rs.length])
  const finals = runs.map((rs) => rs.reduce((a, c) => a + c[c.length - 1], 0) / rs.length)
  const COL = ['var(--ink-3)', 'var(--cd)']
  return (
    <Figure
      no={no}
      title="Same average push, very different spread"
      side={
        <>
          <Slider label="\text{add to every reward}" value={st.offset} min={0} max={8} step={0.5} digits={1} color="var(--cb)" onChange={(offset) => set({ offset })} />
          <Readout
            rows={[
              [<>Average push on B (exact, both)</>, fmt(mean, 3)],
              ['Spread (SD), no baseline', fmt(sds[0], 2)],
              [<>Spread (SD), <M>{'b = \\E[r]'}</M></>, fmt(sds[1], 2)],
              ['π(B) after 300 pulls, no baseline', `${Math.round(finals[0] * 100)}%`],
              ['π(B) after 300 pulls, baseline', `${Math.round(finals[1] * 100)}%`],
            ]}
          />
          <button className="btn ghost" onClick={() => setSeed((k) => k + 1)}>
            <Icon name="shuffle" size={13} /> New random seeds
          </button>
          <div className="hint">
            Each dot is one single-pull estimate of the gradient for arm B, at the uniform starting policy. The gold line is their true average, identical in both rows. Raise the reward
            offset: only the top row widens.
          </div>
        </>
      }
    >
      <Plot dom={[-xmax, xmax, -0.95, 1.7]} aspect={2.4} maxH={250} label="Single-sample gradient estimates with and without a baseline" axes={false} grid={false}>
        {(s) => (
          <>
            <line x1={s.x(-xmax)} x2={s.x(xmax)} y1={s.y(-0.7)} y2={s.y(-0.7)} stroke="var(--rule)" />
            {ticks(-xmax, xmax, 8).map((t) => (
              <g key={t}>
                <line x1={s.x(t)} x2={s.x(t)} y1={s.y(-0.7)} y2={s.y(-0.7) + 4} stroke="var(--ink-4)" />
                <text x={s.x(t)} y={s.y(-0.7) + 16} textAnchor="middle" style={{ font: '10.5px var(--mono)', fill: 'var(--ink-3)' }}>
                  {fmtPlain(t, Math.abs(t) < 1 && t !== 0 ? 1 : 0)}
                </text>
              </g>
            ))}
            <text x={s.x(xmax) - 4} y={s.y(-0.7) - 6} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
              push on B’s preference from one pull
            </text>
            {sets.map((v, row) => {
              const yRow = 1 - row
              const m = v.reduce((a, b) => a + b, 0) / v.length
              return (
                <g key={row}>
                  <rect x={s.x(m - sds[row])} y={s.y(yRow + 0.38)} width={s.x(m + sds[row]) - s.x(m - sds[row])} height={s.y(yRow - 0.38) - s.y(yRow + 0.38)} fill={COL[row]} opacity={0.1} rx={4} />
                  {v.map((g, i) => (
                    <circle key={i} cx={s.x(g)} cy={s.y(yRow + (((i * 0.6180339) % 1) - 0.5) * 0.6)} r={2.4} fill={COL[row]} opacity={0.6} />
                  ))}
                  <text x={s.x(-xmax) + 8} y={s.y(yRow + 0.48)} style={{ fill: COL[row], font: '600 11.5px var(--sans)' }}>
                    {row === 0 ? 'no baseline' : `baseline b = E[r] = ${fmtPlain(Er, 1)}`}
                  </text>
                </g>
              )
            })}
            <line x1={s.x(mean)} x2={s.x(mean)} y1={s.y(-0.5)} y2={s.y(1.55)} stroke="var(--cc)" strokeWidth={2} />
            <text x={s.x(mean) + 5} y={s.y(-0.45)} style={{ fill: 'var(--cc)', font: '11px var(--sans)' }}>
              true gradient {fmtPlain(mean, 3)}
            </text>
          </>
        )}
      </Plot>
      <div style={{ marginTop: 12 }}>
        <Chart
          series={[0, 1].flatMap((b) => [
            ...runs[b].map((c) => ({ pts: c.map((p, t) => [t, p]), color: COL[b], width: 0.8, opacity: 0.28 })),
            { pts: avgCurve(runs[b]), color: COL[b], width: 2.4, label: b ? 'with baseline' : 'no baseline', labelAt: b ? 0.9 : 0.5 },
          ])}
          dom={[0, 300, 0, 1.02]}
          label="Probability of the best arm over 300 pulls, 16 seeded runs per method"
          xlabel="pull"
          ylabel="π(B)"
          maxH={200}
          aspect={2.8}
        />
        <div className="hint" style={{ textAlign: 'center' }}>
          {N_RUNS} seeded learning runs per method (thin lines) and their average (thick). With a large offset and no baseline, many runs lock onto the wrong arm.
        </div>
      </div>
    </Figure>
  )
}

/* ---------------- Figure 3: the short corridor ---------------- */
type CSim = { theta: number[]; w: number[]; ep: number; ps: number[]; Gs: number[]; last: CorridorEp | null; seed: number; dTheta: number; pPrev: number }
const C0 = [1.1, -1.1]
const cInit = (theta = C0): CSim => ({ theta, w: [0, 0, 0], ep: 0, ps: [softmax(theta)[1]], Gs: [], last: null, seed: 1, dTheta: 0, pPrev: softmax(theta)[1] })
function cAdvance(s: CSim, method: PGMethod, alpha: number, k: number): CSim {
  const r = mulberry32(s.seed)
  let { theta, w } = s
  const ps = [...s.ps]
  const Gs = [...s.Gs]
  let last = s.last
  let dTheta = 0
  let pPrev = s.pPrev
  for (let i = 0; i < k; i++) {
    pPrev = softmax(theta)[1]
    const res = corridorTrain(theta, w, method, alpha, 0.1, r)
    dTheta = res.theta[1] - res.theta[0] - (theta[1] - theta[0])
    theta = res.theta
    w = res.w
    last = res.ep
    ps.push(softmax(theta)[1])
    Gs.push(res.G)
  }
  return { theta, w, ep: s.ep + k, ps: ps.slice(-3000), Gs: Gs.slice(-3000), last, seed: seedNext(r), dTheta, pPrev }
}
const dJ = (p: number) => (2 * p * p - 8 * p + 4) / (p * (1 - p)) ** 2
const METHOD_TEX: Record<PGMethod, string> = {
  reinforce: '\\ca{\\theta} \\mathrel{+}= \\ce{\\alpha}\\, \\textstyle\\sum_t \\cb{G_t}\\, \\nabla\\log\\pi(a_t)',
  baseline: '\\ca{\\theta} \\mathrel{+}= \\ce{\\alpha}\\, \\textstyle\\sum_t (\\cb{G_t} - \\cd{\\hat V(s_t)})\\, \\nabla\\log\\pi(a_t)',
  'actor-critic': '\\cc{\\delta_t} = \\cb{r} + \\cd{\\hat V(s_{t+1})} - \\cd{\\hat V(s_t)},\\quad \\ca{\\theta} \\mathrel{+}= \\ce{\\alpha}\\,\\cc{\\delta_t}\\,\\nabla\\log\\pi(a_t)',
}

function Corridor({ last, w, p, method }: { last: CorridorEp | null; w: number[]; p: number; method: PGMethod }) {
  const visits = [0, 1, 2].map((s) => last?.states.filter((x) => x === s).length ?? 0)
  const vmax = Math.max(1, ...visits)
  const truth = corridorV(p)
  const wv = useGlide(w, 0.05, 260)
  return (
    <svg viewBox="0 0 600 132" width="100%" role="img" aria-label="Short corridor with three cells and a goal; the middle cell reverses the actions" style={{ display: 'block', maxWidth: 620, margin: '0 auto 8px' }}>
      {[0, 1, 2, 3].map((s) => {
        const x = 18 + s * 144
        return (
          <g key={s}>
            <rect x={x} y={10} width={132} height={56} rx={6} fill={s === 3 ? 'color-mix(in oklab, var(--cd) 82%, var(--sheet))' : s === 1 ? 'var(--paper-3)' : 'var(--sheet)'} stroke="var(--rule)" />
            <text x={x + 66} y={34} textAnchor="middle" style={{ font: '600 13px var(--sans)', fill: s === 3 ? 'var(--sheet)' : 'var(--ink)' }}>
              {s === 0 ? 'start' : s === 3 ? 'goal' : s === 1 ? 'swapped' : 'cell 3'}
            </text>
            <text x={x + 66} y={54} textAnchor="middle" style={{ font: '11.5px var(--sans)', fill: s === 3 ? 'var(--sheet)' : 'var(--ink-3)' }}>
              {s === 0 ? '← stays put' : s === 1 ? '→ goes left, ← goes right' : s === 2 ? '→ reaches goal' : 'episode ends'}
            </text>
            {s < 3 && (
              <>
                <rect x={x + 16} y={76} width={(visits[s] / vmax) * 100} height={10} rx={2} fill="var(--cb)" opacity={0.7} />
                <text x={x + 16} y={100} style={{ font: '10.5px var(--sans)', fill: 'var(--cb)' }}>
                  {last ? `${visits[s]} visits last episode` : 'visits'}
                </text>
                {method !== 'reinforce' && (
                  <text x={x + 16} y={120} style={{ font: '10.5px var(--mono)', fill: 'var(--cd)' }}>
                    V̂ {fmtPlain(wv[s], 1)} (true {fmtPlain(truth[s], 1)})
                  </text>
                )}
              </>
            )}
          </g>
        )
      })}
    </svg>
  )
}

export function CorridorFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('policy-grad-corridor', { method: 'reinforce' as PGMethod, alpha: 0.002 })
  const [sim, setSim] = useState<CSim>(() => cInit())
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(10)
  const run = (k: number) => setSim((s) => cAdvance(s, st.method, st.alpha, k))
  useLoop(() => run(1), playing, speed)
  const p = softmax(sim.theta)[1]
  const th = useGlide(sim.theta, 1e-3, 220)
  const restart = (theta = C0) => (setPlaying(false), setSim(cInit(theta)))
  const trail = sim.ps.slice(-80)
  return (
    <Figure
      no={no}
      title="Climbing the expected return in the short corridor"
      actions={
        <button className="btn ghost" onClick={() => (reset(), restart())}>
          <Icon name="reset" size={13} /> Defaults
        </button>
      }
      side={
        <>
          <Seg value={st.method} label="Method" options={[{ v: 'reinforce', l: 'REINFORCE' }, { v: 'baseline', l: '+ baseline' }, { v: 'actor-critic', l: 'Actor-critic' }]} onChange={(method) => (set((q) => ({ ...q, method })), restart(sim.theta))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(METHOD_TEX[st.method], true) }} />
          <svg viewBox="0 0 260 74" width="100%" role="img" aria-label="Preferences for left and right">
            {['left', 'right'].map((l, i) => (
              <g key={l}>
                <text x={4} y={22 + i * 30} style={{ font: '12px var(--sans)', fill: 'var(--ink-2)' }}>
                  θ {l}
                </text>
                <line x1={130} x2={130} y1={4} y2={70} stroke="var(--rule)" />
                <rect x={Math.min(130, 130 + th[i] * 30)} y={10 + i * 30} width={Math.abs(th[i] * 30)} height={16} rx={2} fill="var(--ca)" opacity={0.85} />
                <text x={256} y={22 + i * 30} textAnchor="end" style={{ font: '500 11.5px var(--mono)', fill: 'var(--ca)' }}>
                  {fmtPlain(th[i], 2)}
                </text>
              </g>
            ))}
          </svg>
          <Slider label="\alpha\ \text{(learning rate)}" value={st.alpha} min={0.0002} max={0.01} log digits={4} color="var(--ce)" onChange={(alpha) => set((q) => ({ ...q, alpha }))} />
          <Readout
            rows={[
              ['Episodes', sim.ep],
              [<Key c="ca">{'p = \\pi(\\text{right})'}</Key>, fmt(p, 3)],
              [<Key c="cd" name="Expected return">{'J(p)'}</Key>, fmt(corridorJ(p), 1)],
              ['Last episode return', sim.Gs.length ? sim.Gs[sim.Gs.length - 1] : '…'],
              ['Last change in p', sim.ep ? `${fmt(sim.pPrev, 3)} → ${fmt(p, 3)}` : '…'],
            ]}
          />
          {sim.ps.length > 1 && (
            <Chart series={[{ pts: sim.ps.map((v, i) => [i, v]), color: 'var(--ca)', width: 1.4 }]} hlines={[{ y: CORRIDOR_BEST, color: 'var(--cd)', label: 'best p' }]} dom={[0, Math.max(50, sim.ps.length - 1), 0, 1]} label="Probability of right over episodes" xlabel="episode" ylabel="p" maxH={120} />
          )}
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={() => run(1)} stepLabel="Episode" onReset={() => restart()} speed={speed} onSpeed={setSpeed} counter={`episode ${sim.ep}`} />
          <button className="btn" onClick={() => (setPlaying(false), run(100))}>
            +100 episodes
          </button>
          <span>Drag the red dot to choose a starting policy.</span>
        </>
      }
    >
      <Corridor last={sim.last} w={sim.w} p={p} method={st.method} />
      <Plot dom={[0, 1, -100, 0]} aspect={2} maxH={300} label="Expected return J against the probability of going right" xlabel="p = π(right)" ylabel="expected return J(p)">
        {(s) => (
          <>
            <path d={fnPath(s, (x) => (x > 0.005 && x < 0.995 ? corridorJ(x) : NaN))} fill="none" stroke="var(--cd)" strokeWidth={2} />
            <line x1={s.x(CORRIDOR_BEST)} x2={s.x(CORRIDOR_BEST)} y1={s.y(-100)} y2={s.y(corridorJ(CORRIDOR_BEST))} stroke="var(--cd)" strokeDasharray="4 4" />
            <text x={s.x(CORRIDOR_BEST) + 6} y={s.y(-6)} style={{ fill: 'var(--cd)' }}>
              best p = {fmtPlain(CORRIDOR_BEST, 2)}, J = {fmtPlain(corridorJ(CORRIDOR_BEST), 1)}
            </text>
            {trail.map((v, i) => (
              <circle key={i} cx={s.x(v)} cy={s.y(corridorJ(v))} r={2.6} fill="var(--ca)" opacity={0.08 + (0.5 * i) / trail.length} />
            ))}
            {p > 0.02 && p < 0.98 && (
              <line x1={s.x(p - 0.09)} x2={s.x(p + 0.09)} y1={s.y(corridorJ(p) - 0.09 * dJ(p))} y2={s.y(corridorJ(p) + 0.09 * dJ(p))} stroke="var(--cc)" strokeWidth={2} strokeLinecap="round" />
            )}
            <Handle
              s={s}
              x={p}
              y={Math.max(-99, corridorJ(p))}
              color="var(--ca)"
              label="Starting probability of going right"
              onMove={(x) => {
                const q = Math.max(0.03, Math.min(0.97, x))
                const l = Math.log(q / (1 - q))
                restart([-l / 2, l / 2])
              }}
            />
          </>
        )}
      </Plot>
      <div className="hint" style={{ textAlign: 'center' }}>
        Green curve: the exact expected return for every <M>p</M>. Gold: its slope at the current policy, the true gradient that each episode only estimates.
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <BanditFigure />
    <VarianceFigure />
    <CorridorFigure />
  </>
)

export default function PolicyGrad() {
  return (
    <>
      <Question>
        Instead of learning how good every action is and then picking the best, can we nudge the agent’s action <em>probabilities</em> directly in whatever direction makes reward
        more likely?
      </Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Give the agent a dial for each action, a <strong>preference</strong>. Higher preference means the action is chosen more often. The agent tries an action at random according to
          those odds and sees the reward. If it went <em>better than usual</em>, turn that action’s dial up a little; if worse, turn it down. Over many tries, good actions win the
          probability.
        </p>
        <p>
          Start with the simplest world: three slot-machine arms that pay random amounts, with no states at all. This is called a <strong>bandit</strong>. Arm B pays the most on
          average, but each pull is noisy.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Every arm pays a positive reward on average. With the baseline switched off, the agent pulls the <em>worst</em> arm A and gets +0.8. Does A’s preference go up or down?
          </>
        }
        answer={0}
        why="The agent only sees that the reward was positive, so it pushes A up, even though A is the worst arm. Without a baseline it cannot tell that 0.8 is a poor result here."
        options={['Up', 'Down', 'It stays the same']}
        reveal="Step until arm A is pulled and look at its gold push arrow. Then switch the baseline on and compare."
      />
      <BanditFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Collect the preferences into a vector <M>{'\\ca{\\theta} = (\\theta_A, \\theta_B, \\theta_C)'}</M>. A <strong>softmax policy</strong> turns them into probabilities:
        </p>
        <MB>{'\\cd{\\pi_\\theta(a)} = \\frac{e^{\\ca{\\theta_a}}}{\\sum_b e^{\\ca{\\theta_b}}}'}</MB>
        <p>
          Exponentials are always positive and dividing by their sum makes them add to 1. The goal is to make the average reward, <M>{'J(\\theta) = \\E_{a\\sim\\pi_\\theta}[\\cb{r}]'}</M>,
          as large as possible by gradient <em>ascent</em> on <M>{'\\theta'}</M>. The derivation below shows that one pull gives an honest estimate of the gradient, which leads to the{' '}
          <strong>REINFORCE</strong> update:
        </p>
        <MB>{'\\ca{\\theta} \\leftarrow \\ca{\\theta} + \\ce{\\alpha}\\,(\\cb{r} - b)\\,\\nabla_\\theta \\log \\cd{\\pi_\\theta(a)}, \\qquad \\frac{\\partial \\log \\pi_\\theta(a)}{\\partial \\theta_k} = \\mathbb{1}[k = a] - \\cd{\\pi_\\theta(k)}'}</MB>
        <p>
          Read it as: <M>{'\\cb{r} - b'}</M> says how much better than expected this pull was (<M>b</M> is the <strong>baseline</strong>, here the average reward so far). The pulled arm{' '}
          <M>a</M> gets pushed by <M>{'(1 - \\pi_a)'}</M> times that surprise; every other arm <M>k</M> gets pushed the opposite way by <M>{'\\pi_k'}</M> times it.{' '}
          <M>{'\\mathbb{1}[k = a]'}</M> is 1 when <M>k</M> is the pulled arm and 0 otherwise.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Start uniform, <M>{'\\theta = (0, 0, 0)'}</M>, so each <M>{'\\pi = 1/3'}</M>. The agent pulls B and gets <M>{'r = 2.5'}</M>; the baseline is <M>{'b = 1.5'}</M>; <M>{'\\alpha = 0.1'}</M>.
          </p>
          <ol>
            <li>
              Surprise: <M>{'r - b = 1.0'}</M>.
            </li>
            <li>
              Arm B: <M>{'\\Delta\\theta_B = 0.1 \\cdot 1.0 \\cdot (1 - \\tfrac13) = +0.0667'}</M>.
            </li>
            <li>
              Arms A and C: <M>{'\\Delta\\theta = 0.1 \\cdot 1.0 \\cdot (0 - \\tfrac13) = -0.0333'}</M> each.
            </li>
            <li>
              New chance of B: <M>{'\\frac{e^{0.0667}}{e^{0.0667} + 2e^{-0.0333}} = \\frac{1.069}{1.069 + 1.934} \\approx 0.356'}</M>, up from 0.333.
            </li>
          </ol>
          <p style={{ margin: 0 }}>The side panel of Figure 1 does exactly this arithmetic after every pull; the three pushes always add to zero.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="The log-derivative trick">
        <p>
          We need <M>{'\\nabla_\\theta J'}</M>, but <M>J</M> is an average over random actions, and the agent never sees the probabilities of rewards. The trick rewrites the gradient as an
          average the agent <em>can</em> sample. Let <M>{'\\bar r(a)'}</M> be arm <M>a</M>’s mean reward.
        </p>
        <Steps
          rows={[
            ['J(\\theta) = \\sum_a \\pi_\\theta(a)\\,\\bar r(a)', 'Average reward: each arm’s mean, weighted by how often it is pulled.'],
            ['\\nabla J = \\sum_a \\nabla\\pi_\\theta(a)\\;\\bar r(a)', 'Only the probabilities depend on θ; the mean rewards do not.'],
            ['\\nabla \\pi_\\theta(a) = \\pi_\\theta(a)\\,\\nabla \\log \\pi_\\theta(a)', 'Chain rule: ∇log π = ∇π / π. Multiply both sides by π.'],
            ['\\nabla J = \\sum_a \\pi_\\theta(a)\\,\\bar r(a)\\,\\nabla\\log\\pi_\\theta(a) = \\E_{a\\sim\\pi}\\big[\\,r\\,\\nabla\\log\\pi_\\theta(a)\\,\\big]', 'The sum is again weighted by π, so it is an average over pulls. One pull gives r ∇log π(a), an unbiased estimate.'],
            ['\\E_{a\\sim\\pi}\\big[\\,b\\,\\nabla\\log\\pi_\\theta(a)\\,\\big] = b\\,\\nabla\\textstyle\\sum_a \\pi_\\theta(a) = b\\,\\nabla 1 = 0', 'Subtracting any baseline b that does not depend on the action changes nothing on average.'],
            ['\\log\\pi_\\theta(a) = \\theta_a - \\log\\textstyle\\sum_b e^{\\theta_b} \\;\\Rightarrow\\; \\frac{\\partial}{\\partial\\theta_k} = \\mathbb{1}[k=a] - \\pi_\\theta(k)', 'For softmax: differentiate θ_a (gives the indicator) and the log-sum-exp (gives the softmax itself).'],
          ]}
        />
        <p>
          The baseline leaves the average push untouched but can shrink its spread enormously. Figure 2 shows 240 single-pull estimates at the starting policy, with and without it.
        </p>
      </Section>

      <Predict
        prompt={<>In Figure 2, raise “add to every reward” from 0 to 8. What happens to the no-baseline row?</>}
        answer={1}
        why="The average push stays the same, but every single push now carries that extra 8, so the pushes jump around much more."
        options={['Its average moves right', 'It spreads out, average unchanged', 'Nothing changes']}
        reveal="Adding a constant to every reward does not change which arm is best, so the true gradient cannot change."
      />
      <VarianceFigure no="2" />

      <Section id="sequences" no="§5" title="Episodes, stochastic policies and actor-critic">
        <p>
          With several steps per episode, each action is credited with the return that followed it, <M>{'\\cb{G_t}'}</M> (the sum of rewards from step <M>t</M> on; no discount here, since with one the exact gradient gets an extra factor <M>{'\\gamma^t'}</M> in every term):
        </p>
        <MB>{'\\nabla J = \\E\\Big[\\sum_t (\\cb{G_t} - b(s_t))\\,\\nabla_\\theta\\log\\pi_\\theta(a_t \\mid s_t)\\Big]'}</MB>
        <p>
          Figure 3 uses a famous small task. Three cells and a goal, −1 per move. The agent cannot tell the cells apart, so it uses one coin everywhere: go right with probability{' '}
          <M>p</M>. In the middle cell the floor is mirrored, so “right” goes left. Always-right loops forever; always-left never leaves the start. The best policy is{' '}
          <em>random</em>, about 59% right, something no greedy value-based method can represent.
        </p>
        <p>
          An <strong>actor-critic</strong> learns the baseline too. The critic is a value estimate <M>{'\\cd{\\hat V(s)}'}</M> trained like Q-learning’s TD target; the actor uses the TD
          error <M>{'\\cc{\\delta} = \\cb{r} + \\gamma\\cd{\\hat V(s\')} - \\cd{\\hat V(s)}'}</M> in place of <M>{'G_t - b'}</M>, so it can update after every move instead of waiting for the
          episode to end.
        </p>
        <CorridorFigure no="3" />
        <Deeper title="Why can a random policy be optimal here?">
          <p>
            Solving the Bellman equations for the three cells gives the exact expected return <M>{'J(p) = \\frac{2p - 4}{p(1-p)}'}</M>. It is −∞ at both ends (stuck forever) and peaks
            where its derivative vanishes, <M>{'p^2 - 4p + 2 = 0'}</M>, so <M>{'p^* = 2 - \\sqrt2 \\approx 0.586'}</M> with <M>{'J \\approx -11.66'}</M>. Because the agent cannot see which
            cell it is in and keeps no memory of its moves, mixing the two actions is the best it can do. Policy gradients find this mixture by following the slope of <M>{'J'}</M>.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Tuning language models.</strong> RLHF fine-tunes a chat model with PPO, a policy-gradient method with a learned critic. Newer methods such as GRPO sample several
            answers to the same prompt and use their average reward as the baseline, the same idea as in Figure 2. They also divide by the spread of those rewards.
          </p>
          <p>
            <strong>Continuous control.</strong> Robots choose real-valued torques. A Gaussian policy outputs a mean and spread, and the same <M>{'\\nabla\\log\\pi'}</M> trick gives its
            gradient, where Q-learning’s max over actions would be awkward.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Game playing.</strong> AlphaGo’s policy network was improved by policy gradients from self-play, alongside a value network acting as critic.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Skipping the baseline when rewards are all positive.</strong> Every pulled action then gets pushed up, and luck decides which one runs away with the probability.
              Figure 2 at offset 8 shows the damage.
            </>,
            <>
              <strong>Using a baseline that depends on the action taken.</strong> The proof that it averages to zero needs <M>b</M> to be the same whichever action was chosen. A
              state-dependent <M>{'b(s)'}</M> is fine; <M>{'b(s, a)'}</M> biases the gradient.
            </>,
            <>
              <strong>A learning rate so large the policy collapses.</strong> Once one probability reaches nearly 1, the others are almost never sampled, their gradients vanish, and
              learning stops, possibly on the wrong action.
            </>,
            <>
              <strong>Confusing <M>{'\\nabla\\log\\pi'}</M> with <M>{'\\nabla\\pi'}</M>.</strong> The extra <M>{'1/\\pi'}</M> is what corrects for rare actions being sampled rarely: when
              they do occur, their update is larger.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="pinew"
          prompt={
            <>
              Three arms, <M>{'\\theta = (0, 0, 0)'}</M>. Arm B is pulled with <M>{'r - b = 1.0'}</M> and <M>{'\\alpha = 0.1'}</M>. What is the new probability of B? Three decimals.
            </>
          }
          answer={0.356}
          tol={0.004}
          hint="B gains 0.1 × 1.0 × (1 − 1/3); A and C each lose 0.1 × 1.0 × 1/3. Then apply softmax."
          solution={<M>{'\\frac{e^{0.0667}}{e^{0.0667} + 2e^{-0.0333}} = \\frac{1.0690}{1.0690 + 1.9344} \\approx 0.356'}</M>}
        />
        <NumQ
          id="glog"
          prompt={
            <>
              The policy is <M>{'\\pi = (0.5, 0.3, 0.2)'}</M>. Arm C (the third) is pulled and <M>{'r - b = -2'}</M>. What is the gradient estimate’s component for <M>{'\\theta_C'}</M>?
            </>
          }
          answer={-1.6}
          tol={0.001}
          hint="Component k is (r − b)(1[k = a] − π_k). Here k = a = C."
          solution={<M>{'(-2)(1 - 0.2) = -1.6'}</M>}
        />
        <MCQ
          id="unbiased"
          prompt="Why does subtracting a baseline b not bias the policy gradient?"
          choices={[
            { t: 'Because the average of ∇log π over actions drawn from π is zero', ok: true, why: 'Σ π ∇log π = Σ ∇π = ∇1 = 0, so b times it vanishes on average while the spread of the estimate can shrink.' },
            { t: 'Because b is small compared with the rewards', why: 'b can be large; in Figure 2 it is 5.5 with the offset at 4. Its size does not matter, only that it does not depend on the action.' },
            { t: 'Because b is subtracted from every arm’s preference equally', why: 'b multiplies the push vector e_a − π, which differs per arm. The cancellation happens only on average.' },
          ]}
        />
        <MCQ
          id="critic"
          prompt="In actor-critic, what does the critic contribute?"
          choices={[
            { t: 'A learned estimate of how good each state is', ok: true, why: 'The critic’s δ = r + γV̂(s′) − V̂(s) is a lower-variance (slightly biased) stand-in for the full return minus a baseline.' },
            { t: 'The actions the agent takes', why: 'The actor (the policy) chooses actions; the critic only judges them.' },
            { t: 'An exact model of the environment’s probabilities', why: 'Neither part needs the model; the critic learns values from experience, like Q-learning.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        This completes the reinforcement-learning chapter: describe the problem as an MDP, plan with Bellman backups when the model is known, learn values from experience when it is
        not, and differentiate expected reward directly when the policy itself is what you want to shape.
      </Callout>
    </>
  )
}
