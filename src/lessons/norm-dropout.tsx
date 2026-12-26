import { useEffect, useMemo, useState } from 'react'
import { axisStats, dropout, dropoutMask, gradNorms, normalize, type NormAxis } from '../math/norm-dropout'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Plot, pathOf, ticks } from '../ui/Plot'
import { MatrixView } from '../ui/viz'
import { useGlide } from '../ui/motion'
import { M, MB, fmt, tex } from '../ui/Tex'

const EPS = 1e-5
const X0 = [
  [3, 1, 5, -1, 2],
  [3, 1.5, 12, -3, 2.5],
  [7, 0.5, 9, -2, 1],
  [7, 1.2, 15, -0.5, 3],
]
const ROWS = ['s₁', 's₂', 's₃', 's₄']
const COLS = ['f₁', 'f₂', 'f₃', 'f₄', 'f₅']
const sum = (a: number[]) => a.reduce((s, x) => s + x, 0)
const par = (x: number) => (x < 0 ? `(${fmt(x, 1)})` : fmt(x, 1))

const STAGES = [
  { v: 0, l: 'x' },
  { v: 1, l: 'x − μ' },
  { v: 2, l: '÷ σ' },
  { v: 3, l: '× γ + β' },
]

/**
 * The signature view: one lane per normalization group (a column for batch norm, a row for layer norm).
 * Dots glide through the four stages of the formula, and each lane's mean tick and ±1 sd bar are recomputed
 * from the dots on screen, so you watch misaligned lanes line up.
 */
function MorphLanes({ X, axis, gamma, beta, stage, sel }: { X: number[][]; axis: NormAxis; gamma: number; beta: number; stage: number; sel: number }) {
  const { mu, xhat } = normalize(X, axis, 1, 0, EPS)
  const bn = axis === 'batch'
  const G = bn ? X[0].length : X.length
  const lane = (g: number) => (bn ? X.map((_, i) => [i, g]) : X[0].map((_, j) => [g, j]))
  const val = (i: number, j: number) => {
    const g = bn ? j : i
    return stage === 0 ? X[i][j] : stage === 1 ? X[i][j] - mu[g] : stage === 2 ? xhat[i][j] : gamma * xhat[i][j] + beta
  }
  const flat: number[] = []
  for (let g = 0; g < G; g++) for (const [i, j] of lane(g)) flat.push(val(i, j))
  const ext = stage === 3 ? [beta - gamma, beta + gamma] : stage > 0 ? [0] : []
  let lo = Math.min(...flat, ...ext)
  let hi = Math.max(...flat, ...ext)
  const pd = (hi - lo) * 0.08 + 0.2
  lo -= pd
  hi += pd
  const shown = useGlide([...flat, lo, hi], 0.05)
  const [L0, H0] = shown.slice(-2)
  const W = 560
  const top = 18
  const lh = 30
  const H = top + G * lh + 26
  const x = (t: number) => 54 + ((t - L0) / (H0 - L0)) * (W - 70)
  const per = bn ? X.length : X[0].length
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Each normalization group drawn as a lane of dots, moving through the steps of the formula" style={{ display: 'block', marginTop: 10 }}>
      {ticks(L0, H0, 7).map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={top - 6} y2={H - 22} stroke="var(--grid)" />
          <text x={x(t)} y={H - 8} textAnchor="middle" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
            {String(t).replace('-', '−')}
          </text>
        </g>
      ))}
      {stage === 3 && (
        <g style={{ transition: 'opacity 300ms' }}>
          <rect x={x(beta - gamma)} y={top - 6} width={Math.max(0, x(beta + gamma) - x(beta - gamma))} height={G * lh + 2} fill="var(--ca)" fillOpacity={0.06} />
          <line x1={x(beta)} x2={x(beta)} y1={top - 6} y2={H - 22} stroke="var(--ca)" strokeWidth={1.2} />
          <text x={x(beta) + 4} y={top + 2} style={{ font: 'italic 12px var(--serif)', fill: 'var(--ca)' }}>
            β
          </text>
        </g>
      )}
      {Array.from({ length: G }, (_, g) => {
        const cy = top + g * lh + lh / 2
        const pts = shown.slice(g * per, (g + 1) * per)
        const m = pts.reduce((s2, t) => s2 + t, 0) / per
        const sd = Math.sqrt(pts.reduce((s2, t) => s2 + (t - m) ** 2, 0) / per)
        const on = g === sel
        const c = stage === 3 ? 'var(--cd)' : 'var(--cb)'
        return (
          <g key={g} opacity={on ? 1 : 0.55}>
            <text x={8} y={cy + 4} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
              {bn ? COLS[g] : ROWS[g]}
            </text>
            <line x1={x(m - sd)} x2={x(m + sd)} y1={cy} y2={cy} stroke={c} strokeWidth={6} strokeOpacity={0.16} strokeLinecap="round" />
            <line x1={x(m)} x2={x(m)} y1={cy - 9} y2={cy + 9} stroke={c} strokeWidth={1.4} />
            {pts.map((t, k) => (
              <circle key={k} cx={x(t)} cy={cy + (k - (per - 1) / 2) * 2.2} r={on ? 4.2 : 3.6} fill={on ? c : 'var(--sheet)'} stroke={c} strokeWidth={1.2} />
            ))}
          </g>
        )
      })}
      <text x={W - 16} y={top - 6} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
        {`one lane per ${bn ? 'feature (column)' : 'sample (row)'} · tick = mean · band = ±1 sd`}
      </text>
    </svg>
  )
}

export function NormFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('norm-dropout-fig1', { axis: 'batch' as NormAxis, gamma: 1, beta: 0, i: 3, j: 0, outlier: false, stage: 3 })
  const [playing, setPlaying] = useState(false)
  useLoop(() => set((s) => (s.stage >= 3 ? (setPlaying(false), s) : { ...s, stage: s.stage + 1 })), playing, 0.9)
  const X = st.outlier ? X0.map((r, i) => r.map((v, j) => (i === 3 && j === 2 ? 45 : v))) : X0
  const { Y, mu, v } = normalize(X, st.axis, st.gamma, st.beta, EPS)
  const bn = st.axis === 'batch'
  const g = bn ? st.j : st.i
  const inGroup = (i: number, j: number) => (bn ? j === st.j : i === st.i)
  const grp = bn ? X.map((r) => r[st.j]) : X[st.i]
  const x = X[st.i][st.j]
  const sd = Math.sqrt(v[g] + EPS)
  const after = axisStats(Y)
  const sub = bn ? `_{${st.j + 1}}` : `_{${st.i + 1}}`
  const live = `\\begin{aligned}\\mu${sub} &= \\tfrac{1}{${grp.length}}(${grp.map(par).join('+')}) = ${fmt(mu[g])}\\\\ \\sigma${sub}^2 &= ${fmt(v[g])}\\\\ \\cd{y} &= \\ca{${fmt(st.gamma)}}\\cdot\\frac{\\cb{${fmt(x, 1)}} - ${fmt(mu[g])}}{${fmt(sd)}} + \\ca{${fmt(st.beta)}} = \\cd{${fmt(Y[st.i][st.j])}}\\end{aligned}`
  const list = (a: number[]) => a.map((m) => fmt(m, 2).replace('-', '−')).join('  ')
  return (
    <Figure
      no={no}
      title="Batch norm and layer norm on a 4 × 5 activation matrix"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.axis} label="Normalization" options={[{ v: 'batch', l: 'Batch norm' }, { v: 'layer', l: 'Layer norm' }]} onChange={(a) => set((s) => ({ ...s, axis: a }))} />
          <Slider label="\gamma \text{ (scale)}" value={st.gamma} min={0.2} max={3} digits={2} color="var(--ca)" onChange={(x) => set((s) => ({ ...s, gamma: x }))} />
          <Slider label="\beta \text{ (shift)}" value={st.beta} min={-2} max={2} digits={2} color="var(--ca)" onChange={(x) => set((s) => ({ ...s, beta: x }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(live, true) }} />
          <div style={{ font: '500 12px/1.6 var(--mono)' }}>
            <div className="hint">Column means after:</div>
            <div style={{ color: bn ? 'var(--cd)' : 'var(--ink-2)' }}>{list(after.colMean)}</div>
            <div className="hint">Row means after:</div>
            <div style={{ color: bn ? 'var(--ink-2)' : 'var(--cd)' }}>{list(after.rowMean)}</div>
          </div>
          <div className="hint">
            {bn
              ? 'Batch norm: every column (one feature across the batch) now has mean β and spread γ. Rows do not.'
              : 'Layer norm: every row (one sample across its features) now has mean β and spread γ. Columns do not.'}{' '}
            Click any cell to pick its {bn ? 'column' : 'row'}.
          </div>
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={() => (set((s) => ({ ...s, stage: 0 })), setPlaying(true))} disabled={playing}>
            <Icon name="play" size={13} /> Play the steps
          </button>
          <Seg value={st.stage} label="Step of the formula" options={STAGES} onChange={(k) => (setPlaying(false), set((s) => ({ ...s, stage: k })))} />
          <Toggle checked={st.outlier} onChange={(b) => set((s) => ({ ...s, outlier: b }))}>
            Outlier: s₄’s f₃ = 45
          </Toggle>
        </>
      }
    >
      <div style={{ display: 'flex', gap: 18, flexWrap: 'wrap', justifyContent: 'center' }}>
        <MatrixView A={X} color="var(--cb)" rows={ROWS} cols={COLS} digits={1} cell={40} highlight={inGroup} onCell={(i, j) => set((s) => ({ ...s, i, j }))} label={<M>{'\\cb{X}\\text{ before (batch × features)}'}</M>} />
        <MatrixView A={Y} color="var(--cd)" rows={ROWS} cols={COLS} digits={2} cell={40} highlight={inGroup} onCell={(i, j) => set((s) => ({ ...s, i, j }))} label={<M>{'\\cd{Y}\\text{ after}'}</M>} />
      </div>
      <MorphLanes X={X} axis={st.axis} gamma={st.gamma} beta={st.beta} stage={st.stage} sel={g} />
    </Figure>
  )
}

const ACT = [0.8, 1.2, 0.5, 1.5, 1.0, 0.7, 1.3, 0.9, 0.6, 1.1]

const SUBS = ['₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉', '₁₀']

export function DropoutFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('norm-dropout-fig2', { p: 0.5, scaled: true, mode: 'train', sel: 1 })
  // Transient: the current mask's seed and a running average over every mask drawn so far.
  const [run, setRun] = useState({ seed: 1, n: 0, acc: ACT.map(() => 0) })
  const [playing, setPlaying] = useState(false)
  const train = st.mode === 'train'
  const maskOf = (seed: number) => (train ? dropoutMask(ACT.length, st.p, mulberry32(seed * 7919)) : ACT.map(() => 1))
  const mask = maskOf(run.seed)
  const y = train ? dropout(ACT, mask, st.p, st.scaled) : ACT
  const draw = () =>
    setRun((r) => {
      const seed = r.seed + 1
      const yy = train ? dropout(ACT, maskOf(seed), st.p, st.scaled) : ACT
      return { seed, n: r.n + 1, acc: r.acc.map((s2, k) => s2 + yy[k]) }
    })
  useLoop(draw, playing, 6)
  const clear = () => setRun((r) => ({ ...r, n: 0, acc: ACT.map(() => 0) }))
  useEffect(clear, [st.p, st.scaled, st.mode])
  const avg = run.n ? run.acc.map((s2) => s2 / run.n) : null
  const yS = useGlide(y, 0.02, 320)
  const W = 560
  const H = 270
  const cw = (W - 50) / ACT.length
  const ymax = Math.max(...ACT) * (st.scaled && train ? 1 / Math.max(0.1, 1 - st.p) : 1) * 1.08
  const by = (val: number) => 238 - (Math.min(val, ymax) / ymax) * 170
  const k = st.scaled ? 1 / (1 - st.p) : 1
  const i = st.sel
  const eq = train
    ? `\\cd{y_{${i + 1}}} = \\frac{m_{${i + 1}}\\,\\cb{a_{${i + 1}}}}{${st.scaled ? `1-\\ca{p}` : '1'}} = \\frac{${mask[i]}\\cdot\\cb{${fmt(ACT[i], 1)}}}{${st.scaled ? fmt(1 - st.p) : '1'}} = \\cd{${fmt(y[i])}}`
    : `\\cd{y_{${i + 1}}} = \\cb{a_{${i + 1}}} = \\cd{${fmt(ACT[i], 1)}}`
  const ev = train ? `\\E[\\cd{y_{${i + 1}}}] = (1-\\ca{p})\\cdot ${fmt(ACT[i] * k)} + \\ca{p}\\cdot 0 = ${fmt((1 - st.p) * ACT[i] * k)}` : ''
  return (
    <Figure
      no={no}
      title="Dropout on one layer: one mask, and the average over many"
      actions={
        <button className="btn ghost" onClick={() => (reset(), clear(), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.mode} label="Mode" options={[{ v: 'train', l: 'Training' }, { v: 'test', l: 'Test' }]} onChange={(m) => set((s) => ({ ...s, mode: m }))} />
          <Slider label="p \text{ (drop probability)}" value={st.p} min={0} max={0.9} digits={2} color="var(--ca)" onChange={(x) => set((s) => ({ ...s, p: x }))} />
          <Toggle checked={st.scaled} onChange={(b) => set((s) => ({ ...s, scaled: b }))}>
            Scale survivors by <M>{'1/(1-p)'}</M>
          </Toggle>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(eq + (ev ? `\\\\[4pt] ${ev}` : ''), true) }} />
          <Readout
            rows={[
              ['Units kept', `${mask.reduce((s2, m) => s2 + m, 0)} of ${ACT.length}`],
              [<Key c="cb">{'\\textstyle\\sum a_i\\text{ (input)}'}</Key>, fmt(sum(ACT))],
              [<Key c="cd">{'\\textstyle\\sum y_i\\text{ (this mask)}'}</Key>, fmt(sum(y))],
              [<Key c="ce">{`\\textstyle\\text{average over ${run.n} masks}`}</Key>, avg ? fmt(sum(avg)) : '…'],
            ]}
          />
          <div className="hint">
            {!train
              ? 'At test time every unit is on and nothing is rescaled.'
              : st.scaled
                ? 'Press Play. Each mask is very different, but the violet running averages settle onto the blue outlines: on average the layer passes its input through unchanged.'
                : 'Without rescaling the violet averages settle at (1 − p) of the blue outlines. At test time, with every unit on, the next layer would see bigger numbers than in training.'}
          </div>
        </>
      }
      foot={<PlayBar playing={playing} onPlay={setPlaying} onStep={draw} stepLabel="New mask" onReset={() => (setPlaying(false), clear())} counter={`${run.n} masks averaged`} disabled={!train} />}
    >
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Layer of units with a dropout mask" style={{ display: 'block' }}>
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <line x1={40} x2={W - 6} y1={by(t * ymax)} y2={by(t * ymax)} stroke="var(--grid)" />
            <text x={34} y={by(t * ymax) + 3.5} textAnchor="end" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
              {+(t * ymax).toFixed(1)}
            </text>
          </g>
        ))}
        {ACT.map((a, n) => {
          const cx = 44 + (n + 0.5) * cw
          const on = mask[n] === 1
          return (
            <g key={n} tabIndex={0} role="button" aria-label={`Unit ${n + 1}: ${on ? 'kept' : 'dropped'}`} onClick={() => set((s) => ({ ...s, sel: n }))} onKeyDown={(e) => e.key === 'Enter' && set((s) => ({ ...s, sel: n }))} style={{ cursor: 'pointer', outline: 'none' }}>
              <rect x={cx - cw / 2} y={4} width={cw} height={H - 8} fill={n === i ? 'color-mix(in oklab, var(--ink) 6%, transparent)' : 'transparent'} rx={4} />
              <circle cx={cx} cy={26} r={12} fill={on ? 'var(--cd)' : 'var(--sheet)'} stroke={on ? 'var(--cd)' : 'var(--ink-4)'} strokeDasharray={on ? undefined : '3 3'} strokeWidth={1.3} style={{ transition: 'fill 200ms, stroke 200ms' }} />
              <path d={`M${cx - 5} 21 L${cx + 5} 31 M${cx + 5} 21 L${cx - 5} 31`} stroke="var(--ink-3)" strokeWidth={1.3} style={{ opacity: on ? 0 : 1, transition: 'opacity 200ms' }} />
              <rect x={cx - cw * 0.3} y={by(yS[n])} width={cw * 0.6} height={Math.max(0, 238 - by(yS[n]))} fill="var(--cd)" fillOpacity={0.7} rx={2} />
              <rect x={cx - cw * 0.3} y={by(a)} width={cw * 0.6} height={238 - by(a)} fill="none" stroke="var(--cb)" strokeWidth={1.2} strokeDasharray="4 3" rx={2} />
              {avg && <line x1={cx - cw * 0.42} x2={cx + cw * 0.42} y1={by(avg[n])} y2={by(avg[n])} stroke="var(--ce)" strokeWidth={2.2} strokeLinecap="round" />}
              <text x={cx} y={256} textAnchor="middle" style={{ font: 'italic 12px var(--serif)', fill: 'var(--ink-2)' }}>
                {`a${SUBS[n]}`}
              </text>
            </g>
          )
        })}
        <line x1={40} x2={W - 6} y1={238} y2={238} stroke="var(--ink-3)" />
        <text x={W - 8} y={14} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
          <tspan fill="var(--cb)">dashed = input a</tspan> · <tspan fill="var(--cd)">bar = output y</tspan> · <tspan fill="var(--ce)">line = running average</tspan>
        </text>
      </svg>
    </Figure>
  )
}

const log10 = (x: number) => Math.log10(Math.max(x, 1e-300))
const sci = (x: number) => (x === 0 ? '0' : x < 0.01 || x > 999 ? `${(x / 10 ** Math.floor(Math.log10(x))).toFixed(1)}\\times10^{${Math.floor(Math.log10(x))}}` : fmt(x))

export function ResidualFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('norm-dropout-fig3', { L: 30, sigma: 0.5, scaled: false, seed: 1 })
  const alpha = st.scaled ? 1 / Math.sqrt(st.L) : 1
  const plain = useMemo(() => gradNorms(st.L, 16, st.sigma, st.seed, false), [st.L, st.sigma, st.seed])
  const res = useMemo(() => gradNorms(st.L, 16, st.sigma, st.seed, true, alpha), [st.L, st.sigma, st.seed, alpha])
  // Animated backward pass: the gradient is revealed layer by layer from the output (l = L) to the input.
  const [front, setFront] = useState(0)
  const [playing, setPlaying] = useState(false)
  useLoop(() => setFront((f) => (f <= 0 ? (setPlaying(false), 0) : f - 1)), playing, Math.max(8, st.L / 2.5))
  const f0 = Math.min(front, st.L)
  const pts = (g: number[]) => g.map((v, l) => [l, log10(v)]).filter(([l]) => l >= f0)
  return (
    <Figure
      no={no}
      title="Gradient size at each layer: plain stack versus residual stack"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="L \text{ (depth)}" value={st.L} min={2} max={50} step={1} digits={0} color="var(--ca)" onChange={(x) => set((s) => ({ ...s, L: Math.round(x) }))} />
          <Slider label="\sigma \text{ (weight scale)}" value={st.sigma} min={0.2} max={2} digits={2} color="var(--ca)" onChange={(x) => set((s) => ({ ...s, sigma: x }))} />
          <Seg value={st.scaled ? 's' : '1'} label="Branch scale" options={[{ v: '1', l: 'x + F(x)' }, { v: 's', l: 'x + F(x)/√L' }]} onChange={(b) => set((s) => ({ ...s, scaled: b === 's' }))} />
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className="btn primary" onClick={() => (setFront(st.L), setPlaying(true))} disabled={playing}>
              <Icon name="play" size={13} /> Backpropagate
            </button>
            <button className="btn" onClick={() => set((s) => ({ ...s, seed: s.seed + 1 }))}>
              <Icon name="shuffle" size={14} /> New weights
            </button>
          </div>
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(`\\begin{aligned}\\text{plain: } \\|\\cc{\\mathbf g_0}\\| &= ${sci(plain[0])}\\\\ \\text{residual: } \\|\\cc{\\mathbf g_0}\\| &= ${sci(res[0])}\\end{aligned}`, true),
            }}
          />
          <Readout
            rows={[
              [<Key c="ce">{'\\text{plain, at input}'}</Key>, `10^${fmt(log10(plain[0]), 1)}`],
              [<Key c="cc">{'\\text{residual, at input}'}</Key>, `10^${fmt(log10(res[0]), 1)}`],
            ]}
          />
          <div className="hint">
            The gradient starts with size 1 at the output (right) and is multiplied by one layer’s derivative per step as it travels left. Height −4 on this axis means 10⁻⁴ = 0.0001.
          </div>
        </>
      }
    >
      <Plot dom={[0, st.L, -12, 3]} aspect={1.7} maxH={400} label="Log gradient norm by layer" xlabel="layer l (0 = input)" ylabel="log₁₀ ‖gradient‖">
        {(s) => (
          <>
            <path d={pathOf(s, pts(plain))} fill="none" stroke="var(--ce)" strokeWidth={1.8} strokeLinejoin="round" />
            <path d={pathOf(s, pts(res))} fill="none" stroke="var(--cc)" strokeWidth={1.8} strokeLinejoin="round" />
            {st.L <= 30 &&
              plain.map((v, l) =>
                l < f0 ? null : (
                  <g key={l}>
                    <circle cx={s.x(l)} cy={s.y(log10(v))} r={2.3} fill="var(--ce)" />
                    <circle cx={s.x(l)} cy={s.y(log10(res[l]))} r={2.3} fill="var(--cc)" />
                  </g>
                ),
              )}
            {[
              { g: plain, c: 'var(--ce)', t: 'plain' },
              { g: res, c: 'var(--cc)', t: 'residual' },
            ].map(({ g, c, t }) => {
              const yv = Math.max(-11.4, Math.min(2.4, log10(g[f0])))
              return (
                <g key={t}>
                  <circle cx={s.x(f0)} cy={s.y(yv)} r={playing ? 5 : 0} fill={c} style={{ transition: 'r 200ms' }} />
                  <text x={s.x(f0) + (f0 > st.L * 0.75 ? -8 : 8)} y={s.y(yv) + (t === 'plain' ? 14 : -8)} textAnchor={f0 > st.L * 0.75 ? 'end' : 'start'} style={{ font: '600 12px var(--sans)', fill: c }}>
                    {t}
                  </text>
                </g>
              )
            })}
            <text x={s.x(st.L) - 6} y={s.y(2.2)} textAnchor="end" style={{ font: '12px var(--sans)', fill: 'var(--ink-3)' }}>
              ← gradient flows this way
            </text>
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <NormFigure />
    <DropoutFigure />
    <ResidualFigure />
  </>
)

export default function NormDropout() {
  return (
    <>
      <Question>Stack fifty layers and training often stalls: numbers drift, gradients fade, the network memorizes. Which three small tricks make deep networks trainable?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Each layer of a network feeds the next. If one layer outputs numbers around 100 and the next expects numbers around 1, learning gets slow and unstable. <strong>Normalization</strong>{' '}
          fixes this by re-centring and re-scaling a layer’s outputs to mean 0 and spread 1, then letting the network pick its own scale.
        </p>
        <p>
          <strong>Dropout</strong> switches off random units during training, so the network cannot lean on any single one. <strong>Residual connections</strong> give every layer a shortcut
          that skips it, so the training signal has a direct road back to early layers. This lesson takes each in turn, with a figure you can poke.
        </p>
      </Section>

      <Section id="norm" no="§2" title="Batch norm and layer norm">
        <p>
          The <Term t="activation">activations</Term> of a layer for a batch of inputs form a <Term t="matrix">matrix</Term> <M>{'\\cb{X}'}</M>: one row per sample in the batch, one column
          per feature. Both methods do the same arithmetic. They differ only in <em>which numbers they average together</em>.
        </p>
        <ul>
          <li>
            <strong>Batch norm</strong> averages down each <strong>column</strong>: one feature, across all samples in the batch.
          </li>
          <li>
            <strong>Layer norm</strong> averages along each <strong>row</strong>: one sample, across all its features.
          </li>
        </ul>

      <Predict
        prompt={
          <>
            Switch Figure 1 from batch norm to layer norm. After layer norm, which means will all equal <M>{'\\ca{\\beta}'}</M>?
          </>
        }
        answer={1}
        why="Layer norm works on one example at a time, and each example is a row. So it resets the average of every row to β. Batch norm does the same for every column."
        options={['Each column’s mean', 'Each row’s mean', 'Both']}
        reveal="Watch the two lists of means under the equation. Only one list turns into copies of β."
      />
      <NormFigure no="1" />
      <p>
        The lanes under the matrices are the heart of it. Each lane holds one group of numbers that get averaged together; the tick marks its mean and the pale band spans one
        standard deviation either side. Press <strong>Play the steps</strong>: subtracting the mean <M>{'\\mu'}</M> slides every tick to 0, dividing by the standard deviation <M>{'\\sigma'}</M> squeezes every band to
        the same width, and <M>{'\\ca{\\gamma}'}</M>, <M>{'\\ca{\\beta}'}</M> then stretch and slide all lanes together. Lanes that started at wildly different places end up lined up.
      </p>

      <p>
        Write <M>{'\\cb{x_{ij}}'}</M> for the number in row <M>i</M> (sample) and column <M>j</M> (feature), with <M>B</M> rows. Batch norm first finds each column’s mean{' '}
        <M>{'\\mu_j'}</M> (the average) and variance <M>{'\\sigma_j^2'}</M> (the average squared distance from that mean):
      </p>
      <MB>{'\\mu_j = \\frac{1}{B}\\sum_{i=1}^{B} \\cb{x_{ij}}, \\qquad \\sigma_j^2 = \\frac{1}{B}\\sum_{i=1}^{B} (\\cb{x_{ij}} - \\mu_j)^2'}</MB>
      <p>
        In words: add up the column and divide by how many there are; then do the same with the squared gaps from that average. The square root <M>{'\\sigma_j'}</M> is the standard
        deviation, the typical gap. Then each number is standardized and given a new scale and shift:
      </p>
      <MB>{'\\hat x_{ij} = \\frac{\\cb{x_{ij}} - \\mu_j}{\\sqrt{\\sigma_j^2 + \\varepsilon}}, \\qquad \\cd{y_{ij}} = \\ca{\\gamma}\\,\\hat x_{ij} + \\ca{\\beta}'}</MB>
      <p>
        Read it as: subtract the column’s average, divide by its typical gap, then stretch by <M>{'\\ca{\\gamma}'}</M> and slide by <M>{'\\ca{\\beta}'}</M>. The tiny constant{' '}
        <M>{'\\varepsilon'}</M> (here <M>{'10^{-5}'}</M>) only prevents division by zero. <M>{'\\ca{\\gamma}'}</M> and <M>{'\\ca{\\beta}'}</M> are learned{' '}
        <Term t="parameter">parameters</Term> (in real layers, one pair per feature). Layer norm is the same formula with the roles swapped: average over <M>j</M> within a row instead.
      </p>

      <Worked>
        <p style={{ margin: 0 }}>
          Set <M>{'\\ca{\\gamma} = 2'}</M>, <M>{'\\ca{\\beta} = 0.5'}</M>, batch norm, and click cell <M>{'(s_4, f_1)'}</M> in Figure 1. Column <M>{'f_1'}</M> is <M>{'(3, 3, 7, 7)'}</M>.
        </p>
        <ol>
          <li>
            Mean: <M>{'\\mu_1 = (3+3+7+7)/4 = 5'}</M>.
          </li>
          <li>
            Variance: gaps are <M>{'-2, -2, 2, 2'}</M>; squares are all 4; average <M>{'\\sigma_1^2 = 4'}</M>, so <M>{'\\sigma_1 = 2'}</M>.
          </li>
          <li>
            Standardize <M>{'x = 7'}</M>: <M>{'(7-5)/2 = 1'}</M>. The column becomes <M>{'(-1, -1, 1, 1)'}</M>.
          </li>
          <li>
            Scale and shift: <M>{'2\\cdot 1 + 0.5 = 2.5'}</M>. The whole column becomes <M>{'(-1.5, -1.5, 2.5, 2.5)'}</M>, mean 0.5, standard deviation 2.
          </li>
        </ol>
        <p style={{ margin: 0 }}>
          Now switch to layer norm and click <M>{'(s_1, f_1)'}</M>. Row <M>{'s_1 = (3, 1, 5, -1, 2)'}</M> has mean 2 and variance 4, so <M>{'3 \\mapsto 2\\cdot\\frac{3-2}{2} + 0.5 = 1.5'}</M>.
        </p>
      </Worked>

      <p>Why does standardizing always land on mean 0 and spread 1? Two lines of algebra, done for one column (drop the index j and ignore the tiny ε):</p>
      <Steps
        rows={[
          ['\\tfrac{1}{B}\\sum_i \\hat x_i = \\tfrac{1}{\\sigma}\\Big(\\tfrac{1}{B}\\sum_i x_i - \\mu\\Big)', 'Average the standardized values. The 1/σ is common to every term, so it factors out.'],
          ['= \\tfrac{1}{\\sigma}(\\mu - \\mu) = 0', 'The average of the x values is μ by definition.'],
          ['\\tfrac{1}{B}\\sum_i \\hat x_i^2 = \\tfrac{1}{\\sigma^2}\\cdot\\tfrac{1}{B}\\sum_i (x_i-\\mu)^2 = \\tfrac{\\sigma^2}{\\sigma^2} = 1', 'Since the new mean is 0, the variance is the average square. The sum is σ² by definition.'],
          ['\\text{mean}(\\cd{y}) = \\ca{\\gamma}\\cdot 0 + \\ca{\\beta},\\quad \\text{sd}(\\cd{y}) = |\\ca{\\gamma}|\\cdot 1', 'Stretching by γ stretches the spread by |γ|; adding β moves the mean by β.'],
        ]}
      />
      <Deeper title="Why give the scale back with γ and β?">
        <p>
          Forcing every layer to mean 0 and spread 1 could remove something useful (for example, a sigmoid works very differently near 0 than near 3). With{' '}
          <M>{'\\ca{\\gamma} = \\sqrt{\\sigma^2+\\varepsilon}'}</M> and <M>{'\\ca{\\beta} = \\mu'}</M> batch norm can undo the normalization of that batch exactly, so little is lost. (Layer norm cannot: each sample has its own <M>{'\\mu'}</M> and <M>{'\\sigma'}</M>, while the scale and shift are shared by all samples.) What changes is that the
          scale is now held in two parameters that gradient descent can adjust directly, instead of being smeared across every weight in earlier layers.
        </p>
        <p>
          At test time batch norm cannot rely on a batch (you may be predicting one example), so it uses running averages of <M>{'\\mu_j'}</M> and <M>{'\\sigma_j^2'}</M> collected during
          training. Layer norm needs no such trick: each sample normalizes itself. Turn on the outlier in Figure 1 to see the difference. Under batch norm it changes every sample’s{' '}
          <M>{'f_3'}</M>; under layer norm it changes only row <M>{'s_4'}</M>.
        </p>
      </Deeper>
      </Section>

      <Section id="dropout" no="§3" title="Dropout and the 1/(1 − p) rescaling">
        <p>
          During training, dropout flips a biased coin for every unit: with probability <M>{'\\ca{p}'}</M> the unit is set to zero. The coin flips form a mask <M>{'m_i'}</M>, which is 1
          (keep) or 0 (drop). Survivors are then multiplied by <M>{'1/(1-\\ca{p})'}</M>:
        </p>
        <MB>{'\\cd{y_i} = \\frac{m_i\\,\\cb{a_i}}{1-\\ca{p}}, \\qquad m_i = \\begin{cases} 1 & \\text{with probability } 1-\\ca{p} \\\\ 0 & \\text{with probability } \\ca{p}\\end{cases}'}</MB>
        <p>
          In words: each output is either zero or its input boosted by <M>{'1/(1-p)'}</M>. The boost exists so the <em>average</em> output stays equal to the input. Here is why, using the
          expected value <M>{'\\E'}</M> (the long-run average over many masks):
        </p>
        <Steps
          rows={[
            ['\\E[\\cd{y_i}] = (1-\\ca{p})\\cdot\\frac{\\cb{a_i}}{1-\\ca{p}} + \\ca{p}\\cdot 0', 'Average over the two outcomes, each weighted by its probability: kept (1 − p) or dropped (p).'],
            ['= \\cb{a_i}', 'The (1 − p) factors cancel. Dropout changes each sample but not the average.'],
          ]}
        />
        <Worked>
          <p style={{ margin: 0 }}>
            With <M>{'p = 0.5'}</M>, unit 2 has <M>{'a_2 = 1.2'}</M>. Kept, it outputs <M>{'1.2/0.5 = 2.4'}</M>; dropped, 0. Half the time each, so the average is{' '}
            <M>{'(2.4 + 0)/2 = 1.2 = a_2'}</M>. Click unit 2 in Figure 2 and press New mask a few times to see both outcomes, then Play to watch the running average settle.
          </p>
        </Worked>
      </Section>
      <DropoutFigure no="2" />
      <p>
        Turn off the rescaling, press Play, and the violet averages settle at <M>{'(1-p)'}</M> of the blue outlines. At test time every unit is on, so the next layer would suddenly receive inputs about{' '}
        <M>{'1/(1-p)'}</M> times bigger than in training. Rescaling during training (“inverted dropout”) removes that mismatch and leaves test time untouched.
      </p>

      <Section id="residual" no="§4" title="Residual connections and the gradient highway">
        <p>
          A residual block adds its input back to its output: <M>{'\\mathbf y = \\mathbf x + F(\\mathbf x)'}</M>, where <M>F</M> is the layer’s own computation. The layer only has to learn
          the <em>change</em> to make, and doing nothing (<M>{'F = 0'}</M>) is easy.
        </p>
        <svg viewBox="0 0 520 96" width="100%" role="img" aria-label="Residual block: x goes through F and is also added back by a skip connection" style={{ display: 'block', maxWidth: 520, margin: '4px auto 10px' }}>
          <path d="M60 60 H180 M260 60 H352 M384 60 H470" stroke="var(--ink-2)" strokeWidth={1.6} fill="none" />
          <path d="M100 60 V18 H368 V44" stroke="var(--cc)" strokeWidth={2} fill="none" />
          <rect x={180} y={42} width={80} height={36} rx={6} fill="var(--sheet)" stroke="var(--ink-2)" />
          <text x={220} y={65} textAnchor="middle" style={{ font: 'italic 15px var(--serif)', fill: 'var(--ink)' }}>
            F
          </text>
          <circle cx={368} cy={60} r={16} fill="var(--sheet)" stroke="var(--ink-2)" />
          <text x={368} y={66} textAnchor="middle" style={{ font: '18px var(--sans)', fill: 'var(--ink)' }}>
            +
          </text>
          <text x={40} y={65} textAnchor="middle" style={{ font: 'italic 600 15px var(--serif)', fill: 'var(--ink)' }}>
            x
          </text>
          <text x={490} y={65} textAnchor="middle" style={{ font: 'italic 600 15px var(--serif)', fill: 'var(--ink)' }}>
            y
          </text>
          <text x={234} y={12} textAnchor="middle" style={{ font: '12px var(--sans)', fill: 'var(--cc)' }}>
            skip connection: derivative exactly 1
          </text>
        </svg>
        <p>
          Training needs the <Term t="gradient">gradient</Term> of the loss with respect to early layers, and <Term t="backprop">backpropagation</Term> gets it by multiplying one local{' '}
          <Term t="derivative">derivative</Term> per layer (the <Term t="chain">chain rule</Term>). For one residual block the local derivative is
        </p>
        <MB>{'\\frac{d\\mathbf y}{d\\mathbf x} = \\cc{1 + F\'(\\mathbf x)}'}</MB>
        <p>
          In words: the skip path contributes exactly 1 and the layer contributes <M>{"F'"}</M>. A plain layer contributes only <M>{"F'"}</M>. Stack two residual blocks and multiply:
        </p>
        <Steps
          rows={[
            ['\\mathbf h_1 = \\mathbf x + F_1(\\mathbf x),\\quad \\mathbf y = \\mathbf h_1 + F_2(\\mathbf h_1)', 'Two blocks in a row.'],
            ["\\frac{d\\mathbf y}{d\\mathbf x} = \\frac{d\\mathbf y}{d\\mathbf h_1}\\cdot\\frac{d\\mathbf h_1}{d\\mathbf x} = (1 + F_2')(1 + F_1')", 'Chain rule: multiply the local derivatives.'],
            ["= 1 + F_1' + F_2' + F_2'F_1'", 'Expand the brackets. The lone 1 is a path through both skips that touches no layer at all.'],
          ]}
        />
        <Worked>
          <p style={{ margin: 0 }}>
            Let both layers have <M>{"F' = 0.1"}</M>. A plain stack gives <M>{'0.1 \\times 0.1 = 0.01'}</M>: the gradient shrank a hundredfold in two layers. The residual stack gives{' '}
            <M>{'(1.1)(1.1) = 1.21 = 1 + 0.1 + 0.1 + 0.01'}</M>. After 30 plain layers, <M>{'0.1^{30} = 10^{-30}'}</M>; early layers would receive essentially no signal.
          </p>
        </Worked>
        <p>
          In a real network each <M>{"F'"}</M> is a matrix (how every output of the layer responds to every input), with mixed signs, so the extra terms partly cancel. Figure 3 does the real
          computation for a stack of 16-unit tanh layers, using the same random weights for both stacks.
        </p>
      </Section>
      <ResidualFigure no="3" />
      <p>
        With small weights (<M>{'\\sigma = 0.5'}</M>) the violet plain curve dives towards <M>{'10^{-10}'}</M> while the gold residual curve stays within a factor of 10 of <M>{'10^0 = 1'}</M>. Push{' '}
        <M>{'\\sigma'}</M> and <M>L</M> up and the residual gradient grows instead, because every block adds a little. Choosing <M>{'F(x)/\\sqrt L'}</M> shrinks each branch and keeps it
        near 1 at any depth. Real networks do the same job by putting normalization inside each branch or starting each branch’s last <M>{'\\gamma'}</M> at zero.
      </p>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Convolutional networks use batch norm.</strong> A ResNet block is convolution, batch norm, ReLU, convolution, batch norm, then the skip addition. Batch norm statistics
            are taken over the batch and over every pixel position of a channel.
          </p>
          <p>
            <strong>Transformers use layer norm and residuals everywhere.</strong> Each token is normalized over its own features, so the result never depends on batch size or other
            sentences. A block computes <M>{'\\mathbf x + \\text{Attention}(\\text{LN}(\\mathbf x))'}</M>, then <M>{'\\mathbf x + \\text{MLP}(\\text{LN}(\\mathbf x))'}</M>.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Dropout is a regularizer.</strong> It fights <Term t="overfit">overfitting</Term> by making the network spread information over many units. Typical rates are{' '}
            <M>{'p = 0.1'}</M> in transformers and up to 0.5 in older fully connected layers.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Normalizing along the wrong axis.</strong> Batch norm averages over samples, so in a dense layer a batch of one makes every variance 0 and every output <M>{'\\beta'}</M>. Use
              layer norm when batches are tiny or sequences vary in length.
            </>,
            <>
              <strong>Forgetting train and eval mode.</strong> At test time dropout must be off and batch norm must use its running averages. Leaving training mode on gives noisy or
              batch-dependent predictions.
            </>,
            <>
              <strong>Dropping without rescaling (or rescaling twice).</strong> Without the <M>{'1/(1-p)'}</M> factor the average activation shrinks during training and jumps at test time.
              Frameworks already apply it; do not add it again.
            </>,
            <>
              <strong>Thinking residuals solve everything.</strong> The skip path makes vanishing gradients unlikely, but unscaled branches make activations and gradients grow with depth, as
              Figure 3 shows at large <M>{'\\sigma'}</M>. Branches still need normalization or careful scaling.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="bn"
          prompt={
            <>
              One feature has values <M>{'(1, 1, 5, 5)'}</M> across a batch. Batch norm uses <M>{'\\gamma = 3'}</M>, <M>{'\\beta = -1'}</M> (ignore ε). What does the value 5 become?
            </>
          }
          answer={2}
          tol={0.01}
          hint="Mean first (3). The gaps are −2, −2, 2, 2, so the variance is 4 and σ = 2. Standardize 5, then multiply by γ and add β."
          solution={<M>{'\\hat x = (5-3)/2 = 1,\\quad y = 3\\cdot 1 + (-1) = 2'}</M>}
        />
        <NumQ
          id="drop"
          prompt={
            <>
              Inverted dropout with <M>{'p = 0.2'}</M>. A unit with activation 3.0 survives the mask. What does it output?
            </>
          }
          answer={3.75}
          tol={0.005}
          hint="Survivors are divided by 1 − p."
          solution={<M>{'3.0 / (1 - 0.2) = 3.0/0.8 = 3.75'}</M>}
        />
        <MCQ
          id="axis"
          prompt="You need each example’s output to be completely independent of the other examples in its batch. Which normalization?"
          choices={[
            { t: 'Batch norm', why: 'Batch norm’s mean and variance come from the whole batch, so changing one example changes every other example’s output (try the outlier toggle).' },
            { t: 'Layer norm', ok: true, why: 'Layer norm computes statistics within each sample’s own row, so other samples never enter the calculation.' },
            { t: 'Either; they are the same formula', why: 'The formula is the same but the axis differs, and the axis decides which numbers are averaged together.' },
          ]}
        />
        <MCQ
          id="dead"
          prompt={
            <>
              In a stack of 3 layers, every layer happens to have <M>{"F' = 0"}</M>. What is the gradient from output to input for a plain stack and for a residual stack?
            </>
          }
          choices={[
            { t: 'Plain 0, residual 0', why: 'The residual stack has a factor (1 + 0) per layer, which is 1, not 0.' },
            { t: 'Plain 0, residual 1', ok: true, why: 'Plain: 0 × 0 × 0 = 0. Residual: (1 + 0)³ = 1. The skip path carries the gradient straight through even when every layer is dead.' },
            { t: 'Plain 1, residual 3', why: 'Products of derivatives multiply rather than add, and a plain layer with zero derivative passes nothing back.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        These three tools appear together in the transformer block: attention and an MLP, each wrapped as <M>{'\\mathbf x + F(\\text{LN}(\\mathbf x))'}</M>, with dropout on the branches.
      </Callout>
    </>
  )
}
