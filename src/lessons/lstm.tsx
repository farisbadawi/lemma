import { useMemo, useRef, useState, type CSSProperties, type PointerEvent as RPE } from 'react'
import { TOY, cellGrad, lstmForward, withForgetBias, type LStep } from '../math/lstm'
import { bptt, noiseSeq } from '../math/rnn'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { M, MB, fmt, tex } from '../ui/Tex'

const NS = 6
const PRESETS: Record<string, number[]> = {
  'Store, hold, erase': [1, 0, 0, -1, 0.5, 0],
  'Store then hold': [1, 0, 0, 0, 0, 0],
  'Keep adding': [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
  Quiet: [0, 0, 0, 0, 0, 0],
}
const sv = (v: number) => (Math.abs(v) < 0.005 && v !== 0 ? v.toExponential(0) : v.toFixed(2)).replace(/-/g, '−')
const LBL: CSSProperties = { font: '11px var(--sans)', fill: 'var(--ink-3)' }
const NUM: CSSProperties = { font: '500 10.5px var(--mono)', fill: 'var(--ink)' }
const FADE: CSSProperties = { transition: 'opacity 300ms ease-out' }
/** Smooth profile through control points [x, halfWidth], drawn as a closed ribbon around the line y = cy. */
function ribbon(pts: number[][], cy: number) {
  const edge = (sgn: number, P: number[][]) => P.map(([x, a], j) => (j === 0 ? `${x} ${cy + sgn * a}` : `C${(P[j - 1][0] + x) / 2} ${cy + sgn * P[j - 1][1]} ${(P[j - 1][0] + x) / 2} ${cy + sgn * a} ${x} ${cy + sgn * a}`)).join(' ')
  return `M${edge(-1, pts)} L${edge(1, [...pts].reverse())} Z`
}
const thick = (c: number) => 1.5 + 22 * Math.min(1.6, Math.abs(c))

/** The cell for one step, drawn as the classic schematic with live values. */
function CellSchematic({ s, t }: { s: LStep; t: number }) {
  const gate = (x: number, v: number, name: string) => (
    <g>
      <circle cx={x} cy={170} r={19} fill={`color-mix(in oklab, var(--ce) ${Math.round(6 + 50 * Math.min(1, Math.abs(v)))}%, var(--sheet))`} stroke="var(--ce)" strokeWidth={1} style={{ transition: 'fill 250ms' }} />
      <text x={x} y={174} textAnchor="middle" style={NUM}>
        {sv(v)}
      </text>
      <text x={x} y={145} textAnchor="middle" style={{ font: 'italic 13px var(--serif)', fill: 'var(--ce)' }}>
        {name}
      </text>
    </g>
  )
  const op = (x: number, y: number, sym: string) => (
    <g>
      <circle cx={x} cy={y} r={10} fill="var(--sheet)" stroke="var(--ink-2)" strokeWidth={1.2} />
      <text x={x} y={y + 4.5} textAnchor="middle" style={{ font: '15px var(--sans)', fill: 'var(--ink)' }}>
        {sym}
      </text>
    </g>
  )
  const ln = (d: string, c = 'var(--ink-3)', w = 1.2) => <path d={d} fill="none" stroke={c} strokeWidth={w} strokeLinecap="round" />
  return (
    <svg viewBox="0 0 520 252" width="100%" role="img" aria-label={`LSTM cell at step ${t} with live gate values`} style={{ display: 'block', maxWidth: 560 }}>
      <rect x={66} y={18} width={378} height={206} rx={16} fill="color-mix(in oklab, var(--paper-2) 60%, transparent)" stroke="var(--rule)" />
      {ln('M14 50 H140 M160 50 H240 M260 50 H506', 'var(--cd)', 2.4)}
      {ln('M150 151 V60', 'var(--ce)')}
      {ln('M215 151 L244 120 M285 151 L256 120 M250 102 V60', 'var(--ce)')}
      {ln('M400 50 V80 M400 104 V130 M372 162 L392 147 M400 150 V205 H506', 'var(--cd)')}
      {ln('M14 205 H355 M150 205 V189 M215 205 V189 M285 205 V189 M355 205 V189')}
      {ln('M110 246 V205', 'var(--cb)', 1.6)}
      {op(150, 50, '×')}
      {op(250, 50, '+')}
      {op(250, 112, '×')}
      {op(400, 140, '×')}
      <rect x={380} y={81} width={40} height={22} rx={6} fill="var(--sheet)" stroke="var(--ink-3)" />
      <text x={400} y={96} textAnchor="middle" style={{ font: '11px var(--sans)', fill: 'var(--ink-2)' }}>
        tanh
      </text>
      {gate(150, s.f, 'f forget')}
      {gate(215, s.i, 'i')}
      {gate(285, s.g, 'g')}
      {gate(355, s.o, 'o')}
      <text x={14} y={40} style={{ font: 'italic 12px var(--serif)', fill: 'var(--cd)' }}>{`c${'₀₁₂₃₄₅₆'[t - 1]} = ${sv(s.cPrev)}`}</text>
      <text x={506} y={40} textAnchor="end" style={{ font: 'italic 600 12px var(--serif)', fill: 'var(--cd)' }}>{`c${'₀₁₂₃₄₅₆'[t]} = ${sv(s.c)}`}</text>
      <text x={258} y={88} style={{ ...LBL, fill: 'var(--cd)' }}>{`write ${sv(s.i * s.g)}`}</text>
      <text x={14} y={222} style={{ font: 'italic 12px var(--serif)', fill: 'var(--cd)' }}>{`h${'₀₁₂₃₄₅₆'[t - 1]} = ${sv(s.hPrev)}`}</text>
      <text x={506} y={222} textAnchor="end" style={{ font: 'italic 600 12px var(--serif)', fill: 'var(--cd)' }}>{`h${'₀₁₂₃₄₅₆'[t]} = ${sv(s.h)}`}</text>
      <text x={118} y={244} style={{ font: 'italic 12px var(--serif)', fill: 'var(--cb)' }}>{`x${'₀₁₂₃₄₅₆'[t]} = ${sv(s.x)}`}</text>
    </svg>
  )
}

export function ConveyorFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('lstm-conveyor', { xs: PRESETS['Store, hold, erase'], bf: 3, sel: 1 })
  const [ph, setPh] = useState<number | null>(null)
  useLoop(() => setPh((p) => (p === null || p >= NS ? null : p + 1)), ph !== null, 1.3)
  const svg = useRef<SVGSVGElement>(null)
  const p = withForgetBias(TOY, st.bf)
  const S = lstmForward(st.xs, p)
  const cs = [0, ...S.map((s) => s.c)]
  const cG = useGlide(cs, 0.12)
  const fG = useGlide(S.map((s) => s.f), 0.12)
  const igG = useGlide(S.map((s) => s.i * s.g), 0.12)
  const on = (k: number) => ph === null || k <= ph
  const t = ph === null ? st.sel : Math.max(1, ph)
  const s = S[t - 1]
  const W = 640
  const H = 352
  const L = 84
  const step = (W - L - 30) / NS
  const xb = (k: number) => L + 12 + k * step
  const xc = (k: number) => xb(k - 1) + step / 2
  const CY = 66
  const [GT, GB] = [258, 306]
  const gy = (x: number) => GT + ((1 - x) / 2) * (GB - GT)
  const setX = (k: number, v: number) => set((q) => ({ ...q, sel: k, xs: q.xs.map((x, i) => (i === k - 1 ? Math.max(-1, Math.min(1, Math.round(v * 10) / 10)) : x)) }))
  const drag = (e: RPE, k: number) => {
    const b = svg.current?.getBoundingClientRect()
    if (b) setX(k, 1 - ((((e.clientY - b.top) / b.height) * H - GT) / (GB - GT)) * 2)
  }
  const kept = S.slice(1).reduce((a, q) => a * q.f, 1)
  const h1 = fmt(s.hPrev)
  const xt = `\\cb{${fmt(s.x, 1)}}`
  const live = [
    `\\ce{f_{${t}}} &= \\sigma(6${xt} + 0.1(${h1}) + \\ca{${fmt(st.bf, 1)}}) = \\ce{${fmt(s.f, 3)}} && \\text{keep this share of the old memory}`,
    `\\ce{i_{${t}}} &= \\sigma(6${xt} + 0.1(${h1}) - 3) = \\ce{${fmt(s.i, 3)}}, \\quad \\ce{g_{${t}}} = \\tanh(2${xt} + 0.1(${h1})) = \\ce{${fmt(s.g, 3)}} && \\text{how much to write, and what}`,
    `\\cd{c_{${t}}} &= \\ce{f_{${t}}}\\,\\cd{c_{${t - 1}}} + \\ce{i_{${t}}}\\,\\ce{g_{${t}}} = (${fmt(s.f, 3)})(${fmt(s.cPrev, 3)}) + (${fmt(s.i, 3)})(${fmt(s.g, 3)}) = \\cd{${fmt(s.c, 3)}} && \\text{the conveyor: multiply, then add}`,
    `\\cd{h_{${t}}} &= \\ce{o_{${t}}}\\tanh(\\cd{c_{${t}}}) = (${fmt(s.o, 3)})\\tanh(${fmt(s.c, 3)}) = \\cd{${fmt(s.h, 3)}} && \\text{what the cell shows outside}`,
  ]
  return (
    <Figure
      no={no}
      title="The cell state as a conveyor belt"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setPh(null))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\text{forget bias } b_f" value={st.bf} min={-2} max={6} step={0.1} digits={1} color="var(--ca)" onChange={(bf) => set((q) => ({ ...q, bf }))} />
          <Readout
            rows={[
              [<Key c="cd" name="Memory at the last step">{`c_{${NS}}`}</Key>, sv(S[NS - 1].c)],
              [<>Share of step 1 still kept <M>{'f_2 f_3 \\cdots f_6'}</M></>, fmt(kept, 3)],
              [<span>Quiet-step forget gate <M>{'\\sigma(b_f)'}</M></span>, fmt(1 / (1 + Math.exp(-st.bf)), 3)],
            ]}
          />
          <div className="hint">
            The toy cell is wired so a <b>positive</b> input stores, a <b>negative</b> input erases and an input <b>near 0</b> holds. Drag the blue dots to write your own sequence; click a
            column to open that step below.
          </div>
          <div className="hint">
            The product <M>{'f_2\\cdots f_6'}</M> is the share of step 1’s memory still on the belt at step 6, ignoring new writes.
          </div>
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={() => setPh(ph === null ? 0 : null)}>
            <Icon name={ph === null ? 'play' : 'pause'} size={14} /> {ph === null ? 'Run the sequence' : 'Stop'}
          </button>
          <Seg value="" label="Input presets" options={Object.keys(PRESETS).map((k) => ({ v: k, l: k }))} onChange={(k) => (setPh(null), set((q) => ({ ...q, xs: PRESETS[k] })))} />
        </>
      }
    >
      <svg ref={svg} viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Cell state drawn as a ribbon over six steps, with forget valves, writes, gate meters and inputs" style={{ display: 'block', touchAction: 'none', userSelect: 'none' }}>
        <rect x={xb(t - 1)} y={10} width={step} height={H - 14} rx={8} fill="color-mix(in oklab, var(--ce) 8%, transparent)" />
        <text x={6} y={CY + 4} style={{ ...LBL, fill: 'var(--cd)' }}>cell state c</text>
        <text x={6} y={178} style={{ ...LBL, fill: 'var(--ce)' }}>gates</text>
        <text x={6} y={236} style={{ ...LBL, fill: 'var(--cd)' }}>output h</text>
        <text x={6} y={(GT + GB) / 2 + 4} style={{ ...LBL, fill: 'var(--cb)' }}>input x</text>
        {Array.from({ length: NS }, (_, j) => {
          const k = j + 1
          const q = S[j]
          const x0 = xb(k - 1)
          const x1 = xb(k)
          const xv = xc(k) - 0.16 * step
          const xi = xc(k) + 0.14 * step
          const a0 = thick(cG[k - 1])
          const af = thick(fG[j] * cG[k - 1])
          const a1 = thick(cG[k])
          const ig = igG[j]
          return (
            <g key={k} onClick={() => set((o) => ({ ...o, sel: k }))} style={{ cursor: 'pointer' }}>
              <g opacity={on(k) ? 1 : 0.12} style={FADE}>
                <path
                  d={ribbon([[x0, a0], [xv - 7, a0], [xv + 7, af], [xi - 7, af], [xi + 7, a1], [x1, a1]], CY)}
                  fill={`color-mix(in oklab, ${q.c < 0 ? 'var(--ink-3)' : 'var(--cd)'} 26%, var(--sheet))`}
                  stroke={q.c < 0 ? 'var(--ink-3)' : 'var(--cd)'}
                  strokeWidth={1}
                />
                <line x1={xv} x2={xv} y1={CY - a0 - 7} y2={CY + a0 + 7} stroke="var(--ce)" strokeWidth={1.4} />
                <text x={xv} y={CY - Math.max(a0, 8) - 12} textAnchor="middle" style={{ font: '500 10.5px var(--mono)', fill: 'var(--ce)' }}>
                  {`×${q.f.toFixed(2)}`}
                </text>
                {Math.abs(ig) > 0.01 ? (
                  <>
                    <line x1={xi} x2={xi} y1={132} y2={CY + a1 + 5} stroke={ig < 0 ? 'var(--ink-3)' : 'var(--cd)'} strokeWidth={1 + 8 * Math.min(1, Math.abs(ig))} strokeOpacity={0.65} />
                    <path d={`M${xi} ${CY + a1 + 1} l-5 7 h10 z`} fill={ig < 0 ? 'var(--ink-3)' : 'var(--cd)'} />
                  </>
                ) : (
                  <line x1={xi} x2={xi} y1={132} y2={CY + a1 + 5} stroke="var(--ink-4)" strokeDasharray="2 3" />
                )}
                <text x={xi + 7} y={130} style={{ font: '500 10.5px var(--mono)', fill: 'var(--cd)' }}>
                  {(q.i * q.g >= 0 ? '+' : '') + sv(q.i * q.g)}
                </text>
                <text x={x1} y={CY + 4} textAnchor="middle" style={{ ...NUM, paintOrder: 'stroke', stroke: 'var(--sheet)', strokeWidth: 3 }}>
                  {sv(q.c)}
                </text>
                {(['f', 'i', 'o'] as const).map((gname, m) => {
                  const gx = xc(k) + (m - 1) * 13
                  const v = q[gname]
                  return (
                    <g key={gname}>
                      <rect x={gx - 3.5} y={150} width={7} height={50} rx={3.5} fill="var(--rule)" />
                      <rect x={gx - 3.5} y={200 - 50 * v} width={7} height={50 * v} rx={3.5} fill="var(--ce)" style={{ transition: 'y 250ms, height 250ms' }} />
                      <text x={gx} y={213} textAnchor="middle" style={{ font: 'italic 10.5px var(--serif)', fill: 'var(--ce)' }}>
                        {gname}
                      </text>
                    </g>
                  )
                })}
                <text x={xc(k)} y={236} textAnchor="middle" style={{ ...NUM, fill: 'var(--cd)' }}>
                  {sv(q.h)}
                </text>
              </g>
              <g
                tabIndex={0}
                role="slider"
                aria-label={`Input x${k}`}
                aria-valuenow={st.xs[j]}
                aria-valuemin={-1}
                aria-valuemax={1}
                style={{ cursor: 'ns-resize', outline: 'none' }}
                onPointerDown={(e) => {
                  ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
                  drag(e, k)
                }}
                onPointerMove={(e) => e.buttons && drag(e, k)}
                onKeyDown={(e) => {
                  const d = e.key === 'ArrowUp' ? 0.1 : e.key === 'ArrowDown' ? -0.1 : 0
                  if (d) (e.preventDefault(), setX(k, st.xs[j] + d))
                }}
              >
                <rect x={xc(k) - step / 2 + 3} y={GT - 6} width={step - 6} height={GB - GT + 12} fill="transparent" />
                <rect x={xc(k) - 2.5} y={GT} width={5} height={GB - GT} rx={2.5} fill="var(--rule)" />
                <line x1={xc(k) - 7} x2={xc(k) + 7} y1={gy(0)} y2={gy(0)} stroke="var(--ink-3)" />
                <rect x={xc(k) - 2.5} y={Math.min(gy(0), gy(st.xs[j]))} width={5} height={Math.abs(gy(st.xs[j]) - gy(0))} fill="var(--cb)" />
                <circle cx={xc(k)} cy={gy(st.xs[j])} r={6.5} fill="var(--sheet)" stroke="var(--cb)" strokeWidth={2.2} />
              </g>
              <text x={xc(k)} y={GB + 18} textAnchor="middle" style={{ ...NUM, fill: 'var(--cb)' }}>
                {sv(st.xs[j])}
              </text>
              <text x={xc(k)} y={H - 6} textAnchor="middle" style={{ ...LBL, fill: k === t ? 'var(--ink)' : 'var(--ink-3)' }}>
                {`t=${k}`}
              </text>
            </g>
          )
        })}
        <text x={xb(0)} y={CY + 4} textAnchor="middle" style={NUM}>
          0
        </text>
      </svg>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, alignItems: 'center', marginTop: 6 }}>
        <div style={{ flex: '1 1 320px', minWidth: 0 }}>
          <CellSchematic s={s} t={t} />
        </div>
      </div>
      <div className="live" style={{ marginTop: 6 }} dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}${live.join('\\\\[3pt]')}\\end{aligned}`, true) }} />
    </Figure>
  )
}

const N = 30
export function FlowFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('lstm-flow', { w: 0.9, bf: 5, sigma: 0.1, seed: 4 })
  const [ph, setPh] = useState<number | null>(null)
  useLoop(() => setPh((p) => (p === null || p >= N ? null : p + 1)), ph !== null, 14)
  const xs = useMemo(() => noiseSeq(N, st.sigma, st.seed), [st.sigma, st.seed])
  const rnn = bptt(xs, { w: st.w, u: 1, b: 0, act: 'tanh' }).g
  const ls = cellGrad(xs, withForgetBias(TOY, st.bf))
  const rG = useGlide(rnn.map(Math.abs), 0.08)
  const lG = useGlide(ls.full.map(Math.abs), 0.08)
  const cG = useGlide(ls.conveyor, 0.08)
  const W = 640
  const H = 290
  const X0 = 40
  const bw = (W - X0 - 16) / (N + 1)
  const x = (t: number) => X0 + (t + 0.5) * bw
  const MID = 142
  const R = 104
  const top = Math.max(1, ...lG, ...rG)
  const hy = (v: number) => (R * Math.min(v, top)) / top
  const on = (t: number) => ph === null || t >= N - ph
  const fq = 1 / (1 + Math.exp(-st.bf))
  return (
    <Figure
      no={no}
      title="Thirty steps back: plain RNN against LSTM"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setPh(null))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\text{RNN weight } w" value={st.w} min={0} max={1.2} color="var(--ca)" onChange={(w) => set((q) => ({ ...q, w }))} />
          <Slider label="\text{LSTM forget bias } b_f" value={st.bf} min={-1} max={6} step={0.1} digits={1} color="var(--ca)" onChange={(bf) => set((q) => ({ ...q, bf }))} />
          <Slider label="\text{filler size } \sigma" value={st.sigma} min={0} max={0.5} color="var(--cb)" onChange={(sigma) => set((q) => ({ ...q, sigma }))} />
          <Readout
            rows={[
              ['Typical forget gate', fmt(fq, 3)],
              ['Steps back', 'RNN / LSTM'],
              ...[10, 20, 30].map((n): [string, string] => [`${n} steps back`, `${sv(rnn[N - n])} / ${sv(ls.full[N - n])}`]),
            ]}
          />
          <div className="hint">Both networks read the same 30 steps of small filler input. Bars show how much of a change at step t still reaches step 30.</div>
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={() => setPh(ph === null ? 0 : null)}>
            <Icon name={ph === null ? 'play' : 'pause'} size={14} /> {ph === null ? 'Send the gradient back' : 'Stop'}
          </button>
          <button className="btn ghost" onClick={() => set((q) => ({ ...q, seed: q.seed + 1 }))}>
            <Icon name="shuffle" size={13} /> New filler
          </button>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Gradient magnitude at each of 30 earlier steps: LSTM bars above the axis, plain RNN bars below" style={{ display: 'block' }}>
        <line x1={X0} x2={W - 16} y1={MID - R} y2={MID - R} stroke="var(--grid)" />
        <line x1={X0} x2={W - 16} y1={MID + R} y2={MID + R} stroke="var(--grid)" />
        <text x={X0 - 6} y={MID - R + 4} textAnchor="end" style={LBL}>{+top.toPrecision(2)}</text>
        <text x={X0 - 6} y={MID + R + 4} textAnchor="end" style={LBL}>{+top.toPrecision(2)}</text>
        {Array.from({ length: N + 1 }, (_, t) => (
          <g key={t} opacity={on(t) ? 1 : 0.08} style={FADE}>
            <rect x={x(t) - bw * 0.34} y={MID - 1 - hy(lG[t])} width={bw * 0.68} height={Math.max(0.6, hy(lG[t]))} rx={1.5} fill="var(--cc)" />
            <rect x={x(t) - bw * 0.34} y={MID + 1} width={bw * 0.68} height={Math.max(0.6, hy(rG[t]))} rx={1.5} fill="var(--cc)" opacity={0.75} />
          </g>
        ))}
        <path d={cG.map((v, t) => `${t ? 'L' : 'M'}${x(t)} ${MID - 1 - hy(v)}`).join('')} fill="none" stroke="var(--ce)" strokeWidth={1.3} strokeDasharray="4 3" opacity={ph === null ? 1 : 0} style={FADE} />
        <line x1={X0} x2={W - 16} y1={MID} y2={MID} stroke="var(--ink-3)" />
        <text x={X0 + 4} y={MID - R - 8} style={{ font: '600 12px var(--sans)', fill: 'var(--cc)' }}>
          LSTM: gradient reaching each step
        </text>
        <text x={X0 + 4} y={MID + R + 20} style={{ font: '600 12px var(--sans)', fill: 'var(--cc)' }}>
          plain RNN: gradient reaching each step
        </text>
        <text x={W - 18} y={MID - R - 8} textAnchor="end" style={{ font: 'italic 11.5px var(--serif)', fill: 'var(--ce)' }}>
          dashed: the forget gates alone
        </text>
        <text x={x(0)} y={MID + R + 38} textAnchor="middle" style={LBL}>
          t = 0
        </text>
        <text x={x(N)} y={MID + R + 38} textAnchor="middle" style={LBL}>
          t = 30
        </text>
        <text x={(x(0) + x(N)) / 2} y={MID + R + 38} textAnchor="middle" style={LBL}>
          ← further into the past
        </text>
      </svg>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <ConveyorFigure />
    <FlowFigure />
  </>
)

const ROW: CSSProperties = { borderTop: '1px solid var(--rule)', padding: '8px 10px', verticalAlign: 'middle' }
const GRU_ROWS: [string, string, string][] = [
  ['Keep old memory', '\\ce{f_t} = \\sigma(W_f[h_{t-1}, x_t] + b_f)', '1 - \\ce{z_t},\\quad \\ce{z_t} = \\sigma(W_z[h_{t-1}, x_t] + b_z)'],
  ['Write new memory', '\\ce{i_t} = \\sigma(W_i[h_{t-1}, x_t] + b_i)', '\\ce{z_t}\\ \\text{(the same gate)}'],
  ['Candidate content', '\\ce{g_t} = \\tanh(W_g[h_{t-1}, x_t] + b_g)', '\\tilde h_t = \\tanh(W_h[\\ce{r_t}\\odot h_{t-1}, x_t] + b_h)'],
  ['Memory update', '\\cd{c_t} = \\ce{f_t}\\odot \\cd{c_{t-1}} + \\ce{i_t}\\odot \\ce{g_t}', '\\cd{h_t} = (1 - \\ce{z_t})\\odot \\cd{h_{t-1}} + \\ce{z_t}\\odot \\tilde h_t'],
  ['What is shown', '\\cd{h_t} = \\ce{o_t}\\odot\\tanh(\\cd{c_t})', '\\cd{h_t}\\ \\text{itself (no separate cell state)}'],
  ['Path back one step', '\\partial c_t/\\partial c_{t-1} \\approx \\ce{f_t}', '\\partial h_t/\\partial h_{t-1} \\approx 1 - \\ce{z_t}'],
]

export default function LSTM() {
  return (
    <>
      <Question>A plain RNN forgets because every step squashes and multiplies its memory. What if the memory could ride through time untouched unless the network chose to change it?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          In a plain RNN, the whole memory is rewritten at every step: multiplied by <M>w</M>, mixed with the input and squashed by tanh. Anything stored early gets processed again and again,
          and the gradient shrinks with each pass.
        </p>
        <p>
          The LSTM (long short-term memory) adds a second, protected lane called the <strong>cell state</strong> <M>{'\\cd{c_t}'}</M>. Picture a conveyor belt. At each step only two things
          happen to it: a <strong>forget gate</strong> scales what is on the belt (keep 100%, 50%, 0%), and an <strong>input gate</strong> lets new content be added. No squashing on the belt
          itself. A third, <strong>output gate</strong> decides how much of the belt to show as the hidden state <M>{'\\cd{h_t}'}</M>.
        </p>
        <p>
          A gate is just a <Term t="sigmoid">sigmoid</Term> output, a number between 0 (closed) and 1 (open), computed from the current input and the previous hidden state. The network learns
          when to open each one.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Choose <b>Store then hold</b>: the cell writes about 0.92 at step 1, then sees five quiet inputs. With forget bias 3, how much is left on the belt at step 6?
          </>
        }
        answer={1}
        options={['All of it', 'About 80%', 'Almost none']}
        reveal="Each quiet step multiplies by f ≈ 0.955, so five steps keep about 0.955⁵ ≈ 0.79. Now raise the forget bias to 6 and watch the belt stay almost perfectly level."
      />
      <ConveyorFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Write <M>{'[h_{t-1}, x_t]'}</M> for the previous hidden state and the current input stacked into one vector. Each gate is a small linear layer followed by a squashing function:
        </p>
        <MB>{'\\ce{f_t} = \\sigma(W_f[h_{t-1}, x_t] + b_f), \\quad \\ce{i_t} = \\sigma(W_i[h_{t-1}, x_t] + b_i), \\quad \\ce{o_t} = \\sigma(W_o[h_{t-1}, x_t] + b_o)'}</MB>
        <p>
          <M>\sigma</M> is the sigmoid, so each gate is between 0 and 1. A fourth layer proposes the <strong>candidate</strong> content, between −1 and 1:{' '}
          <M>{'\\ce{g_t} = \\tanh(W_g[h_{t-1}, x_t] + b_g)'}</M>. Then the two lines that define an LSTM:
        </p>
        <MB>{'\\cd{c_t} = \\ce{f_t}\\odot\\cd{c_{t-1}} + \\ce{i_t}\\odot\\ce{g_t}, \\qquad \\cd{h_t} = \\ce{o_t}\\odot\\tanh(\\cd{c_t})'}</MB>
        <p>
          Read the first aloud: “new memory = forget gate times old memory, plus input gate times candidate.” The symbol <M>\odot</M> means multiply entry by entry. The second: “show the memory,
          squashed, through the output gate.” In Figure 1 everything is one number, so <M>\odot</M> is ordinary multiplication.
        </p>
        <Deeper title="The hand-set weights in Figure 1">
          <p>
            Real LSTMs learn their weights. Figure 1 uses fixed ones chosen to make a readable memory cell: pre-activations <M>{'6x_t + 0.1h_{t-1} + b_f'}</M> for forget,{' '}
            <M>{'6x_t + 0.1h_{t-1} - 3'}</M> for input, <M>{'2x_t + 0.1h_{t-1}'}</M> for the candidate and <M>{'3x_t + 0.1h_{t-1} + 1'}</M> for output. A strong positive input opens the input gate
            (store), a strong negative one shuts the forget gate (erase), and near zero the forget gate sits at <M>{'\\sigma(b_f)'}</M> (hold).
          </p>
        </Deeper>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Reset Figure 1 (forget bias 3) and click step 1, where <M>{'x_1 = 1'}</M> and <M>{'c_0 = h_0 = 0'}</M>.
          </p>
          <ol>
            <li>
              Forget: <M>{'f_1 = \\sigma(6 + 0 + 3) = \\sigma(9) = 1.000'}</M>. Input: <M>{'i_1 = \\sigma(6 - 3) = \\sigma(3) = 0.953'}</M>.
            </li>
            <li>
              Candidate: <M>{'g_1 = \\tanh(2) = 0.964'}</M>.
            </li>
            <li>
              Belt: <M>{'c_1 = 1.000\\times 0 + 0.953\\times 0.964 = 0.918'}</M>. This is the green “+0.92” flowing into the ribbon.
            </li>
            <li>
              Output: <M>{'o_1 = \\sigma(3 + 1) = 0.982'}</M>, so <M>{'h_1 = 0.982\\times\\tanh(0.918) = 0.982\\times 0.725 = 0.712'}</M>.
            </li>
            <li>
              Step 2 is quiet: <M>{'f_2 = \\sigma(0.1\\times 0.712 + 3) = 0.956'}</M>, so the belt carries <M>{'0.956\\times 0.918 = 0.878'}</M> plus a tiny write, giving{' '}
              <M>{'c_2 = 0.881'}</M>.
            </li>
          </ol>
        </Worked>
      </Section>

      <Section id="gradients" no="§4" title="Why gradients survive">
        <p>
          In the RNN lesson the gradient going back one step was multiplied by <M>{'w(1-h_k^2)'}</M>, a squashing slope times a fixed weight. Now follow the gradient along the belt instead.
        </p>
        <Steps
          rows={[
            ['c_k = f_k\\,c_{k-1} + i_k\\,g_k', 'The belt update. The gates and candidate depend on h_{k−1} and x_k, not on c_{k−1}.'],
            ['\\frac{\\partial c_k}{\\partial c_{k-1}} = f_k', 'Differentiate with h_{k−1} held fixed. The added term i_k g_k does not contain c_{k−1}, and the derivative of a sum passes straight through.'],
            ['\\frac{\\partial c_T}{\\partial c_t} \\approx \\prod_{k=t+1}^{T} f_k', 'Chain rule along the belt: one forget gate per step. (Other paths go through h; they are usually small and Figure 2 includes them.)'],
            ['f_k \\approx 1 \\;\\Rightarrow\\; \\prod_{k} f_k \\approx 1', 'If the network keeps the forget gate open, the gradient reaches far back almost unchanged.'],
          ]}
        />
        <p>
          Compare the factors. The RNN multiplies by <M>{'w(1 - h_k^2)'}</M> whether it wants to or not. The LSTM multiplies by <M>{'f_k'}</M>, a number the network <em>chooses</em> at each step
          and which involves no tanh slope. When nothing needs forgetting, <M>{'f_k \\approx 1'}</M> and the error signal crosses dozens of steps.
        </p>
        <FlowFigure no="2" />
        <p>
          With the defaults, at most <M>{'0.9^{30} \\approx 0.04'}</M> of the RNN’s gradient survives 30 steps (the readout shows less, because the tanh slope trims every factor), while the LSTM keeps nearly 90%. The dashed violet line is the forget-gate product alone; the
          bars are the exact gradient through every path, and they track it closely.
        </p>
        <Deeper title="Why the forget bias is initialised high">
          <p>
            At the start of training the weights are small, so <M>{'f_k \\approx \\sigma(b_f)'}</M>. With <M>{'b_f = 0'}</M> that is 0.5, and 30 steps keep <M>{'0.5^{30} \\approx 10^{-9}'}</M>:
            exactly the vanishing problem. Initialising <M>{'b_f'}</M> to 1 or more (Gers et al. 2000; Jozefowicz et al. 2015) starts the belt with far less friction: a bias of 1 keeps <M>{'\\sigma(1) \\approx 0.73'}</M> of the memory at each step, a bias of 3 keeps <M>{'\\sigma(3) \\approx 0.95'}</M>. Try{' '}
            <M>{'b_f = 0'}</M> in Figure 2. The original 1997 LSTM had no forget gate at all, which is the same as <M>{'f_k = 1'}</M>: the “constant error carousel”.
          </p>
        </Deeper>
      </Section>

      <Section id="gru" no="§5" title="GRUs: the same idea with fewer parts">
        <p>
          The gated recurrent unit (GRU, Cho et al. 2014) merges the belt and the hidden state into one vector, and ties forgetting to writing with a single <strong>update gate</strong>{' '}
          <M>{'\\ce{z_t}'}</M>: whatever share is written is exactly the share forgotten. A <strong>reset gate</strong> <M>{'\\ce{r_t}'}</M> decides how much old memory the candidate may look at.
        </p>
        <div style={{ overflowX: 'auto', margin: '14px 0' }}>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 14 }}>
            <thead>
              <tr style={{ textAlign: 'left', color: 'var(--ink-3)', fontSize: 12 }}>
                <th style={{ padding: '6px 10px' }}>Role</th>
                <th style={{ padding: '6px 10px' }}>LSTM</th>
                <th style={{ padding: '6px 10px' }}>GRU</th>
              </tr>
            </thead>
            <tbody>
              {GRU_ROWS.map(([role, a, b]) => (
                <tr key={role}>
                  <td style={{ ...ROW, color: 'var(--ink-2)', fontSize: 13, whiteSpace: 'nowrap' }}>{role}</td>
                  <td style={ROW}>
                    <M>{a}</M>
                  </td>
                  <td style={ROW}>
                    <M>{b}</M>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          The GRU update reads: “new memory = keep <M>{'1 - z_t'}</M> of the old, take <M>{'z_t'}</M> of the candidate”, a weighted average. Its direct path back one step is{' '}
          <M>{'1 - z_t'}</M>, so when the update gate is near 0 the gradient passes through just like an LSTM with <M>{'f \\approx 1'}</M>. It has three weight blocks instead of four, so it is
          about 25% smaller; in practice the two perform similarly and the choice is usually empirical.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>The workhorse of 2014 to 2018.</strong> Google Translate’s neural system, speech recognisers and handwriting recognisers were stacks of LSTMs. The encoder-decoder models in
            the encoder-decoder lesson were built from them.
          </p>
          <p>
            <strong>Residual connections are the same trick.</strong> A ResNet layer computes <M>{'x + F(x)'}</M>: an addition with a path whose derivative is 1, like the belt with its forget gate fully open. The
            transformer’s residual stream is a conveyor belt through depth instead of time.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Still in use.</strong> LSTMs remain common for time series, on-device speech and control, and recent variants (xLSTM) revisit the gating idea at large scale.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Thinking the forget gate forgets when it is 1.</strong> It is a “keep” gate: <M>{'f = 1'}</M> keeps everything, <M>{'f = 0'}</M> erases.
            </>,
            <>
              <strong>Mixing up <M>c</M> and <M>h</M>.</strong> The cell state <M>c</M> is the protected long-term memory; <M>h</M> is the filtered view passed to the next layer and to the gates.
            </>,
            <>
              <strong>Claiming LSTMs cannot have vanishing or exploding gradients.</strong> They make long paths <em>possible</em>; if the network learns small forget gates, gradients still
              vanish, and paths through <M>h</M> can still blow up (clipping is still used).
            </>,
            <>
              <strong>Assuming one GRU convention.</strong> Some libraries (PyTorch) write <M>{'h_t = (1 - z_t)\\odot\\tilde h_t + z_t\\odot h_{t-1}'}</M>, swapping the roles of{' '}
              <M>{'z_t'}</M> and <M>{'1 - z_t'}</M>. Check the documentation before reading a trained gate.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="cell"
          prompt={
            <>
              <M>{'c_{t-1} = 0.8,\\ f_t = 0.5,\\ i_t = 0.9,\\ g_t = -0.6'}</M>. What is <M>{'c_t'}</M>?
            </>
          }
          answer={-0.14}
          tol={0.001}
          hint="Multiply the old memory by the forget gate, then add input gate times candidate."
          solution={<M>{'0.5\\times 0.8 + 0.9\\times(-0.6) = 0.40 - 0.54 = -0.14'}</M>}
        />
        <NumQ
          id="carry"
          prompt={
            <>
              The forget gate is 0.98 at every step and nothing new is written. What fraction of the gradient on <M>{'c_{50}'}</M> reaches <M>{'c_{20}'}</M>? Give two decimals.
            </>
          }
          answer={0.545}
          tol={0.006}
          hint="There are 30 steps between them, each multiplying by one forget gate."
          solution={
            <>
              <M>{'0.98^{30} \\approx 0.55'}</M>. A plain RNN with factor 0.5 per step would keep <M>{'0.5^{30} \\approx 10^{-9}'}</M>.
            </>
          }
        />
        <MCQ
          id="why"
          prompt="What is the main reason gradients survive longer along an LSTM’s cell state than through an RNN’s hidden state?"
          choices={[
            { t: 'The LSTM has more parameters', why: 'Size is not the mechanism. A huge plain RNN still multiplies by squashing slopes at every step.' },
            { t: 'Each step back multiplies only by the forget gate', ok: true, why: 'Exactly: ∂c_k/∂c_{k−1} = f_k, with no tanh slope and no fixed weight forced on it.' },
            { t: 'The sigmoid gates have larger derivatives than tanh', why: 'The sigmoid’s slope is at most 0.25, smaller than tanh’s. The gate value, not its slope, is what multiplies the gradient.' },
            { t: 'The output gate amplifies gradients', why: 'The output gate appears once at the end, not at every step along the belt.' },
          ]}
        />
        <MCQ
          id="gru"
          prompt={
            <>
              In a GRU, what happens when the update gate <M>{'z_t'}</M> is 0?
            </>
          }
          choices={[
            { t: 'The memory is erased', why: 'With z = 0, the update keeps (1 − 0) = all of the old memory.' },
            { t: 'The memory is copied unchanged and the gradient passes straight back', ok: true, why: 'h_t = 1·h_{t−1} + 0·h̃_t, so ∂h_t/∂h_{t−1} = 1 along the direct path, just like an LSTM with f = 1.' },
            { t: 'The candidate replaces the memory completely', why: 'That is z = 1 in this convention.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        An LSTM can carry information across a long sentence. The encoder-decoder lesson uses two of them as an encoder and a decoder to translate one sequence into another, hit a new bottleneck, and see
        how attention was invented to remove it.
      </Callout>
    </>
  )
}
