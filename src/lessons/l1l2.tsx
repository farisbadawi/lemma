import { useId, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { FEATURES, TRUE_W, constrainedL1, constrainedL2, ellipse, lambdaMax, makeRegression, paths, quad, ridge, lasso, softThreshold } from '../math/l1l2'
import { logGrid } from '../math/regularization'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Handle, Plot, pathOf, ticks } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

/* L1 things are violet, L2 things are dark grey, optima (results) are green, what you move is red. */
const L1C = 'var(--ce)'
const L2C = 'var(--ink-2)'

type Series = { pts: number[][]; color: string; width?: number; dash?: string; label?: string; at?: number; dy?: number; anchor?: 'start' | 'middle' | 'end' }
type Mark = { x: number; color: string; dash?: string; label?: string }

/** Line chart with a logarithmic x axis (powers of ten). Click or drag to pick an x value. */
function LogChart({ x0, x1, y0, y1, series, marks = [], dots = [], onPick, xlabel, ylabel, label, height = 180 }: { x0: number; x1: number; y0: number; y1: number; series: Series[]; marks?: Mark[]; dots?: { x: number; y: number; color: string }[]; onPick?: (x: number) => void; xlabel: string; ylabel: string; label: string; height?: number }) {
  const wrap = useRef<HTMLDivElement>(null)
  const [W, setW] = useState(600)
  useLayoutEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.max(260, Math.floor(e.contentRect.width))))
    ro.observe(wrap.current!)
    return () => ro.disconnect()
  }, [])
  const clip = 'lc' + useId().replace(/:/g, '')
  const [pl, pr, pt, pb] = [40, 12, 12, 28]
  const w = W - pl - pr
  const h = height - pt - pb
  const [a, b] = [Math.log10(x0), Math.log10(x1)]
  const X = (v: number) => pl + ((Math.log10(v) - a) / (b - a)) * w
  const Y = (v: number) => pt + (1 - (Math.max(y0 - (y1 - y0), Math.min(y1 + (y1 - y0), v)) - y0) / (y1 - y0)) * h
  const dec: number[] = []
  for (let k = Math.ceil(a - 1e-9); k <= b + 1e-9; k++) dec.push(k)
  const pick = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect()
    onPick?.(10 ** (a + Math.max(0, Math.min(1, (e.clientX - r.left - pl) / w)) * (b - a)))
  }
  const near = (pts: number[][], x: number) => pts.reduce((q, p) => (Math.abs(Math.log10(p[0] / x)) < Math.abs(Math.log10(q[0] / x)) ? p : q))
  return (
    <div ref={wrap} style={{ width: '100%' }}>
      <svg className="plot" width={W} height={height} viewBox={`0 0 ${W} ${height}`} role="img" aria-label={label} style={{ cursor: onPick ? 'ew-resize' : undefined }} onPointerDown={(e) => onPick && (e.currentTarget.setPointerCapture(e.pointerId), pick(e))} onPointerMove={(e) => onPick && e.buttons && pick(e)}>
        <rect x={pl} y={pt} width={w} height={h} fill="var(--sheet)" stroke="var(--rule)" />
        {dec.map((k) => <line key={'g' + k} className="gridline" x1={X(10 ** k)} x2={X(10 ** k)} y1={pt} y2={pt + h} />)}
        {ticks(y0, y1, 4).map((t) => (
          <g key={'y' + t}>
            <line className={Math.abs(t) < 1e-9 ? 'axis' : 'gridline'} x1={pl} x2={pl + w} y1={Y(t)} y2={Y(t)} />
            <text x={pl - 6} y={Y(t) + 3.5} textAnchor="end">{String(+t.toPrecision(3)).replace('-', '−')}</text>
          </g>
        ))}
        {dec.map((k) => (
          <text key={'t' + k} x={X(10 ** k)} y={pt + h + 17} textAnchor="middle">
            {k >= 0 && k <= 4 ? String(10 ** k) : <>10<tspan dy={-5} fontSize={8}>{k < 0 ? '−' + -k : k}</tspan></>}
          </text>
        ))}
        <text className="axislabel" x={pl + w - 4} y={pt + h - 7} textAnchor="end">{xlabel}</text>
        <text className="axislabel" x={pl + 7} y={pt + 16}>{ylabel}</text>
        <defs>
          <clipPath id={clip}>
            <rect x={pl} y={pt} width={w} height={h} />
          </clipPath>
        </defs>
        <g clipPath={`url(#${clip})`}>
          {series.map((sr, i) => <path key={i} d={sr.pts.map(([x, y], j) => `${j ? 'L' : 'M'}${X(x).toFixed(1)} ${Y(y).toFixed(1)}`).join('')} fill="none" stroke={sr.color} strokeWidth={sr.width ?? 1.8} strokeDasharray={sr.dash} strokeLinejoin="round" />)}
          {marks.map((m, i) => (
            <g key={i}>
              <line x1={X(m.x)} x2={X(m.x)} y1={pt} y2={pt + h} stroke={m.color} strokeWidth={1.6} strokeDasharray={m.dash} />
              {m.label && <text x={X(m.x) + 4} y={pt + 12 + 13 * i} style={{ fill: m.color }}>{m.label}</text>}
            </g>
          ))}
          {dots.map((d, i) => <circle key={'d' + i} cx={X(d.x)} cy={Y(d.y)} r={3.6} fill="var(--sheet)" stroke={d.color} strokeWidth={1.6} />)}
          {series.map((sr, i) => {
            if (!sr.label || sr.at === undefined) return null
            const q = near(sr.pts, sr.at)
            return <text key={'l' + i} x={X(q[0]) + (sr.anchor === 'start' ? 4 : 0)} y={Y(q[1]) + (sr.dy ?? -6)} textAnchor={sr.anchor ?? 'middle'} style={{ fill: sr.color, font: '500 11px var(--sans)' }}>{sr.label}</text>
          })}
        </g>
      </svg>
    </div>
  )
}

/* ---------------- Figure 1: budgets, contours and corners ---------------- */

const SHAPES: Record<string, { l: string; A: number[][] }> = {
  round: { l: 'Round', A: [[1, 0], [0, 1]] },
  stretched: { l: 'Stretched', A: [[1, 0], [0, 0.3]] },
  correlated: { l: 'Correlated', A: [[1, 0.6], [0.6, 1]] },
}
type Mode = 'l1' | 'l2' | 'both'
const pair = (w: number[]) => `(${fmt(w[0])},\\ ${fmt(w[1])})`
const zeroNote = (w: number[]) => (w[0] === 0 ? 'w₁ = 0' : w[1] === 0 ? 'w₂ = 0' : '')

export function BudgetFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('l1l2-fig1', { c: [2.4, 0.7], t: 1.5, shape: 'stretched', mode: 'both' as Mode, zone: true })
  const A = SHAPES[st.shape].A
  const c = st.c
  const w1 = constrainedL1(A, c, st.t)
  const w2 = constrainedL2(A, c, st.t)
  const q1 = quad(A, c, w1)
  const q2 = quad(A, c, w2)
  const show1 = st.mode !== 'l2'
  const show2 = st.mode !== 'l1'
  const [g, setG] = useState(1)
  const [playing, setPlaying] = useState(false)
  useLoop(() => setG((v) => (v + 0.012 >= 1 ? (setPlaying(false), 1) : v + 0.012)), playing, 50)
  const qmax = Math.max(show1 ? q1 : 0, show2 ? q2 : 0)
  const lvl = g * g * qmax
  const inside = Math.abs(c[0]) + Math.abs(c[1]) <= st.t
  const sparse = !inside && (w1[0] === 0 || w1[1] === 0)
  const t = st.t
  return (
    <Figure
      no={no}
      title="The best weights inside a budget: diamond (L1) or circle (L2)"
      actions={
        <button className="btn ghost" onClick={() => (setPlaying(false), setG(1), reset())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}${show1 ? `\\cd{\\vw_{L1}} &= ${pair(w1)}` : ''}${show1 && show2 ? '\\\\' : ''}${show2 ? `\\cd{\\vw_{L2}} &= ${pair(w2)}` : ''}\\end{aligned}`, true) }} />
          <Slider label="\text{budget } \ca{t}" value={st.t} min={0.3} max={3} step={0.05} color="var(--ca)" onChange={(v) => set((q) => ({ ...q, t: v }))} />
          <Seg value={st.mode} label="Penalty" options={[{ v: 'l1', l: 'L1' }, { v: 'l2', l: 'L2' }, { v: 'both', l: 'Both' }]} onChange={(m) => set((q) => ({ ...q, mode: m }))} />
          <Seg value={st.shape} label="Loss shape" options={Object.entries(SHAPES).map(([v, s]) => ({ v, l: s.l }))} onChange={(v) => set((q) => ({ ...q, shape: v }))} />
          <Readout
            rows={[
              [<Key c="ca">{'\\hat{\\vw}\\ \\text{(least squares)}'}</Key>, `(${fmt(c[0])}, ${fmt(c[1])})`],
              [<>Total absolute weight <M>{'|\\hat w_1| + |\\hat w_2|'}</M></>, fmt(Math.abs(c[0]) + Math.abs(c[1]))],
              ['Loss at L1 / L2 answer', `${fmt(q1)} / ${fmt(q2)}`],
            ]}
          />
          <div className="hint">
            {inside ? (
              <>The least-squares point already fits inside the budget, so the constraint changes nothing.</>
            ) : sparse ? (
              <><span className="badge ok">Corner</span> The L1 answer has <b>{zeroNote(w1)}</b> exactly. The L2 answer only shrinks both weights.</>
            ) : (
              <>Here the L1 answer lands on a flat edge, so both weights survive. Drag <span className="c-a">ŵ</span> into a shaded wedge.</>
            )}
          </div>
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={() => (setG(0), setPlaying(true))} disabled={playing}>
            <Icon name="play" size={13} /> Inflate the loss
          </button>
          <Toggle checked={st.zone} onChange={(b) => set((q) => ({ ...q, zone: b }))}>Shade where L1 gives a zero</Toggle>
          <Seg value="" label="Preset" options={[{ v: 'w', l: 'Worked example' }]} onChange={() => set((q) => ({ ...q, c: [3, 0.5], t: 2, shape: 'round', mode: 'both' }))} />
        </>
      }
    >
      <Plot
        dom={[-3.2, 3.2, -3.2, 3.2]}
        equal
        maxH={470}
        label="Loss contours with L1 diamond and L2 circle"
        xlabel="w₁"
        ylabel="w₂"
        heat={st.zone && show1 ? { key: `${st.shape}-${t}`, f: (x, y) => (Math.abs(x) + Math.abs(y) > t && constrainedL1(A, [x, y], t).some((v) => v === 0) ? 1 : 0), colors: ['--paper', '--ce'], alpha: 0.16 } : undefined}
      >
        {(s) => (
          <>
            {[0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4].map((r) => <path key={r} d={pathOf(s, ellipse(A, c, r * r)) + 'Z'} fill="none" stroke="var(--ink-4)" strokeWidth={0.8} opacity={0.7} />)}
            {show2 && <circle cx={s.x(0)} cy={s.y(0)} r={s.x(t) - s.x(0)} fill={show1 ? 'none' : 'color-mix(in oklab, var(--ink-2) 8%, transparent)'} stroke={L2C} strokeWidth={1.4} strokeDasharray={show1 ? '5 4' : undefined} />}
            {show1 && <path d={`M${s.x(t)} ${s.y(0)}L${s.x(0)} ${s.y(t)}L${s.x(-t)} ${s.y(0)}L${s.x(0)} ${s.y(-t)}Z`} fill="color-mix(in oklab, var(--ce) 12%, transparent)" stroke={L1C} strokeWidth={1.6} strokeLinejoin="round" />}
            {show1 && !inside && <path d={pathOf(s, ellipse(A, c, Math.min(lvl, q1))) + 'Z'} fill="none" stroke="var(--cd)" strokeWidth={1.5} />}
            {show2 && !inside && <path d={pathOf(s, ellipse(A, c, Math.min(lvl, q2))) + 'Z'} fill="none" stroke="var(--cd)" strokeWidth={1.2} strokeDasharray="4 3" />}
            {show1 && (
              <g style={{ opacity: lvl >= q1 - 1e-9 ? 1 : 0, transition: 'opacity .25s' }}>
                <circle cx={s.x(w1[0])} cy={s.y(w1[1])} r={6} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={2} />
                <text x={s.x(w1[0]) + 9} y={s.y(w1[1]) + (w1[1] < w2[1] || !show2 ? 16 : -9)} style={{ font: '600 12px var(--sans)', fill: L1C }}>
                  L1{sparse ? `: ${zeroNote(w1)}` : ''}
                </text>
              </g>
            )}
            {show2 && (
              <g style={{ opacity: lvl >= q2 - 1e-9 ? 1 : 0, transition: 'opacity .25s' }}>
                <circle cx={s.x(w2[0])} cy={s.y(w2[1])} r={5.5} fill="var(--sheet)" stroke="var(--cd)" strokeWidth={2.2} />
                <text x={s.x(w2[0]) + 9} y={s.y(w2[1]) + (w1[1] < w2[1] || !show1 ? -9 : 16)} style={{ font: '600 12px var(--sans)', fill: L2C }}>
                  L2
                </text>
              </g>
            )}
            <text x={s.x(c[0]) + 11} y={s.y(c[1]) - 11} style={{ font: 'italic 600 14px var(--serif)', fill: 'var(--ca)' }}>
              ŵ
            </text>
            <Handle s={s} x={c[0]} y={c[1]} color="var(--ca)" label="Least-squares point" onMove={(x, y) => (setPlaying(false), setG(1), set((q) => ({ ...q, c: [+x.toFixed(2), +y.toFixed(2)] })))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------------- Figure 2: the shrinkage rule for one weight ---------------- */

export function ShrinkFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('l1l2-fig2', { w: 1.8, lam: 0.8 })
  const L = softThreshold(st.w, st.lam)
  const R = st.w / (1 + st.lam)
  return (
    <Figure
      no={no}
      title="What each penalty does to one weight"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned} \\text{L1: } & S(\\ca{${fmt(st.w)}}, ${fmt(st.lam)}) = \\cd{${fmt(L)}} \\\\ \\text{L2: } & \\tfrac{\\ca{${fmt(st.w)}}}{1 + ${fmt(st.lam)}} = \\cd{${fmt(R)}} \\end{aligned}`, true) }} />
          <Slider label="\ca{\hat w}\ \text{(starting weight)}" hint="The weight the data would choose with no penalty." value={st.w} min={-3} max={3} color="var(--ca)" onChange={(v) => set((q) => ({ ...q, w: v }))} />
          <Slider label="\lambda\ \text{(penalty strength)}" value={st.lam} min={0} max={2} onChange={(v) => set((q) => ({ ...q, lam: v }))} />
          <div className="hint">
            {L === 0 ? (
              <><span className="badge ok">Dead zone</span> <M>{'|\\hat w| \\le \\lambda'}</M>, so L1 returns exactly 0. L2 still returns {fmt(R)}.</>
            ) : (
              <>L1 subtracted {fmt(st.lam)} from the size of the weight; L2 divided it by {fmt(1 + st.lam)}.</>
            )}
          </div>
        </>
      }
    >
      <Plot dom={[-3, 3, -3, 3]} equal maxH={380} label="Shrinkage maps for L1 and L2" xlabel="ŵ (no penalty)" ylabel="w (penalized)">
        {(s) => (
          <>
            <rect x={s.x(-st.lam)} y={s.y(3)} width={s.x(st.lam) - s.x(-st.lam)} height={s.y(-3) - s.y(3)} fill="color-mix(in oklab, var(--ce) 10%, transparent)" />
            <path d={pathOf(s, [[-3, -3], [3, 3]])} stroke="var(--ink-4)" strokeDasharray="4 4" fill="none" />
            <path d={pathOf(s, [[-3, -3 / (1 + st.lam)], [3, 3 / (1 + st.lam)]])} stroke={L2C} strokeWidth={1.8} fill="none" />
            <path d={pathOf(s, [[-3, softThreshold(-3, st.lam)], [-st.lam, 0], [st.lam, 0], [3, softThreshold(3, st.lam)]])} stroke={L1C} strokeWidth={2.4} fill="none" strokeLinejoin="round" />
            <text x={s.x(2.2)} y={s.y(2.2) - 8} textAnchor="end" style={{ font: '500 11px var(--sans)', fill: 'var(--ink-3)' }}>no penalty</text>
            <text x={s.x(2.9)} y={s.y(2.9 / (1 + st.lam)) - 8} textAnchor="end" style={{ font: '600 11px var(--sans)', fill: L2C }}>L2: divide</text>
            <text x={s.x(2.9)} y={s.y(softThreshold(2.9, st.lam)) + 16} textAnchor="end" style={{ font: '600 11px var(--sans)', fill: L1C }}>L1: subtract, stop at 0</text>
            <line x1={s.x(st.w)} x2={s.x(st.w)} y1={s.y(Math.min(L, R, 0))} y2={s.y(Math.max(L, R, 0))} stroke="var(--ink-4)" strokeDasharray="2 3" />
            <circle cx={s.x(st.w)} cy={s.y(R)} r={5} fill="var(--sheet)" stroke="var(--cd)" strokeWidth={2} />
            <circle cx={s.x(st.w)} cy={s.y(L)} r={5.5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.5} />
            <Handle s={s} x={st.w} y={0} color="var(--ca)" r={6} label="Unpenalized weight" onMove={(x) => set((q) => ({ ...q, w: +x.toFixed(2) }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------------- Figure 3: coefficient paths ---------------- */

const FCOL = ['var(--cb)', 'var(--ce)', 'var(--cd)', 'var(--cc)', 'var(--ink-3)']
const LAMS = logGrid(1e-3, 100, 121)

function CoefBars({ r, l }: { r: number[]; l: number[] }) {
  const W = 280
  const rowH = 30
  const k = 22
  const cx = [118, 222]
  return (
    <svg viewBox={`0 0 ${W} ${rowH * 5 + 22}`} width="100%" role="img" aria-label="Ridge and lasso coefficients at the current lambda">
      <text x={cx[0]} y={12} textAnchor="middle" style={{ font: '600 11px var(--sans)', fill: L2C }}>ridge</text>
      <text x={cx[1]} y={12} textAnchor="middle" style={{ font: '600 11px var(--sans)', fill: L1C }}>lasso</text>
      {cx.map((x) => <line key={x} x1={x} x2={x} y1={18} y2={18 + rowH * 5} stroke="var(--ink-4)" />)}
      {FEATURES.map((f, j) => {
        const y = 22 + j * rowH
        return (
          <g key={f}>
            <text x={4} y={y + 15} style={{ font: '12px var(--sans)', fill: FCOL[j] }}>{f}</text>
            {[r[j], l[j]].map((v, m) => (
              <g key={m}>
                <rect x={Math.min(cx[m], cx[m] + v * k)} y={y + 4} width={Math.abs(v * k)} height={14} rx={2} fill={m === 1 ? FCOL[j] : 'none'} stroke={FCOL[j]} strokeWidth={1.2} style={{ transition: 'all .2s' }} />
                <line x1={cx[m] + TRUE_W[j] * k} x2={cx[m] + TRUE_W[j] * k} y1={y + 1} y2={y + 21} stroke="var(--ink)" strokeWidth={1.2} opacity={0.5} />
                {m === 1 && v === 0 && <text x={cx[m] + 5} y={y + 15} style={{ font: '600 10.5px var(--mono)', fill: L1C }}>0</text>}
              </g>
            ))}
          </g>
        )
      })}
    </svg>
  )
}

export function PathFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('l1l2-fig3', { logLam: -0.6 })
  const { X, y } = useMemo(() => makeRegression(), [])
  const P = useMemo(() => paths(X, y, LAMS), [X, y])
  const lam = 10 ** st.logLam
  const r = useMemo(() => ridge(X, y, lam), [X, y, lam])
  const l = useMemo(() => lasso(X, y, lam).w, [X, y, lam])
  const lmax = lambdaMax(X, y)
  const exits = FEATURES.map((_, j) => {
    const i = P.lasso.findIndex((_, i2) => P.lasso.slice(i2).every((w) => w[j] === 0))
    return i > 0 ? LAMS[i] : NaN
  })
  const chart = (which: 'ridge' | 'lasso') => (
    <LogChart
      x0={1e-3}
      x1={100}
      y0={-2}
      y1={2.2}
      height={170}
      label={`${which} coefficient paths`}
      xlabel="λ"
      ylabel={which === 'ridge' ? 'ridge weights' : 'lasso weights'}
      onPick={(v) => set({ logLam: Math.round(Math.log10(v) * 20) / 20 })}
      series={FEATURES.map((f, j) => ({ pts: LAMS.map((x, i) => [x, P[which][i][j]]), color: FCOL[j], width: 1.8, label: which === 'ridge' ? f : undefined, at: 1e-3, anchor: 'start' as const, dy: j === 0 || j === 3 ? 13 : -5 }))}
      marks={[{ x: lam, color: 'var(--ca)' }]}
      dots={which === 'lasso' ? exits.map((x, j) => ({ x, y: 0, color: FCOL[j] })).filter((d) => isFinite(d.x)) : []}
    />
  )
  return (
    <Figure
      no={no}
      title="Coefficient paths: five weights as the price λ rises"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\log_{10}\ca{\lambda}" hint="Penalty strength λ as a power of 10. Further right means a heavier penalty." value={st.logLam} min={-3} max={2} step={0.05} color="var(--ca)" onChange={(v) => set({ logLam: v })} />
          <CoefBars r={r} l={l} />
          <Readout
            rows={[
              [<Key c="ca" name="Penalty strength">{'\\lambda'}</Key>, fmt(lam, 3)],
              ['Lasso weights exactly 0', `${l.filter((v) => v === 0).length} of 5`],
              ['Ridge weights exactly 0', `${r.filter((v) => v === 0).length} of 5`],
              [<>Penalty that zeroes every weight <M>{'\\lambda_{\\max}'}</M></>, fmt(lmax)],
            ]}
          />
          <div className="hint">Outlined bars are ridge, filled bars lasso; the thin dark tick is the true weight used to generate the data.</div>
        </>
      }
    >
      {chart('ridge')}
      {chart('lasso')}
    </Figure>
  )
}

export const Lab = () => (
  <>
    <BudgetFigure />
    <PathFigure />
  </>
)

export default function L1L2() {
  return (
    <>
      <Question>Two penalties that look almost the same on paper behave completely differently: one shrinks the weights without switching any off, the other sets some of them to exactly zero. Why?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Ridge regularization charges for the <em>squares</em> of the weights (the L2 penalty). Lasso charges for their <em>absolute values</em> (the L1 penalty). The names come from
          the two <Term t="norm">norms</Term>: <M>{'\\|\\vw\\|_2'}</M> is ordinary length and <M>{'\\|\\vw\\|_1'}</M> adds up the sizes of the components.
        </p>
        <p>
          A price on weights works like a budget: the weights must stay inside a region around zero. For L2 that region is a circle; for L1 it is a diamond with corners on the axes.
          Picture the loss as a bowl whose contours are ellipses around the unpenalized best point <M>{'\\ca{\\hat\\vw}'}</M>. Inflate the ellipses until one first touches the region:
          the touching point is the answer, and a diamond tends to be touched at a corner, where one weight is exactly zero.
        </p>
      </Section>

      <Predict
        prompt={<>With the budget smaller than the distance to <M>{'\\ca{\\hat\\vw}'}</M>, where on the violet diamond will the best L1 weights usually land?</>}
        answer={1}
        options={['Somewhere along a flat edge', 'On a corner, where one weight is exactly 0', 'At the centre, where both weights are 0']}
        reveal="Usually a corner. Press Inflate the loss: the growing green ellipse hits the diamond's tip first. The shaded wedges show every position of ŵ that ends on a corner. Drag ŵ out of them and the answer slides onto an edge instead."
      />
      <BudgetFigure no="1" />
      <p>
        Two things to try. Switch to L2 and notice the circle has no corners: the green point slides smoothly around it and, for the Round and Stretched shapes, a weight is zero only if <M>{'\\ca{\\hat\\vw}'}</M> already
        sat on an axis. Then choose the Correlated shape: when two features overlap, the ellipses tilt, and in some directions the corner advantage shrinks.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>
          With <M>n</M> examples <M>{'(\\cb{\\vx_i}, \\cb{y_i})'}</M> and standardized features, both methods minimize the average squared error plus a penalty:
        </p>
        <MB>{'J_{L1}(\\vw) = \\frac{1}{2n}\\sum_{i=1}^{n}(\\cb{y_i} - \\vw\\cdot\\cb{\\vx_i})^2 + \\lambda\\sum_j |w_j| \\qquad J_{L2}(\\vw) = \\frac{1}{2n}\\sum_{i=1}^{n}(\\cb{y_i} - \\vw\\cdot\\cb{\\vx_i})^2 + \\frac{\\lambda}{2}\\sum_j w_j^2'}</MB>
        <p>
          Read both as: misfit on the data, plus <M>\lambda</M> times a measure of how big the weights are. The only difference is <M>{'|w_j|'}</M> versus <M>{'w_j^2'}</M>. The
          factors <M>{'\\tfrac12'}</M> are there only to make the derivatives tidy.
        </p>
        <p>
          The budget picture in Figure 1 is the same problem written another way: minimize the misfit subject to <M>{'|w_1| + |w_2| \\le \\ca{t}'}</M> (or{' '}
          <M>{'w_1^2 + w_2^2 \\le \\ca{t}^2'}</M>). Every price <M>\lambda</M> matches some budget <M>{'\\ca{t}'}</M>: a higher price means a smaller budget. The worked example checks
          this with actual numbers.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Take a round bowl (independent, standardized features) with unpenalized best <M>{'\\hat\\vw = (3, 0.5)'}</M> and price <M>{'\\lambda = 1'}</M>. The rules derived in §4:
          </p>
          <ol>
            <li>
              L1 moves each weight toward zero by <M>\lambda</M> and stops at zero: <M>{'(3 - 1,\\ 0.5 - 1 \\to 0) = (2, 0)'}</M>. The small weight is gone.
            </li>
            <li>
              L2 divides each weight by <M>{'1 + \\lambda'}</M>: <M>{'(3/2,\\ 0.5/2) = (1.5, 0.25)'}</M>. Both shrink; neither vanishes.
            </li>
            <li>
              The L1 answer has <M>{'|2| + |0| = 2'}</M>, so it should be the budget answer for <M>{'\\ca{t} = 2'}</M>. Press the Worked example preset in Figure 1: the L1 point sits on
              the corner <M>{'(2, 0)'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            In the same view the L2 point is <M>{'(1.97, 0.33)'}</M>: <M>{'\\hat\\vw'}</M> scaled by <M>{'2/\\|\\hat\\vw\\| = 2/3.04 \\approx 0.66'}</M>. A round bowl shrinks straight
            toward the origin.
          </p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why L1 gives exact zeros">
        <p>
          Take one standardized feature. Then the misfit term is a parabola in <M>w</M> centred on the unpenalized answer <M>{'\\ca{\\hat w}'}</M>, and the penalized problems become:
        </p>
        <Steps
          rows={[
            ['\\tfrac12(w - \\ca{\\hat w})^2 + \\lambda|w|', 'The L1 objective for one weight (plus a constant that does not depend on w).'],
            ['w > 0:\\ \\ w - \\ca{\\hat w} + \\lambda = 0 \\Rightarrow w = \\ca{\\hat w} - \\lambda', 'For positive w, |w| = w has slope 1. Valid only if the answer really is positive, i.e. ŵ > λ.'],
            ['w < 0:\\ \\ w = \\ca{\\hat w} + \\lambda', 'For negative w, |w| = −w has slope −1. Valid only if ŵ < −λ.'],
            ['|\\ca{\\hat w}| \\le \\lambda:\\ \\ w = 0', 'Neither branch is valid. The objective falls toward 0 from the left and rises away from it on the right: the minimum sits at the kink.'],
            ['\\tfrac12(w - \\ca{\\hat w})^2 + \\tfrac{\\lambda}{2}w^2 \\Rightarrow w - \\ca{\\hat w} + \\lambda w = 0 \\Rightarrow w = \\dfrac{\\ca{\\hat w}}{1 + \\lambda}', 'L2 for comparison: smooth, one equation, and the answer is zero only if ŵ is.'],
          ]}
        />
        <p>
          The three L1 cases combine into the <strong>soft-thresholding</strong> rule <M>{'S(\\hat w, \\lambda) = \\text{sign}(\\hat w)\\max(|\\hat w| - \\lambda, 0)'}</M>. The key is the
          kink in <M>{'\\lambda|w|'}</M>: its slope jumps from <M>{'-\\lambda'}</M> to <M>{'+\\lambda'}</M> at zero, enough to hold back any pull smaller than <M>\lambda</M>. The square{' '}
          <M>{'w^2'}</M> has slope 0 at zero, so it holds nothing back there.
        </p>
        <ShrinkFigure no="2" />
        <Deeper title="Many correlated features: coordinate descent">
          <p>
            With several features that overlap, there is no single formula. Coordinate descent applies the one-weight rule repeatedly: fix every weight except <M>{'w_j'}</M>, compute how
            well feature <M>j</M> explains what the others leave over, and soft-threshold that.
          </p>
          <Steps
            rows={[
              ['\\rho_j = \\frac1n\\sum_i \\cb{x_{ij}}\\Big(\\cb{y_i} - \\sum_{k\\ne j} w_k \\cb{x_{ik}}\\Big)', 'The partial residual: what is left after the other features, correlated with feature j.'],
              ['w_j \\leftarrow S(\\rho_j, \\lambda)', 'With a standardized feature, that is the one-weight answer above.'],
              ['\\text{repeat over } j = 1, \\dots, p \\text{ until nothing changes}', 'Each update can only lower J. J is convex and its kinks are separate, one per weight, so the sweep converges to the minimum.'],
            ]}
          />
          <p>This is exactly what Figure 3 runs for every value of λ, and it is how standard lasso solvers work.</p>
        </Deeper>
      </Section>

      <Section id="paths" no="§5" title="Coefficient paths">
        <p>
          A regression with five standardized features, generated with known true weights: <span style={{ color: FCOL[0] }}>size</span> 2, <span style={{ color: FCOL[1] }}>rooms</span>{' '}
          0.8 (and strongly correlated with size), <span style={{ color: FCOL[2] }}>age</span> −1.5, and two features with no effect at all,{' '}
          <span style={{ color: FCOL[3] }}>distance</span> and <span style={{ color: FCOL[4] }}>noise</span>. Slide <M>{'\\ca{\\lambda}'}</M> and watch both sets of weights.
        </p>
        <PathFigure no="3" />
        <p>
          Read the lasso panel from left to right. The two useless features hit zero first (the hollow dots mark where each weight leaves for good). Then <em>rooms</em> drops out even
          though it truly matters: it carries much the same information as <em>size</em>, and L1 prefers to keep one of a correlated pair. Above <M>{'\\lambda_{\\max}'}</M> every weight
          is zero. The ridge weights shrink as a group and reach zero only in the limit. A single ridge line can rise for a while or cross zero on the way, as <em>rooms</em> and <em>distance</em> do, but it never stays there.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Feature selection.</strong> With thousands of candidate features (genes, words, sensor channels), the lasso returns a model that uses only a handful, which is cheaper to
            run and easier to explain.
          </p>
          <p>
            <strong>Elastic net.</strong> Mixing the two penalties, <M>{'\\lambda_1\\|\\vw\\|_1 + \\tfrac{\\lambda_2}{2}\\|\\vw\\|_2^2'}</M>, keeps L1's sparsity while splitting weight
            across correlated features more evenly, instead of picking one arbitrarily.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Neural networks.</strong> Weight decay is the usual choice, and with plain gradient descent it is the same as an L2 penalty. L1 appears when sparsity is the goal, for example to push many weights or activations to zero.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Expecting ridge to select features.</strong> L2 shrinks the weights as a group but does not switch any of them off, as the ridge panel shows. For exact zeros you need L1.
            </>,
            <>
              <strong>Skipping standardization.</strong> Both penalties compare weight sizes across features. If one feature is in metres and another in millimetres, the penalty is unfair
              to one of them.
            </>,
            <>
              <strong>Reading a lasso zero as "this feature is useless".</strong> With correlated features the lasso keeps one and drops the others, as it did to <em>rooms</em>. A zero
              means "not needed given the others", not "unrelated to the target".
            </>,
            <>
              <strong>Mixing up budget and price.</strong> A bigger <M>{'\\lambda'}</M> means a <em>smaller</em> budget <M>{'\\ca{t}'}</M> and stronger shrinkage.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="soft"
          prompt={
            <>
              One standardized feature has unpenalized weight <M>{'\\hat w = -1.2'}</M>. What weight does the lasso give with <M>{'\\lambda = 0.5'}</M>?
            </>
          }
          answer={-0.7}
          tol={0.001}
          hint="Soft-thresholding moves the weight toward zero by λ. Here |ŵ| > λ, so it does not reach zero."
          solution={<M>{'S(-1.2, 0.5) = -(1.2 - 0.5) = -0.7'}</M>}
        />
        <NumQ
          id="ridge1"
          prompt={
            <>
              Same feature, same <M>{'\\hat w = -1.2'}</M>, but ridge with <M>{'\\lambda = 0.5'}</M>. What weight results?
            </>
          }
          answer={-0.8}
          tol={0.001}
          hint="Ridge divides the unpenalized weight by 1 + λ."
          solution={<M>{'-1.2 / 1.5 = -0.8'}</M>}
        />
        <MCQ
          id="corner"
          prompt={<>Why does the L1 penalty produce exact zeros while L2 does not?</>}
          choices={[
            { t: 'L1 penalties are larger than L2 penalties', why: 'Not necessarily: for weights below 1, w² is smaller than |w|, yet size alone does not create zeros. Shape does.' },
            { t: 'The L1 region has corners on the axes, and its penalty has a kink at zero', ok: true, why: 'The diamond’s corners poke out along the axes, so expanding contours often touch there first. Algebraically, the kink in |w| holds the weight at 0 whenever |ŵ| ≤ λ.' },
            { t: 'L1 uses a different loss function for the data', why: 'Both use the same squared-error misfit. Only the penalty differs.' },
            { t: 'Coordinate descent rounds small numbers to zero', why: 'The zeros are exact solutions of the optimization, not rounding: soft-thresholding returns 0 by formula.' },
          ]}
        />
        <MCQ
          id="corr"
          prompt={<>Two features are nearly identical copies and both relate to the target. What does each penalty tend to do?</>}
          choices={[
            { t: 'Both penalties zero out both features', why: 'The target depends on them, so dropping both would cost a lot of misfit.' },
            { t: 'Lasso keeps one and zeros the other; ridge splits the weight between them', ok: true, why: 'Spending the L1 budget on one copy is as good as spreading it, so the lasso settles on a corner. L2 charges squares, and w² + w² is cheaper than (2w)², so ridge prefers to share.' },
            { t: 'Ridge keeps one and zeros the other; lasso splits the weight', why: 'This is the reverse. L2 never produces exact zeros here.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Shrinking weights makes a model less flexible and its predictions less jumpy from one training set to the next. The bias and variance lesson measures exactly that trade: bias, variance and
        how they add up to test error.
      </Callout>
    </>
  )
}
