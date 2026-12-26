import { useMemo, useState, type CSSProperties } from 'react'
import { growth, logb, longProduct, probabilities, sciFromLog10 } from '../math/explog'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Handle, Plot, fnPath, pathOf, ticks } from '../ui/Plot'
import { M, MB, tex } from '../ui/Tex'

const n2 = (v: number) => String(+v.toFixed(2)).replace(/^-0$/, '0')
const SUP: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' }
const sup = (n: number) => String(n).split('').map((c) => SUP[c]).join('')
/** A positive number given by its log10, as TeX "m × 10^e" (works far outside float range). */
const sciTex = (l10: number) => {
  const [m, e] = sciFromLog10(l10)
  return Math.abs(e) < 4 ? n2(10 ** l10) : `${m.toFixed(2)}\\times10^{${e}}`
}
const bigTex = (v: number) => (v >= 1e7 ? sciTex(Math.log10(v)) : v >= 1 ? v.toLocaleString('en-US').replace(/,/g, '{,}') : n2(v))
const ANIM = `@media (prefers-reduced-motion: no-preference) {
  .lm-slide { animation: lm-slide 650ms cubic-bezier(.2,.7,.2,1) both }
  .lm-in { animation: lm-in 420ms cubic-bezier(.2,.7,.2,1) both }
  .lm-cancel { animation: lm-cancel 600ms 300ms ease both }
}
@keyframes lm-slide { from { transform: translate(var(--dx), var(--dy)); opacity: .6 } to { transform: none; opacity: 1 } }
@keyframes lm-in { from { transform: translateY(-10px); opacity: 0 } to { transform: none; opacity: 1 } }
@keyframes lm-cancel { from { opacity: 1 } to { opacity: .25 } }`

/* ---------- Figure 1: exponent rules by counting factors ---------- */
type Mode = 'prod' | 'quot' | 'pow'
function Blocks({ b, a, c, mode, nonce }: { b: number; a: number; c: number; mode: Mode; nonce: number }) {
  const W = 520
  const X0 = 64
  const widest = mode === 'prod' ? a + c : Math.max(a, c, 1)
  const S = Math.min(34, Math.floor((W - X0 - 120) / Math.max(widest, 1)) - 8)
  const step = S + 8
  const key = `${mode}${b}${a}${c}${nonce}`
  const blk = (x: number, y: number, col: string, k: string, extra?: { cls?: string; style?: CSSProperties; op?: number }) => (
    <g key={k} className={extra?.cls} style={extra?.style} opacity={extra?.op}>
      <rect x={x} y={y} width={S} height={S} rx={4} fill={`color-mix(in oklab, ${col} 18%, var(--sheet))`} stroke={col} strokeWidth={1.4} />
      <text x={x + S / 2} y={y + S / 2 + 4.5} textAnchor="middle" style={{ font: `600 ${S > 26 ? 13 : 11}px var(--mono)`, fill: col }}>
        {b}
      </text>
    </g>
  )
  const lab = (y: number, t: string, col = 'var(--ink-2)') => (
    <text x={X0 - 12} y={y + S / 2 + 5} textAnchor="end" style={{ font: 'italic 500 16px var(--serif)', fill: col }}>
      {t}
    </text>
  )
  const val = (y: number, t: string, col = 'var(--ink-3)') => (
    <text x={W - 6} y={y + S / 2 + 5} textAnchor="end" style={{ font: '500 13px var(--mono)', fill: col }}>
      {t}
    </text>
  )
  const empty = (y: number, t = '1 (no factors)') => (
    <text x={X0} y={y + S / 2 + 5} style={{ font: '13px var(--sans)', fill: 'var(--ink-3)' }}>
      {t}
    </text>
  )
  const fmtV = (e: number) => (b ** Math.abs(e) >= 1e7 ? '' : ` = ${e >= 0 ? (b ** e).toLocaleString('en-US') : `1/${(b ** -e).toLocaleString('en-US')}`}`)
  if (mode === 'prod') {
    const [yA, yC, yR] = [8, 8 + step + 6, 8 + 2 * step + 40]
    return (
      <svg viewBox={`0 0 ${W} ${yR + S + 30}`} width="100%" role="img" aria-label={`${b}^${a} times ${b}^${c} is ${b}^${a + c}`} style={{ display: 'block' }}>
        <style>{ANIM}</style>
        {lab(yA, `${b}${sup(a)}`, 'var(--ca)')}
        {a ? Array.from({ length: a }, (_, i) => blk(X0 + i * step, yA, 'var(--ca)', 'a' + i)) : empty(yA)}
        {val(yA, `= ${b}${sup(a)}${fmtV(a)}`)}
        {lab(yC, `${b}${sup(c)}`, 'var(--cb)')}
        {c ? Array.from({ length: c }, (_, i) => blk(X0 + i * step, yC, 'var(--cb)', 'c' + i)) : empty(yC)}
        {val(yC, `= ${b}${sup(c)}${fmtV(c)}`)}
        <line x1={X0 - 50} x2={W - 6} y1={yR - 18} y2={yR - 18} stroke="var(--rule)" />
        {lab(yR, `${b}${sup(a)}·${b}${sup(c)}`)}
        {a + c === 0 && empty(yR)}
        {Array.from({ length: a + c }, (_, i) => {
          const fromA = i < a
          const sx = X0 + (fromA ? i : i - a) * step
          const sy = fromA ? yA : yC
          const x = X0 + i * step
          return blk(x, yR, fromA ? 'var(--ca)' : 'var(--cb)', key + 'r' + i, { cls: 'lm-slide', style: { ['--dx' as string]: `${sx - x}px`, ['--dy' as string]: `${sy - yR}px`, animationDelay: `${i * 40}ms` } as CSSProperties })
        })}
        {val(yR, `= ${b}${sup(a + c)}${fmtV(a + c)}`, 'var(--cd)')}
        <text x={X0} y={yR + S + 22} style={{ font: '12.5px var(--sans)', fill: 'var(--ink-3)' }}>
          {a} + {c} = {a + c} factors of {b}
        </text>
      </svg>
    )
  }
  if (mode === 'quot') {
    const m = Math.min(a, c)
    const [yA, yC, yR] = [8, 8 + step + 18, 8 + 2 * step + 64]
    const left = a - c
    const cross = (x: number, y: number, k: string) => (
      <path key={k} className="lm-in" d={`M${x - 3} ${y + S + 3} L${x + S + 3} ${y - 3}`} stroke="var(--ink-2)" strokeWidth={1.6} style={{ animationDelay: '300ms' }} />
    )
    return (
      <svg viewBox={`0 0 ${W} ${yR + S + 30}`} width="100%" role="img" aria-label={`${b}^${a} divided by ${b}^${c} is ${b}^${a - c}`} style={{ display: 'block' }}>
        <style>{ANIM}</style>
        {lab(yA, `${b}${sup(a)}`, 'var(--ca)')}
        {a ? Array.from({ length: a }, (_, i) => blk(X0 + i * step, yA, 'var(--ca)', key + 'a' + i, i < m ? { cls: 'lm-cancel', op: 0.25 } : undefined)) : empty(yA)}
        <line x1={X0 - 4} x2={X0 + Math.max(a, c, 1) * step} y1={yA + S + 9} y2={yA + S + 9} stroke="var(--ink-2)" strokeWidth={1.5} />
        {lab(yC, `${b}${sup(c)}`, 'var(--cb)')}
        {c ? Array.from({ length: c }, (_, i) => blk(X0 + i * step, yC, 'var(--cb)', key + 'c' + i, i < m ? { cls: 'lm-cancel', op: 0.25 } : undefined)) : empty(yC)}
        {Array.from({ length: m }, (_, i) => (
          <g key={key + 'x' + i}>
            {cross(X0 + i * step, yA, 'xa' + i)}
            {cross(X0 + i * step, yC, 'xc' + i)}
          </g>
        ))}
        <line x1={X0 - 50} x2={W - 6} y1={yR - 18} y2={yR - 18} stroke="var(--rule)" />
        {lab(yR, `${b}${sup(a)}/${b}${sup(c)}`)}
        {left === 0 && empty(yR, '1: every factor cancelled')}
        {left > 0 && Array.from({ length: left }, (_, i) => blk(X0 + i * step, yR, 'var(--ca)', key + 'r' + i, { cls: 'lm-in', style: { animationDelay: `${700 + i * 40}ms` } }))}
        {left < 0 && (
          <g>
            <text x={X0 + 6} y={yR + S / 2 + 5} style={{ font: '600 15px var(--mono)', fill: 'var(--ink-2)' }}>
              1 ÷
            </text>
            {Array.from({ length: -left }, (_, i) => blk(X0 + 40 + i * step, yR, 'var(--cb)', key + 'r' + i, { cls: 'lm-in', style: { animationDelay: `${700 + i * 40}ms` } }))}
          </g>
        )}
        {val(yR, `= ${b}${sup(left)}${fmtV(left)}`, 'var(--cd)')}
        <text x={X0} y={yR + S + 22} style={{ font: '12.5px var(--sans)', fill: 'var(--ink-3)' }}>
          {m} pair{m === 1 ? '' : 's'} cancel, leaving {Math.abs(left)} factor{Math.abs(left) === 1 ? '' : 's'} {left < 0 ? 'on the bottom' : left > 0 ? 'on top' : ''}
        </text>
      </svg>
    )
  }
  const rows = Math.max(c, 0)
  const H = 8 + Math.max(rows, 1) * step + 30
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`(${b}^${a})^${c} is ${b}^${a * c}`} style={{ display: 'block' }}>
      <style>{ANIM}</style>
      {rows === 0 && empty(8, '1: zero copies of anything multiply to 1')}
      {Array.from({ length: rows }, (_, r) => (
        <g key={key + 'row' + r}>
          {lab(8 + r * step, `${b}${sup(a)}`, 'var(--ca)')}
          {a ? Array.from({ length: a }, (_, i) => blk(X0 + i * step, 8 + r * step, 'var(--ca)', 'p' + i, { cls: 'lm-in', style: { animationDelay: `${r * 90}ms` } })) : empty(8 + r * step)}
          <text x={X0 + Math.max(a, 1) * step + 10} y={8 + r * step + S / 2 + 5} style={{ font: '12px var(--sans)', fill: 'var(--cb)' }}>
            copy {r + 1}
          </text>
        </g>
      ))}
      <text x={W - 6} y={H - 10} textAnchor="end" style={{ font: '500 13px var(--mono)', fill: 'var(--cd)' }}>
        {c} rows × {a} = {a * c} factors: {b}
        {sup(a * c)}
        {fmtV(a * c)}
      </text>
    </svg>
  )
}

export function RulesFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('explog-fig1', { b: 2, a: 3, c: 2, mode: 'prod' as Mode })
  const [nonce, setNonce] = useState(0)
  const { b, a, c, mode } = st
  const ex = (n: number, col: string) => (n === 0 ? '1' : `\\${col}{${Array(n).fill(b).join('\\cdot ')}}`)
  const val = (e: number) => (e >= 0 ? bigTex(b ** e) : `\\tfrac{1}{${bigTex(b ** -e)}}`)
  const src =
    mode === 'prod'
      ? `\\ca{${b}^{${a}}}\\cdot\\cb{${b}^{${c}}} = (${ex(a, 'ca')})(${ex(c, 'cb')}) = ${b}^{\\ca{${a}}+\\cb{${c}}} = \\cd{${val(a + c)}}`
      : mode === 'quot'
        ? `\\frac{\\ca{${b}^{${a}}}}{\\cb{${b}^{${c}}}} = \\frac{${ex(a, 'ca')}}{${ex(c, 'cb')}} = ${b}^{\\ca{${a}}-\\cb{${c}}} = \\cd{${val(a - c)}}`
        : `(\\ca{${b}^{${a}}})^{\\cb{${c}}} = ${b}^{\\ca{${a}}\\times\\cb{${c}}} = ${b}^{${a * c}} = \\cd{${val(a * c)}}`
  const hint =
    mode === 'prod'
      ? 'Multiplying lines the factors up end to end, so the counts add. Set a = 0: b⁰ contributes no factors, and multiplying by nothing is multiplying by 1.'
      : mode === 'quot'
        ? 'Each factor on top cancels one on the bottom. Equal counts leave 1, which is why b⁰ = 1. More on the bottom leaves a fraction: a negative exponent.'
        : 'c copies of a row of a factors: a × c factors in total. Raising a power to a power multiplies the exponents.'
  const upd = (p: Partial<typeof st>) => (set((s) => ({ ...s, ...p })), setNonce((k) => k + 1))
  return (
    <Figure
      no={no}
      title="Exponents count factors, so the rules are just counting"
      actions={
        <>
          <button className="btn ghost" onClick={() => setNonce((k) => k + 1)}>
            <Icon name="play" size={13} /> Replay
          </button>
          <button className="btn ghost" onClick={() => (reset(), setNonce((k) => k + 1))}>
            <Icon name="reset" size={13} /> Reset
          </button>
        </>
      }
      side={
        <>
          <Slider label={'\\ca{a}\\text{ (first exponent)}'} value={a} min={0} max={6} step={1} digits={0} color="var(--ca)" onChange={(v) => upd({ a: v })} />
          <Slider label={'\\cb{c}\\text{ (second exponent)}'} value={c} min={0} max={6} step={1} digits={0} color="var(--cb)" onChange={(v) => upd({ c: v })} />
          <div style={{ fontSize: 12.5, color: 'var(--ink-3)' }}>Base b</div>
          <Seg value={b} label="Base" options={[2, 3, 10].map((v) => ({ v, l: String(v) }))} onChange={(v) => upd({ b: v })} />
          <div className="hint">{hint}</div>
        </>
      }
      foot={<Seg value={mode} label="Rule" options={[{ v: 'prod', l: <M>{'b^a\\cdot b^c'}</M> }, { v: 'quot', l: <M>{'b^a / b^c'}</M> }, { v: 'pow', l: <M>{'(b^a)^c'}</M> }]} onChange={(v) => upd({ mode: v })} />}
    >
      <div className="live" style={{ marginBottom: 10 }} dangerouslySetInnerHTML={{ __html: tex(src, true) }} />
      <Blocks b={b} a={a} c={c} mode={mode} nonce={nonce} />
    </Figure>
  )
}

/* ---------- Figure 2: the logarithm is the exponential, mirrored ---------- */
export function MirrorFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('explog-fig2', { b: 2, x: 1 })
  const [t, setT] = useState(1)
  const folding = t < 1
  useLoop(() => setT((v) => Math.min(1, v + 0.012)), folding, 60)
  const [gb] = useGlide([st.b], 0.3, 520)
  const b = gb
  const flat = Math.abs(st.b - 1) < 0.025
  const y = st.b ** st.x
  const e = easeInOut(t)
  const pts = useMemo(() => {
    const out: number[][] = []
    for (let x = -3.5; x <= 6.5; x += 0.025) {
      const v = b ** x
      if (v < 9) out.push([x, v])
    }
    return out
  }, [b])
  const yq = b ** st.x
  const xl = flat ? 4 : Math.max(-3.2, Math.min(4, logb(st.b, 5)))
  return (
    <Figure
      no={no}
      title="The logarithm is the exponential, reflected in the line y = x"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setT(1))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label={'\\text{base } \\ca{b}'} value={st.b} min={0.2} max={5} step={0.05} digits={2} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, b: v, x: clampX(v, s.x) }))} />
          {flat ? (
            <div className="hint" style={{ color: 'var(--ca)' }}>
              b = 1: every power of 1 is 1, so the exponential is flat and there is no logarithm base 1.
            </div>
          ) : (
            <>
              <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned} \\cb{${n2(st.b)}^{\\ca{${n2(st.x)}}}} &= ${n2(y)} \\\\ \\iff \\cd{\\log_{${n2(st.b)}} ${n2(y)}} &= \\ca{${n2(st.x)}} \\end{aligned}`, true) }} />
              <Readout
                rows={[
                  [<span className="c-b">exponential</span>, `${n2(st.x)} → ${n2(y)}`],
                  [<span className="c-d">logarithm</span>, `${n2(y)} → ${n2(st.x)}`],
                  [<>Same answer from natural logs <M>{`\\ln ${n2(y)} \\,/\\, \\ln ${n2(st.b)}`}</M></>, n2(Math.log(y) / Math.log(st.b))],
                ]}
              />
              <div className="hint">
                Swapping input and output is a reflection in the line y = x. The blue curve never touches 0, so the green one never reaches x = 0: logs of 0 and negatives do not exist.
              </div>
            </>
          )}
        </>
      }
      foot={
        <>
          <Seg
            value={st.b}
            label="Base presets"
            options={[
              { v: 2, l: '2' },
              { v: +Math.E.toFixed(2), l: 'e' },
              { v: 10, l: '10' },
              { v: 0.5, l: '½' },
            ]}
            onChange={(v) => set((s) => ({ ...s, b: v, x: clampX(v, s.x) }))}
          />
          <button className="btn" onClick={() => setT(0)} disabled={flat}>
            <Icon name="play" size={13} /> Fold across y = x
          </button>
        </>
      }
    >
      <Plot dom={[-3.5, 6.5, -3.5, 6.5]} equal maxH={440} label={`Exponential base ${n2(st.b)} and its logarithm, mirrored in y = x`} xlabel="x" ylabel="y">
        {(s) => (
          <>
            <line x1={s.x(-3.5)} y1={s.y(-3.5)} x2={s.x(6.5)} y2={s.y(6.5)} stroke="var(--ink-4)" strokeDasharray="5 5" />
            <text x={s.x(5.2)} y={s.y(5.6)} textAnchor="end" style={{ font: 'italic 500 13px var(--serif)', fill: 'var(--ink-3)' }}>
              y = x
            </text>
            <path d={fnPath(s, (x) => b ** x, 400)} fill="none" stroke="var(--cb)" strokeWidth={2.4} />
            {!flat && <path d={fnPath(s, (x) => logb(b, x), 600)} fill="none" stroke="var(--cd)" strokeWidth={2.4} strokeOpacity={folding ? 0.15 : 1} />}
            {folding && <path d={pathOf(s, pts.map(([x, v]) => [x + (v - x) * e, v + (x - v) * e]))} fill="none" stroke="var(--ce)" strokeWidth={2.4} />}
            {!flat && !folding && (
              <>
                <line x1={s.x(st.x)} y1={s.y(yq)} x2={s.x(yq)} y2={s.y(st.x)} stroke="var(--ce)" strokeWidth={1.2} strokeDasharray="3 3" />
                <circle cx={s.x(yq)} cy={s.y(st.x)} r={5.5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={2} />
                <text x={s.x(yq) + 9} y={s.y(st.x) + 16} style={{ font: '600 12px var(--mono)', fill: 'var(--cd)' }}>
                  ({n2(y)}, {n2(st.x)})
                </text>
                <text x={s.x(st.x) - 9} y={s.y(yq) - 10} textAnchor="end" style={{ font: '600 12px var(--mono)', fill: 'var(--cb)' }}>
                  ({n2(st.x)}, {n2(y)})
                </text>
              </>
            )}
            <text x={s.x(xl) + (st.b < 1 ? 10 : -10)} y={s.y(b ** xl) + (flat ? -10 : 0)} textAnchor={st.b < 1 ? 'start' : 'end'} style={{ font: 'italic 500 14px var(--serif)', fill: 'var(--cb)' }}>
              y = {n2(st.b)}ˣ
            </text>
            {!flat && !folding && (
              <text x={s.x(6.2)} y={s.y(logb(b, 6.2)) + (st.b > 1 ? 20 : -10)} textAnchor="end" style={{ font: 'italic 500 14px var(--serif)', fill: 'var(--cd)' }}>
                y = log{n2(st.b).split('').map((ch) => SUB[ch] ?? ch).join('')} x
              </text>
            )}
            {!flat && !folding && <Handle s={s} x={st.x} y={yq} color="var(--ca)" label="Point on the exponential" onMove={(x) => set((q) => ({ ...q, x: clampX(q.b, Math.round(x * 10) / 10) }))} />}
          </>
        )}
      </Plot>
    </Figure>
  )
}
const clampX = (b: number, x: number) => Math.max(b < 1 ? Math.max(-3, logb(b, 6.2)) : -3, Math.min(b > 1 ? Math.min(3, logb(b, 6.2)) : 3, x))
const SUB: Record<string, string> = { '0': '₀', '1': '₁', '2': '₂', '3': '₃', '4': '₄', '5': '₅', '6': '₆', '7': '₇', '8': '₈', '9': '₉', '.': '.' }
const easeInOut = (k: number) => (k < 0.5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2)

/* ---------- Figure 3: a log scale straightens exponential growth ---------- */
function LogScaleFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('explog-fig3', { g: 2, log: false })
  const [tm] = useGlide([st.log ? 1 : 0], 0.5, 800)
  const N = 15
  const data = growth(st.g, N)
  const all = data.flatMap((d) => [d.exp, d.lin])
  const yMax = Math.max(...all) * 1.05
  const lo = 10 ** Math.floor(Math.log10(Math.min(...all)))
  const hi = 10 ** Math.ceil(Math.log10(Math.max(...all)))
  const [W, H, L, R, T, B] = [520, 300, 58, 92, 14, 34]
  const X = (x: number) => L + (x / N) * (W - L - R)
  const fy = (v: number) => (1 - tm) * (v / yMax) + tm * ((Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo)))
  const Y = (v: number) => T + (1 - fy(v)) * (H - T - B)
  const path = (k: 'exp' | 'lin') => data.map((d, i) => `${i ? 'L' : 'M'}${X(d.x).toFixed(1)} ${Y(d[k]).toFixed(1)}`).join('')
  const linT = ticks(0, yMax, 5).filter((v) => v > 0)
  const logT = Array.from({ length: Math.round(Math.log10(hi / lo)) + 1 }, (_, i) => lo * 10 ** i)
  const slope = Math.log10(st.g)
  const tl = (v: number) => (v >= 1e4 ? `10${sup(Math.round(Math.log10(v)))}` : v.toLocaleString('en-US'))
  const tlLin = (v: number) => (v >= 1e4 ? `${+(v / 1000).toPrecision(3)}k` : String(v))
  const last = data[N]
  return (
    <Figure
      no={no}
      title="On a log scale, exponential growth is a straight line"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label={'\\text{growth factor } \\ca{g}'} value={st.g} min={1.2} max={3} step={0.05} digits={2} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, g: v }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned} y &= \\cb{\\ca{${n2(st.g)}}^{\\,x}} \\\\ \\log_{10} y &= x \\cdot \\log_{10} \\ca{${n2(st.g)}} = \\cc{${slope.toFixed(3)}}\\,x \\end{aligned}`, true) }} />
          <Readout
            rows={[
              ['Powers of 10 gained per step', slope.toFixed(3)],
              ['Steps to grow ×10', n2(1 / slope)],
              ['Steps to double', n2(Math.log(2) / Math.log(st.g))],
            ]}
          />
          <div className="hint">
            {st.log
              ? 'Equal heights now mean equal ratios. The exponential is a straight line with slope log₁₀ g; the straight-line series bends over and flattens.'
              : 'On ordinary axes the exponential hugs zero for most of the range, then shoots up. Its early values are invisible.'}
          </div>
        </>
      }
      foot={
        <Toggle checked={st.log} onChange={(v) => set((s) => ({ ...s, log: v }))}>
          Log scale on the y-axis
        </Toggle>
      }
    >
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`Exponential and linear growth on a ${st.log ? 'logarithmic' : 'linear'} y-axis`} style={{ display: 'block' }}>
        <rect x={L} y={T} width={W - L - R} height={H - T - B} fill="var(--sheet)" stroke="var(--rule)" />
        {linT.map((v) => (
          <g key={'l' + v} opacity={1 - tm}>
            <line x1={L} x2={W - R} y1={Y(v)} y2={Y(v)} stroke="var(--grid)" />
            <text x={L - 7} y={Y(v) + 4} textAnchor="end" style={{ font: '10.5px var(--mono)', fill: 'var(--ink-3)' }}>
              {tlLin(v)}
            </text>
          </g>
        ))}
        {logT.map((v) => (
          <g key={'g' + v} opacity={tm}>
            <line x1={L} x2={W - R} y1={Y(v)} y2={Y(v)} stroke="var(--grid)" />
            <text x={L - 7} y={Y(v) + 4} textAnchor="end" style={{ font: '10.5px var(--mono)', fill: 'var(--ink-3)' }}>
              {tl(v)}
            </text>
          </g>
        ))}
        {[0, 5, 10, 15].map((x) => (
          <text key={x} x={X(x)} y={H - B + 17} textAnchor="middle" style={{ font: '10.5px var(--mono)', fill: 'var(--ink-3)' }}>
            {x}
          </text>
        ))}
        <text x={W - R} y={H - 4} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
          step x
        </text>
        <path d={path('lin')} fill="none" stroke="var(--ce)" strokeWidth={2} />
        <path d={path('exp')} fill="none" stroke="var(--cb)" strokeWidth={2.2} />
        {data.map((d) => (
          <g key={d.x}>
            <circle cx={X(d.x)} cy={Y(d.lin)} r={2.6} fill="var(--ce)" />
            <circle cx={X(d.x)} cy={Y(d.exp)} r={3} fill="var(--cb)" />
          </g>
        ))}
        <text x={X(N) + 8} y={Y(last.exp) + (last.exp >= last.lin ? -2 : 12)} style={{ font: '600 11.5px var(--mono)', fill: 'var(--cb)' }}>
          ×{n2(st.g)}/step
        </text>
        <text x={X(N) + 8} y={Y(last.lin) + (last.exp >= last.lin ? 12 : -2)} style={{ font: '600 11.5px var(--mono)', fill: 'var(--ce)' }}>
          +2000/step
        </text>
      </svg>
    </Figure>
  )
}

/* ---------- Figure 4: multiplying many probabilities underflows; adding logs does not ---------- */
const NMAX = 800
export function UnderflowFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('explog-fig4', { typ: 0.2, f32: false })
  const [n, setN] = useState(NMAX)
  const [playing, setPlaying] = useState(false)
  const p = useMemo(() => probabilities(st.typ, NMAX), [st.typ])
  const run = useMemo(() => longProduct(p, st.f32), [p, st.f32])
  useLoop(() => (n >= NMAX ? setPlaying(false) : setN(Math.min(NMAX, n + 2))), playing, 60)
  const l10 = run.logSum.map((v) => v / Math.LN10)
  const yMin = Math.min(-60, Math.floor(l10[NMAX] / 50) * 50 - 10)
  const fz = run.firstZero
  const dead = fz > 0 && n >= fz
  const prodLine = run.prod.slice(0, fz > 0 ? fz : NMAX + 1).map((v, i) => [i, Math.log10(v)])
  return (
    <Figure
      no={no}
      title="A product of many probabilities collapses to 0; the sum of their logs does not"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setN(NMAX), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label={'\\text{typical } \\cb{p_i}'} value={st.typ} min={0.02} max={0.9} step={0.01} digits={2} color="var(--cb)" onChange={(v) => set((s) => ({ ...s, typ: v }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\begin{aligned} \\prod_{i=1}^{\\ca{${n}}} \\cb{p_i} &= ${dead ? '0 \\;\\text{(underflow)}' : sciTex(Math.log10(run.prod[n]))} \\\\ \\sum_{i=1}^{\\ca{${n}}} \\ln \\cb{p_i} &= \\cd{${run.logSum[n].toFixed(1)}} \\end{aligned}`,
                true,
              ),
            }}
          />
          <Readout
            rows={[
              ['True product, from the log sum', <M>{n ? sciTex(l10[n]) : '1'}</M>],
              ['Product computed directly', dead ? <b style={{ color: 'var(--neg)' }}>exactly 0</b> : 'still positive'],
              [`Underflows at n =`, fz > 0 ? String(fz) : `beyond ${NMAX}`],
            ]}
          />
          <div className="hint">
            {st.f32
              ? 'GPUs usually compute in 32-bit floats, whose smallest positive number is about 10⁻⁴⁵. The product dies almost immediately.'
              : 'A 64-bit float cannot hold anything below about 10⁻³²⁴. Past that the product is exactly 0, and every model would score the same 0.'}
          </div>
        </>
      }
      foot={
        <>
          <PlayBar
            playing={playing}
            onPlay={(v) => (v && n >= NMAX && setN(0), setPlaying(v))}
            onStep={() => setN(n >= NMAX ? 10 : Math.min(NMAX, n + 10))}
            stepLabel="+10 points"
            onReset={() => (setN(0), setPlaying(false))}
            counter={`n = ${n}`}
          />
          <Toggle checked={st.f32} onChange={(v) => set((s) => ({ ...s, f32: v }))}>
            32-bit floats (GPU)
          </Toggle>
        </>
      }
    >
      <svg viewBox="0 0 520 44" width="100%" role="img" aria-label="The first 104 probabilities, each below 1" style={{ display: 'block', marginBottom: 4 }}>
        {p.slice(0, 104).map((v, i) => (
          <rect key={i} x={38 + i * 4.6} y={36 - v * 32} width={3.2} height={v * 32} fill="var(--cb)" opacity={i < n ? 0.85 : 0.25} />
        ))}
        <line x1={38} x2={516} y1={4} y2={4} stroke="var(--ink-4)" strokeDasharray="2 3" />
        <text x={32} y={8} textAnchor="end" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
          1
        </text>
        <text x={32} y={38} textAnchor="end" style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
          0
        </text>
      </svg>
      <Plot dom={[0, NMAX, yMin, 8]} aspect={1.7} maxH={330} label="Log of the likelihood against the number of data points" xlabel="n data points" ylabel="log₁₀ of the product">
        {(s) => (
          <>
            <path d={pathOf(s, l10.map((v, i) => [i, v]))} fill="none" stroke="var(--cd)" strokeOpacity={0.22} strokeWidth={2} />
            <path d={pathOf(s, l10.slice(0, n + 1).map((v, i) => [i, v]))} fill="none" stroke="var(--cd)" strokeWidth={2.4} />
            <path d={pathOf(s, prodLine.slice(0, n + 1))} fill="none" stroke="var(--ink)" strokeWidth={1.4} strokeDasharray="5 3" />
            {fz > 0 && (
              <g opacity={dead ? 1 : 0.3}>
                <line x1={s.x(fz)} x2={s.x(fz)} y1={s.y(prodLine[fz - 1][1])} y2={s.y(yMin)} stroke="var(--neg)" strokeWidth={2} />
                <circle cx={s.x(fz)} cy={s.y(prodLine[fz - 1][1])} r={4} fill="var(--neg)" />
                <text x={s.x(fz) + 8} y={s.y(prodLine[fz - 1][1]) + (fz > NMAX * 0.7 ? -10 : 4)} textAnchor={fz > NMAX * 0.7 ? 'end' : 'start'} style={{ font: '600 11.5px var(--sans)', fill: 'var(--neg)' }}>
                  product hits exactly 0 here
                </text>
              </g>
            )}
            <line x1={s.x(n)} x2={s.x(n)} y1={s.y(8)} y2={s.y(yMin)} stroke="var(--ca)" strokeOpacity={0.5} />
            <circle cx={s.x(n)} cy={s.y(l10[n])} r={4.5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.5} />
            <text x={s.x(Math.min(n, NMAX * 0.62)) + 8} y={s.y(l10[Math.min(n, Math.round(NMAX * 0.62))]) + 18} style={{ font: '600 11.5px var(--sans)', fill: 'var(--cd)' }}>
              sum of logs: finite
            </text>
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <MirrorFigure />
    <UnderflowFigure />
  </>
)

export default function ExpLog() {
  return (
    <>
      <Question>Why does every ML library work with log-probabilities instead of probabilities, and what exactly is a logarithm?</Question>

      <Section id="intuition" no="§1" title="Intuition: exponents count factors">
        <p>
          An exponent is shorthand for repeated multiplication. <M>{'2^5'}</M> means five 2s multiplied together. The base (2) is what gets multiplied; the exponent (5) counts how many
          times.
        </p>
        <MB>{'2^{\\ca{5}} = \\underbrace{2\\cdot2\\cdot2\\cdot2\\cdot2}_{\\ca{5}\\text{ factors}} = 32'}</MB>
        <p>
          Every rule for exponents comes from counting those factors. A logarithm asks the reverse question: how many factors of 2 make 32? The answer, 5, is written{' '}
          <M>{'\\log_2 32 = 5'}</M>.
        </p>
      </Section>

      <Predict
        prompt={<>Before touching the figure: <M>{'2^3 \\cdot 2^4 = 2^{\\,?}'}</M></>}
        answer={0}
        options={['7', '12', '64']}
        reveal="Count factors: three 2s next to four 2s make seven 2s, so the exponents add. Set a = 3, c = 4 in Figure 1."
      />
      <RulesFigure no="1" />

      <Section id="math" no="§2" title="The mathematics of exponents">
        <p>For a base <M>{'b > 0'}</M> and exponents <M>{'\\ca{a}'}</M> and <M>{'\\cb{c}'}</M>, counting factors gives three rules:</p>
        <MB>{'b^{\\ca{a}}\\cdot b^{\\cb{c}} = b^{\\ca{a}+\\cb{c}} \\qquad \\frac{b^{\\ca{a}}}{b^{\\cb{c}}} = b^{\\ca{a}-\\cb{c}} \\qquad (b^{\\ca{a}})^{\\cb{c}} = b^{\\ca{a}\\cb{c}}'}</MB>
        <p>
          Read them as: multiplying powers adds the counts; dividing cancels factors, so it subtracts; a power of a power multiplies. The quotient rule forces two definitions. With{' '}
          <M>{'a = c'}</M> everything cancels, so <M>{'b^0 = 1'}</M>. With nothing on top, <M>{'b^{-c} = 1/b^{c}'}</M>: a negative exponent means divide.
        </p>
        <p>
          Exponents need not be whole numbers. The power rule says <M>{'(b^{1/2})^2 = b^1 = b'}</M>, so <M>{'b^{1/2}'}</M> is the positive number whose square is <M>b</M>: <M>{'\\sqrt b'}</M>.
          Filling in every real exponent this way gives the smooth curve <M>{'y = b^x'}</M>, the <strong>exponential</strong>. The most important base is{' '}
          <M>{'e \\approx 2.718'}</M>, written <M>{'\\exp(x) = e^x'}</M>.
        </p>
      </Section>

      <Section id="logs" no="§3" title="Logarithms undo exponentials">
        <p>
          For a positive base <M>b</M> other than 1 and a positive <M>y</M>, the logarithm base <M>b</M> answers “what power of <M>b</M> gives <M>y</M>?”:
        </p>
        <MB>{'\\cd{\\log_b y = x} \\quad\\iff\\quad \\cb{b^x = y}'}</MB>
        <p>
          So <M>{'\\log_{10} 1000 = 3'}</M> and <M>{'\\log_2 \\tfrac18 = -3'}</M>. The natural log <M>{'\\ln'}</M> is <M>{'\\log_e'}</M>. Because the log swaps the roles of input and
          output, its graph is the exponential’s graph reflected in the diagonal line <M>{'y = x'}</M>.
        </p>
      </Section>
      <MirrorFigure no="2" />

      <Section id="worked" no="§4" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>Evaluate three expressions by counting factors, then check each in the figures.</p>
          <ol>
            <li>
              <M>{'2^3\\cdot 2^2 = 2^{3+2} = 2^5 = 32'}</M>. Figure 1 at its reset position shows the five blocks.
            </li>
            <li>
              <M>{'10^5 / 10^2 = 10^{5-2} = 1000'}</M>. In Figure 1 choose the quotient rule, base 10, a = 5, c = 2: two pairs cancel.
            </li>
            <li>
              <M>{'\\log_2 4 = 2'}</M>, because <M>{'2^2 = 4'}</M>. In Figure 2 with base 2, drag the red point to x = 2: its green mirror image reads <M>{'(4, 2)'}</M>.
            </li>
          </ol>
        </Worked>
      </Section>

      <Section id="derivation" no="§5" title="Logs turn products into sums">
        <p>The single most useful property of logs follows from the product rule for exponents. Let <M>{'x = b^m'}</M> and <M>{'y = b^n'}</M>, so <M>{'m = \\log_b x'}</M> and <M>{'n = \\log_b y'}</M>:</p>
        <Steps
          rows={[
            ['x\\,y = b^m\\, b^n', 'Write both numbers as powers of b.'],
            ['x\\,y = b^{m+n}', 'Product rule: the counts of factors add.'],
            ['\\log_b(x\\,y) = m + n', 'By definition, the log of b^(m+n) is the exponent m + n.'],
            ['\\log_b(x\\,y) = \\log_b x + \\log_b y', 'Substitute back m = log x and n = log y.'],
            ['\\log \\prod_i p_i = \\sum_i \\log p_i', 'Apply it repeatedly: the log of a long product is the sum of the logs.'],
          ]}
        />
        <Deeper title="Two more rules, and changing base">
          <p>
            The same argument with the quotient and power rules gives <M>{'\\log(x/y) = \\log x - \\log y'}</M> and <M>{'\\log(x^k) = k\\log x'}</M>. To change base, write{' '}
            <M>{'y = b^x'}</M> and take natural logs of both sides: <M>{'\\ln y = x\\ln b'}</M>, so <M>{'\\log_b y = \\ln y / \\ln b'}</M>. The last readout row in Figure 2 checks this.
          </p>
        </Deeper>
      </Section>

      <Section id="scale" no="§6" title="Log scales">
        <p>
          On a log scale, equal vertical distances mean equal <em>ratios</em>: 1 to 10 takes the same space as 10 to 100. Exponential growth multiplies by the same factor{' '}
          <M>{'\\ca{g}'}</M> every step. If the starting value is 1, taking logs gives <M>{'\\log y = x \\log \\ca{g}'}</M>, a straight line (any other starting value just moves the line up or down). The simulated data below shows both kinds of growth.
        </p>
      </Section>
      <LogScaleFigure no="3" />

      <Section id="likelihood" no="§7" title="Why ML adds logs instead of multiplying probabilities">
        <p>
          A model’s <Term t="likelihood">likelihood</Term> on a dataset of independent examples is the product of the probabilities it gives each correct answer, <M>{'\\prod_i \\cb{p_i}'}</M>. Each factor is below
          1, so the product shrinks with every data point. If a typical factor is <M>g</M>, then after <M>n</M> points it is roughly <M>{'g^n'}</M>, which is exponential decay. A computer stores numbers with limited range, and soon the product becomes exactly 0.
        </p>
        <p>
          The log-likelihood <M>{'\\sum_i \\ln \\cb{p_i}'}</M> holds the same information as a manageable negative number. Because <M>{'\\ln'}</M> always increases, the model with the higher
          likelihood also has the higher log-likelihood, so maximizing either picks the same model. Press Play and watch the product fall off the cliff.
        </p>
      </Section>
      <UnderflowFigure no="4" />

      <Section id="ml" no="§8" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Losses are negative log-likelihoods.</strong> Cross-entropy loss is <M>{'-\\frac1n\\sum_i \\ln p_i'}</M>: the average negative log of the probability given to the right
            answer. Minimizing it maximizes the likelihood, safely.
          </p>
          <p>
            <strong>Softmax uses exponentials.</strong> <Term t="softmax">Softmax</Term> turns scores into probabilities with <M>{'e^{z_k}'}</M>. Libraries compute its log with the{' '}
            <Term t="lse">log-sum-exp</Term> trick, for the same overflow and underflow reasons as Figure 4.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Hyperparameters live on log scales.</strong> Learning rates are searched over 0.1, 0.01, 0.001: equal steps in <M>{'\\log_{10}'}</M>. Training curves of loss are often
            plotted with a log axis, for the reason Figure 3 shows.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§9" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Adding exponents in a sum.</strong> <M>{'2^3 + 2^2 = 12'}</M>, not <M>{'2^5'}</M>. The rules only apply to products.
            </>,
            <>
              <strong>Splitting the log of a sum.</strong> <M>{'\\log(x + y)'}</M> has no simple formula. It is the log of a <em>product</em> that splits.
            </>,
            <>
              <strong>Stacked exponents.</strong> <M>{'(2^3)^2 = 2^6 = 64'}</M>, but <M>{'2^{3^2} = 2^9 = 512'}</M>. A tower is evaluated from the top down.
            </>,
            <>
              <strong>Taking the log of 0.</strong> No power of a positive base gives 0, so <M>{'\\log 0'}</M> is undefined (it heads to <M>{'-\\infty'}</M>). This is why a model that gives a
              correct answer probability 0 gets infinite cross-entropy loss.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§10" title="Check your understanding">
        <NumQ id="log2" prompt={<>Compute <M>{'\\log_2 32'}</M>.</>} answer={5} tol={0} hint="How many factors of 2 multiply to 32? Halve 32 until you reach 1 and count the halvings." solution={<M>{'2^5 = 32 \\Rightarrow \\log_2 32 = 5'}</M>} />
        <NumQ
          id="logprod"
          prompt={<>Compute <M>{'\\log_{10}(0.01 \\times 0.001)'}</M>.</>}
          answer={-5}
          tol={0}
          hint="The log of a product is the sum of the logs. What are log₁₀ 0.01 and log₁₀ 0.001?"
          solution={<M>{'\\log_{10} 0.01 + \\log_{10} 0.001 = -2 + (-3) = -5'}</M>}
        />
        <MCQ
          id="rule"
          prompt={<>Simplify <M>{'3^4 \\cdot 3^2'}</M>.</>}
          choices={[
            { t: <M>{'3^6'}</M>, ok: true, why: 'Four factors of 3 next to two more make six: the exponents add.' },
            { t: <M>{'3^8'}</M>, why: 'Multiplying exponents is the rule for a power of a power, (3⁴)², not for a product.' },
            { t: <M>{'9^6'}</M>, why: 'The base stays 3; only the count of factors changes.' },
          ]}
        />
        <MCQ
          id="whylog"
          prompt="Why do ML libraries maximize the log-likelihood rather than the likelihood itself?"
          choices={[
            { t: 'The log gives a different, better model', why: 'ln always increases, so the same parameters maximize both. Nothing about the best model changes.' },
            { t: 'A product of many probabilities underflows to 0', ok: true, why: 'Exactly what Figure 4 shows. Sums are also easier to differentiate than long products.' },
            { t: 'Logs make every probability positive', why: 'Logs of probabilities are negative (or 0). The point is range and stability, not sign.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        With notation, functions, graphs and logs in hand, the foundations are done. In the vectors lesson, data becomes lists of numbers with a length, a direction and a dot product.
      </Callout>
    </>
  )
}
