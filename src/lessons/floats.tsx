import { useState, type ReactNode } from 'react'
import { BF16, F16, F32, type Fmt, allValues, decode, encode, exactDecimal, f32, info, neighbours, roundTo, ulp } from '../math/floats'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider } from '../ui/controls'
import { Callout, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { Handle, Plot, pathOf } from '../ui/Plot'
import { M, MB, tex } from '../ui/Tex'
import { useGlide } from '../ui/motion'

/* Field colours, used in prose, bit strips and equations alike: sign violet (\ce), exponent gold (\cc), mantissa blue (\cb). Your number is red, the stored value green. */
const FC = { s: 'var(--ce)', e: 'var(--cc)', m: 'var(--cb)' }
const fieldOf = (i: number, f: Fmt) => (i === 0 ? 's' : i <= f.e ? 'e' : 'm')

/** Readable number: plain decimals in the comfortable range, otherwise scientific. Unicode minus. */
export function sci(v: number, p = 6) {
  if (Number.isNaN(v)) return 'NaN'
  if (!isFinite(v)) return v > 0 ? '∞' : '−∞'
  if (v === 0) return Object.is(v, -0) ? '−0' : '0'
  const a = Math.abs(v)
  const s = a >= 1e6 || a < 1e-4 ? v.toExponential(p - 1).replace(/\.?0+e/, 'e') : String(+v.toPrecision(p))
  return s.replace('-', '−')
}
/** Shortest decimal that rounds to the same float32. */
function short32(v: number) {
  if (!isFinite(v)) return String(v)
  if (Object.is(v, -0)) return '-0'
  for (let p = 1; p <= 9; p++) {
    const t = Number(v.toPrecision(p))
    if (f32(t) === v) return String(t)
  }
  return String(v)
}
/** Keep the first n significant digits of an exact decimal string, then an ellipsis. */
function trimDigits(s: string, n = 34) {
  let sig = 0
  for (let i = 0; i < s.length; i++) {
    const ch = s[i]
    if (ch < '0' || ch > '9') continue
    if (sig > 0 || ch !== '0') sig++
    if (sig > n) return s.slice(0, i) + '…'
  }
  return s
}
function parse(t: string) {
  const u = t.trim().toLowerCase().replace('−', '-').replace(/,/g, '')
  if (/^[+-]?(inf|infinity|∞)$/.test(u)) return u.startsWith('-') ? -Infinity : Infinity
  if (u === 'nan') return NaN
  if (u === 'pi' || u === 'π') return Math.PI
  return u === '' || !isFinite(Number(u)) ? null : Number(u)
}

function BitCells({ bits, f, x0, y0, cell, onFlip }: { bits: string; f: Fmt; x0: number; y0: number; cell: number; onFlip?: (i: number) => void }) {
  return (
    <g>
      {bits.split('').map((b, i) => {
        const c = FC[fieldOf(i, f)]
        const on = b === '1'
        return (
          <g key={i} onClick={onFlip && (() => onFlip(i))} style={{ cursor: onFlip ? 'pointer' : undefined }} role={onFlip ? 'button' : undefined} aria-label={onFlip ? `Bit ${i}, ${fieldOf(i, f) === 's' ? 'sign' : fieldOf(i, f) === 'e' ? 'exponent' : 'mantissa'}, value ${b}. Click to flip.` : undefined}>
            <rect x={x0 + i * cell + 1} y={y0} width={cell - 2} height={cell * 1.3} rx={3} style={{ fill: `color-mix(in oklab, ${c} ${on ? 78 : 12}%, var(--sheet))`, transition: 'fill 260ms ease-out' }} />
            {cell >= 14 && (
              <text x={x0 + i * cell + cell / 2} y={y0 + cell * 0.88} textAnchor="middle" style={{ font: `500 ${Math.round(cell * 0.6)}px var(--mono)`, fill: on ? 'var(--sheet)' : 'var(--ink-3)', pointerEvents: 'none' }}>
                {b}
              </text>
            )}
          </g>
        )
      })}
    </g>
  )
}

const PRESETS1 = ['0.1', '1', '-2.5', 'pi', '16777217', '1e-40', '3e38', '1e39']

export function FloatFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('floats-fig1', { text: '0.1' })
  const [draft, setDraft] = useState<string | null>(null)
  const px = parse(st.text)
  const x = px ?? 0
  const r = f32(x)
  const enc = encode(r, F32)
  const I = info(F32)
  const flip = (i: number) => {
    const b = enc.bits.split('')
    b[i] = b[i] === '1' ? '0' : '1'
    const v = decode(b.join(''), F32)
    setDraft(null)
    set({ text: Number.isNaN(v) ? 'NaN' : short32(v) })
  }
  const eUnb = enc.kind === 'subnormal' ? I.emin : enc.E - I.bias
  const frac = enc.M / 2 ** 23
  const lead = enc.kind === 'subnormal' ? 0 : 1
  const formula =
    enc.kind === 'normal'
      ? `(-1)^{\\ce{${enc.s}}}\\times 2^{\\cc{${enc.E}} - 127} \\times \\big(1 + \\tfrac{\\cb{${enc.M}}}{2^{23}}\\big) = ${enc.s ? '-' : ''}2^{${eUnb}}\\times ${(1 + frac).toPrecision(9)}`
      : enc.kind === 'subnormal'
        ? `(-1)^{\\ce{${enc.s}}}\\times 2^{-126} \\times \\big(0 + \\tfrac{\\cb{${enc.M}}}{2^{23}}\\big)\\quad\\text{(subnormal: }\\cc{E}=0\\text{, no hidden leading 1)}`
      : enc.kind === 'zero'
        ? '\\text{exponent and mantissa all 0: the value is } \\pm 0'
        : enc.kind === 'infinity'
          ? '\\text{exponent all 1, mantissa 0: } \\pm\\infty'
          : '\\text{exponent all 1, mantissa not 0: NaN (not a number)}'
  const nb = isFinite(x) && Math.abs(x) <= I.max ? neighbours(x, F32) : null
  const err = r - x
  const W = 680
  const cell = 20
  const X0 = (W - 32 * cell) / 2
  return (
    <Figure
      no={no}
      title="A float32, bit by bit (click any bit to flip it)"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setDraft(null))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <label className="hint" htmlFor="float-in">
            Type a number (try 1e-45, inf, 2^24 = 16777216)
          </label>
          <input
            id="float-in"
            className="numin"
            style={{ width: '100%', height: 34, fontSize: 15, borderColor: px === null ? 'var(--neg)' : 'var(--rule)' }}
            value={draft ?? st.text}
            onChange={(e) => {
              setDraft(e.target.value)
              if (parse(e.target.value) !== null) set({ text: e.target.value })
            }}
            onBlur={() => setDraft(null)}
            inputMode="decimal"
          />
          <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
            {PRESETS1.map((p) => (
              <button key={p} className="btn ghost" style={{ padding: '2px 8px' }} onClick={() => (setDraft(null), set({ text: p }))}>
                {p === 'pi' ? 'π' : p}
              </button>
            ))}
          </div>
          <div>
            <div className="hint">Exact value stored</div>
            <div style={{ font: '500 12.5px/1.45 var(--mono)', wordBreak: 'break-all', color: 'var(--cd)' }}>{trimDigits(exactDecimal(r), 60)}</div>
          </div>
          <Readout
            rows={[
              ['You typed (as a double)', sci(x, 10)],
              ['Rounding error', isFinite(err) ? sci(err, 3) : 'overflow'],
              ['Relative error', isFinite(err) && x !== 0 ? sci(Math.abs(err / x), 3) : '…'],
              ['Gap to the next float', isFinite(r) ? sci(ulp(r, F32), 3) : '…'],
              ['Kind', enc.kind],
            ]}
          />
        </>
      }
    >
      <svg viewBox={`0 0 ${W} 250`} width="100%" role="img" aria-label={`float32 bits ${enc.bits}`} style={{ display: 'block', userSelect: 'none' }}>
        {[
          ['s', 0, 1, 'sign'],
          ['e', 1, 8, 'exponent (8 bits)'],
          ['m', 9, 23, 'mantissa, the fraction (23 bits)'],
        ].map(([k, a, n, l]) => (
          <g key={k as string}>
            <path d={`M${X0 + (a as number) * cell + 2} 30 v-6 H${X0 + ((a as number) + (n as number)) * cell - 2} v6`} fill="none" stroke={FC[k as 's']} strokeWidth={1.2} />
            <text x={X0 + ((a as number) + (n as number) / 2) * cell} y={16} textAnchor="middle" style={{ font: '600 12px var(--sans)', fill: FC[k as 's'] }}>
              {k === 's' ? 's' : l}
            </text>
          </g>
        ))}
        <BitCells bits={enc.bits} f={F32} x0={X0} y0={36} cell={cell} onFlip={flip} />
        <g style={{ font: '500 12px var(--mono)' }}>
          <text x={X0 + cell / 2} y={86} textAnchor="middle" fill={FC.s}>
            {enc.s ? '−' : '+'}
          </text>
          <text x={X0 + 5 * cell} y={86} textAnchor="middle" fill={FC.e}>
            E = {enc.E}
          </text>
          <text x={X0 + 5 * cell} y={102} textAnchor="middle" fill={FC.e}>
            {enc.kind === 'normal' ? `2^(${enc.E}−127) = 2^${eUnb}` : enc.E === 0 ? 'all 0: zero/subnormal' : 'all 1: ∞ / NaN'}
          </text>
          <text x={X0 + 20.5 * cell} y={86} textAnchor="middle" fill={FC.m}>
            M = {enc.M}
          </text>
          <text x={X0 + 20.5 * cell} y={102} textAnchor="middle" fill={FC.m}>
            {lead} + M/2²³ = {(lead + frac).toPrecision(9)}
          </text>
        </g>
        {nb && (
          <g>
            <text x={20} y={146} style={{ font: '600 12px var(--sans)', fill: 'var(--ink-2)' }}>
              {nb.lo === nb.hi ? 'Your number is exactly representable.' : 'Your number falls between two floats and is rounded to the nearer one:'}
            </text>
            {nb.lo !== nb.hi && (() => {
              const L = 70
              const R = W - 70
              const pos = (v: number) => L + ((v - nb.lo) / (nb.hi - nb.lo)) * (R - L)
              return (
                <g>
                  <line x1={L} x2={R} y1={196} y2={196} stroke="var(--ink-3)" strokeWidth={1} />
                  {[nb.lo, nb.hi].map((v, i) => (
                    <g key={i}>
                      <line x1={pos(v)} x2={pos(v)} y1={182} y2={210} stroke={v === r ? 'var(--cd)' : 'var(--ink-2)'} strokeWidth={v === r ? 3 : 1.5} />
                      <text x={pos(v)} y={228} textAnchor="middle" style={{ font: '500 11.5px var(--mono)', fill: v === r ? 'var(--cd)' : 'var(--ink-3)' }}>
                        {sci(v, 12)}
                      </text>
                    </g>
                  ))}
                  <line x1={(L + R) / 2} x2={(L + R) / 2} y1={190} y2={202} stroke="var(--ink-4)" strokeDasharray="2 2" />
                  <path d={`M${pos(x)} 192 l-6 -11 h12 Z`} fill="var(--ca)" />
                  <text x={pos(x)} y={174} textAnchor="middle" style={{ font: '500 11.5px var(--mono)', fill: 'var(--ca)' }}>
                    {sci(x, 12)}
                  </text>
                  <text x={(L + R) / 2} y={244} textAnchor="middle" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
                    gap {sci(nb.hi - nb.lo, 4)} (dashed: halfway)
                  </text>
                </g>
              )
            })()}
          </g>
        )}
        {!nb && (
          <text x={20} y={170} style={{ font: '600 12px var(--sans)', fill: 'var(--neg)' }}>
            {Number.isNaN(x) ? 'NaN: the result of undefined operations such as 0/0 or ∞ − ∞.' : `|x| exceeds the largest float32 (${sci(I.max, 5)}), so it overflows to ∞.`}
          </text>
        )}
      </svg>
      <div className="live" style={{ marginTop: 6 }} dangerouslySetInnerHTML={{ __html: tex(formula, true) }} />
    </Figure>
  )
}

/* ---------- Figure 2: the number line of a toy format, linear ⇄ log ---------- */

function LineFigure({ no }: { no?: string }) {
  const [st, set] = usePersistent('floats-fig2', { e: 3, m: 3, log: false, v: 5.3 })
  const toy: Fmt = { name: 'toy', e: st.e, m: st.m }
  const I = info(toy)
  const vals = allValues(toy)
  const lmin = Math.log2(I.minSub)
  const lmax = Math.log2(I.max)
  const pos = (v: number) => (st.log ? (v <= 0 ? 0 : 0.04 + (0.96 * (Math.log2(v) - lmin)) / (lmax - lmin)) : v / I.max)
  const inv = (p: number) => (st.log ? (p <= 0.04 ? I.minSub * (p / 0.04) : 2 ** (lmin + ((p - 0.04) / 0.96) * (lmax - lmin))) : p * I.max)
  const P = useGlide(vals.map(pos), 1e-3, 750)
  const v = Math.min(st.v, I.max)
  const near = roundTo(v, toy)
  const nb = neighbours(Math.min(v, I.max), toy)
  const gap = nb.hi > nb.lo ? nb.hi - nb.lo : ulp(near, toy)
  const pows = vals.filter((q) => q >= I.minNormal && 2 ** Math.round(Math.log2(q)) === q)
  return (
    <Figure
      no={no}
      title="Every number a tiny float format can store, on one line"
      side={
        <>
          <Seg value={st.log ? 'log' : 'lin'} label="Axis scale" options={[{ v: 'lin', l: 'Linear axis' }, { v: 'log', l: 'Log axis' }]} onChange={(k) => set((s) => ({ ...s, log: k === 'log' }))} />
          <Slider label="\text{exponent bits}" value={st.e} min={2} max={4} step={1} digits={0} color="var(--cc)" onChange={(e) => set((s) => ({ ...s, e }))} />
          <Slider label="\text{mantissa bits}" value={st.m} min={1} max={4} step={1} digits={0} color="var(--cb)" onChange={(m) => set((s) => ({ ...s, m }))} />
          <Readout
            rows={[
              ['Numbers ≥ 0 it can store', vals.length],
              [<>Per doubling (binade), <M>{'2^m'}</M></>, 2 ** st.m],
              ['Largest', sci(I.max)],
              ['Smallest positive', sci(I.minSub)],
              [<>Probe <span className="c-a">x</span> rounds to</>, <span className="c-d">{sci(near)}</span>],
              ['Gap there', sci(gap)],
              ['Gap ÷ value', near > 0 ? sci(gap / near, 3) : '…'],
            ]}
          />
          <div className="hint">Drag the red probe. On the linear axis the gap keeps growing; divide it by the value and it stays near {sci(2 ** -st.m, 3)} for every normal number.</div>
        </>
      }
    >
      <Plot dom={[-0.02, 1.02, 0, 1]} aspect={3.2} maxH={260} axes={false} grid={false} label="Representable numbers of a toy float format on a number line">
        {(s) => {
          let last = -1e9
          return (
            <>
              <line x1={s.x(0)} x2={s.x(1)} y1={s.y(0.5)} y2={s.y(0.5)} stroke="var(--ink-4)" />
              {vals.map((q, i) => {
                const big = pows.includes(q)
                const sub = q > 0 && q < I.minNormal
                return <line key={i} x1={s.x(P[i])} x2={s.x(P[i])} y1={s.y(big ? 0.66 : 0.6)} y2={s.y(big ? 0.34 : 0.4)} stroke={sub ? 'var(--ce)' : q === near ? 'var(--cd)' : 'var(--ink-2)'} strokeWidth={q === near ? 2.6 : big ? 1.6 : 1} />
              })}
              {[0, ...pows, I.max].map((q) => {
                const i = vals.indexOf(q)
                const xp = s.x(P[i])
                if (xp - last < 26 && q !== I.max) return null
                last = xp
                return (
                  <text key={'l' + q} x={xp} y={s.y(0.2)} textAnchor="middle" style={{ font: '500 11px var(--mono)', fill: 'var(--ink-3)' }}>
                    {q >= 1 || q === 0 ? q : `1/${1 / q}`}
                  </text>
                )
              })}
              <text x={s.x(0)} y={s.y(0.9)} style={{ font: '500 11.5px var(--sans)', fill: 'var(--ink-3)' }}>
                {st.log ? 'Log axis: every doubling gets equal width, and holds the same count of numbers' : 'Linear axis: dense near 0, sparse near the top'}
              </text>
              <text x={s.x(0)} y={s.y(0.08)} style={{ font: '500 11px var(--sans)', fill: 'var(--ce)' }}>
                violet: subnormals
              </text>
              <Handle s={s} x={pos(v)} y={0.76} r={6} color="var(--ca)" shape="diamond" label="Probe value x" onMove={(xp) => set((q) => ({ ...q, v: inv(Math.max(0.001, Math.min(1, xp))) }))} />
            </>
          )
        }}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 3: float32, float16, bfloat16 ---------- */

const FMTS = [F32, F16, BF16]
function FormatsFigure({ no }: { no?: string }) {
  const [st, set] = usePersistent('floats-fig3', { x: 0.1 })
  const W = 680
  const L0 = -46
  const L1 = 40
  const lx = (l: number) => 20 + ((l - L0) / (L1 - L0)) * (W - 40)
  const lg = Math.log10(Math.abs(st.x))
  return (
    <Figure
      no={no}
      title="Three formats: bits, range and precision"
      side={
        <>
          <Slider label="\log_{10} x" hint="Sets x to 10 raised to this power, so you can make x huge or tiny." value={lg} min={-46} max={40} step={0.01} digits={2} color="var(--ca)" onChange={(k) => set({ x: 10 ** k })} />
          <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
            {[0.1, 1 / 3, 1000.5, 70000, 1e-6, 1e-9, 1e38].map((p) => (
              <button key={p} className="btn ghost" style={{ padding: '2px 8px' }} onClick={() => set({ x: p })}>
                {p === 1 / 3 ? '1/3' : sci(p)}
              </button>
            ))}
          </div>
          <Readout rows={FMTS.map((f) => {
            const v = roundTo(st.x, f)
            const re = Math.abs(v - st.x) / st.x
            return [f.name, <span style={{ color: !isFinite(v) || v === 0 ? 'var(--neg)' : 'var(--cd)' }}>{sci(v, 8)}{isFinite(v) && v !== 0 ? ` (err ${sci(re, 2)})` : v === 0 ? ' underflow' : ' overflow'}</span>] as [string, ReactNode]
          })} />
          <div className="hint">Exponent bits buy range (the bars). Mantissa bits buy precision (the relative error).</div>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} 330`} width="100%" role="img" aria-label="Bit layouts and representable ranges of float32, float16 and bfloat16" style={{ display: 'block' }}>
        {FMTS.map((f, k) => {
          const I = info(f)
          const y = 14 + k * 100
          const bits = encode(roundTo(st.x, f), f).bits
          return (
            <g key={f.name}>
              <text x={20} y={y + 10} style={{ font: '600 13px var(--sans)', fill: 'var(--ink)' }}>
                {f.name}
              </text>
              <text x={W - 20} y={y + 10} textAnchor="end" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
                1 + <tspan fill={FC.e}>{f.e} exponent</tspan> + <tspan fill={FC.m}>{f.m} mantissa</tspan> bits · ≈{I.digits.toFixed(1)} digits
              </text>
              <BitCells bits={bits} f={f} x0={20} y0={y + 18} cell={(W - 40) / 32} />
              <rect x={lx(Math.log10(I.minSub))} y={y + 64} width={lx(Math.log10(I.minNormal)) - lx(Math.log10(I.minSub))} height={10} rx={2} fill={FC.e} fillOpacity={0.25} />
              <rect x={lx(Math.log10(I.minNormal))} y={y + 64} width={lx(Math.log10(I.max)) - lx(Math.log10(I.minNormal))} height={10} rx={2} fill={FC.e} fillOpacity={0.7} />
              <text x={lx(Math.log10(I.max)) + 5} y={y + 73} style={{ font: '500 10.5px var(--mono)', fill: 'var(--ink-3)' }}>
                {sci(I.max, 3)}
              </text>
              <text x={lx(Math.log10(I.minSub)) - 5} y={y + 73} textAnchor="end" style={{ font: '500 10.5px var(--mono)', fill: 'var(--ink-3)' }}>
                {sci(I.minSub, 2)}
              </text>
              <line x1={lx(lg)} x2={lx(lg)} y1={y + 58} y2={y + 80} stroke="var(--ca)" strokeWidth={2} />
              <path d={`M${lx(lg)} ${y + 58} l-4.5 -7 h9 Z`} fill="var(--ca)" />
            </g>
          )
        })}
        {[-40, -30, -20, -10, 0, 10, 20, 30].map((l) => (
          <text key={l} x={lx(l)} y={322} textAnchor="middle" style={{ font: '10px var(--mono)', fill: 'var(--ink-4)' }}>
            1e{l}
          </text>
        ))}
      </svg>
    </Figure>
  )
}

/* ---------- Figure 4: four failures ---------- */

type Bench = 'sum' | 'over' | 'under' | 'cancel'
function BenchFigure({ no }: { no?: string }) {
  const [st, set] = usePersistent('floats-fig4', { view: 'sum' as Bench, a: '0.1', b: '0.2', c: '0.3', k: 18, n: 30, h: -4 })
  const I = info(F32)
  let stage: ReactNode
  let side: ReactNode
  if (st.view === 'sum') {
    const [a, b, c] = [st.a, st.b, st.c].map((t) => parse(t) ?? 0)
    const rows = [
      { name: 'float64 (JavaScript, Python)', sum: a + b, c },
      { name: 'float32 (a GPU tensor)', sum: f32(f32(a) + f32(b)), c: f32(c) },
    ]
    stage = (
      <div style={{ display: 'grid', gap: 14, padding: 8 }}>
        {rows.map((r) => (
          <div key={r.name}>
            <div style={{ font: '600 13px var(--sans)', marginBottom: 4 }}>
              {r.name}: <span className={r.sum === r.c ? 'badge ok' : 'badge warn'}>{r.sum === r.c ? 'a + b == c' : 'a + b != c'}</span>
            </div>
            <div style={{ font: '500 12.5px/1.6 var(--mono)', wordBreak: 'break-all' }}>
              <div>
                <span className="c-a">a + b</span> = {trimDigits(exactDecimal(r.sum), 40)}
              </div>
              <div>
                <span className="c-b">c</span>&nbsp;&nbsp;&nbsp;&nbsp; = {trimDigits(exactDecimal(r.c), 40)}
              </div>
            </div>
          </div>
        ))}
      </div>
    )
    side = (
      <>
        {(['a', 'b', 'c'] as const).map((k) => (
          <label key={k} style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <span className={k === 'c' ? 'c-b' : 'c-a'} style={{ width: 14 }}>
              {k}
            </span>
            <input className="numin" style={{ flex: 1, borderColor: 'var(--rule)' }} value={st[k]} onChange={(e) => set((s) => ({ ...s, [k]: e.target.value }))} aria-label={`Number ${k}`} />
          </label>
        ))}
        <div className="hint">Every value shown is the exact number stored. Neither 0.1 nor 0.2 is stored exactly, so whether the rounded sum lands on the rounded 0.3 is luck: it misses in float64 and happens to hit in float32.</div>
      </>
    )
  } else if (st.view === 'over') {
    const x = 10 ** st.k
    const naive = (x: number) => Math.sqrt(f32(f32(f32(x) * f32(x)) * 2))
    const safe = (x: number) => f32(f32(x) * Math.SQRT2)
    const ks = Array.from({ length: 201 }, (_, i) => i * 0.2)
    stage = (
      <Plot dom={[0, 40, 0, 42]} aspect={2} maxH={320} label="Norm of (x, x) computed naively and with scaling, log scale" xlabel="log₁₀ x" ylabel="log₁₀ ‖(x, x)‖">
        {(s) => (
          <>
            <rect x={s.x(0)} y={s.y(42)} width={s.x(40) - s.x(0)} height={s.y(Math.log10(I.max)) - s.y(42)} fill="var(--neg)" fillOpacity={0.08} />
            <text x={s.x(1)} y={s.y(40)} style={{ font: '500 11px var(--sans)', fill: 'var(--neg)' }}>
              above float32 max: ∞
            </text>
            <path d={pathOf(s, ks.map((k) => [k, Math.log10(safe(10 ** k))]))} fill="none" stroke="var(--cd)" strokeWidth={2} />
            <path d={pathOf(s, ks.map((k) => [k, Math.log10(naive(10 ** k))]))} fill="none" stroke="var(--ca)" strokeWidth={2} strokeDasharray="5 4" />
            <circle cx={s.x(st.k)} cy={s.y(Math.min(41.5, Math.log10(naive(x)) || 41.5))} r={5} fill="var(--ca)" />
          </>
        )}
      </Plot>
    )
    side = (
      <>
        <Slider label="\log_{10} x" hint="Sets x to 10 raised to this power." value={st.k} min={0} max={38} step={0.1} digits={1} color="var(--ca)" onChange={(k) => set((s) => ({ ...s, k }))} />
        <Readout rows={[['x', sci(x, 4)], [<>x² in float32</>, sci(f32(f32(x) * f32(x)), 4)], [<span className="c-a">naive √(x² + x²)</span>, sci(naive(x), 4)], [<span className="c-d">scaled |x|·√2</span>, sci(safe(x), 4)]]} />
        <div className="hint">The answer is about 1.4x, far below the maximum, yet the naive route squares first and overflows once x passes about 1.8e19. Rescaling before squaring avoids it.</div>
      </>
    )
  } else if (st.view === 'under') {
    const prod = (n: number) => {
      let p = 1
      for (let i = 0; i < n; i++) p = f32(p * f32(0.1))
      return p
    }
    const p = prod(st.n)
    stage = (
      <Plot dom={[0, 60, -62, 2]} aspect={2} maxH={320} label="Product of n copies of 0.1 in float32, log scale" xlabel="n (number of factors 0.1)" ylabel="log₁₀ value">
        {(s) => (
          <>
            <rect x={s.x(0)} y={s.y(Math.log10(I.minNormal))} width={s.x(60) - s.x(0)} height={s.y(Math.log10(I.minSub)) - s.y(Math.log10(I.minNormal))} fill="var(--ce)" fillOpacity={0.1} />
            <rect x={s.x(0)} y={s.y(Math.log10(I.minSub))} width={s.x(60) - s.x(0)} height={s.y(-62) - s.y(Math.log10(I.minSub))} fill="var(--neg)" fillOpacity={0.07} />
            <text x={s.x(1)} y={s.y(-40)} style={{ font: '500 11px var(--sans)', fill: 'var(--ce)' }}>
              subnormal zone
            </text>
            <text x={s.x(1)} y={s.y(-58)} style={{ font: '500 11px var(--sans)', fill: 'var(--neg)' }}>
              below the smallest float32: rounds to 0
            </text>
            <path d={pathOf(s, [[0, 0], [60, -60]])} fill="none" stroke="var(--cd)" strokeWidth={1.5} strokeDasharray="5 4" />
            <path d={pathOf(s, Array.from({ length: 61 }, (_, n) => [n, Math.log10(prod(n))]))} fill="none" stroke="var(--ca)" strokeWidth={2} />
            <circle cx={s.x(st.n)} cy={s.y(p > 0 ? Math.log10(p) : -61)} r={5} fill="var(--ca)" />
          </>
        )}
      </Plot>
    )
    side = (
      <>
        <Slider label="n\ \text{(count of factors)}" hint="Multiplies 0.1 by itself n times." value={st.n} min={1} max={60} step={1} digits={0} color="var(--ca)" onChange={(n) => set((s) => ({ ...s, n }))} />
        <Readout rows={[['True product', `1e−${st.n}`], [<span className="c-a">float32 product</span>, sci(p, 4)], [<span className="c-d">Sum of logs, n·ln 0.1</span>, sci(st.n * Math.log(0.1), 5)]]} />
        <div className="hint">Past n = 37 the product drops into the subnormals and loses digits; at n = 46 it is exactly 0, and every later answer is 0. The dashed green line, the sum of logs, never has this problem. That is the next lesson.</div>
      </>
    )
  } else {
    const h = 10 ** st.h
    const r32 = (h: number) => f32(f32(1 + f32(h)) - 1)
    const r64 = (h: number) => 1 + h - 1
    const rel = (v: number, h: number) => Math.max(1e-17, Math.abs(v - h) / h)
    const hs = Array.from({ length: 201 }, (_, i) => -10 + i * 0.05)
    stage = (
      <Plot dom={[-10, 0, -17, 1]} aspect={2} maxH={320} label="Relative error of (1 + h) − 1 in float32 and float64" xlabel="log₁₀ h" ylabel="log₁₀ relative error">
        {(s) => (
          <>
            <path d={pathOf(s, hs.map((k) => [k, Math.log10(rel(r64(10 ** k), 10 ** k))]))} fill="none" stroke="var(--cb)" strokeWidth={1.4} />
            <path d={pathOf(s, hs.map((k) => [k, Math.log10(rel(r32(10 ** k), 10 ** k))]))} fill="none" stroke="var(--ca)" strokeWidth={1.6} />
            <text x={s.x(-9.8)} y={s.y(-1.5)} style={{ font: '500 11px var(--sans)', fill: 'var(--ca)' }}>
              float32
            </text>
            <text x={s.x(-9.8)} y={s.y(-8.5)} style={{ font: '500 11px var(--sans)', fill: 'var(--cb)' }}>
              float64
            </text>
            <line x1={s.x(st.h)} x2={s.x(st.h)} y1={s.y(1)} y2={s.y(-17)} stroke="var(--ink-4)" strokeDasharray="3 3" />
          </>
        )}
      </Plot>
    )
    const v = r32(h)
    side = (
      <>
        <Slider label="\log_{10} h" hint="Sets h to 10 raised to this power. Further left means a smaller h." value={st.h} min={-10} max={0} step={0.05} digits={2} color="var(--ca)" onChange={(k) => set((s) => ({ ...s, h: k }))} />
        <Readout rows={[['h', sci(h, 6)], [<span className="c-a">(1 + h) − 1, float32</span>, sci(v, 6)], [<span className="c-b">(1 + h) − 1, float64</span>, sci(r64(h), 10)], ['Correct digits (float32)', v === 0 ? '0' : Math.max(0, -Math.log10(rel(v, h))).toFixed(1)]]} />
        <div className="hint">Adding 1 rounds h to the grid near 1, whose spacing is 1.2e-7. Subtracting 1 removes the big part exactly and leaves only that rounding error, now huge relative to h.</div>
      </>
    )
  }
  return (
    <Figure no={no} title="Four ways floating point bites" side={side} foot={<Seg value={st.view} label="Experiment" options={[{ v: 'sum' as Bench, l: '0.1 + 0.2' }, { v: 'over' as Bench, l: 'Overflow' }, { v: 'under' as Bench, l: 'Underflow' }, { v: 'cancel' as Bench, l: 'Cancellation' }]} onChange={(view) => set((s) => ({ ...s, view }))} />}>
      {stage}
    </Figure>
  )
}

export const Lab = () => <FloatFigure />

export default function Floats() {
  return (
    <>
      <Question>Why does 0.1 + 0.2 print as 0.30000000000000004, and why can a model’s loss suddenly turn into NaN halfway through training?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A computer stores a real number the way scientists write <M>{'6.02\\times10^{23}'}</M>: a few significant digits and a power. Floating point does it in binary, with a fixed budget of bits:
          one for the <span className="c-e">sign</span>, some for the <span className="c-c">exponent</span> (the power of two), the rest for the <span className="c-b">mantissa</span> (the significant digits).
        </p>
        <p>
          A fixed number of significant digits has two consequences. Most numbers, including 0.1, cannot be stored exactly and get rounded. And the gaps between storable numbers grow with size: near 1
          they are tiny, near a billion they are 64 in float32 (in float64, still only about 0.0000001).
        </p>
      </Section>

      <Predict
        prompt={
          <>
            <M>{'2^{24} = 16{,}777{,}216'}</M>. Type <b>16777217</b> (one more) into Figure 1. What does float32 store?
          </>
        }
        answer={1}
        options={['16777217 exactly', '16777216', 'Infinity']}
        reveal="At this size the gap between float32 numbers is 2, so 16777217 sits exactly halfway and rounds to the neighbour with an even mantissa. Click the last mantissa bit to see the next float up."
      />
      <FloatFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          A float32 has 1 sign bit <M>{'\\ce{s}'}</M>, an 8-bit exponent field <M>{'\\cc{E}'}</M> (an integer 0 to 255) and a 23-bit mantissa field <M>{'\\cb{M}'}</M> (an integer 0 to{' '}
          <M>{'2^{23}-1'}</M>). For ordinary (“normal”) numbers the value is
        </p>
        <MB>{'x = (-1)^{\\ce{s}} \\times 2^{\\,\\cc{E} - 127} \\times \\Big(1 + \\frac{\\cb{M}}{2^{23}}\\Big)'}</MB>
        <p>
          Read it as: sign, times a power of two, times a number between 1 and 2. The 127 (the <em>bias</em>) lets the exponent go negative without a sign of its own. The leading 1 is not stored, which
          buys a free bit. Two exponent values are reserved: <M>{'\\cc{E}=0'}</M> means zero or a <em>subnormal</em> (leading digit 0, for numbers below <M>{'2^{-126}'}</M>), and <M>{'\\cc{E}=255'}</M> means{' '}
          <M>{'\\pm\\infty'}</M> or NaN.
        </p>
        <p>
          Between <M>{'2^e'}</M> and <M>{'2^{e+1}'}</M> (one <em>binade</em>) the mantissa takes <M>{'2^{23}'}</M> evenly spaced values, so the gap there is
        </p>
        <MB>{'\\text{gap} = 2^{\\,e-23}, \\qquad \\varepsilon = 2^{-23} \\approx 1.19\\times10^{-7}'}</MB>
        <p>
          The gap doubles with every binade, but relative to the numbers themselves it stays about <M>\varepsilon</M>, called machine epsilon. That is why float32 is said to carry about 7 significant
          decimal digits. Figure 2 shows this with a toy format small enough to draw every number.
        </p>
        <LineFigure no="2" />
      </Section>

      <Section id="worked" no="§3" title="Worked example: storing 0.1">
        <Worked>
          <ol style={{ marginTop: 0 }}>
            <li>
              Scale into [1, 2): <M>{'0.1 = 1.6 \\times 2^{-4}'}</M>. So <M>{'\\cc{E} = -4 + 127 = 123'}</M>, which is <M>{'\\cc{01111011}'}</M> in binary.
            </li>
            <li>
              The mantissa must encode the 0.6: <M>{'0.6 \\times 2^{23} = 5{,}033{,}164.8'}</M>. It must be an integer, so it rounds to <M>{'\\cb{M} = 5{,}033{,}165'}</M>.
            </li>
            <li>
              Stored value: <M>{'(1 + 5033165/2^{23}) \\times 2^{-4} = 0.100000001490116\\ldots'}</M>
            </li>
            <li>
              Error: about <M>{'1.49\\times10^{-9}'}</M>, a relative error of <M>{'1.49\\times10^{-8}'}</M>, under the bound <M>{'\\varepsilon/2 \\approx 5.96\\times10^{-8}'}</M> derived next.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Reset Figure 1 and read E = 123, M = 5033165 and the exact stored value off the figure.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="How big can the rounding error be?">
        <Steps
          rows={[
            ['2^e \\le |x| < 2^{e+1}', 'Put x in its binade (normal range, no overflow).'],
            ['\\text{gap} = 2^{e-23}', 'The 2²³ mantissa values split the binade, of width 2ᵉ, evenly.'],
            ['|\\operatorname{fl}(x) - x| \\le \\tfrac12\\,2^{e-23} = 2^{e-24}', 'Rounding to the nearest float moves x at most half a gap.'],
            ['\\frac{|\\operatorname{fl}(x) - x|}{|x|} \\le \\frac{2^{e-24}}{2^{e}} = 2^{-24} = \\tfrac{\\varepsilon}{2}', 'Divide by |x|, which is at least 2ᵉ.'],
            ['\\operatorname{fl}(x) = x\\,(1 + \\delta), \\quad |\\delta| \\le \\tfrac{\\varepsilon}{2}', 'The standard model of rounding: every stored number, and every result of +, −, ×, ÷, carries a tiny relative error δ.'],
          ]}
        />
        <p>
          Relative errors that small are harmless on their own. Trouble comes when a later step blows them up. Subtracting two nearly equal numbers is the classic case: if <M>a</M> and <M>b</M> each carry
          an error of size <M>{'\\varepsilon/2'}</M> relative to themselves, then
        </p>
        <MB>{'\\frac{|\\text{error in } a - b|}{|a - b|} \\;\\lesssim\\; \\frac{|a| + |b|}{|a - b|}\\cdot\\frac{\\varepsilon}{2}'}</MB>
        <p>
          In words: the error is amplified by how much the subtraction cancels. With <M>{'a = 1 + 10^{-6}'}</M> and <M>{'b = 1'}</M> the factor is about <M>{'2\\times10^{6}'}</M>, enough to wipe out most
          of float32’s 7 digits. This is catastrophic cancellation, one of the four failures in Figure 4.
        </p>
      </Section>

      <Section id="formats" no="§5" title="Smaller floats for faster training">
        <p>
          Modern accelerators also compute in 16-bit formats, which halve memory and roughly double speed. They split their 16 bits differently. <strong>float16</strong> keeps 10 mantissa bits (about 3
          digits) but only 5 exponent bits, so its largest value is 65504. <strong>bfloat16</strong> (“brain float”) keeps float32’s 8 exponent bits, hence its whole range, and makes do with 7 mantissa
          bits (about 2 digits).
        </p>
        <FormatsFigure no="3" />
        <p>Move the slider past 65504 and float16 overflows while bfloat16 carries on. Try 1/3 and compare the relative errors: about 2e-4 for float16 against 2e-3 for bfloat16.</p>
      </Section>

      <Section id="failures" no="§6" title="Four ways floating point bites">
        <BenchFigure no="4" />
        <p>
          The four experiments share one idea: each step rounds to the grid of Figure 2, and the danger lies in steps that leave the grid (overflow to <M>\infty</M>, underflow to 0) or that magnify
          rounding error (cancellation). Once an <M>\infty</M> appears, <M>{'\\infty - \\infty'}</M> or <M>{'0 \\times \\infty'}</M> produce NaN, and NaN spreads through every later computation.
        </p>
      </Section>

      <Section id="ml" no="§7" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Mixed-precision training.</strong> Matrix multiplies run in bfloat16 or float16, while a float32 copy of the weights accumulates the updates. Tiny updates added to a large weight would
            otherwise be absorbed, exactly like 16777216 + 1.
          </p>
          <p>
            <strong>Loss scaling.</strong> With float16, small gradients underflow to 0. Training multiplies the loss by a large factor (say 1024) before backpropagation and divides the gradients afterwards.
            bfloat16’s wider range makes this unnecessary, which is a main reason to choose it on hardware that supports it, such as TPUs and recent GPUs.
          </p>
          <p style={{ margin: 0 }}>
            <strong>NaN losses.</strong> An exponential of a large logit overflows to <M>\infty</M>, the softmax divides <M>\infty</M> by <M>\infty</M>, and the loss becomes NaN. The log-sum-exp lesson fixes this.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§8" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Testing floats with ==.</strong> Compare with a tolerance: <M>{'|a - b| \\le \\text{tol}\\cdot\\max(|a|, |b|)'}</M>.
            </>,
            <>
              <strong>“7 digits after the decimal point.”</strong> It is 7 <em>significant</em> digits. At 1,000,000 float32 cannot even store 1,000,000.1.
            </>,
            <>
              <strong>Adding small numbers to a huge running total.</strong> Once the total is large, each small addend is below half a gap and vanishes. Sum in higher precision or in pairs.
            </>,
            <>
              <strong>Subtracting nearly equal quantities.</strong> Formulas like <M>{'\\E[x^2] - (\\E[x])^2'}</M> for a variance cancel badly when the mean is large. Subtract the mean first.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§9" title="Check your understanding">
        <NumQ
          id="gap"
          prompt={
            <>
              What is the gap between consecutive float32 numbers in the binade <M>{'[1024, 2048)'}</M>?
            </>
          }
          answer={2 ** -13}
          tol={0.000003}
          hint="1024 = 2¹⁰, and the gap in [2ᵉ, 2ᵉ⁺¹) is 2^(e − 23)."
          solution={<M>{'2^{10-23} = 2^{-13} \\approx 0.000122'}</M>}
        />
        <NumQ
          id="exp"
          prompt={
            <>
              What integer is stored in the 8-bit exponent field <M>{'\\cc{E}'}</M> for the float32 number 8.0?
            </>
          }
          answer={130}
          tol={0}
          hint="8 = 1.0 × 2³. Add the bias."
          solution={<M>{'8 = 1.0\\times2^{3}, \\quad E = 3 + 127 = 130'}</M>}
        />
        <MCQ
          id="absorb"
          prompt="In float32, what is (100000000 + 1) − 100000000?"
          choices={[
            { t: '1', why: 'That is the exact answer, but near 10⁸ the float32 gap is 8, so 10⁸ + 1 rounds back to 10⁸ before the subtraction happens.' },
            { t: '0', ok: true, why: '10⁸ lies in [2²⁶, 2²⁷), where the gap is 2³ = 8. Adding 1 is less than half a gap, so the sum rounds to 10⁸ and the difference is 0.' },
            { t: '8', why: 'The sum would need to round up to the next float, 10⁸ + 8, but 1 is less than half of 8, so it rounds down.' },
          ]}
        />
        <MCQ
          id="bf16"
          prompt="Why is bfloat16 usually preferred over float16 for training large networks?"
          choices={[
            { t: 'It is more precise', why: 'It is less precise: 7 mantissa bits against float16’s 10.' },
            { t: 'It has the exponent range of float32', ok: true, why: 'Training mostly tolerates low precision but not values turning into ∞ or 0. bfloat16 keeps 8 exponent bits, so its range matches float32.' },
            { t: 'It uses fewer bits than float16', why: 'Both use 16 bits. They split them differently between exponent and mantissa.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Softmax and cross-entropy exponentiate logits, which is exactly where overflow and underflow strike. The log-sum-exp trick computes them safely, using nothing but the facts from this lesson.
      </Callout>
    </>
  )
}
