import { Fragment, useState } from 'react'
import { demoVal, fixStack, flatIndex, linearOnLast, matmulShape, matmulVals, numel, shapeStr, traceStack, type Layer, type Shape } from '../math/shapes'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { M, MB, tex } from '../ui/Tex'

const LBL = { font: '11.5px var(--sans)', fill: 'var(--ink-3)' }
const SYM = (c: string) => ({ font: 'italic 600 14px var(--serif)', fill: c })
const ERR = { font: '500 11.5px/1.45 var(--mono)', color: 'var(--neg)', background: 'color-mix(in oklab, var(--neg) 7%, transparent)', borderRadius: 6, padding: '7px 9px', wordBreak: 'break-word' as const }
const tint = (c: string, p: number) => `color-mix(in oklab, ${c} ${p}%, var(--sheet))`
const big = (n: number) => n.toLocaleString('en-US')
const bytes = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : n >= 1e3 ? `${(n / 1e3).toFixed(1)} kB` : `${n} B`)

/* ---------- Figure 1 (signature): the matrix product laid out so the shapes explain themselves ---------- */

const CS = 30
const G = 14
const CX = 236 // top-left corner of the output Y; X grows left from here, W grows up
const CY = 226

export function MatmulFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('shapes-fig1', { B: 3, n: 4, wr: 4, wc: 3, T: false, sel: [1, 2] as number[] })
  const [filled, setFilled] = useState(Infinity)
  const [playing, setPlaying] = useState(false)
  const inner = st.T ? st.wc : st.wr
  const m = st.T ? st.wr : st.wc
  const ok = st.n === inner
  const xv = (i: number, k: number) => demoVal(i, k, 1)
  const ws = (r: number, c: number) => demoVal(r, c, 2)
  const wv = (k: number, j: number) => (st.T ? ws(j, k) : ws(k, j))
  const Y = ok ? matmulVals(xv, wv, st.B, st.n, m) : null
  const total = st.B * m
  const si = Math.min(st.sel[0], st.B - 1)
  const sj = Math.min(st.sel[1], m - 1)
  useLoop(
    () => {
      const f = filled >= total ? 0 : filled
      setFilled(f + 1)
      set((q) => ({ ...q, sel: [Math.floor(f / m), f % m] }))
      if (f + 1 >= total) setPlaying(false)
    },
    playing && ok,
    2.2,
  )
  const [R] = useGlide([G / 2 + st.n * CS], CS * 0.6)
  const [wTop] = useGlide([CY - G - inner * CS], CS * 0.6)
  const xc = (k: number) => CX - G - (st.n - k) * CS + CS / 2
  const ycell = (i: number) => CY + i * CS + CS / 2
  const wy = (k: number) => CY - G - (inner - k) * CS + CS / 2
  const ox = CX - G / 2
  const oy = CY - G / 2
  const pairs = Math.min(st.n, inner)
  const terms = ok ? Array.from({ length: st.n }, (_, k) => `(${xv(si, k)})(${wv(k, sj)})`).join(' + ') : ''
  const wShape: Shape = st.T ? [st.wc, st.wr] : [st.wr, st.wc]
  const r = matmulShape([st.B, st.n], wShape)
  const cell = (x: number, y: number, fill: string, stroke: string, text: string | number, key: string, sw = 1, onClick?: () => void) => (
    <g key={key} onClick={onClick} style={onClick ? { cursor: 'pointer' } : undefined}>
      <rect x={x + 1} y={y + 1} width={CS - 2} height={CS - 2} rx={3} fill={fill} stroke={stroke} strokeWidth={sw} style={{ transition: 'fill 200ms' }} />
      <text x={x + CS / 2} y={y + CS / 2 + 4} textAnchor="middle" style={{ font: '500 11.5px var(--mono)', fill: 'var(--ink)' }}>
        {text}
      </text>
    </g>
  )
  return (
    <Figure
      no={no}
      title="Why inner dimensions must match"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setFilled(Infinity), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`(\\cb{${st.B}}\\times\\underbrace{\\cb{${st.n}})\\cdot(\\ca{${inner}}}_{${ok ? '\\text{match}' : '\\text{mismatch}'}}\\times\\ca{${m}}) ${ok ? `= \\cd{${st.B}\\times${m}}` : '\\;\\text{undefined}'}`, true) }} />
          {ok ? (
            <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\cd{Y_{${si + 1}${sj + 1}}} = \\textstyle\\sum_{k=1}^{${st.n}} \\cb{X_{${si + 1}k}}\\ca{W_{k${sj + 1}}} = ${terms} = \\cd{${Y![si][sj]}}`, true) }} />
          ) : (
            <div style={ERR}>{!r.ok && r.error}</div>
          )}
          <Slider label="\cb{B}\ \text{(rows of } X)" value={st.B} min={1} max={5} step={1} digits={0} color="var(--cb)" onChange={(B) => set((q) => ({ ...q, B }))} />
          <Slider label="\cb{n}\ \text{(columns of } X)" value={st.n} min={1} max={6} step={1} digits={0} color="var(--cb)" onChange={(n) => set((q) => ({ ...q, n }))} />
          <Slider label="\ca{W}\text{ rows}" value={st.wr} min={1} max={6} step={1} digits={0} color="var(--ca)" onChange={(wr) => set((q) => ({ ...q, wr }))} />
          <Slider label="\ca{W}\text{ columns}" value={st.wc} min={1} max={6} step={1} digits={0} color="var(--ca)" onChange={(wc) => set((q) => ({ ...q, wc }))} />
          <Toggle checked={st.T} onChange={(T) => set((q) => ({ ...q, T }))}>
            Transpose W (use <M>{'W^\\top'}</M>)
          </Toggle>
          <div className="hint">{ok ? 'Click any green cell: its row of X and column of W are paired term by term. Each output needs two lists of the same length.' : 'The row of X and the column of W have different lengths, so some entries have no partner (red). The product does not exist.'}</div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(v) => (v && filled >= total && setFilled(0), setPlaying(v))} onReset={() => (setPlaying(false), setFilled(0))} counter={ok ? `${Math.min(filled, total)} / ${total} outputs` : 'no product'} disabled={!ok} />
          <Seg
            value=""
            label="Presets"
            options={[
              { v: 'match', l: 'Matching' },
              { v: 'miss', l: 'Mismatch' },
              { v: 'torch', l: 'Weight stored (out, in)' },
            ]}
            onChange={(p) => set((q) => ({ ...q, ...(p === 'match' ? { B: 3, n: 4, wr: 4, wc: 3, T: false } : p === 'miss' ? { B: 3, n: 5, wr: 4, wc: 3, T: false } : { B: 2, n: 4, wr: 3, wc: 4, T: false }) }))}
          />
        </>
      }
    >
      <svg viewBox="0 0 470 402" width="100%" role="img" aria-label={`Matrix product of a ${st.B} by ${st.n} matrix and a ${inner} by ${m} matrix`} style={{ display: 'block', maxWidth: 560, margin: '0 auto' }}>
        {/* the fold: X's row length swung up onto W's column */}
        <path d={`M${ox - R} ${oy} A ${R} ${R} 0 0 1 ${ox} ${oy - R}`} fill="none" stroke={ok ? 'var(--cd)' : 'var(--ink-4)'} strokeWidth={1.2} strokeDasharray="3 4" />
        {!ok && <line x1={ox} x2={ox} y1={oy - R} y2={wTop} stroke="var(--neg)" strokeWidth={3} strokeLinecap="round" />}
        {!ok && (
          <text x={ox - 8} y={(oy - R + wTop) / 2 + 4} textAnchor="end" style={{ font: '500 11.5px var(--sans)', fill: 'var(--neg)' }}>
            {Math.abs(inner - st.n)} {inner > st.n ? 'too many rows in W' : 'too few rows in W'}
          </text>
        )}
        {Array.from({ length: st.B }, (_, i) =>
          Array.from({ length: st.n }, (_, k) => {
            const hl = i === si
            const orphan = hl && k >= inner
            return cell(CX - G - (st.n - k) * CS, CY + i * CS, tint('var(--cb)', hl ? 32 : 12), orphan ? 'var(--neg)' : 'var(--rule)', xv(i, k), `x${i}${k}`, orphan ? 2 : 1)
          }),
        )}
        {Array.from({ length: inner }, (_, k) =>
          Array.from({ length: m }, (_, j) => {
            const hl = j === sj
            const orphan = hl && k >= st.n
            return cell(CX + j * CS, CY - G - (inner - k) * CS, tint('var(--ca)', hl ? 30 : 10), orphan ? 'var(--neg)' : 'var(--rule)', wv(k, j), `w${k}${j}`, orphan ? 2 : 1)
          }),
        )}
        {ok
          ? Array.from({ length: st.B }, (_, i) =>
              Array.from({ length: m }, (_, j) => {
                const idx = i * m + j
                const done = idx < filled
                const on = i === si && j === sj
                return cell(CX + j * CS, CY + i * CS, done ? tint('var(--cd)', on ? 40 : 18) : 'var(--sheet)', on ? 'var(--cd)' : 'var(--rule)', done ? Y![i][j] : '', `y${i}${j}`, on ? 2 : 1, () => (setPlaying(false), set((q) => ({ ...q, sel: [i, j] }))))
              }),
            )
          : (
            <g>
              <rect x={CX + 1} y={CY + 1} width={m * CS - 2} height={st.B * CS - 2} rx={4} fill="none" stroke="var(--neg)" strokeDasharray="4 4" />
              <text x={CX + (m * CS) / 2} y={CY + (st.B * CS) / 2 + 4} textAnchor="middle" style={{ font: '500 12px var(--sans)', fill: 'var(--neg)' }}>
                undefined
              </text>
            </g>
          )}
        {/* pairing curves for the selected output: k-th entry of the row meets k-th entry of the column */}
        {Array.from({ length: pairs }, (_, k) => (
          <path key={k} d={`M${xc(k)} ${ycell(si)} Q ${CX + sj * CS + CS / 2} ${ycell(si)} ${CX + sj * CS + CS / 2} ${wy(k)}`} fill="none" stroke="var(--ink-3)" strokeOpacity={0.4} strokeWidth={1} style={{ pointerEvents: 'none' }} />
        ))}
        {/* dimension labels on the diagram */}
        <text x={CX - G - (st.n * CS) / 2} y={CY - 8} textAnchor="middle" style={{ ...LBL, fill: 'var(--cb)' }}>
          n = {st.n}
        </text>
        <text x={CX - G - st.n * CS - 8} y={CY + (st.B * CS) / 2 + 4} textAnchor="end" style={{ ...LBL, fill: 'var(--cb)' }}>
          B = {st.B}
        </text>
        <text x={CX + (m * CS) / 2} y={CY - G - inner * CS - 8} textAnchor="middle" style={{ ...LBL, fill: 'var(--ca)' }}>
          m = {m}
        </text>
        <text x={CX - G - 6} y={CY - G - (inner * CS) / 2 + 4} textAnchor="end" style={{ ...LBL, fill: 'var(--ca)' }} opacity={ok ? 1 : 0}>
          n = {inner}
        </text>
        <text x={CX - G - st.n * CS} y={CY + st.B * CS + 20} style={SYM('var(--cb)')}>
          X
        </text>
        <text x={CX + m * CS + 8} y={CY - G - inner * CS + 14} style={SYM('var(--ca)')}>
          W
        </text>
        <text x={CX + m * CS + 8} y={CY + st.B * CS} style={SYM(ok ? 'var(--cd)' : 'var(--neg)')}>
          Y
        </text>
        {ok && (
          <text x={CX + (m * CS) / 2} y={CY + st.B * CS + 20} textAnchor="middle" style={{ ...LBL, fill: 'var(--cd)' }}>
            {st.B} × {m}
          </text>
        )}
      </svg>
    </Figure>
  )
}

/* ---------- Figure 2: a layer-stack builder ---------- */

type Stack = { B: number; dIn: number; layers: Layer[] }
const MNIST: Stack = {
  B: 32,
  dIn: 784,
  layers: [
    { fanIn: 784, fanOut: 128, relu: true },
    { fanIn: 128, fanOut: 64, relu: true },
    { fanIn: 64, fanOut: 10, relu: false },
  ],
}
const STACKS: Record<string, Stack> = {
  'MNIST MLP': MNIST,
  'Broken edit': { ...MNIST, layers: [{ fanIn: 784, fanOut: 256, relu: true }, MNIST.layers[1], MNIST.layers[2]] },
  'Wrong input width': { ...MNIST, dIn: 28, layers: MNIST.layers },
  Wide: { B: 64, dIn: 784, layers: [{ fanIn: 784, fanOut: 1024, relu: true }, { fanIn: 1024, fanOut: 1024, relu: true }, { fanIn: 1024, fanOut: 10, relu: false }] },
}
const LAYER_COLORS = ['var(--ca)', 'var(--cc)', 'var(--ce)', 'var(--cb)', 'var(--cd)']

function IntIn({ v, label, onChange, bad }: { v: number; label: string; onChange: (v: number) => void; bad?: boolean }) {
  const [d, setD] = useState<string | null>(null)
  const put = (x: number) => onChange(Math.max(1, Math.min(4096, Math.round(x))))
  return (
    <input
      className="numin"
      aria-label={label}
      inputMode="numeric"
      value={d ?? String(v)}
      style={{ width: 56, borderColor: bad ? 'var(--neg)' : 'var(--rule)', color: bad ? 'var(--neg)' : undefined, textAlign: 'center' }}
      onChange={(e) => {
        setD(e.target.value)
        const x = parseInt(e.target.value, 10)
        if (isFinite(x) && x > 0) put(x)
      }}
      onBlur={() => setD(null)}
      onKeyDown={(e) => {
        if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return
        e.preventDefault()
        setD(null)
        put(v + (e.key === 'ArrowUp' ? 1 : -1) * (e.shiftKey ? 16 : 1))
      }}
    />
  )
}

function TensorBar({ shape, max, label, color }: { shape: Shape | null; max: number; label: string; color: string }) {
  const w = shape ? Math.max(1.5, (Math.sqrt(shape[1]) / Math.sqrt(max)) * 100) : 30
  return (
    <div style={{ display: 'grid', gridTemplateColumns: '64px 1fr 112px', alignItems: 'center', gap: 10, minHeight: 24 }}>
      <span style={{ fontSize: 12, color: 'var(--ink-3)', textAlign: 'right' }}>{label}</span>
      <div style={{ height: 16 }}>
        <div style={{ width: `${w}%`, height: '100%', borderRadius: 3, background: shape ? tint(color, 55) : 'transparent', border: shape ? `1px solid ${color}` : '1px dashed var(--ink-4)', transition: 'width 420ms cubic-bezier(0.2, 0.7, 0.2, 1)' }} />
      </div>
      <span style={{ font: '500 12.5px var(--mono)', color: shape ? 'var(--ink)' : 'var(--ink-4)' }}>{shape ? shapeStr(shape) : 'never computed'}</span>
    </div>
  )
}

export function BuilderFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent<Stack>('shapes-fig2', MNIST)
  const t = traceStack(st.B, st.dIn, st.layers)
  const max = Math.max(st.dIn, ...st.layers.map((L) => L.fanOut))
  const last = t.rows.length ? t.rows[t.rows.length - 1].outShape : [st.B, st.dIn]
  const setLayer = (i: number, p: Partial<Layer>) => set((q) => ({ ...q, layers: q.layers.map((L, k) => (k === i ? { ...L, ...p } : L)) }))
  const acts = t.rows.reduce((s, r) => s + (r.outShape ? numel(r.outShape) : 0), st.B * st.dIn)
  return (
    <Figure
      no={no}
      title="A network as a stack of shapes"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="B\ \text{(batch size)}" value={st.B} min={1} max={512} log digits={0} color="var(--cb)" onChange={(B) => set((q) => ({ ...q, B: Math.round(B) }))} />
          <Slider label="d_{\text{in}}\ \text{(input features)}" value={st.dIn} min={1} max={4096} log digits={0} color="var(--cb)" onChange={(dIn) => set((q) => ({ ...q, dIn: Math.round(dIn) }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\text{params} = ${st.layers.map((L) => `${L.fanIn}\\cdot${L.fanOut}+${L.fanOut}`).join(' + ') || '0'} = \\cd{${big(t.total)}}`, true) }} />
          <div>
            <div style={{ fontSize: 12, color: 'var(--ink-3)', marginBottom: 5 }}>Where the parameters live</div>
            <div style={{ display: 'flex', height: 14, borderRadius: 3, overflow: 'hidden', border: '1px solid var(--rule)' }}>
              {st.layers.map((_, i) => (
                <div key={i} title={`Layer ${i + 1}: ${big(t.rows[i].params)}`} style={{ width: `${(t.rows[i].params / Math.max(1, t.total)) * 100}%`, background: tint(LAYER_COLORS[i % 5], 60), transition: 'width 420ms cubic-bezier(0.2, 0.7, 0.2, 1)' }} />
              ))}
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '2px 10px', marginTop: 5, fontSize: 11.5, color: 'var(--ink-3)' }}>
              {st.layers.map((_, i) => (
                <span key={i}>
                  <i className="swatch" style={{ background: LAYER_COLORS[i % 5] }} />
                  {`L${i + 1}: ${Math.round((t.rows[i].params / Math.max(1, t.total)) * 100)}%`}
                </span>
              ))}
            </div>
          </div>
          <Readout
            rows={[
              ['Total parameters', big(t.total)],
              ['Parameter memory (float32)', bytes(t.total * 4)],
              ['Output shape', last ? shapeStr(last) : 'error'],
              ['Activations kept for backprop', big(acts)],
            ]}
          />
          <div className="hint">Bar length grows with the square root of the feature count. Change B: every shape changes, the parameter count does not.</div>
        </>
      }
      foot={
        <>
          <Seg value="" label="Presets" options={Object.keys(STACKS).map((v) => ({ v, l: v }))} onChange={(k) => set(STACKS[k])} />
          <button className="btn" onClick={() => set((q) => ({ ...q, layers: [...q.layers, { fanIn: q.layers.length ? q.layers[q.layers.length - 1].fanOut : q.dIn, fanOut: 32, relu: true }] }))} disabled={st.layers.length >= 6}>
            <Icon name="plus" size={13} /> Add layer
          </button>
          <button className="btn" onClick={() => set((q) => ({ ...q, layers: fixStack(q.dIn, q.layers) }))} disabled={t.firstError < 0}>
            <Icon name="check" size={13} /> Fix every shape
          </button>
        </>
      }
    >
      <div style={{ display: 'grid', gap: 6, padding: '6px 4px' }}>
        <TensorBar shape={[st.B, st.dIn]} max={max} label="input x" color="var(--cb)" />
        {st.layers.map((L, i) => {
          const r = t.rows[i]
          const incoming = r.inShape[1]
          return (
            <Fragment key={i}>
              <div
                style={{
                  marginLeft: 74,
                  border: `1px solid ${r.error ? 'var(--neg)' : 'var(--rule)'}`,
                  borderLeft: `3px solid ${r.error ? 'var(--neg)' : LAYER_COLORS[i % 5]}`,
                  background: r.error ? 'color-mix(in oklab, var(--neg) 5%, var(--sheet))' : 'var(--sheet)',
                  borderRadius: 7,
                  padding: '7px 10px',
                  display: 'flex',
                  gap: 8,
                  alignItems: 'center',
                  flexWrap: 'wrap',
                  opacity: r.reached ? 1 : 0.45,
                  transition: 'opacity 300ms',
                }}
              >
                <span style={{ font: '500 12.5px var(--mono)' }}>Linear(</span>
                <IntIn v={L.fanIn} label={`Layer ${i + 1} input features`} bad={!!r.error} onChange={(fanIn) => setLayer(i, { fanIn })} />
                <span style={{ font: '500 12.5px var(--mono)' }}>,</span>
                <IntIn v={L.fanOut} label={`Layer ${i + 1} output features`} onChange={(fanOut) => setLayer(i, { fanOut })} />
                <span style={{ font: '500 12.5px var(--mono)' }}>)</span>
                <Toggle checked={L.relu} onChange={(relu) => setLayer(i, { relu })}>
                  ReLU
                </Toggle>
                <span style={{ marginLeft: 'auto', font: '12px var(--mono)', color: 'var(--ink-3)' }}>
                  W {L.fanIn}×{L.fanOut} + b {L.fanOut} = {big(r.params)}
                </span>
                <button className="btn ghost" aria-label={`Remove layer ${i + 1}`} onClick={() => set((q) => ({ ...q, layers: q.layers.filter((_, k) => k !== i) }))}>
                  <Icon name="trash" size={13} />
                </button>
                {r.error && (
                  <div style={{ width: '100%', display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                    <div style={{ ...ERR, flex: 1, minWidth: 220 }}>{r.error}</div>
                    <button className="btn" onClick={() => setLayer(i, { fanIn: incoming })}>
                      Set input to {incoming}
                    </button>
                  </div>
                )}
              </div>
              <TensorBar shape={r.outShape} max={max} label={r.outShape ? (L.relu ? 'after ReLU' : 'output') : ''} color={i === st.layers.length - 1 ? 'var(--cd)' : LAYER_COLORS[i % 5]} />
            </Fragment>
          )
        })}
      </div>
    </Figure>
  )
}

/* ---------- Figure 3: sequences and images ---------- */

const CH = ['var(--ca)', 'var(--cd)', 'var(--cb)']

export function TensorFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('shapes-fig3', { mode: 'seq' as 'seq' | 'img', B: 3, T: 6, d: 4, m: 3, sel: 2, C: 3, H: 4, W: 4, flat: false })
  const [k] = useGlide([st.flat && st.mode === 'img' ? 1 : 0], 0.5, 1100)
  const c = 18
  const seq: Shape = [st.B, st.T, st.d]
  const img: Shape = [st.B, st.C, st.H, st.W]
  const lin = linearOnLast(seq, st.d, st.m)
  const shape = st.mode === 'seq' ? seq : img
  const sel = Math.min(st.sel, st.T - 1)
  const n = st.C * st.H * st.W
  const fs = Math.min(16, 560 / n)
  const card = (x: number, y: number, rows: number, cols: number, color: string, key: string, hl?: number) => (
    <g key={key}>
      {Array.from({ length: rows }, (_, i) =>
        Array.from({ length: cols }, (_, j) => (
          <rect
            key={`${i}-${j}`}
            x={x + j * c + 0.75}
            y={y + i * c + 0.75}
            width={c - 1.5}
            height={c - 1.5}
            rx={2}
            fill={tint(color, i === hl ? 48 : 10 + 6 * (demoVal(i, j, 3) + 2))}
            stroke={i === hl ? color : 'var(--rule)'}
            style={{ cursor: 'pointer' }}
            onClick={() => set((q) => ({ ...q, sel: i }))}
          />
        )),
      )}
    </g>
  )
  const ghosts = (x: number, y: number, w: number, h: number, count: number, key: string) =>
    Array.from({ length: count - 1 }, (_, b) => count - 1 - b).map((b) => <rect key={key + b} x={x + b * 9} y={y - b * 9} width={w} height={h} rx={3} fill="var(--sheet)" stroke="var(--ink-4)" />)
  return (
    <Figure
      no={no}
      title="Sequences and images: more axes, same rules"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.mode} label="Tensor kind" options={[{ v: 'seq', l: 'Sequence (B, T, d)' }, { v: 'img', l: 'Image (B, C, H, W)' }]} onChange={(mode) => set((q) => ({ ...q, mode }))} />
          <Slider label="B\ \text{(batch)}" value={st.B} min={1} max={4} step={1} digits={0} color="var(--cb)" onChange={(B) => set((q) => ({ ...q, B }))} />
          {st.mode === 'seq' ? (
            <>
              <Slider label="T\ \text{(tokens)}" value={st.T} min={2} max={8} step={1} digits={0} color="var(--cb)" onChange={(T) => set((q) => ({ ...q, T }))} />
              <Slider label="d\ \text{(features per token)}" value={st.d} min={2} max={8} step={1} digits={0} color="var(--cb)" onChange={(d) => set((q) => ({ ...q, d }))} />
              <Slider label="m\ \text{(layer outputs)}" value={st.m} min={2} max={8} step={1} digits={0} color="var(--ca)" onChange={(m) => set((q) => ({ ...q, m }))} />
              <div className="live" dangerouslySetInnerHTML={{ __html: tex(`(\\cb{${st.B}},\\cb{${st.T}},\\cb{${st.d}})\\cdot(\\ca{${st.d}}\\times\\ca{${st.m}}) = \\cd{${lin.ok ? shapeStr(lin.shape) : ''}}`, true) }} />
              <div className="hint">Click a token row. The layer maps each token’s {st.d} numbers to {st.m} numbers with the same W; B and T pass straight through.</div>
            </>
          ) : (
            <>
              <Slider label="C\ \text{(channels)}" value={st.C} min={1} max={3} step={1} digits={0} color="var(--cb)" onChange={(C) => set((q) => ({ ...q, C }))} />
              <Slider label="H\ \text{(height)}" value={st.H} min={2} max={5} step={1} digits={0} color="var(--cb)" onChange={(H) => set((q) => ({ ...q, H }))} />
              <Slider label="W\ \text{(width)}" value={st.W} min={2} max={5} step={1} digits={0} color="var(--cb)" onChange={(W) => set((q) => ({ ...q, W }))} />
              <div className="live" dangerouslySetInnerHTML={{ __html: tex(`(\\cb{${st.B}},\\cb{${st.C}},\\cb{${st.H}},\\cb{${st.W}}) \\xrightarrow{\\text{flatten}} \\cd{(${st.B},\\ ${n})}`, true) }} />
              <div className="hint">A dense layer wants one row of numbers per example. Flatten unrolls channel 0 row by row, then channel 1, and so on: entry (c, h, w) lands at position c·H·W + h·W + w.</div>
            </>
          )}
          <Readout
            rows={[
              ['Shape', shapeStr(shape)],
              ['Numbers in the tensor', big(numel(shape))],
              ['Real example', st.mode === 'seq' ? '(8, 1024, 768): 6.3 M' : '(32, 3, 224, 224): 4.8 M'],
            ]}
          />
        </>
      }
      foot={
        st.mode === 'img' ? (
          <button className="btn primary" onClick={() => set((q) => ({ ...q, flat: !q.flat }))}>
            <Icon name={st.flat ? 'reset' : 'play'} size={13} /> {st.flat ? 'Fold back to (C, H, W)' : 'Flatten to C·H·W'}
          </button>
        ) : (
          <span className="hint">Real language models: B ≈ 8 to 512, T ≈ 1k to 100k tokens, d ≈ 768 to 8k.</span>
        )
      }
    >
      <svg viewBox="0 0 640 300" width="100%" role="img" aria-label={st.mode === 'seq' ? 'A batch of token sequences and a dense layer applied to each token' : 'An image tensor with channels, and its flattened version'} style={{ display: 'block' }}>
        {st.mode === 'seq' ? (
          <>
            {ghosts(70, 100, st.d * c, st.T * c, st.B, 'gi')}
            {card(70, 100, st.T, st.d, 'var(--cb)', 'in', sel)}
            <text x={70 + (st.d * c) / 2} y={92 - (st.B - 1) * 9} textAnchor="middle" style={{ ...LBL, fill: 'var(--cb)' }}>
              d = {st.d} features
            </text>
            <text x={62} y={100 + (st.T * c) / 2 + 4} textAnchor="end" style={{ ...LBL, fill: 'var(--cb)' }}>
              T = {st.T} tokens
            </text>
            <text x={70 + st.d * c + (st.B - 1) * 9 + 4} y={100 - (st.B - 1) * 9 - 4} style={LBL}>
              {st.B > 1 ? `B = ${st.B} sequences` : 'B = 1'}
            </text>
            <line x1={70 + st.d * c + (st.B - 1) * 9 + 18} x2={360} y1={100 + sel * c + c / 2} y2={100 + sel * c + c / 2} stroke="var(--ink-3)" markerEnd="url(#shp-arr)" style={{ transition: 'all 300ms' }} />
            <text x={(70 + st.d * c + (st.B - 1) * 9 + 18 + 360) / 2} y={100 + sel * c - 6} textAnchor="middle" style={{ ...LBL, fill: 'var(--ca)' }}>
              × W ({st.d}×{st.m})
            </text>
            {ghosts(380, 100, st.m * c, st.T * c, st.B, 'go')}
            {card(380, 100, st.T, st.m, 'var(--cd)', 'out', sel)}
            <text x={380 + (st.m * c) / 2} y={92 - (st.B - 1) * 9} textAnchor="middle" style={{ ...LBL, fill: 'var(--cd)' }}>
              m = {st.m}
            </text>
            <text x={380} y={100 + st.T * c + 22} style={{ ...LBL, fill: 'var(--cd)' }}>
              {lin.ok && shapeStr(lin.shape)}
            </text>
            <text x={70} y={100 + st.T * c + 22} style={{ ...LBL, fill: 'var(--cb)' }}>
              {shapeStr(seq)}
            </text>
          </>
        ) : (
          <>
            {Array.from({ length: st.C }, (_, ci) => st.C - 1 - ci).map((ci) =>
              Array.from({ length: st.H }, (_, h) =>
                Array.from({ length: st.W }, (_, w) => {
                  const idx = flatIndex(ci, h, w, st.H, st.W)
                  const x0 = 90 + ci * 22 + w * c
                  const y0 = 120 - ci * 22 + h * c
                  const x1 = 320 - (n * fs) / 2 + idx * fs
                  const y1 = 150
                  const size = c + (fs - c) * k
                  return (
                    <rect
                      key={`${ci}-${h}-${w}`}
                      x={x0 + (x1 - x0) * k + 0.6}
                      y={y0 + (y1 - y0) * k + 0.6}
                      width={Math.max(1, size - 1.2)}
                      height={Math.max(1, size - 1.2)}
                      rx={2}
                      fill={tint(CH[ci], 22 + 12 * (demoVal(h, w, ci) + 2))}
                      stroke={CH[ci]}
                      strokeWidth={0.6}
                    />
                  )
                }),
              ),
            )}
            <g opacity={1 - k} style={{ pointerEvents: 'none' }}>
              <text x={90 + (st.W * c) / 2} y={120 + st.H * c + 22} textAnchor="middle" style={{ ...LBL, fill: 'var(--cb)' }}>
                W = {st.W}
              </text>
              <text x={82} y={120 + (st.H * c) / 2 + 4} textAnchor="end" style={{ ...LBL, fill: 'var(--cb)' }}>
                H = {st.H}
              </text>
              <text x={90 + st.W * c + (st.C - 1) * 22 + 10} y={120 - (st.C - 1) * 22 + 10} style={LBL}>
                C = {st.C} channel{st.C > 1 ? 's' : ''}
              </text>
              <text x={420} y={120} style={LBL}>
                {st.B > 1 ? `one of B = ${st.B} images` : 'B = 1 image'}
              </text>
              {Array.from({ length: st.B }, (_, b) => (
                <rect key={b} x={420 + b * 22} y={130} width={16} height={16} rx={3} fill={b === 0 ? tint('var(--cb)', 40) : 'var(--sheet)'} stroke="var(--ink-4)" />
              ))}
            </g>
            <g opacity={k} style={{ pointerEvents: 'none' }}>
              {Array.from({ length: st.C }, (_, ci) => {
                const a = 320 - (n * fs) / 2 + ci * st.H * st.W * fs
                const b = a + st.H * st.W * fs
                return (
                  <g key={ci}>
                    <path d={`M${a + 1} 140 v-6 H${b - 1} v6`} fill="none" stroke={CH[ci]} />
                    <text x={(a + b) / 2} y={126} textAnchor="middle" style={{ ...LBL, fill: CH[ci] }}>
                      channel {ci}
                    </text>
                  </g>
                )
              })}
              <text x={320} y={150 + fs + 26} textAnchor="middle" style={{ ...LBL, fill: 'var(--cd)' }}>
                one row of C·H·W = {n} numbers per image: shape ({st.B}, {n}), ready for Linear({n}, m)
              </text>
            </g>
          </>
        )}
        <defs>
          <marker id="shp-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0L10 5L0 10z" fill="var(--ink-3)" />
          </marker>
        </defs>
      </svg>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <MatmulFigure />
    <BuilderFigure />
  </>
)

export default function Shapes() {
  return (
    <>
      <Question>A network is a chain of matrix products. Before running anything, how can you know the shape of every tensor, how many parameters the model has, and whether the pieces even fit?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A <Term t="tensor">tensor</Term> is a grid of numbers, and its <em>shape</em> lists how long each axis is. In a dense network the data is a table of shape <M>{'(\\cb{B}, \\cb{n})'}</M>: one
          row per example, one column per feature. <M>{'\\cb{B}'}</M> is the batch size, the number of examples processed together.
        </p>
        <p>
          A dense layer multiplies that table by a weight <Term t="matrix">matrix</Term> <M>{'\\ca{W}'}</M> of shape <M>{'(\\ca{n}, \\ca{m})'}</M>. Every row of <M>n</M> numbers becomes a row
          of <M>m</M> numbers. The batch rides along untouched; the <M>n</M> disappears; the <M>m</M> appears. The one rule: the left matrix’s columns must equal the right matrix’s rows.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            <M>{'\\cb{X}'}</M> has shape <M>{'(32, 784)'}</M> and <M>{'\\ca{W}'}</M> has shape <M>{'(784, 128)'}</M>. What is the shape of <M>{'XW'}</M>?
          </>
        }
        answer={0}
        options={['(32, 128)', '(784, 784)', '(32, 784)', 'It is an error']}
        reveal="The two 784s meet and cancel; 32 and 128 survive. Figure 1 is the same thing at toy size, (3 × 4)·(4 × 3)."
      />
      <MatmulFigure no="1" />
      <p>
        The figure is laid out so the shapes explain themselves. <M>{'\\cd{Y}'}</M> takes its height from <M>{'\\cb{X}'}</M> and its width from <M>{'\\ca{W}'}</M>. The dashed arc swings the
        length of an <M>X</M> row up onto a <M>W</M> column: when the lengths agree it lands exactly on <M>W</M>’s top edge. Press Play to watch every output get computed as one pairing.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>The shape rule, then the rule for each entry:</p>
        <MB>{'(\\cb{B}\\times\\cb{n})\\cdot(\\ca{n}\\times\\ca{m}) = \\cd{B\\times m}'}</MB>
        <p>
          In words: a <M>B</M>-by-<M>n</M> matrix times an <M>n</M>-by-<M>m</M> matrix gives a <M>B</M>-by-<M>m</M> matrix. The inner pair must be equal; the outer pair is the answer.
        </p>
        <MB>{'\\cd{Y_{ij}} = \\sum_{k=1}^{n} \\cb{X_{ik}}\\,\\ca{W_{kj}}'}</MB>
        <p>
          In words: the entry in row <M>i</M>, column <M>j</M> of <M>Y</M> is the <Term t="dot">dot product</Term> of row <M>i</M> of <M>X</M> with column <M>j</M> of <M>W</M>. The single
          index <M>k</M> walks along both at once, which is exactly why they need the same length <M>n</M>.
        </p>
        <p>
          A full dense layer also adds a bias vector <M>{'\\mathbf b'}</M> of shape <M>{'(m,)'}</M> to every row, <M>{'Y = XW + \\mathbf b'}</M>. Its <Term t="parameter">parameters</Term> are
          the <M>{'n\\cdot m'}</M> weights plus the <M>m</M> biases:
        </p>
        <MB>{'\\#\\text{params} = n\\,m + m'}</MB>
      </Section>

      <Section id="worked" no="§3" title="Worked example: an MNIST classifier">
        <Worked>
          <p style={{ margin: 0 }}>
            MNIST images are 28 × 28 = 784 pixels. Feed a batch of 32 through <code>Linear(784, 128)</code>, ReLU, <code>Linear(128, 64)</code>, ReLU, <code>Linear(64, 10)</code>.
          </p>
          <ol>
            <li>
              Input <M>{'(32, 784)'}</M>. Layer 1: <M>{'(32\\times784)\\cdot(784\\times128) \\to (32, 128)'}</M>. Parameters <M>{'784\\cdot128 + 128 = 100{,}480'}</M>.
            </li>
            <li>
              ReLU acts on each number separately, so the shape stays <M>{'(32, 128)'}</M>. No parameters.
            </li>
            <li>
              Layer 2: <M>{'(32, 128) \\to (32, 64)'}</M>. Parameters <M>{'128\\cdot64 + 64 = 8{,}256'}</M>.
            </li>
            <li>
              Layer 3: <M>{'(32, 64) \\to (32, 10)'}</M>, one score per digit. Parameters <M>{'64\\cdot10 + 10 = 650'}</M>.
            </li>
            <li>
              Total <M>{'100{,}480 + 8{,}256 + 650 = 109{,}386'}</M>. The first layer holds 92% of them, because it touches all 784 pixels.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Figure 2 starts on this network. Check each number, then try the other presets.</p>
        </Worked>
      </Section>
      <BuilderFigure no="2" />
      <p>
        The <em>Broken edit</em> preset is the most common shape bug there is. Someone widened layer 1 to 256 outputs but left layer 2 expecting 128 inputs. The error message names both matrices:{' '}
        <code>(32x256 and 128x64)</code> means a <M>{'32\\times256'}</M> table met a <M>{'128\\times64'}</M> weight matrix, and 256 is not 128. Everything after the failure is never computed.
      </p>

      <Section id="why" no="§4" title="Where the shape rule comes from">
        <Steps
          rows={[
            ['Y_{ij} = \\textstyle\\sum_{k} X_{ik}\\,W_{kj}', 'Definition of the matrix product: entry (i, j) is row i of X dotted with column j of W.'],
            ['i \\in \\{1,\\dots,B\\}', 'i picks a row of X, and X has B rows, so Y has B rows.'],
            ['j \\in \\{1,\\dots,m\\}', 'j picks a column of W, and W has m columns, so Y has m columns.'],
            ['k \\in \\{1,\\dots,n\\} \\text{ for both } X_{ik} \\text{ and } W_{kj}', 'k runs along a row of X (length n) and down a column of W at the same time, so W must have exactly n rows.'],
            ['\\#\\text{params}(W) = n\\cdot m', 'W is a grid with n rows and m columns. The bias adds m more.'],
          ]}
        />
        <Deeper title="Cost of a layer, and PyTorch’s transposed weight">
          <p>
            Each of the <M>{'B\\cdot m'}</M> outputs needs <M>n</M> multiplications and about <M>n</M> additions, so one dense layer costs about <M>{'2Bnm'}</M> floating-point operations. For
            MNIST layer 1 that is <M>{'2\\cdot32\\cdot784\\cdot128 \\approx 6.4'}</M> million.
          </p>
          <p>
            PyTorch stores <code>nn.Linear(784, 128).weight</code> with shape <M>{'(128, 784)'}</M>, that is (out, in), and computes <M>{'XW^\\top + \\mathbf b'}</M>. Load the{' '}
            <em>Weight stored (out, in)</em> preset in Figure 1: the product fails until you transpose.
          </p>
        </Deeper>
      </Section>

      <Section id="nd" no="§5" title="Sequences and images">
        <p>
          Real data often has more axes. Text arrives as <M>{'(\\cb{B}, \\cb{T}, \\cb{d})'}</M>: <M>B</M> sequences, <M>T</M> tokens each, <M>d</M> numbers describing each token. Images arrive as{' '}
          <M>{'(\\cb{B}, \\cb{C}, \\cb{H}, \\cb{W})'}</M>: <M>B</M> images, <M>C</M> colour channels, <M>H</M> rows and <M>W</M> columns of pixels. (Here <M>W</M> is a width, not a weight.)
        </p>
        <p>
          A dense layer always acts on the <em>last</em> axis. On a sequence it maps <M>{'(B, T, d) \\to (B, T, m)'}</M>, applying the same weights to every token. On an image the last axis is
          the width, which is rarely what you want, so you first flatten each image into one row of <M>{'C\\cdot H\\cdot W'}</M> numbers.
        </p>
      </Section>
      <TensorFigure no="3" />

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Transformers</strong> keep a <M>{'(B, T, d_{\\text{model}})'}</M> tensor from start to finish. Every projection is a dense layer on the last axis; GPT-2 small uses{' '}
            <M>{'d_{\\text{model}} = 768'}</M>.
          </p>
          <p>
            <strong>Model sizes</strong> such as “124 million parameters” are sums of <M>{'n\\,m + m'}</M> terms like the ones in Figure 2, plus embedding tables and a few small normalization vectors.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Convolutional networks</strong> use <M>{'(B, C, H, W)'}</M> in PyTorch and <M>{'(B, H, W, C)'}</M> in TensorFlow. Mixing the two conventions is a classic silent bug.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Editing one layer’s width and not the next.</strong> <code>Linear(a, b)</code> must be followed by <code>Linear(b, …)</code>. The error names the mismatched pair.
            </>,
            <>
              <strong>Forgetting to flatten.</strong> A <M>{'(32, 1, 28, 28)'}</M> batch into <code>Linear(784, 128)</code> fails with <code>(896x28 and 784x128)</code>: PyTorch treated the last
              axis, 28, as the features.
            </>,
            <>
              <strong>Expecting batch size to change the model.</strong> <M>B</M> changes every activation shape but no weight shape. The same model runs on 1 example or 512.
            </>,
            <>
              <strong>Mixing up axis order.</strong> <M>{'(B, T, d)'}</M> and <M>{'(T, B, d)'}</M> have the same numbers of elements, so a mix-up may run without errors and silently learn nothing.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ id="params" prompt={<>How many parameters does <code>Linear(256, 64)</code> have, including biases?</>} answer={16448} tol={0} hint="Weights n·m, plus one bias per output." solution={<M>{'256\\cdot64 + 64 = 16{,}384 + 64 = 16{,}448'}</M>} />
        <NumQ
          id="numel"
          prompt={
            <>
              How many numbers are in an image batch of shape <M>{'(16, 3, 32, 32)'}</M>?
            </>
          }
          answer={49152}
          tol={0}
          hint="Multiply all four sizes."
          solution={<M>{'16\\cdot3\\cdot32\\cdot32 = 16\\cdot3072 = 49{,}152'}</M>}
        />
        <MCQ
          id="seq"
          prompt={
            <>
              A batch of shape <M>{'(8, 100, 512)'}</M> goes through <code>Linear(512, 2048)</code>. What comes out?
            </>
          }
          choices={[
            { t: <M>{'(8, 100, 2048)'}</M>, ok: true, why: 'The layer acts on the last axis only: 512 becomes 2048, and the batch and token axes pass through.' },
            { t: <M>{'(8, 2048)'}</M>, why: 'Nothing removes the token axis. Each of the 100 tokens gets its own 2048 outputs.' },
            { t: <M>{'(2048, 100, 512)'}</M>, why: 'The output size replaces the last axis, not the first.' },
            { t: 'An error, because the input is 3D', why: 'Dense layers accept any number of leading axes and treat them all like batch axes.' },
          ]}
        />
        <MCQ
          id="batch"
          prompt="You raise the batch size from 32 to 64 in the MNIST network. What happens to the parameter count?"
          choices={[
            { t: 'It doubles', why: 'Parameters are the shapes of W and b, which never mention B.' },
            { t: 'It stays 109,386', ok: true, why: 'Weights have shape (n, m) and biases (m,). B only changes the activation shapes, which double.' },
            { t: 'It halves', why: 'Nothing about the weights depends on how many examples you feed at once.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        We quietly added a bias of shape <M>{'(m,)'}</M> to a table of shape <M>{'(B, m)'}</M>. Those shapes differ, yet the addition works. The rule that allows it is broadcasting, and it has
        traps of its own.
      </Callout>
    </>
  )
}
