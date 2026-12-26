import { Fragment, useMemo, useState, type CSSProperties } from 'react'
import { attention } from '../math/attention'
import type { Mat } from '../math/linalg'
import { entropy, softmax } from '../math/ml'
import { mulberry32, randn } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, Toggle } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, fnPath, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const TOK = ['the', 'cat', 'sat', 'down']
const X0: Mat = [[-1.4, -0.6], [1.2, 0.4], [0.6, 1.5], [-0.4, 1.2]]
const I2: Mat = [[1, 0], [0, 1]]
const PRESETS: Record<string, { Wq: Mat; Wk: Mat; Wv: Mat }> = {
  Identity: { Wq: I2, Wk: I2, Wv: I2 },
  'Rotate keys': { Wq: I2, Wk: [[0, 1], [-1, 0]], Wv: I2 },
  'Attend to similar': { Wq: [[2, 0], [0, 2]], Wk: [[2, 0], [0, 2]], Wv: I2 },
}
const HATCH = 'repeating-linear-gradient(135deg, var(--rule) 0 1.5px, transparent 1.5px 5px)'
const SM: CSSProperties = { height: 16, color: 'var(--ink-3)', font: '10.5px var(--sans)' }
/** Compact cell text: always 5 characters or fewer. */
const cf = (v: number) => {
  if (!Number.isFinite(v)) return v > 0 ? '∞' : '−∞'
  const s = Math.abs(v) >= 99.5 ? v.toFixed(0) : Math.abs(v) >= 9.995 ? v.toFixed(1) : v.toFixed(2)
  return (/^-0(\.0+)?$/.test(s) ? s.slice(1) : s).replace('-', '−')
}

type MV = { A: Mat; label: string; c: string; rows?: string[]; cols?: string[]; hr?: number[]; hc?: number[]; cell?: number[]; dim?: boolean; prob?: boolean; mask?: boolean; tab?: boolean; onCell?: (i: number, j: number) => void; onPick?: (i: number) => void }
/** A small matrix drawn as heat-coloured cells. Signed values: hue for positive, grey for negative. */
function MatView({ A, label, c, rows, cols, hr = [], hc = [], cell, dim, prob, mask, tab, onCell, onPick }: MV) {
  const mx = prob ? 1 : Math.max(1e-9, ...A.flat().filter(Number.isFinite).map(Math.abs))
  return (
    <div>
      <div style={{ fontSize: 13, marginBottom: 4, whiteSpace: 'nowrap' }}>
        <M>{label}</M> <span style={{ font: '10.5px var(--mono)', color: 'var(--ink-3)' }}>{A.length}×{A[0].length}</span>
      </div>
      <div className="matrix-grid" style={{ gridTemplateColumns: `${rows ? 'auto ' : ''}repeat(${A[0].length}, 40px)${prob ? ' 34px' : ''}` }}>
        {cols && (
          <>
            {rows && <span style={SM} />}
            {cols.map((t) => <span key={t} style={SM}>{t}</span>)}
            {prob && <span style={SM}>Σ</span>}
          </>
        )}
        {A.map((r, i) => (
          <Fragment key={i}>
            {rows && <span style={{ ...SM, height: 30, paddingRight: 4, justifyItems: 'end' }}>{rows[i]}</span>}
            {r.map((v, j) => {
              const off = (mask && j > i) || !Number.isFinite(v)
              const t = Math.min(1, Math.abs(v) / mx)
              const leave = onCell && (() => onCell(-1, -1))
              return (
                <span
                  key={j}
                  tabIndex={tab ? 0 : undefined}
                  aria-label={tab ? `Weight of ${TOK[i]} on ${TOK[j]}: ${cf(v)}` : undefined}
                  onMouseEnter={onCell && (() => onCell(i, j))}
                  onFocus={onCell && (() => onCell(i, j))}
                  onMouseLeave={leave}
                  onBlur={leave}
                  onClick={onPick && (() => onPick(i))}
                  style={{
                    background: off ? HATCH : `color-mix(in oklab, ${v < 0 ? 'var(--ink-3)' : c} ${Math.round(6 + t * 50)}%, var(--sheet))`,
                    color: off ? 'var(--ink-3)' : 'var(--ink)',
                    opacity: dim && !(hr.includes(i) || hc.includes(j)) ? 0.28 : 1,
                    boxShadow: cell && cell[0] === i && cell[1] === j ? 'inset 0 0 0 2px var(--ink)' : undefined,
                    cursor: onCell ? 'pointer' : undefined,
                    transition: 'opacity 120ms',
                  }}
                >
                  {off && Number.isFinite(v) ? '0' : cf(v)}
                </span>
              )
            })}
            {prob && <span style={{ ...SM, height: 30, color: 'var(--cd)', fontFamily: 'var(--mono)' }}>{cf(r.reduce((a, b) => a + b, 0))}</span>}
          </Fragment>
        ))}
      </div>
    </div>
  )
}

function NumIn({ v, label, onChange }: { v: number; label: string; onChange: (v: number) => void }) {
  const [d, setD] = useState<string | null>(null)
  const put = (x: number) => onChange(Math.max(-5, Math.min(5, +x.toFixed(2))))
  return (
    <input
      className="numin"
      style={{ width: 52, borderColor: 'var(--rule)' }}
      aria-label={label}
      inputMode="decimal"
      value={d ?? v.toFixed(2)}
      onChange={(e) => {
        setD(e.target.value)
        const x = parseFloat(e.target.value.replace('−', '-'))
        if (isFinite(x)) put(x)
      }}
      onBlur={() => setD(null)}
      onKeyDown={(e) => {
        if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return
        e.preventDefault()
        setD(null)
        put(v + (e.key === 'ArrowUp' ? 0.1 : -0.1))
      }}
    />
  )
}

const WEdit = ({ name, c, W, onChange }: { name: string; c: string; W: Mat; onChange: (W: Mat) => void }) => (
  <div>
    <div style={{ fontSize: 13, marginBottom: 4 }}>
      <M>{`\\${c}{W_${name}}`}</M>
    </div>
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 52px)', gap: 3 }}>
      {[0, 1].flatMap((i) => [0, 1].map((j) => <NumIn key={`${i}${j}`} v={W[i][j]} label={`W_${name} row ${i + 1} column ${j + 1}`} onChange={(x) => onChange(W.map((r, a) => r.map((y, b) => (a === i && b === j ? x : y))))} />))}
    </div>
  </div>
)

export function AttentionFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('attention', { X: X0, Wq: I2, Wk: I2, Wv: I2, causal: false, scale: true, q: 2, seed: 1 })
  const [hov, setHov] = useState<number[] | null>(null)
  const r = attention(st.X, st.Wq, st.Wk, st.Wv, { causal: st.causal, scale: st.scale })
  const qi = hov ? hov[0] : st.q
  const [ci, cj] = hov ?? [qi, r.weights[qi].indexOf(Math.max(...r.weights[qi]))]
  const dim = hov !== null
  const onCell = (i: number, j: number) => setHov(i < 0 ? null : [i, j])
  const onPick = (q: number) => set((s) => ({ ...s, q }))
  // The line of arithmetic for the active cell (i, j).
  const f = (v: number) => fmt(v, 2)
  const nm = (k: number) => `\\text{${TOK[k]}}`
  const ij = `${nm(ci)},${nm(cj)}`
  const prod = `(\\ca{${f(r.Q[ci][0])}})(\\cb{${f(r.K[cj][0])}}) + (\\ca{${f(r.Q[ci][1])}})(\\cb{${f(r.K[cj][1])}})`
  const qk = `\\ca{\\mathbf q_{${nm(ci)}}}\\cdot\\cb{\\mathbf k_{${nm(cj)}}}`
  const sLine =
    st.causal && cj > ci
      ? `s_{${ij}} &= -\\infty \\quad\\text{(${TOK[cj]} comes after ${TOK[ci]})}`
      : st.scale
        ? `s_{${ij}} &= \\frac{${qk}}{\\sqrt{d_k}} = \\frac{${prod}}{\\sqrt{${r.dk}}} = \\frac{${f(r.raw[ci][cj])}}{${f(Math.sqrt(r.dk))}} = ${f(r.scores[ci][cj])}`
        : `s_{${ij}} &= ${qk} = ${prod} = ${f(r.scores[ci][cj])}`
  const ex = r.scores[ci].map(Math.exp)
  const Z = ex.reduce((a, b) => a + b, 0)
  const mid = isFinite(Z) ? `\\frac{${fmt(ex[cj], 3)}}{${fmt(Z, 3)}} = ` : ''
  const aLine = `a_{${ij}} &= \\frac{e^{s_{${ij}}}}{\\sum_m e^{s_{${nm(ci)},m}}} = ${mid}\\mathbf{${fmt(r.weights[ci][cj], 3)}}`
  const xq = st.X[qi]
  const random = () => {
    const g = mulberry32(st.seed + 1)
    const W = () => [0, 1].map(() => [0, 1].map(() => +randn(g).toFixed(1)))
    set((s) => ({ ...s, seed: s.seed + 1, Wq: W(), Wk: W(), Wv: W() }))
  }
  const row: CSSProperties = { display: 'flex', flexWrap: 'wrap', gap: '14px 12px', alignItems: 'flex-end', marginTop: 14 }
  return (
    <Figure
      no={no}
      title="Self-attention on a four-word sentence"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setHov(null))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      foot={
        <>
          <span>Query</span>
          <Seg value={st.q} label="Query token" options={TOK.map((t, i) => ({ v: i, l: t }))} onChange={onPick} />
          <Toggle checked={st.causal} onChange={(causal) => set((s) => ({ ...s, causal }))}>
            Causal mask
          </Toggle>
          <Toggle checked={st.scale} onChange={(scale) => set((s) => ({ ...s, scale }))}>
            Scale by 1/√dₖ
          </Toggle>
          <Seg value="" label="Presets" options={Object.keys(PRESETS).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, ...PRESETS[k] }))} />
          <button className="btn ghost" onClick={random}>
            <Icon name="shuffle" size={13} /> Random W
          </button>
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16 }}>
        <div style={{ flex: '1 1 270px', maxWidth: 330, minWidth: 0 }}>
          <Plot dom={[-2.5, 2.5, -2.5, 2.5]} equal maxH={310} label="Token embeddings with attention arrows from the query token" xlabel="x₁" ylabel="x₂">
            {(s) => (
              <>
                {st.X.map((xj, j) => {
                  const w = r.weights[qi][j]
                  if (j === qi) return <circle key={j} cx={s.x(xj[0])} cy={s.y(xj[1])} r={13} fill="none" stroke="var(--ce)" strokeWidth={0.5 + 7 * w} opacity={0.3 + 0.7 * w} />
                  const dx = xj[0] - xq[0]
                  const dy = xj[1] - xq[1]
                  const L = Math.hypot(dx, dy) || 1
                  const sh = Math.min(0.3, L / 3)
                  return w < 1e-3 ? null : (
                    <g key={j} opacity={0.3 + 0.7 * w}>
                      <Arrow s={s} from={xq} to={[xj[0] - (dx / L) * sh, xj[1] - (dy / L) * sh]} color="var(--ce)" width={0.8 + 8 * w} head={8 + 5 * w} />
                    </g>
                  )
                })}
                {r.V.map((v, j) => (
                  <path key={j} d={`M${s.x(v[0])} ${s.y(v[1]) - 5}l5 5l-5 5l-5 -5z`} fill="var(--sheet)" stroke="var(--cc)" strokeWidth={1.5} />
                ))}
                <Arrow s={s} from={[0, 0]} to={r.out[qi]} color="var(--cd)" width={2.6} />
                <text x={s.x(r.out[qi][0]) + 8} y={s.y(r.out[qi][1]) + 14} style={{ font: '600 12px var(--sans)', fill: 'var(--cd)' }}>
                  out
                </text>
                {st.X.map((x, i) => (
                  <g key={i}>
                    <Handle s={s} x={x[0]} y={x[1]} r={6} color={i === qi ? 'var(--ca)' : 'var(--ink-2)'} label={`Token ${TOK[i]}`} onMove={(a, b) => set((o) => ({ ...o, X: o.X.map((p, k) => (k === i ? [+a.toFixed(2), +b.toFixed(2)] : p)) }))} />
                    <text x={s.x(x[0]) + 10} y={s.y(x[1]) - 9} style={{ font: '600 12.5px var(--sans)', fill: i === qi ? 'var(--ca)' : 'var(--ink-2)' }}>
                      {TOK[i]}
                    </text>
                  </g>
                ))}
              </>
            )}
          </Plot>
        </div>
        <div style={{ flex: '1 1 250px', minWidth: 0, display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12 }}>
            <WEdit name="Q" c="ca" W={st.Wq} onChange={(Wq) => set((s) => ({ ...s, Wq }))} />
            <WEdit name="K" c="cb" W={st.Wk} onChange={(Wk) => set((s) => ({ ...s, Wk }))} />
            <WEdit name="V" c="cc" W={st.Wv} onChange={(Wv) => set((s) => ({ ...s, Wv }))} />
          </div>
          <div className="hint">
            Drag a word. Violet arrows run from the <span className="c-a">query</span> to every key, thicker for larger weight. The <span className="c-d">green arrow</span> is its output: a weighted
            average of the <span className="c-c">gold value points</span>, so it always lands inside their hull. Hover or tab through <M>A</M> to see any cell worked out; click to make that row the query.
          </div>
        </div>
      </div>
      <div className="live" style={{ marginTop: 12 }} dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}${sLine}\\\\ ${aLine}\\end{aligned}`, true) }} />
      <div style={{ overflowX: 'auto', paddingBottom: 4 }}>
        <div style={row}>
          <MatView A={st.X} label="X" c="var(--ink-3)" rows={TOK} hr={[ci, cj]} dim={dim} />
          <MatView A={r.Q} label="\ca{Q}=XW_Q" c="var(--ca)" hr={[ci]} dim={dim} />
          <MatView A={r.K} label="\cb{K}=XW_K" c="var(--cb)" hr={[cj]} dim={dim} />
          <MatView A={r.V} label="\cc{V}=XW_V" c="var(--cc)" hr={[cj]} dim={dim} />
        </div>
        <div style={row}>
          <MatView A={r.raw} label="\ca{Q}\cb{K}^\top" c="var(--ce)" cols={TOK} hr={[ci]} hc={[cj]} cell={[ci, cj]} dim={dim} onCell={onCell} />
          <MatView A={r.scores} label={`S=${st.scale ? 'QK^\\top/\\sqrt{d_k}' : 'QK^\\top'}${st.causal ? '+M' : ''}`} c="var(--ce)" cols={TOK} hr={[ci]} hc={[cj]} cell={[ci, cj]} dim={dim} onCell={onCell} />
          <MatView A={r.weights} label="A=\text{softmax}(S)" c="var(--ce)" rows={TOK} cols={TOK} prob mask={st.causal} tab hr={[ci]} hc={[cj]} cell={[ci, cj]} dim={dim} onCell={onCell} onPick={onPick} />
          <MatView A={r.out} label="\cd{\text{out}}=A\cc{V}" c="var(--cd)" hr={[ci]} dim={dim} />
        </div>
      </div>
    </Figure>
  )
}

const NK = 8
const DS = [2, 4, 8, 16, 32, 64, 128, 256, 512]
/** One random query against NK random keys, `trials` times, all components N(0, 1). */
function simulate(d: number, trials = 160, seed = 11) {
  const g = mulberry32(seed)
  let s1 = 0
  let s2 = 0
  let hr = 0
  let hs = 0
  let ex = { raw: [] as number[], sc: [] as number[] }
  for (let t = 0; t < trials; t++) {
    const q = Array.from({ length: d }, () => randn(g))
    const z = Array.from({ length: NK }, () => q.reduce((a, qm) => a + qm * randn(g), 0))
    for (const v of z) (s1 += v), (s2 += v * v)
    const pr = softmax(z)
    const ps = softmax(z.map((v) => v / Math.sqrt(d)))
    hr += entropy(pr)
    hs += entropy(ps)
    if (t === 0) ex = { raw: pr, sc: ps }
  }
  const n = trials * NK
  return { d, sd: Math.sqrt(s2 / n - (s1 / n) ** 2), hr: hr / trials, hs: hs / trials, ex }
}

export function ScaleFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('attention-scale', { d: 64 })
  const curve = useMemo(() => DS.map((d) => simulate(d)), [])
  const cur = useMemo(() => simulate(st.d), [st.d])
  const lx = Math.log2(st.d)
  const cap: CSSProperties = { font: '500 12px var(--sans)', color: 'var(--ink-2)', margin: '2px 0 4px 38px' }
  const marker = (s: { x: (v: number) => number; y: (v: number) => number }, top: number) => <line x1={s.x(lx)} x2={s.x(lx)} y1={s.y(0)} y2={s.y(top)} stroke="var(--ce)" strokeDasharray="3 3" />
  const bars = [
    { l: 'unscaled', p: cur.ex.raw, c: 'var(--ca)' },
    { l: 'scaled by 1/√d', p: cur.ex.sc, c: 'var(--cd)' },
  ]
  return (
    <Figure
      no={no}
      title="Why divide by √d: dot products grow with dimension"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="d\ \text{(vector dimension)}" value={st.d} min={2} max={512} log digits={0} color="var(--ce)" onChange={(d) => set({ d: Math.round(d) })} />
          <Readout
            rows={[
              [<M>{'\\text{std of }\\mathbf q\\cdot\\mathbf k'}</M>, fmt(cur.sd)],
              [<>Scale factor <M>{'\\sqrt d'}</M></>, fmt(Math.sqrt(st.d))],
              [<M>{'\\text{std of }\\mathbf q\\cdot\\mathbf k/\\sqrt d'}</M>, fmt(cur.sd / Math.sqrt(st.d))],
              [<Key c="ca">{'H\\text{ unscaled}'}</Key>, `${fmt(cur.hr)} bits`],
              [<Key c="cd">{'H\\text{ scaled}'}</Key>, `${fmt(cur.hs)} bits`],
              ['Uniform over 8 keys', '3.00 bits'],
            ]}
          />
          <svg viewBox="0 0 240 116" width="100%" role="img" aria-label="Softmax weights over 8 keys for one random query, unscaled and scaled">
            {bars.map((b, g) => (
              <g key={b.l} transform={`translate(0 ${g * 58})`}>
                <text x={0} y={10} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
                  one query, {b.l}
                </text>
                {b.p.map((w, k) => (
                  <rect key={k} x={k * 30 + 3} y={52 - 36 * w} width={24} height={Math.max(0.8, 36 * w)} fill={b.c} rx={2} />
                ))}
                <line x1={0} x2={240} y1={52.5} y2={52.5} stroke="var(--rule)" />
              </g>
            ))}
          </svg>
          <div className="hint">H is the softmax entropy: 3 bits means attention spread evenly over 8 keys, 0 bits means all of it on one key.</div>
        </>
      }
    >
      <div style={cap}>Spread of q·k against log₂ d (1 means d = 2, 9 means d = 512)</div>
      <Plot dom={[0.5, 10.3, 0, 25]} aspect={2.3} maxH={190} label="Standard deviation of q·k against log2 of the dimension" xlabel="log₂ d" ylabel="std">
        {(s) => (
          <>
            <path d={fnPath(s, (x) => Math.sqrt(2 ** x))} fill="none" stroke="var(--ink-3)" strokeDasharray="4 4" />
            {marker(s, 25)}
            {curve.map((c) => (
              <g key={c.d}>
                <circle cx={s.x(Math.log2(c.d))} cy={s.y(c.sd)} r={4} fill="var(--ca)" />
                <circle cx={s.x(Math.log2(c.d))} cy={s.y(c.sd / Math.sqrt(c.d))} r={4} fill="var(--cd)" />
              </g>
            ))}
          </>
        )}
      </Plot>
      <div style={{ ...cap, marginTop: 10 }}>Softmax entropy over 8 keys, in bits</div>
      <Plot dom={[0.5, 10.3, 0, 3.3]} aspect={2.3} maxH={190} label="Average softmax entropy against log2 of the dimension" xlabel="log₂ d" ylabel="bits">
        {(s) => (
          <>
            <line x1={s.x(0.5)} x2={s.x(10.3)} y1={s.y(3)} y2={s.y(3)} stroke="var(--ink-3)" strokeDasharray="4 4" />
            {marker(s, 3.3)}
            {[
              { k: 'hr' as const, c: 'var(--ca)' },
              { k: 'hs' as const, c: 'var(--cd)' },
            ].map(({ k, c }) => (
              <g key={k}>
                <path d={pathOf(s, curve.map((p) => [Math.log2(p.d), p[k]]))} fill="none" stroke={c} strokeWidth={2} />
                {curve.map((p) => <circle key={p.d} cx={s.x(Math.log2(p.d))} cy={s.y(p[k])} r={3.5} fill={c} />)}
              </g>
            ))}
          </>
        )}
      </Plot>
      <div className="hint" style={{ margin: '8px 0 0 38px' }}>
        <Key c="ca">{'\\text{unscaled}'}</Key> &nbsp; <Key c="cd">{'\\text{scaled by }1/\\sqrt d'}</Key> &nbsp; dashed: <M>{'\\sqrt d'}</M> (top), the 3-bit maximum (bottom).
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <AttentionFigure />
    <ScaleFigure />
  </>
)

export default function Attention() {
  return (
    <>
      <Question>In “the cat sat down”, how does the word “sat” decide which other words matter for understanding it, using nothing but arithmetic?</Question>
      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A dictionary lookup takes a query, finds the key that matches it exactly, and returns that key’s value. Attention is a soft version of the same idea. Every token produces three
          vectors: a <Term t="query">query</Term> (what am I looking for?), a key (what do I offer?) and a value (what I hand over if chosen).
        </p>
        <p>
          Each query is compared with every key by a <Term t="dot">dot product</Term>, so aligned vectors score high. A <Term t="softmax">softmax</Term> turns one token’s scores into weights that
          are positive and sum to 1. The token’s output is the weighted average of all the values. Nothing is picked outright: every token gets some share, and the shares are worked out afresh for each input from learned matrices.
        </p>
      </Section>
      <Predict
        prompt="Turn on the causal mask, which stops each word from looking at later words. What will the first row of A (the query “the”) become?"
        answer={1}
        options={['Four equal weights of 0.25', 'A single 1 on “the” itself', 'All zeros']}
        reveal="“the” may only look at positions up to its own, which is just itself. Softmax over a single finite score returns 1, whatever the score is."
      />
      <AttentionFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Let <M>n</M> be the number of tokens (4 above) and <M>{'d_{\\text{model}}'}</M> the length of each token’s embedding (2 above, hundreds or thousands in real models). Stack the embeddings
          as rows of <M>{'X \\in \\R^{n\\times d_{\\text{model}}}'}</M>. Three learned matrices <M>{'W_Q, W_K \\in \\R^{d_{\\text{model}}\\times d_k}'}</M> and{' '}
          <M>{'W_V \\in \\R^{d_{\\text{model}}\\times d_v}'}</M> project every token at once:
        </p>
        <MB>{'\\ca{Q} = XW_Q \\in \\R^{n\\times d_k}, \\qquad \\cb{K} = XW_K \\in \\R^{n\\times d_k}, \\qquad \\cc{V} = XW_V \\in \\R^{n\\times d_v}'}</MB>
        <p>
          Row <M>i</M> of <M>Q</M> is token <M>i</M>’s query <M>{'\\ca{\\mathbf q_i}'}</M>; likewise <M>{'\\cb{\\mathbf k_j}'}</M> and <M>{'\\cc{\\mathbf v_j}'}</M>. The whole operation is one line:
        </p>
        <MB>{'\\underbrace{\\cd{\\text{out}}}_{n\\times d_v} = \\underbrace{\\text{softmax}\\!\\left(\\frac{\\ca{Q}\\cb{K}^\\top}{\\sqrt{d_k}}\\right)}_{A,\\;n\\times n}\\,\\underbrace{\\cc{V}}_{n\\times d_v}'}</MB>
        <p>
          Entry by entry: the score <M>{'s_{ij} = \\ca{\\mathbf q_i}\\cdot\\cb{\\mathbf k_j}/\\sqrt{d_k}'}</M> says how well token <M>i</M>’s question matches token <M>j</M>’s offer. The softmax
          runs along each row, <M>{'a_{ij} = e^{s_{ij}} / \\sum_{m=1}^{n} e^{s_{im}}'}</M>, so every row of <M>A</M> sums to 1 (the Σ column in the figure). Row <M>i</M> of the output is{' '}
          <M>{'\\cd{\\text{out}_i} = \\sum_j a_{ij}\\,\\cc{\\mathbf v_j}'}</M>, a weighted average of values.
        </p>
        <p>
          Why separate <M>{'W_Q'}</M> and <M>{'W_K'}</M>? Because <M>{'QK^\\top = X W_Q W_K^\\top X^\\top'}</M>, and with <M>{'W_Q = W_K'}</M> this is symmetric: “sat” would score “cat” exactly as
          highly as “cat” scores “sat”. Different matrices allow one-way relations. Try the <em>Rotate keys</em> preset: every score with itself becomes exactly 0, and <M>{'s_{ij} = -s_{ji}'}</M>.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Two tokens, <M>{'d_k = 2'}</M>. Token 1 has query <M>{'\\ca{\\mathbf q_1} = (1, 2)'}</M>; the keys are <M>{'\\cb{\\mathbf k_1} = (1, 0)'}</M>, <M>{'\\cb{\\mathbf k_2} = (0, 1)'}</M>{' '}
            and the values <M>{'\\cc{\\mathbf v_1} = (4, 0)'}</M>, <M>{'\\cc{\\mathbf v_2} = (0, 4)'}</M>.
          </p>
          <ol>
            <li>
              Raw scores: <M>{'\\mathbf q_1\\cdot\\mathbf k_1 = 1\\cdot1 + 2\\cdot0 = 1'}</M> and <M>{'\\mathbf q_1\\cdot\\mathbf k_2 = 1\\cdot0 + 2\\cdot1 = 2'}</M>.
            </li>
            <li>
              Scale by <M>{'1/\\sqrt2 \\approx 0.707'}</M>: <M>{'s_{11} \\approx 0.707'}</M>, <M>{'s_{12} \\approx 1.414'}</M>.
            </li>
            <li>
              Softmax: <M>{'e^{0.707} \\approx 2.028'}</M>, <M>{'e^{1.414} \\approx 4.113'}</M>, total <M>{'6.141'}</M>, so <M>{'a_{11} \\approx 0.330'}</M> and <M>{'a_{12} \\approx 0.670'}</M>.
            </li>
            <li>
              Output: <M>{'0.330\\,(4, 0) + 0.670\\,(0, 4) = (1.32,\\ 2.68)'}</M>, closer to <M>{'\\mathbf v_2'}</M> because <M>{'\\mathbf k_2'}</M> matched better.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            Without scaling the scores 1 and 2 give weights 0.269 and 0.731: the same ranking, but sharper. That sharpening is harmless here and ruinous at <M>{'d_k = 512'}</M>, as §4 shows.
          </p>
        </Worked>
      </Section>

      <Section id="scaling" no="§4" title="Why scale the scores">
        <p>
          Suppose the components of <M>{'\\mathbf q'}</M> and <M>{'\\mathbf k'}</M> are independent, each with mean 0 and variance 1 (roughly true at initialization). How big is a typical score?
        </p>
        <Steps
          rows={[
            ['\\mathbf q\\cdot\\mathbf k = \\sum_{m=1}^{d_k} q_m k_m', 'Definition of the dot product: d_k products added up.'],
            ['\\E[q_m k_m] = \\E[q_m]\\,\\E[k_m] = 0', 'q_m and k_m are independent, so the mean of the product is the product of the means, and each mean is 0.'],
            ['\\operatorname{Var}(q_m k_m) = \\E[q_m^2 k_m^2] - 0^2 = \\E[q_m^2]\\,\\E[k_m^2] = 1', 'Variance is E[X²] − (E[X])². Independence factors the mean again, and E[q_m²] = Var(q_m) + 0² = 1.'],
            ['\\operatorname{Var}(\\mathbf q\\cdot\\mathbf k) = \\sum_{m=1}^{d_k}\\operatorname{Var}(q_m k_m) = d_k', 'Each term uses its own pair of components, so the terms are independent, and variances of independent terms add.'],
            ['\\operatorname{Var}\\!\\left(\\mathbf q\\cdot\\mathbf k/\\sqrt{d_k}\\right) = d_k / d_k = 1', 'Multiplying a random quantity by c multiplies its variance by c². Here c = 1/√dₖ.'],
          ]}
        />
        <p>
          So unscaled scores have standard deviation <M>{'\\sqrt{d_k}'}</M>: about 22.6 when <M>{'d_k = 512'}</M>. Gaps that large make softmax nearly one-hot. Its derivative,{' '}
          <M>{'\\partial a_i/\\partial s_j = a_i(\\delta_{ij} - a_j)'}</M> (quotient rule on <M>{'e^{s_i}/\\sum_m e^{s_m}'}</M>; <M>{'\\delta_{ij}'}</M> is 1 when <M>{'i = j'}</M>, else 0), is then
          near zero for every pair, because each term has a factor near 0. Learning stalls. Dividing by <M>{'\\sqrt{d_k}'}</M> keeps scores at unit spread whatever the width.
        </p>
        <ScaleFigure no="2" />
      </Section>

      <Section id="mask" no="§5" title="Causal masking">
        <p>
          A language model learns to predict token <M>{'i+1'}</M> from tokens <M>{'1, \\dots, i'}</M>, and it trains on every position of a sentence in one pass. Without care, position <M>i</M> could
          simply read token <M>{'i+1'}</M>, the answer it is meant to predict. A <Term t="mask">causal mask</Term> forbids that by adding <M>M</M> to the scores before the softmax:
        </p>
        <MB>{'M_{ij} = \\begin{cases} 0 & j \\le i \\\\ -\\infty & j > i \\end{cases}, \\qquad A = \\text{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}} + M\\right)'}</MB>
        <p>
          Since <M>{'e^{-\\infty} = 0'}</M>, future tokens get weight exactly 0, and the softmax denominator now sums only over allowed tokens, so each row still sums to 1. In Figure 1 the
          hatched cells are the masked ones; the row for “the” collapses to a single 1.
        </p>
      </Section>

      <Section id="heads" no="§6" title="Many heads, and word order">
        <p>
          One row of <M>A</M> is one weighted average, one focus. A verb may need its subject and its object at the same time. Transformers therefore run several attentions in parallel.
        </p>
        <Deeper title="Multi-head attention: the equations">
          <MB>{'\\text{head}_h = \\text{Attention}\\big(XW_Q^{(h)},\\, XW_K^{(h)},\\, XW_V^{(h)}\\big), \\qquad h = 1, \\dots, H'}</MB>
          <MB>{'\\text{MultiHead}(X) = \\big[\\,\\text{head}_1 \\;\\cdots\\; \\text{head}_H\\,\\big]\\,W_O'}</MB>
          <p>
            Each head has its own <M>{'W^{(h)} \\in \\R^{d_{\\text{model}}\\times d_k}'}</M>, usually with <M>{'d_k = d_v = d_{\\text{model}}/H'}</M>. Concatenating the <M>H</M> outputs side by side
            gives an <M>{'n\\times d_{\\text{model}}'}</M> matrix, and <M>{'W_O \\in \\R^{d_{\\text{model}}\\times d_{\\text{model}}}'}</M> mixes the heads back together. Because each head is narrower,
            <M>H</M> heads cost about the same as one full-width head. GPT-2 small uses <M>{'d_{\\text{model}} = 768'}</M> split into 12 heads of 64. Separate matrices mean separate notions of
            “match”: trained heads often specialize, one tracking the previous word, another linking a verb to its object.
          </p>
        </Deeper>
        <p>
          Attention without a mask cannot see word order. Let <M>P</M> be a permutation matrix (it reorders rows; <M>{'P^\\top P = I'}</M>) and feed in <M>PX</M>:
        </p>
        <Steps
          rows={[
            ['(PX)W_Q = P(XW_Q) = PQ', 'Matrix multiplication is associative: reordering rows before or after projecting gives the same thing. Same for K and V.'],
            ['(PQ)(PK)^\\top = P\\,QK^\\top P^\\top', 'The transpose of a product reverses the order: (PK)ᵀ = KᵀPᵀ.'],
            ['\\text{softmax}(PSP^\\top) = P\\,\\text{softmax}(S)\\,P^\\top', 'Pᵀ on the right only shuffles entries within each row, and a softmax does not care about order (the denominator sums the same numbers). P on the left reorders rows.'],
            ['P A P^\\top\\, P V = P\\,AV = P\\,\\text{out}', 'PᵀP = I: undoing a shuffle leaves the identity.'],
          ]}
        />
        <p>
          Shuffle the input and the outputs shuffle the same way, nothing else changes: attention sees a bag of words, so “dog bites man” and “man bites dog” look alike. Models fix this by
          adding a position vector to each embedding (fixed sinusoids in the original transformer, learned vectors in GPT-2) or by rotating <M>{'\\mathbf q_i'}</M> and{' '}
          <M>{'\\mathbf k_j'}</M> by angles proportional to their positions (RoPE), which makes <M>{'\\mathbf q_i\\cdot\\mathbf k_j'}</M> depend on the offset <M>{'i - j'}</M>.
        </p>
      </Section>

      <Section id="ml" no="§7" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Every transformer layer is attention followed by a small MLP</strong>, stacked dozens of times. This lesson’s equation is the part that lets tokens exchange information.
          </p>
          <p>
            <strong>Large language models</strong> use causal self-attention for next-token prediction. The mask is what lets them train on every position of a long document in parallel.
          </p>
          <p>
            <strong>Cross-attention</strong> takes queries from one sequence and keys and values from another. A translation decoder queries the encoded source sentence; in text-to-image
            diffusion models, image patches query the prompt’s tokens. Then <M>A</M> is <M>{'n\\times m'}</M>, with <M>m</M> the length of the other sequence.
          </p>
          <p style={{ margin: 0 }}>
            <strong>The KV cache.</strong> When generating, the mask guarantees that old keys and values never change as new tokens arrive, so they are stored. Each new token computes one{' '}
            <M>{'\\mathbf q, \\mathbf k, \\mathbf v'}</M> and one row of <M>A</M>, about <M>n</M> work instead of <M>{'n^2'}</M>. The <M>{'n\\times n'}</M> score matrix is also why long contexts are
            expensive: cost grows with the square of the length.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§8" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Masking after the softmax.</strong> Zeroing future weights afterwards leaves rows that sum to less than 1. Put <M>{'-\\infty'}</M> into the scores first.
            </>,
            <>
              <strong>Softmax along the wrong axis.</strong> Each query’s weights over keys must sum to 1, so normalize rows of <M>{'QK^\\top'}</M>. Normalizing columns mixes up who is asking.
            </>,
            <>
              <strong>Dropping the scale, or dividing by d_k.</strong> Without <M>{'1/\\sqrt{d_k}'}</M> the softmax saturates and gradients vanish; dividing by <M>{'d_k'}</M> overcorrects and flattens
              every row toward uniform.
            </>,
            <>
              <strong>Reading attention weights as explanations.</strong> A large weight on a token with a tiny value vector moves the output very little, and later layers and heads remix
              everything. Weights show where a head looked, not why the model decided.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§9" title="Check your understanding">
        <NumQ
          id="att-std"
          prompt={<>Query and key components are independent with mean 0 and variance 1, and <M>{'d_k = 64'}</M>. What is the standard deviation of <M>{'\\mathbf q\\cdot\\mathbf k'}</M> before scaling?</>}
          answer={8}
          tol={0}
          hint="Each of the 64 products contributes variance 1, so the variance is 64. The standard deviation is its square root."
          solution={<><M>{'\\operatorname{Var} = d_k = 64'}</M>, so the standard deviation is <M>{'\\sqrt{64} = 8'}</M>. Dividing by <M>{'\\sqrt{64} = 8'}</M> brings it back to 1.</>}
        />
        <NumQ
          id="att-weight"
          prompt={<>With <M>{'d_k = 2'}</M>, the query <M>{'(2, 0)'}</M> meets keys <M>{'(1, 0)'}</M> and <M>{'(0, 1)'}</M>. What weight does it put on the first key after scaling and softmax? Three decimals.</>}
          answer={0.8044}
          tol={0.003}
          hint="Scaled scores are 2/√2 ≈ 1.414 and 0/√2 = 0. Then compute e^1.414 / (e^1.414 + e^0)."
          solution={<M>{'\\frac{e^{1.414}}{e^{1.414} + e^{0}} = \\frac{4.113}{5.113} \\approx 0.804'}</M>}
        />
        <MCQ
          id="att-mask"
          prompt="Why does a causal mask put −∞ into the scores before the softmax, instead of setting future weights to 0 afterwards?"
          choices={[
            { t: 'Because future tokens then get exactly zero weight', ok: true, why: 'The softmax denominator then sums only over allowed tokens, so each row renormalizes by itself.' },
            { t: 'There is no difference; both give the same weights', why: 'Zeroing afterwards keeps the other weights as they were, so each row sums to less than 1. With the starting values of Figure 1, the row for “the” would sum to only 0.78.' },
            { t: 'Because −∞ is cheaper to compute than 0', why: 'Both are a single assignment. What matters is how the softmax treats the value.' },
          ]}
        />
        <MCQ
          id="att-perm"
          prompt="A model has attention with no mask and no positional information. You reverse the order of the input tokens. What happens to the attention outputs?"
          choices={[
            { t: 'Nothing at all; the outputs come back in the original order', why: 'Each output stays attached to its own token, so the list of outputs is reversed as well.' },
            { t: 'Each token gets the same output as before, and the list is reversed too', ok: true, why: 'Attention is permutation-equivariant (§6): reorder the input rows and the output rows reorder the same way. Without positions it cannot tell “dog bites man” from “man bites dog”.' },
            { t: 'Every output changes, since the scores now pair different tokens', why: 'Scores depend only on which two tokens are paired, not where they sit, and every pair still exists after reversing.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">Attention lets tokens share information. The transformer block wraps it with an MLP, residual connections and normalization, then stacks the block many times.</Callout>
    </>
  )
}
