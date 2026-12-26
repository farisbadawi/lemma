import { useMemo, useState, type ReactNode } from 'react'
import type { Mat } from '../math/linalg'
import { norm } from '../math/linalg'
import { mulberry32, randn } from '../math/prob'
import { addM, block, initBlock, modelParams, rowStats, sinusoid } from '../math/transformer'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { MatrixView } from '../ui/viz'
import { M, MB, fmt, tex } from '../ui/Tex'

/* ---------- A tiny real block: 4 tokens, d = 4, 2 heads, MLP width 16 ---------- */
const TOK = ['the', 'cat', 'sat', 'down']
const D = 4
function makeModel(seed: number) {
  const r = mulberry32(700 + seed)
  const E = TOK.map(() => Array.from({ length: D }, () => +randn(r).toFixed(2)))
  const P = sinusoid(TOK.length, D).map((row) => row.map((v) => +v.toFixed(2)))
  return { E, P, X: addM(E, P), p: initBlock(D, 2, seed) }
}

type SId = 'emb' | 'ln1' | 'mha' | 'add1' | 'ln2' | 'mlp' | 'add2'
type Stage = { id: SId; label: string; sub: string; c: string; skip?: number }
const EMB: Stage = { id: 'emb', label: 'Embedding + position', sub: 'X = E + P', c: 'var(--cb)' }
const MHA = (sub: string): Stage => ({ id: 'mha', label: 'Multi-head attention', sub, c: 'var(--ce)' })
const POST: Stage[] = [
  EMB,
  MHA('A = MHA(X)'),
  { id: 'add1', label: 'Add & layer norm', sub: 'H = LN(X + A)', c: 'var(--cb)', skip: 0 },
  { id: 'mlp', label: 'MLP', sub: 'F = MLP(H)', c: 'var(--ca)' },
  { id: 'add2', label: 'Add & layer norm', sub: 'Y = LN(H + F)', c: 'var(--cd)', skip: 2 },
]
const PRE: Stage[] = [
  EMB,
  { id: 'ln1', label: 'Layer norm', sub: 'LN(X)', c: 'var(--cb)' },
  MHA('A = MHA(LN(X))'),
  { id: 'add1', label: 'Add', sub: 'H = X + A', c: 'var(--cb)', skip: 0 },
  { id: 'ln2', label: 'Layer norm', sub: 'LN(H)', c: 'var(--cb)' },
  { id: 'mlp', label: 'MLP', sub: 'F = MLP(LN(H))', c: 'var(--ca)' },
  { id: 'add2', label: 'Add', sub: 'Y = H + F', c: 'var(--cd)', skip: 3 },
]

const BW = 156
const BH = 40
const GAP = 18
const X0 = 50
const TOP = 26
const CELL = 8.5
/** The block as a flow chart. Each stage carries a thumbnail of its 4×4 output, all on one colour scale, so you can watch the stream change. */
function Diagram({ stages, sel, onSel, T }: { stages: Stage[]; sel: SId; onSel: (s: SId) => void; T: Record<SId, Mat> }) {
  const y = (i: number) => TOP + i * (BH + GAP)
  const cx = X0 + BW / 2
  const rx = X0 + BW + 20
  const H = y(stages.length) - GAP + 34
  const down = (yy: number) => `M${cx - 4} ${yy - 6}L${cx} ${yy}L${cx + 4} ${yy - 6}Z`
  return (
    <svg viewBox={`0 0 ${rx + 16} ${H}`} width="100%" style={{ maxWidth: 270, display: 'block', margin: '0 auto' }} role="group" aria-label="Transformer block diagram. Each stage is a button that shows its tensor.">
      <text x={cx} y={11} textAnchor="middle" style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
        the · cat · sat · down
      </text>
      {stages.map((_, i) => (
        <g key={'a' + i}>
          <line x1={cx} x2={cx} y1={i === 0 ? 16 : y(i - 1) + BH} y2={y(i) - 3} stroke="var(--ink-4)" strokeWidth={1.2} />
          <path d={down(y(i) - 1)} fill="var(--ink-4)" />
        </g>
      ))}
      <line x1={cx} x2={cx} y1={y(stages.length - 1) + BH} y2={H - 14} stroke="var(--ink-4)" strokeWidth={1.2} />
      <path d={down(H - 12)} fill="var(--ink-4)" />
      <text x={cx + 8} y={H - 2} style={{ font: '10.5px var(--sans)', fill: 'var(--ink-3)' }}>
        to the next block
      </text>
      {stages.map((s, i) => {
        if (s.skip === undefined) return null
        const ys = y(s.skip) + BH + GAP / 2
        const ye = y(i) + BH / 2
        return (
          <g key={'r' + i}>
            <circle cx={cx} cy={ys} r={2.6} fill="var(--cb)" />
            <path d={`M${cx} ${ys}H${rx}V${ye}H${X0 + BW + 7}`} fill="none" stroke="var(--cb)" strokeWidth={1.2} />
            <path d={`M${X0 + BW + 1} ${ye}l7 -4v8z`} fill="var(--cb)" />
            <text transform={`translate(${rx + 9} ${(ys + ye) / 2}) rotate(90)`} textAnchor="middle" style={{ font: '9.5px var(--sans)', fill: 'var(--cb)', letterSpacing: 0.4 }}>
              residual
            </text>
          </g>
        )
      })}
      {stages.map((s, i) => {
        const on = s.id === sel
        const A = T[s.id]
        const hy = y(i) + (BH - 4 * CELL) / 2
        return (
          <g
            key={s.id}
            role="button"
            tabIndex={0}
            aria-pressed={on}
            aria-label={`${s.label}: ${s.sub}`}
            onClick={() => onSel(s.id)}
            onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), onSel(s.id))}
            style={{ cursor: 'pointer', outline: 'none' }}
          >
            {A.map((row, a) =>
              row.map((v, b) => (
                <rect
                  key={`${a}${b}`}
                  x={4 + b * CELL}
                  y={hy + a * CELL}
                  width={CELL - 1}
                  height={CELL - 1}
                  rx={1}
                  fill={v < 0 ? 'var(--ink-3)' : s.c}
                  fillOpacity={0.08 + 0.85 * Math.min(1, Math.abs(v) / 2.5)}
                  style={{ transition: 'fill-opacity 380ms ease-out' }}
                />
              )),
            )}
            <rect x={X0} y={y(i)} width={BW} height={BH} rx={6} fill={`color-mix(in oklab, ${s.c} ${on ? 20 : 7}%, var(--sheet))`} stroke={on ? s.c : 'var(--rule)'} strokeWidth={on ? 2 : 1} style={{ transition: 'stroke 200ms' }} />
            <text x={cx} y={y(i) + 17} textAnchor="middle" style={{ font: '600 12.5px var(--sans)', fill: 'var(--ink)' }}>
              {s.label}
            </text>
            <text x={cx} y={y(i) + 31} textAnchor="middle" style={{ font: '10.5px var(--mono)', fill: on ? s.c : 'var(--ink-3)' }}>
              {s.sub}
            </text>
          </g>
        )
      })}
    </svg>
  )
}

type Item = { A: Mat; t: string; c: string; cols?: string[]; cell?: number; digits?: number } | string
function Tensors({ items, tok, onTok }: { items: Item[]; tok: number; onTok: (i: number) => void }) {
  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '14px 10px', alignItems: 'center' }}>
      {items.map((it, k) =>
        typeof it === 'string' ? (
          <span key={k} style={{ color: 'var(--ink-3)', paddingTop: 18 }} dangerouslySetInnerHTML={{ __html: tex(it) }} />
        ) : (
          <MatrixView
            key={k}
            A={it.A}
            color={it.c}
            rows={TOK}
            cols={it.cols}
            cell={it.cell ?? 40}
            digits={it.digits ?? 2}
            highlight={(i) => i === tok}
            onCell={(i) => i !== tok && onTok(i)}
            label={
              <>
                <M>{it.t}</M> <span style={{ font: '10.5px var(--mono)', color: 'var(--ink-3)' }}>{`${it.A.length}×${it.A[0].length}`}</span>
              </>
            }
          />
        ),
      )}
    </div>
  )
}

const vec = (x: number[]) => `(${x.map((a) => fmt(a, 2)).join(',\\,')})`
/** Layer norm of one row, written out with the row's own numbers. */
function lnTex(s: number[], out: number[], a: string, b: string) {
  const { mean, sd } = rowStats(s)
  return `\\mu &= ${fmt(mean, 3)},\\quad \\sigma = ${fmt(sd, 3)}\\\\ ${b}_1 &= \\frac{${a}_1-\\mu}{\\sigma} = \\frac{${fmt(s[0], 2)} - (${fmt(mean, 3)})}{${fmt(sd, 3)}} = ${fmt(out[0], 3)}\\\\ ${b} &= ${vec(out)}`
}

export function BlockFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('transformer-block', { stage: 'emb' as SId, pre: false, causal: false, seed: 1, tok: 1 })
  const [playing, setPlaying] = useState(false)
  const m = useMemo(() => makeModel(st.seed), [st.seed])
  const r = block(m.X, m.p, { pre: st.pre, causal: st.causal })
  const stages = st.pre ? PRE : POST
  const idx = Math.max(0, stages.findIndex((s) => s.id === st.stage))
  const cur = stages[idx]
  const T: Record<SId, Mat> = { emb: m.X, ln1: r.attIn, mha: r.att.out, add1: r.h1, ln2: r.mlpIn, mlp: r.ff.out, add2: r.out }
  const next = () =>
    set((s) => {
      const L = s.pre ? PRE : POST
      const k = Math.max(0, L.findIndex((x) => x.id === s.stage))
      return k >= L.length - 1 ? s : { ...s, stage: L[k + 1].id }
    })
  useLoop(() => (idx >= stages.length - 1 ? setPlaying(false) : next()), playing, 0.8)
  const i = st.tok
  const onTok = (t: number) => set((s) => ({ ...s, tok: t }))
  const X = { A: m.X, t: '\\cb{X}', c: 'var(--cb)' }
  const A = { A: r.att.out, t: '\\ce{A}', c: 'var(--ce)' }
  const Hm = { A: r.h1, t: '\\cb{H}', c: 'var(--cb)' }
  const F = { A: r.ff.out, t: '\\ca{F}', c: 'var(--ca)' }
  let items: Item[] = []
  let live = ''
  let hint: ReactNode = null
  if (cur.id === 'emb') {
    items = [{ A: m.E, t: 'E\\ \\text{(token rows)}', c: 'var(--cb)' }, '+', { A: m.P, t: 'P\\ \\text{(positions)}', c: 'var(--cb)' }, '=', X]
    live = `\\cb{\\mathbf x}_{\\text{${TOK[i]}}} &= \\mathbf e_{\\text{${TOK[i]}}} + \\mathbf p_{${i}}\\\\ &= ${vec(m.E[i])}\\\\ &\\;+ ${vec(m.P[i])}\\\\ &= ${vec(m.X[i])}`
    hint = <>Each word looks up its own learned row of <M>E</M>. Adding row <M>{`${i}`}</M> of <M>P</M> stamps it with its position. Without <M>P</M> the block could not tell “cat sat” from “sat cat”.</>
  } else if (cur.id === 'ln1' || cur.id === 'ln2') {
    const src = cur.id === 'ln1' ? m.X : r.h1
    const out = cur.id === 'ln1' ? r.attIn : r.mlpIn
    items = [cur.id === 'ln1' ? X : Hm, '\\xrightarrow{\\ \\text{LN}\\ }', { A: out, t: `\\text{LN}(${cur.id === 'ln1' ? 'X' : 'H'})`, c: 'var(--cb)' }]
    live = lnTex(src[i], out[i], cur.id === 'ln1' ? 'x' : 'h', '\\hat{\\mathbf x}')
    hint = <>Layer norm rescales each token row on its own: subtract the row’s mean, divide by its spread. Only the copy sent into the sublayer is normalized; the stream on the left keeps its raw values.</>
  } else if (cur.id === 'mha') {
    const [h1, h2] = r.att.per
    items = [
      { A: h1.weights, t: '\\text{head 1 weights}', c: 'var(--ce)', cols: TOK, cell: 38 },
      { A: h2.weights, t: '\\text{head 2 weights}', c: 'var(--ce)', cols: TOK, cell: 38 },
      { A: r.att.concat, t: '[\\text{head}_1,\\text{head}_2]', c: 'var(--ce)', cols: ['h₁', 'h₁', 'h₂', 'h₂'] },
      '\\times W_O =',
      A,
    ]
    live = `\\text{head}_1 &= \\textstyle\\sum_j a^{(1)}_{ij}\\mathbf v^{(1)}_j = ${vec(h1.out[i])}\\\\ \\text{head}_2 &= \\textstyle\\sum_j a^{(2)}_{ij}\\mathbf v^{(2)}_j = ${vec(h2.out[i])}\\\\ \\ce{\\mathbf a} &= [\\text{head}_1,\\text{head}_2]\\,W_O\\\\ &= ${vec(r.att.out[i])}`
    hint = <>Two heads run ordinary attention side by side, each in its own 2-number slice (<M>{'d_k = d/h = 2'}</M>). Row “{TOK[i]}” of a weight matrix says how much {TOK[i]} takes from each word. The two outputs are placed side by side and <M>{'W_O'}</M> blends them.</>
  } else if (cur.id === 'mlp') {
    const on = r.ff.hidden[i].filter((v) => v > 0).length
    items = [{ A: r.mlpIn, t: st.pre ? '\\text{LN}(H)' : '\\cb{H}', c: 'var(--cb)' }, '\\to', { A: r.ff.hidden, t: '\\text{ReLU}(\\,\\cdot\\,W_1 + \\mathbf b_1)', c: 'var(--ca)', cell: 30, digits: 1 }, '\\to', F]
    live = `\\mathbf z &= \\mathbf h W_1 + \\mathbf b_1 \\in \\R^{16}\\\\ &\\text{ReLU keeps } ${on} \\text{ of } 16\\\\ \\ca{\\mathbf f} &= \\text{ReLU}(\\mathbf z)\\,W_2 + \\mathbf b_2\\\\ &= ${vec(r.ff.out[i])}`
    hint = <>The MLP widens each token to 16 numbers, zeroes the negative ones (the pale zeros), and narrows back to 4. It reads one row at a time: no information moves between tokens here.</>
  } else {
    const first = cur.id === 'add1'
    const a = first ? X : Hm
    const b = first ? A : F
    const sum = first ? r.sum1 : r.sum2
    const res = first ? r.h1 : r.out
    const nm = first ? ['\\cb{\\mathbf x}', '\\ce{\\mathbf a}'] : ['\\cb{\\mathbf h}', '\\ca{\\mathbf f}']
    if (st.pre) {
      items = [a, '+', b, '=', { A: res, t: first ? '\\cb{H}' : '\\cd{Y}', c: first ? 'var(--cb)' : 'var(--cd)' }]
      live = `${first ? '\\cb{\\mathbf h}' : '\\cd{\\mathbf y}'} &= ${nm[0]} + ${nm[1]}\\\\ &= ${vec((first ? m.X : r.h1)[i])}\\\\ &\\;+ ${vec((first ? r.att.out : r.ff.out)[i])}\\\\ &= ${vec(res[i])}`
    } else {
      items = [a, '+', b, '=', { A: sum, t: 'S', c: 'var(--cb)' }, '\\xrightarrow{\\ \\text{LN}\\ }', { A: res, t: first ? '\\cb{H}' : '\\cd{Y}', c: first ? 'var(--cb)' : 'var(--cd)' }]
      live = `\\mathbf s &= ${nm[0]} + ${nm[1]} = ${vec(sum[i])}\\\\ ${lnTex(sum[i], res[i], 's', first ? '\\cb{\\mathbf h}' : '\\cd{\\mathbf y}')}`
    }
    hint = first ? (
      <>The residual add keeps everything already in the stream and adds attention’s update on top. {st.pre ? 'In pre-norm nothing rescales H, so its spread can drift from 1.' : 'Layer norm then resets each row to mean 0 and spread 1.'}</>
    ) : (
      <>The block’s output has the same 4 × 4 shape as <M>X</M>, so it can feed straight into the next block. GPT-2 small stacks 12 of these; GPT-3 stacks 96.</>
    )
  }
  const out = T[cur.id]
  const rs = rowStats(out[i])
  return (
    <Figure
      no={no}
      title="One transformer block, stage by stage"
      actions={
        <button className="btn ghost" onClick={() => (setPlaying(false), reset())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}${live}\\end{aligned}`, true) }} />
          <Readout
            rows={[
              ['Shape of this tensor', `${out.length} × ${out[0].length}`],
              [<>Mean of the “{TOK[i]}” row</>, fmt(rs.mean, 3)],
              [<>Spread <M>\sigma</M> of that row</>, fmt(rs.sd, 3)],
              [<>Length of that row</>, fmt(norm(out[i]), 3)],
            ]}
          />
          <div className="hint">{hint}</div>
        </>
      }
      foot={
        <>
          <PlayBar
            playing={playing}
            onPlay={(p) => {
              if (p && idx >= stages.length - 1) set((s) => ({ ...s, stage: 'emb' }))
              setPlaying(p)
            }}
            onStep={next}
            stepLabel="Next stage"
            onReset={() => (setPlaying(false), set((s) => ({ ...s, stage: 'emb' })))}
            counter={`stage ${idx + 1} of ${stages.length}`}
          />
          <Seg value={i} label="Token" options={TOK.map((t, k) => ({ v: k, l: t }))} onChange={onTok} />
          <Seg value={st.pre ? 'pre' : 'post'} label="Norm placement" options={[{ v: 'post', l: 'Post-norm (2017)' }, { v: 'pre', l: 'Pre-norm (GPT-2)' }]} onChange={(v) => set((s) => ({ ...s, pre: v === 'pre' }))} />
          <Toggle checked={st.causal} onChange={(causal) => set((s) => ({ ...s, causal }))}>
            Causal mask
          </Toggle>
          <button className="btn ghost" onClick={() => set((s) => ({ ...s, seed: s.seed + 1 }))}>
            <Icon name="shuffle" size={13} /> New weights
          </button>
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 18, alignItems: 'flex-start' }}>
        <div style={{ flex: '0 1 250px', minWidth: 220 }}>
          <Diagram stages={stages} sel={cur.id} onSel={(id) => (setPlaying(false), set((s) => ({ ...s, stage: id })))} T={T} />
        </div>
        <div style={{ flex: '1 1 300px', minWidth: 0, overflowX: 'auto' }}>
          <div className="eyebrow" style={{ marginBottom: 8, color: cur.c }}>
            {cur.label}
          </div>
          <Tensors items={items} tok={i} onTok={onTok} />
          <div className="hint" style={{ marginTop: 12 }}>
            The small squares beside each stage are its output, drawn on one shared colour scale. Click a stage, or press Play to walk the tokens through. Hover a row to follow a different token.
          </div>
        </div>
      </div>
    </Figure>
  )
}

/* ---------- Where the parameters live: matrices drawn with area = parameter count ---------- */
const PRESETS: Record<string, { d: number; h: number; L: number }> = {
  'GPT-2 small': { d: 768, h: 12, L: 12 },
  'GPT-2 medium': { d: 1024, h: 16, L: 24 },
  'GPT-2 XL': { d: 1600, h: 25, L: 48 },
}
const big = (x: number) => Math.round(x).toLocaleString('en-US')
const short = (x: number) => (x >= 1e9 ? `${(x / 1e9).toFixed(2)}B` : x >= 1e6 ? `${(x / 1e6).toFixed(1)}M` : x >= 1e3 ? `${(x / 1e3).toFixed(1)}K` : `${Math.round(x)}`)
const texBig = (x: number) => big(x).replace(/,/g, '{,}')

function Areas({ d, h }: { d: number; h: number }) {
  const u = 62
  const g = 12
  const x0 = 6
  const y0 = 30
  const ok = d % h === 0
  const w2x = x0 + 4 * u + 3 * g + 26
  const lab = { font: 'italic 15px var(--serif)', fill: 'var(--ink)' } as const
  const small = { font: '10.5px var(--sans)', fill: 'var(--ink-3)' } as const
  const slices = (x: number, horiz: boolean) =>
    Array.from({ length: Math.min(h, 64) - 1 }, (_, j) => {
      const t = ((j + 1) * u) / h
      return horiz ? <line key={j} x1={x} x2={x + u} y1={y0 + t} y2={y0 + t} stroke="var(--ce)" strokeOpacity={0.45} strokeWidth={0.7} /> : <line key={j} x1={x + t} x2={x + t} y1={y0} y2={y0 + u} stroke="var(--ce)" strokeOpacity={0.45} strokeWidth={0.7} />
    })
  const grid = (x: number, y: number, nx: number, ny: number) =>
    Array.from({ length: nx * ny }, (_, k) => <rect key={k} x={x + (k % nx) * u} y={y + Math.floor(k / nx) * u} width={u} height={u} fill="none" stroke="var(--ca)" strokeOpacity={0.35} strokeDasharray="3 3" strokeWidth={0.8} />)
  return (
    <svg viewBox={`0 0 ${w2x + u + 8} ${y0 + 4 * u + 48}`} width="100%" style={{ maxWidth: 470, display: 'block' }} role="img" aria-label="Weight matrices of one block drawn with area proportional to parameter count">
      <text x={x0} y={14} style={small}>
        Attention: four d × d squares{h > 1 ? `, each cut into h = ${h} head slices` : ''}
      </text>
      {['Q', 'K', 'V', 'O'].map((n, k) => {
        const x = x0 + k * (u + g)
        return (
          <g key={n}>
            <rect x={x} y={y0} width={u} height={u} fill="color-mix(in oklab, var(--ce) 14%, var(--sheet))" stroke="var(--ce)" strokeWidth={1} />
            {slices(x, n === 'O')}
            <rect x={x + u / 2 - 15} y={y0 + u / 2 - 11} width={30} height={20} rx={4} fill="var(--sheet)" opacity={0.85} />
            <text x={x + u / 2} y={y0 + u / 2 + 4} textAnchor="middle" style={lab}>
              W<tspan style={{ fontSize: 10 }} dy={3}>{n}</tspan>
            </text>
          </g>
        )
      })}
      <g>
        <rect x={x0} y={y0 + u + 34} width={4 * u} height={u} fill="color-mix(in oklab, var(--ca) 12%, var(--sheet))" stroke="var(--ca)" strokeWidth={1} />
        {grid(x0, y0 + u + 34, 4, 1)}
        <text x={x0 + 2 * u} y={y0 + 1.5 * u + 38} textAnchor="middle" style={lab}>
          W<tspan style={{ fontSize: 10 }} dy={3}>1</tspan>
          <tspan dy={-3} style={small}>
            {'  '}d × 4d
          </tspan>
        </text>
        <text x={x0} y={y0 + u + 26} style={small}>
          MLP: W₁ and W₂ cover eight of the same squares
        </text>
      </g>
      <g>
        <rect x={w2x} y={y0} width={u} height={4 * u} fill="color-mix(in oklab, var(--ca) 12%, var(--sheet))" stroke="var(--ca)" strokeWidth={1} />
        {grid(w2x, y0, 1, 4)}
        <text x={w2x + u / 2} y={y0 + 2 * u + 4} textAnchor="middle" style={lab}>
          W<tspan style={{ fontSize: 10 }} dy={3}>2</tspan>
        </text>
        <text x={w2x + u / 2} y={y0 + 2 * u + 20} textAnchor="middle" style={small}>
          4d × d
        </text>
      </g>
      <text x={x0} y={y0 + 4 * u + 30} style={{ ...small, fill: ok ? 'var(--ink-3)' : 'var(--neg)' }}>
        {ok ? `One square = d² = ${big(d * d)} weights. Head slices are ${d / h} columns wide.` : `d = ${d} is not divisible by h = ${h}: heads must split d evenly.`}
      </text>
    </svg>
  )
}

export function ParamFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('transformer-params', { d: 768, h: 12, L: 12 })
  const m = modelParams(st.d, st.L)
  const parts = [
    { k: 'Embeddings', v: m.emb, c: 'var(--cb)' },
    { k: 'Attention', v: st.L * m.attn, c: 'var(--ce)' },
    { k: 'MLP', v: st.L * m.mlp, c: 'var(--ca)' },
    { k: 'Norms', v: st.L * m.norms + m.finalNorm, c: 'var(--ink-3)' },
  ]
  const fr = useGlide(parts.map((p) => p.v / m.total), 0.02)
  let acc = 0
  const W = 560
  return (
    <Figure
      no={no}
      title="Where the parameters live"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="d_{\text{model}}" value={st.d} min={64} max={4096} step={64} digits={0} color="var(--cb)" onChange={(d) => set((s) => ({ ...s, d }))} />
          <Slider label="h\ \text{(heads)}" value={st.h} min={1} max={64} step={1} digits={0} color="var(--ce)" onChange={(h) => set((s) => ({ ...s, h }))} />
          <Slider label="L\ \text{(blocks)}" value={st.L} min={1} max={96} step={1} digits={0} onChange={(L) => set((s) => ({ ...s, L }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\text{block} &= 12d^2 + 13d\\\\ &= 12(${st.d})^2 + 13(${st.d})\\\\ &= ${texBig(m.total)}\\end{aligned}`, true) }} />
          <Readout
            rows={[
              [<>All {st.L} blocks</>, big(m.blocks)],
              ['Token + position tables', big(m.emb)],
              ['Final layer norm', big(m.finalNorm)],
              [<b>Total</b>, <b>{big(m.total + 0)}</b>],
              [<>Size of each head <M>{'d_k = d/h'}</M></>, st.d % st.h === 0 ? String(st.d / st.h) : <span className="badge warn">not whole</span>],
              ['Attention weights per layer (not parameters)', `${st.h} × 1024 × 1024`],
            ]}
          />
        </>
      }
      foot={
        <>
          <span>Presets</span>
          <Seg value="" label="Presets" options={Object.keys(PRESETS).map((k) => ({ v: k, l: k }))} onChange={(k) => set(PRESETS[k])} />
        </>
      }
    >
      <Areas d={st.d} h={st.h} />
      <div style={{ marginTop: 16, fontSize: 13 }}>
        Whole model: <b>{short(m.total)}</b> parameters (vocabulary 50,257, context 1,024, as in GPT-2)
      </div>
      <svg viewBox={`0 0 ${W} 56`} width="100%" style={{ display: 'block', marginTop: 6 }} role="img" aria-label="Share of parameters by component">
        {parts.map((p, k) => {
          const x = acc * W
          const w = fr[k] * W
          acc += fr[k]
          return (
            <g key={p.k}>
              <rect x={x} y={4} width={Math.max(0, w - 1.5)} height={24} rx={3} fill={p.c} fillOpacity={0.8} />
              {w > 70 && (
                <text x={x + 6} y={45} style={{ font: '11px var(--sans)', fill: p.c }}>
                  {p.k} {Math.round(fr[k] * 100)}%
                </text>
              )}
            </g>
          )
        })}
      </svg>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <BlockFigure />
    <ParamFigure />
  </>
)

/* Worked example numbers, computed from the figure's default state so they always match it after Reset. */
const W0 = (() => {
  const m = makeModel(1)
  const s = block(m.X, m.p, { pre: false }).sum1[1]
  const { mean, sd } = rowStats(s)
  return { s, mean, sd, dev: s.map((v) => v - mean), h: s.map((v) => (v - mean) / sd) }
})()

export default function Transformer() {
  const f = (x: number) => fmt(x, 2)
  return (
    <>
      <Question>Attention lets tokens share information. What else does a transformer layer need, why can the same layer be stacked 96 times, and where do its billions of parameters actually sit?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A transformer block takes a list of token vectors in and hands a list of the same size out. Inside, two things happen in turn. First the tokens <em>talk</em>: multi-head attention
          lets each token gather information from the others. Then each token <em>thinks alone</em>: a small two-layer network (the MLP) transforms every token vector separately.
        </p>
        <p>
          Neither step overwrites the token vectors. Each computes an update and <em>adds</em> it on, so the vectors behave like a running notebook called the residual stream. Layer norm rescales
          each token vector to a standard size so that numbers neither explode nor fade as dozens of blocks are stacked.
        </p>
      </Section>

      <Predict
        prompt="The input to Figure 1 is 4 tokens with 4 numbers each. It passes through attention, an MLP that widens to 16 numbers, and two layer norms. What shape comes out?"
        answer={1}
        options={['4 × 16', '4 × 4', '1 × 4, one summary vector']}
        reveal="Press Play and watch the shape readout at every stage. The block always returns the shape it was given, which is exactly what lets the next block take its output as input."
      />
      <BlockFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Let <M>n</M> be the number of tokens and <M>d</M> (often written <M>{'d_{\\text{model}}'}</M>) the length of each token vector. The stream is a matrix <M>{'\\cb{X}\\in\\R^{n\\times d}'}</M>:
          one row per token. In Figure 1, <M>{'n = d = 4'}</M>.
        </p>
        <MB>{'\\cb{X} = E[\\text{tokens}] + P'}</MB>
        <p>
          Read: “look up each token’s learned row in the table <M>E</M>, then add the row of <M>P</M> for its position”. We use the sine and cosine positions of the original paper.
        </p>
        <p>
          <strong>Multi-head attention.</strong> Split the work into <M>h</M> heads. Head <M>k</M> has its own projections <M>{'W_Q^{(k)}, W_K^{(k)}, W_V^{(k)}\\in\\R^{d\\times d_k}'}</M> with{' '}
          <M>{'d_k = d/h'}</M>, and runs the attention from the attention lesson:
        </p>
        <MB>{'\\text{head}_k = \\text{softmax}\\!\\Big(\\tfrac{Q_k K_k^\\top}{\\sqrt{d_k}}\\Big)V_k, \\qquad \\ce{\\text{MHA}(X)} = [\\text{head}_1,\\dots,\\text{head}_h]\\,W_O'}</MB>
        <p>
          Read: “each head attends in its own small <M>{'d_k'}</M>-dimensional space; the head outputs are laid side by side (concatenated) back to width <M>d</M>, and <M>{'W_O\\in\\R^{d\\times d}'}</M>{' '}
          mixes them”. Different heads can track different relations, say one for the previous word and one for the subject.
        </p>
        <p>
          <strong>The MLP</strong> acts on one token row <M>{'\\mathbf h\\in\\R^d'}</M> at a time:
        </p>
        <MB>{'\\ca{\\text{MLP}(\\mathbf h)} = \\text{ReLU}(\\mathbf h W_1 + \\mathbf b_1)\\,W_2 + \\mathbf b_2, \\qquad W_1\\in\\R^{d\\times 4d},\\; W_2\\in\\R^{4d\\times d}'}</MB>
        <p>
          Read: “widen to <M>4d</M> numbers, zero the negatives (ReLU, the <Term t="activation">activation</Term>), narrow back to <M>d</M>”. GPT models use GELU, a smoothed ReLU.
        </p>
        <p>
          <strong>Layer norm</strong> works on one row <M>{'\\mathbf x\\in\\R^d'}</M> too. With <M>{'\\mu = \\frac1d\\sum_j x_j'}</M> (its mean) and{' '}
          <M>{'\\sigma^2 = \\frac1d\\sum_j (x_j-\\mu)^2'}</M> (its variance):
        </p>
        <MB>{'\\text{LN}(\\mathbf x) = \\boldsymbol\\gamma\\odot\\frac{\\mathbf x - \\mu}{\\sqrt{\\sigma^2+\\varepsilon}} + \\boldsymbol\\beta'}</MB>
        <p>
          Read: “subtract the row’s own average, divide by its own spread, then let the learned vectors <M>{'\\boldsymbol\\gamma'}</M> (scale) and <M>{'\\boldsymbol\\beta'}</M> (shift) adjust”.{' '}
          <M>\odot</M> multiplies entry by entry and <M>{'\\varepsilon\\approx 10^{-5}'}</M> prevents dividing by zero. They start at <M>{'\\boldsymbol\\gamma = \\mathbf 1, \\boldsymbol\\beta = \\mathbf 0'}</M>, as in the figure.
        </p>
        <p>
          <strong>The block</strong> (post-norm, the layout of the 2017 paper and the default in Figure 1) chains these with two residual adds:
        </p>
        <MB>{'\\cb{H} = \\text{LN}\\big(\\cb{X} + \\ce{\\text{MHA}(X)}\\big), \\qquad \\cd{Y} = \\text{LN}\\big(\\cb{H} + \\ca{\\text{MLP}(H)}\\big)'}</MB>
        <p>Read: “add attention’s update to the stream and normalize; add the MLP’s update and normalize again”. Every term is <M>{'n\\times d'}</M>, so the sums are well defined.</p>
        <p>
          <strong>Pre-norm.</strong> Since GPT-2, most models move the norm <em>inside</em> the branch: <M>{'H = X + \\text{MHA}(\\text{LN}(X))'}</M> and <M>{'Y = H + \\text{MLP}(\\text{LN}(H))'}</M>.
          The stream itself is then never normalized, only the copies fed to each sublayer, and one final layer norm sits after the last block. Switch Figure 1 to pre-norm and compare the spread
          of the final row: it is no longer pinned to 1. Why this trains better is derived in §4.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example: one token through add and norm">
        <Worked>
          <p style={{ margin: 0 }}>
            Reset Figure 1 (post-norm, no mask), pick <b>cat</b> and click <b>Add &amp; layer norm</b>. The row of <M>{'S = X + A'}</M> for cat is <M>{`\\mathbf s = ${vec(W0.s)}`}</M>.
          </p>
          <ol>
            <li>
              Mean: <M>{`\\mu = \\tfrac14(${W0.s.map(f).join(' + ').replace(/\+ -/g, '- ')}) = ${fmt(W0.mean, 3)}`}</M>.
            </li>
            <li>
              Gaps from the mean: <M>{vec(W0.dev)}</M>. Their squares average to <M>{`\\sigma^2 = ${fmt(W0.sd ** 2, 3)}`}</M>, so <M>{`\\sigma = ${fmt(W0.sd, 3)}`}</M>.
            </li>
            <li>
              Divide each gap by <M>\sigma</M>: <M>{`\\mathbf h = ${vec(W0.h)}`}</M>. This is cat’s row of <M>H</M> in the figure.
            </li>
            <li>
              Check: the four entries of <M>{'\\mathbf h'}</M> add to 0 and their squares add to 4, so their mean is 0 and their spread is 1. The readout says the same.
            </li>
          </ol>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Counting the parameters">
        <p>
          A <Term t="parameter">parameter</Term> is a learned number. Count them for one block with model width <M>d</M> and an MLP that widens by 4. Every weight matrix contributes rows × columns,
          every bias one number per output.
        </p>
        <Steps
          rows={[
            ['W_Q, W_K, W_V:\\; 3\\,(d\\cdot d) + 3d', <>Each head’s projection is <M>{'d\\times d/h'}</M>; <M>h</M> of them make <M>{'d\\times d'}</M>. So the number of heads cancels out.</>],
            ['W_O:\\; d\\cdot d + d', 'The output mix maps the concatenated width d back to d, plus a bias.'],
            ['W_1, W_2:\\; d\\cdot 4d + 4d + 4d\\cdot d + d = 8d^2 + 5d', 'The MLP: widen (d × 4d, bias 4d), then narrow (4d × d, bias d).'],
            ['2\\text{ layer norms}:\\; 2\\cdot(d + d) = 4d', 'Each norm learns γ and β, both of length d.'],
            ['\\text{block} = 4d^2 + 4d + 8d^2 + 5d + 4d = 12d^2 + 13d', 'Add the lines. For large d the 12d² term dominates: two thirds of it is MLP.'],
          ]}
        />
        <p>
          Figure 2 draws that count as area. Each square is one <M>{'d\\times d'}</M> matrix. Attention owns four squares; the MLP’s two long rectangles cover eight. Drag the heads slider: the squares
          are sliced more finely, but no area is added.
        </p>
        <Predict
          prompt="GPT-2 small has d = 768. Roughly what share of its 124 million parameters sits in the MLPs?"
          answer={1}
          why="Each of the 12 blocks has an MLP with about 4.7 million numbers. Together that is about 57 million of the 124 million."
          options={['About 10%', 'About 45%', 'About 90%']}
          reveal="Pick the GPT-2 small preset and read the bar under the squares. The token table is large too, because the vocabulary has 50,257 rows."
        />
        <ParamFigure no="2" />
        <Worked title="Check: GPT-2 small">
          <ol style={{ marginTop: 0 }}>
            <li>
              One block: <M>{'12(768)^2 + 13(768) = 7{,}077{,}888 + 9{,}984 = 7{,}087{,}872'}</M>.
            </li>
            <li>
              Twelve blocks: <M>{'12 \\times 7{,}087{,}872 = 85{,}054{,}464'}</M>.
            </li>
            <li>
              Tables: tokens <M>{'50{,}257\\times768 = 38{,}597{,}376'}</M> and positions <M>{'1{,}024\\times 768 = 786{,}432'}</M>. Final layer norm: <M>{'2\\times768 = 1{,}536'}</M>.
            </li>
            <li>
              Total: <M>{'124{,}439{,}808'}</M>, the published “124M”. The output layer reuses the token table, so it adds nothing. The GPT-2 small preset reproduces every line.
            </li>
          </ol>
        </Worked>
        <Deeper title="Why pre-norm trains more easily">
          <p>Combine a block’s two updates into one function <M>{'F_\\ell'}</M>. In pre-norm the stream is never rescaled, so each block only adds:</p>
          <Steps
            rows={[
              ['\\mathbf x_{\\ell+1} = \\mathbf x_\\ell + F_\\ell(\\mathbf x_\\ell)', 'One pre-norm block: the stream plus an update (the norm is inside F).'],
              ['\\mathbf x_L = \\mathbf x_0 + \\sum_{\\ell=0}^{L-1} F_\\ell(\\mathbf x_\\ell)', 'Apply it L times. Every update lands on the same running sum.'],
              ['\\frac{\\partial \\mathbf x_L}{\\partial \\mathbf x_0} = I + \\frac{\\partial}{\\partial \\mathbf x_0}\\sum_{\\ell} F_\\ell(\\mathbf x_\\ell)', 'Differentiate. The identity I is always there: a direct path to the first block that passes through no F. The gradient vanishes only if the F terms happen to cancel it, which is unlikely.'],
            ]}
          />
          <p>
            In post-norm, <M>{'\\mathbf x_{\\ell+1} = \\text{LN}(\\mathbf x_\\ell + F_\\ell(\\mathbf x_\\ell))'}</M>. Every path back to <M>{'\\mathbf x_0'}</M> passes through <M>L</M> layer norms, each dividing
            by a spread, and there is no clean <M>I</M>. Xiong et al. (2020) also showed that, at initialization, post-norm gives large gradients near the output layer, which is why the original transformer needed a slow learning-rate warm-up. Pre-norm can train without one.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Every GPT-style model is this block, repeated.</strong> GPT-3 uses <M>{'d = 12{,}288'}</M>, 96 heads and 96 pre-norm blocks with a causal mask:{' '}
            <M>{'96\\times 12\\,(12{,}288)^2 \\approx 174'}</M> billion parameters in the blocks alone.
          </p>
          <p>
            <strong>BERT is the post-norm encoder</strong> without a mask, so every token sees the whole sentence. Vision transformers feed image patches in place of words.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Modern variants keep the skeleton.</strong> Llama-style models swap layer norm for RMSNorm (no mean subtraction), the ReLU MLP for a gated one (SwiGLU), and added positions for
            rotary ones. A forward pass costs about one multiply and one add (2 operations) per weight per token, so the MLP dominates compute as well, unless the context is several times longer than <M>d</M>.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>“More heads means more parameters.”</strong> Heads split <M>d</M> into slices of width <M>{'d/h'}</M>. The count <M>{'12d^2 + 13d'}</M> has no <M>h</M> in it; Figure 2’s heads
              slider moves no number.
            </>,
            <>
              <strong>“The MLP mixes tokens.”</strong> It reads one row at a time. Only attention moves information between positions.
            </>,
            <>
              <strong>Normalizing across tokens.</strong> Layer norm averages over one token’s <M>d</M> features. Batch norm, used in CNNs, averages over examples instead.
            </>,
            <>
              <strong>Treating the residual add as optional.</strong> Without it each block must reproduce everything it does not change, and deep stacks lose their gradient path (§4).
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="tf-block512"
          prompt={<>How many parameters are in one block with <M>{'d = 512'}</M> (MLP width <M>4d</M>, all biases, two layer norms)?</>}
          answer={3152384}
          tol={0}
          hint="Use 12d² + 13d with d = 512."
          solution={<M>{'12(512)^2 + 13(512) = 3{,}145{,}728 + 6{,}656 = 3{,}152{,}384'}</M>}
        />
        <NumQ
          id="tf-ln"
          prompt={<>Layer-normalize the row <M>{'(2, 4, 6, 8)'}</M> with <M>{'\\gamma = 1, \\beta = 0'}</M> and ignoring <M>\varepsilon</M>. What is the first entry? Three decimals.</>}
          answer={-1.342}
          tol={0.003}
          hint="Mean first (5). Then the variance: the average of the squared gaps 9, 1, 1, 9. Divide the first gap by the square root."
          solution={<M>{'\\mu = 5,\\ \\sigma^2 = \\tfrac{9+1+1+9}{4} = 5,\\ \\frac{2-5}{\\sqrt5} \\approx -1.342'}</M>}
        />
        <MCQ
          id="tf-heads"
          prompt={<>A block has <M>{'d = 768'}</M> and 12 heads. You change it to 24 heads. What happens?</>}
          choices={[
            { t: 'Parameters double, because there are twice as many heads', why: 'Each head gets half as many columns (32 instead of 64), so the total width is still 768.' },
            { t: 'Parameters stay the same; each head works in 32 dimensions instead of 64', ok: true, why: 'The four d × d attention matrices are just sliced more finely. What does grow is the number of n × n attention-weight matrices held in memory while running.' },
            { t: 'Parameters halve, because each head is smaller', why: 'There are twice as many of the half-size heads, so nothing is lost.' },
          ]}
        />
        <MCQ
          id="tf-mix"
          prompt="Which part of the block can move information from the token “cat” into the token “sat”?"
          choices={[
            { t: 'The MLP', why: 'The MLP transforms each row on its own; cat’s numbers never enter sat’s computation there.' },
            { t: 'Layer norm', why: 'Layer norm uses only the row’s own mean and spread.' },
            { t: 'Multi-head attention', ok: true, why: 'Attention is the only step where row i’s output is a weighted mix of other rows (the values of every token it attends to).' },
            { t: 'The residual add', why: 'It adds each token’s update to that same token’s row.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Stack these blocks, add a causal mask and a softmax over the vocabulary, and you have a language model. The MLP holds two thirds of each block; mixture of experts keeps many MLPs and lets
        each token use only a few.
      </Callout>
    </>
  )
}
