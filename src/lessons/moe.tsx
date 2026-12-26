import { useState } from 'react'
import type { Mat } from '../math/linalg'
import { auxLoss, capacity, dispatch, moeCost, route } from '../math/moe'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

/* ---------- Sixteen tokens in a 2-D embedding plane, four experts ---------- */
const WORDS = ['the', 'old', 'fox', 'ran', 'past', 'a', 'red', 'barn', 'as', 'rain', 'fell', 'on', 'wet', 'hay', 'at', 'dusk']
const X: Mat = [[1, 0], [1.6, 0.7], [0.4, 1.5], [-1.3, 1.2], [1.8, -0.6], [-0.7, -1.6], [2.2, 0.2], [0.9, 1.1], [-1.9, 0.3], [0.2, -1.9], [1.2, -1.3], [-0.2, 1.9], [1.3, 0.4], [-1.4, -0.4], [0.6, -0.3], [-0.9, 1.8]]
const NE = 4
const EC = ['var(--ca)', 'var(--cb)', 'var(--cd)', 'var(--ce)']
const W0: Mat = [[2, 0.3], [1, 1.8], [0, -2], [-1, 0.6]]
const PRESETS: Record<string, Mat> = {
  Balanced: [[1.6, 2], [-1.2, 2.3], [2.1, 0.3], [-0.5, -2.1]],
  Lopsided: [[2.4, 0.6], [0.5, 0.6], [0.2, -0.6], [-0.4, 0.1]],
}
const sub = ['₁', '₂', '₃', '₄']

/** Angular wedges of the plane won by each expert. With no router bias only a token's direction decides the winner. */
function wedges(W: Mat) {
  const win = (a: number) => {
    const z = W.map((w) => w[0] * Math.cos(a) + w[1] * Math.sin(a))
    return z.indexOf(Math.max(...z))
  }
  const out: { e: number; pts: number[][] }[] = []
  const N = 360
  for (let i = 0; i <= N; i++) {
    const a = (i / N) * 2 * Math.PI
    const e = win(a)
    const p = [6 * Math.cos(a), 6 * Math.sin(a)]
    if (!out.length || out[out.length - 1].e !== e) out.push({ e, pts: [[0, 0], ...(out.length ? [out[out.length - 1].pts[out[out.length - 1].pts.length - 1]] : []), p] })
    else out[out.length - 1].pts.push(p)
  }
  return out
}

const CH = 17
/** Each expert's buffer as a bucket with C slots. Tokens fill it in arrival order; late arrivals spill over the rim and are dropped. */
function Buckets({ top, gates, d, C, sel }: { top: number[][]; gates: number[][]; d: ReturnType<typeof dispatch>; C: number; sel: number }) {
  const bw = 60
  const gap = 14
  const x0 = 8
  const H = 330
  const base = H - 34
  const tall = Math.max(C, ...d.demand) + 0.6
  const sh = Math.min(CH, (base - 20) / tall)
  const rim = base - C * sh
  const chips: { key: string; t: number; r: number; e: number; x: number; y: number; kept: boolean }[] = []
  for (let e = 0; e < NE; e++) {
    const x = x0 + e * (bw + gap)
    d.slots[e].forEach((s, j) => chips.push({ key: `${s.t}-${s.r}`, t: s.t, r: s.r, e, x: x + 3, y: base - (j + 1) * sh, kept: true }))
    d.over[e].forEach((s, j) => chips.push({ key: `${s.t}-${s.r}`, t: s.t, r: s.r, e, x: x + 3, y: rim - 5 - (j + 1) * sh, kept: false }))
  }
  chips.sort((a, b) => (a.key < b.key ? -1 : 1))
  return (
    <svg viewBox={`0 0 ${x0 * 2 + NE * bw + (NE - 1) * gap} ${H}`} width="100%" style={{ display: 'block', maxWidth: 330 }} role="img" aria-label={`Expert buffers with capacity ${C}. ${d.dropped} assignments dropped.`}>
      {EC.map((c, e) => {
        const x = x0 + e * (bw + gap)
        return (
          <g key={e}>
            <path d={`M${x} ${rim - 4}V${base + 2}H${x + bw}V${rim - 4}`} fill="color-mix(in oklab, var(--paper-2) 60%, transparent)" stroke="var(--ink-4)" strokeWidth={1.2} />
            <line x1={x - 4} x2={x + bw + 4} y1={rim} y2={rim} stroke="var(--ink-2)" strokeDasharray="3 3" strokeWidth={1} style={{ transition: 'all 420ms var(--ease)' }} />
            <text x={x + bw / 2} y={base + 17} textAnchor="middle" style={{ font: '600 12px var(--sans)', fill: c }}>
              Expert {e + 1}
            </text>
            <text x={x + bw / 2} y={base + 30} textAnchor="middle" style={{ font: '10.5px var(--mono)', fill: d.demand[e] > C ? 'var(--neg)' : 'var(--ink-3)' }}>
              {d.demand[e]} / {C}
            </text>
          </g>
        )
      })}
      {chips.map((c) => {
        const g = gates[c.t][c.r]
        return (
          <g key={c.key} style={{ transform: `translate(${c.x}px, ${c.y}px)`, transition: 'transform 480ms cubic-bezier(0.2, 0.7, 0.2, 1)' }}>
            <rect
              width={bw - 6}
              height={Math.max(2, sh - 2)}
              rx={3}
              fill={c.kept ? EC[c.e] : 'var(--sheet)'}
              fillOpacity={c.kept ? 0.22 + 0.6 * g : 1}
              stroke={c.t === sel ? 'var(--ink)' : c.kept ? EC[c.e] : 'var(--ink-3)'}
              strokeWidth={c.t === sel ? 1.8 : 0.8}
              strokeDasharray={c.kept ? undefined : '3 2'}
            />
            {sh >= 11 && (
              <text x={(bw - 6) / 2} y={sh / 2 + 2.5} textAnchor="middle" style={{ font: `${Math.min(10.5, sh - 4)}px var(--sans)`, fill: c.kept ? 'var(--ink)' : 'var(--ink-3)', textDecoration: c.kept ? undefined : 'line-through' }}>
                {WORDS[c.t]}
                {top[0].length > 1 ? (c.r === 0 ? ' ¹' : ' ²') : ''}
              </text>
            )}
          </g>
        )
      })}
      {d.dropped > 0 && (
        <text x={x0} y={12} style={{ font: '10.5px var(--sans)', fill: 'var(--neg)' }}>
          Above the dashed rim: dropped ({d.dropped})
        </text>
      )}
    </svg>
  )
}

/** Router probabilities for every token: four bars each, chosen experts in colour, dropped choices hollow. */
function Strip({ probs, top, kept, sel, onSel }: { probs: Mat; top: number[][]; kept: boolean[][]; sel: number; onSel: (t: number) => void }) {
  const W = 560
  const gw = W / WORDS.length
  const bh = 46
  return (
    <svg viewBox={`0 0 ${W} 74`} width="100%" style={{ display: 'block', marginTop: 10 }} role="group" aria-label="Router probabilities per token">
      {probs.map((p, t) => (
        <g key={t} role="button" tabIndex={0} aria-label={`Select token ${WORDS[t]}`} onClick={() => onSel(t)} onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), onSel(t))} style={{ cursor: 'pointer', outline: 'none' }}>
          <rect x={t * gw + 1} y={0} width={gw - 2} height={72} rx={4} fill={t === sel ? 'var(--paper-2)' : 'transparent'} />
          {p.map((v, e) => {
            const r = top[t].indexOf(e)
            const chosen = r >= 0
            const drop = chosen && !kept[t][r]
            const x = t * gw + 4 + e * ((gw - 8) / NE)
            return (
              <rect
                key={e}
                x={x}
                y={6}
                width={(gw - 8) / NE - 1.5}
                height={bh}
                rx={1}
                fill={chosen && !drop ? EC[e] : drop ? 'none' : 'var(--ink-4)'}
                fillOpacity={chosen ? 0.9 : 0.45}
                stroke={drop ? EC[e] : 'none'}
                strokeDasharray="2 1.5"
                style={{ transformBox: 'fill-box', transformOrigin: 'bottom', transform: `scaleY(${Math.max(0.02, v)})`, transition: 'transform 320ms var(--ease)' }}
              />
            )
          })}
          <text x={t * gw + gw / 2} y={66} textAnchor="middle" style={{ font: `${t === sel ? 600 : 400} 10px var(--sans)`, fill: t === sel ? 'var(--ink)' : 'var(--ink-3)' }}>
            {WORDS[t]}
          </text>
        </g>
      ))}
    </svg>
  )
}

export function RouterFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('moe-router', { W: W0, k: 1, cf: 1, tok: 0 })
  const r = route(X, st.W, st.k)
  const C = capacity(X.length, NE, st.k, st.cf)
  const d = dispatch(r.top, NE, C)
  const bal = auxLoss(r.probs, r.top, NE)
  const t = st.tok
  const v = (x: number[], dg = 2) => `(${x.map((a) => fmt(a, dg)).join(',\\,')})`
  const pmax = r.probs.map((p) => Math.max(...p))
  const live = [
    `\\mathbf z &= (\\mathbf w_e\\cdot\\mathbf x) = ${v(r.logits[t])}`,
    `\\mathbf p &= \\text{softmax}(\\mathbf z) = ${v(r.probs[t])}`,
    `\\text{top-}${st.k} &: ${r.top[t].map((e) => `\\text{E}_{${e + 1}}`).join(',\\ ')}`,
    `g &= ${v(r.gates[t], 3)}${r.top[t].some((_, k) => !d.kept[t][k]) ? '\\quad\\text{(some dropped)}' : ''}`,
  ].join('\\\\')
  const auxTex = `\\mathcal L_{\\text{aux}} = 4\\textstyle\\sum_e f_eP_e = 4(${bal.f.map((f, e) => `${fmt(f, 2)}\\cdot${fmt(bal.P[e], 2)}`).join('+')}) = \\mathbf{${fmt(bal.loss, 3)}}`
  const slots = NE * C
  const used = d.slots.reduce((a, s) => a + s.length, 0)
  return (
    <Figure
      no={no}
      title="A router sends sixteen tokens to four experts"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\text{capacity factor } c_f" value={st.cf} min={0.5} max={2} step={0.05} color="var(--ca)" onChange={(cf) => set((s) => ({ ...s, cf }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}${live}\\end{aligned}`, true) }} />
          <Readout
            rows={[
              [<>Capacity per expert <M>{'C = \\lceil c_f\\,k\\,n/E\\rceil'}</M></>, <M>{`\\lceil ${fmt(st.cf, 2)}\\cdot${st.k}\\cdot16/4\\rceil = ${C}`}</M>],
              ['Assignments dropped', <b style={{ color: d.dropped ? 'var(--neg)' : 'var(--pos)' }}>{d.dropped}</b>],
              ['Slots used / reserved', `${used} / ${slots}`],
            ]}
          />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(auxTex, true) }} />
          <div className="hint">
            Drag an arrow tip to move an expert’s router vector. The coloured wedge is the set of directions that expert wins. Raising <M>{'c_f'}</M> stops drops but reserves slots that sit empty.
          </div>
        </>
      }
      foot={
        <>
          <span>Experts per token</span>
          <Seg value={st.k} label="k" options={[{ v: 1, l: 'k = 1' }, { v: 2, l: 'k = 2' }]} onChange={(k) => set((s) => ({ ...s, k }))} />
          <span>Router</span>
          <Seg value="" label="Router presets" options={[{ v: 'Default', l: 'Default' }, ...Object.keys(PRESETS).map((k) => ({ v: k, l: k }))]} onChange={(k) => set((s) => ({ ...s, W: k === 'Default' ? W0 : PRESETS[k] }))} />
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, alignItems: 'flex-end' }}>
        <div style={{ flex: '1 1 260px', maxWidth: 340, minWidth: 0 }}>
          <Plot dom={[-2.8, 2.8, -2.4, 2.4]} equal maxH={320} label="Token embeddings and router vectors" xlabel="x₁" ylabel="x₂">
            {(s) => (
              <>
                {wedges(st.W).map((w, i) => (
                  <path key={i} d={pathOf(s, w.pts) + 'Z'} fill={EC[w.e]} fillOpacity={0.09} stroke="none" />
                ))}
                {X.map((x, i) => {
                  const kept = d.kept[i][0]
                  const e = r.top[i][0]
                  return (
                    <g key={i} onClick={() => set((q) => ({ ...q, tok: i }))} style={{ cursor: 'pointer' }}>
                      {i === t && <circle cx={s.x(x[0])} cy={s.y(x[1])} r={10} fill="none" stroke="var(--ink)" strokeWidth={1.2} />}
                      <circle
                        cx={s.x(x[0])}
                        cy={s.y(x[1])}
                        r={5}
                        fill={kept ? EC[e] : 'var(--sheet)'}
                        fillOpacity={kept ? 0.3 + 0.7 * pmax[i] : 1}
                        stroke={kept ? EC[e] : 'var(--ink-3)'}
                        strokeDasharray={kept ? undefined : '2 2'}
                        strokeWidth={1.3}
                        style={{ transition: 'fill 300ms, fill-opacity 300ms' }}
                      />
                      {i === t && (
                        <text x={s.x(x[0]) + 12} y={s.y(x[1]) + 4} style={{ font: '600 11.5px var(--sans)', fill: 'var(--ink)' }}>
                          {WORDS[i]}
                        </text>
                      )}
                    </g>
                  )
                })}
                {st.W.map((w, e) => (
                  <g key={e}>
                    <Arrow s={s} from={[0, 0]} to={w} color={EC[e]} width={1.6} head={8} />
                    <text x={s.x(w[0]) + (w[0] >= 0 ? 9 : -22)} y={s.y(w[1]) - 9} style={{ font: 'italic 600 13px var(--serif)', fill: EC[e] }}>
                      w{sub[e]}
                    </text>
                    <Handle s={s} x={w[0]} y={w[1]} r={5.5} color={EC[e]} label={`Router vector of expert ${e + 1}`} onMove={(a, b) => set((q) => ({ ...q, W: q.W.map((u, j) => (j === e ? [+a.toFixed(2), +b.toFixed(2)] : u)) }))} />
                  </g>
                ))}
              </>
            )}
          </Plot>
        </div>
        <div style={{ flex: '1 1 240px', minWidth: 0 }}>
          <Buckets top={r.top} gates={r.gates} d={d} C={C} sel={t} />
        </div>
      </div>
      <Strip probs={r.probs} top={r.top} kept={d.kept} sel={t} onSel={(tok) => set((q) => ({ ...q, tok }))} />
      <div className="hint" style={{ marginTop: 6 }}>
        Bars: each token’s four router probabilities. Coloured bars are the chosen experts, hollow ones were chosen but dropped. A token’s dot is fainter when its router is unsure.
      </div>
    </Figure>
  )
}

/* ---------- Stored versus used: every tile is one expert MLP ---------- */
const CPRE: Record<string, { E: number; k: number }> = { Dense: { E: 1, k: 1 }, 'Mixtral-like': { E: 8, k: 2 }, 'Switch-like': { E: 128, k: 1 }, 'DeepSeek-like': { E: 256, k: 8 } }
const D_MODEL = 4096
const bil = (x: number) => (x >= 1e9 ? `${(x / 1e9).toFixed(2)}B` : `${(x / 1e6).toFixed(0)}M`)

function pick(E: number, k: number, tok: number) {
  const g = mulberry32(31 * tok + 7)
  const idx = Array.from({ length: E }, (_, i) => i)
  for (let i = E - 1; i > 0; i--) {
    const j = Math.floor(g() * (i + 1))
    ;[idx[i], idx[j]] = [idx[j], idx[i]]
  }
  return new Set(idx.slice(0, Math.min(k, E)))
}

export function CostFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('moe-cost', { E: 8, k: 2 })
  const [tok, setTok] = useState(0)
  const [playing, setPlaying] = useState(false)
  useLoop(() => setTok((x) => x + 1), playing, 2)
  const k = Math.min(st.k, st.E)
  const c = moeCost(D_MODEL, st.E, k)
  const on = pick(st.E, k, tok)
  const cols = Math.min(st.E, 16)
  const rows = Math.ceil(st.E / cols)
  const W = 560
  const tw = (W - 70) / 16
  const th = Math.min(26, 150 / rows)
  const ratio = c.total / c.active
  const bar = (v: number) => Math.max(2, (v / c.total) * (W - 150))
  return (
    <Figure
      no={no}
      title="Parameters stored versus parameters used per token"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setTok(0), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="E\ \text{(experts)}" value={st.E} min={1} max={256} step={1} digits={0} color="var(--ca)" onChange={(E) => set((s) => ({ ...s, E }))} />
          <Slider label="k\ \text{(active per token)}" value={st.k} min={1} max={8} step={1} digits={0} color="var(--cd)" onChange={(kk) => set((s) => ({ ...s, k: kk }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\text{stored} &= 4d^2 + E\\cdot 8d^2\\\\ \\text{used} &= 4d^2 + k\\cdot 8d^2\\\\ \\frac{\\text{stored}}{\\text{used}} &= \\frac{4 + 8\\cdot${st.E}}{4 + 8\\cdot${k}} \\approx ${fmt(ratio, 1)}\\end{aligned}`, true) }} />
          <Readout
            rows={[
              ['One expert MLP', bil(c.expert)],
              ['Stored per layer', bil(c.total)],
              ['Used per token per layer', bil(c.active)],
              ['Compute per token', `≈ ${bil(2 * c.active)} FLOPs`],
            ]}
          />
          <div className="hint">Width d = 4,096 and an MLP 4d wide, for one layer. Router weights (d × E) are included but tiny.</div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={() => setTok((x) => x + 1)} stepLabel="Next token" onReset={() => (setPlaying(false), setTok(0))} counter={`token ${tok + 1}`} />
          <Seg value="" label="Presets" options={Object.keys(CPRE).map((x) => ({ v: x, l: x }))} onChange={(x) => set(CPRE[x])} />
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${rows * (th + 3) + 120}`} width="100%" style={{ display: 'block' }} role="img" aria-label={`${st.E} expert tiles, ${k} lit for the current token`}>
        <text x={0} y={12} style={{ font: '10.5px var(--sans)', fill: 'var(--ink-3)' }}>
          Shared attention
        </text>
        <rect x={0} y={20} width={tw * 0.9} height={th / 2} rx={2} fill="var(--cb)" fillOpacity={0.75} />
        <text x={70} y={12} style={{ font: '10.5px var(--sans)', fill: 'var(--ink-3)' }}>
          {st.E} expert MLPs (each twice attention’s area). Lit: the {k} this token uses.
        </text>
        {Array.from({ length: st.E }, (_, e) => {
          const lit = on.has(e)
          return (
            <rect
              key={e}
              x={70 + (e % cols) * tw}
              y={20 + Math.floor(e / cols) * (th + 3)}
              width={tw - 3}
              height={th}
              rx={2}
              fill="var(--ca)"
              fillOpacity={lit ? 0.85 : 0.07}
              stroke={lit ? 'var(--ca)' : 'var(--ink-4)'}
              strokeWidth={0.8}
              style={{ transition: 'fill-opacity 260ms var(--ease)' }}
            />
          )
        })}
        {[
          { y: rows * (th + 3) + 46, v: c.total, l: 'Stored', c: 'var(--ink-3)', op: 0.35 },
          { y: rows * (th + 3) + 82, v: c.active, l: 'Used per token', c: 'var(--ca)', op: 0.85 },
        ].map((b) => (
          <g key={b.l}>
            <text x={0} y={b.y + 13} style={{ font: '11.5px var(--sans)', fill: 'var(--ink-2)' }}>
              {b.l}
            </text>
            <rect x={100} y={b.y} width={bar(b.v)} height={18} rx={3} fill={b.c} fillOpacity={b.op} style={{ transition: 'width 420ms var(--ease)' }} />
            <text x={100 + bar(b.v) + 6} y={b.y + 13} style={{ font: '11px var(--mono)', fill: 'var(--ink-2)' }}>
              {bil(b.v)}
            </text>
          </g>
        ))}
      </svg>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <RouterFigure />
    <CostFigure />
  </>
)

export default function MoE() {
  return (
    <>
      <Question>A dense model runs every one of its parameters for every token. Could a model store eight times more parameters while spending about the same compute per token?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          In a transformer block the MLP holds two thirds of the parameters, and every token passes through all of it. A <em>mixture of experts</em> (MoE) replaces that one MLP with several
          MLPs, the experts, plus a tiny router that sends each token to just one or two of them.
        </p>
        <p>
          The model now stores <M>E</M> MLPs but each token pays for only <M>k</M>. The catch is traffic. If the router favours one expert, that expert is swamped while others sit idle. Hardware
          gives each expert a fixed number of slots per batch (its capacity), and tokens that arrive at a full expert are dropped.
        </p>
      </Section>

      <Predict
        prompt="In Figure 1, Expert 1 attracts 6 of the 16 tokens but has room for only 4. What happens to the other two?"
        answer={1}
        options={['They wait for the next batch', 'They skip the expert and continue unchanged', 'They move to their second-choice expert']}
        reveal="Look above the dashed rim of Expert 1. With top-1 routing the late arrivals get no expert output at all; the residual connection carries them past the layer unchanged."
      />
      <RouterFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          <strong>The router.</strong> Each expert <M>e</M> owns a router vector <M>{'\\mathbf w_e'}</M> (the arrows). For a token <M>{'\\cb{\\mathbf x}'}</M> the router scores every expert
          with a dot product and turns the scores into probabilities with a <Term t="softmax">softmax</Term>:
        </p>
        <MB>{'z_e = \\mathbf w_e\\cdot\\cb{\\mathbf x}, \\qquad p_e = \\frac{e^{z_e}}{\\sum_{j=1}^{E} e^{z_j}}'}</MB>
        <p>
          Read: “score each expert by how well the token lines up with its vector, then share out probability by those scores”. Scaling <M>{'\\mathbf x'}</M> scales every score equally, so only
          its direction decides the winner: hence the wedges. Distance from the centre makes the softmax more confident.
        </p>
        <p>
          <strong>Top-k and gates.</strong> Let <M>{'T(\\mathbf x)'}</M> be the <M>k</M> experts with the largest <M>{'p_e'}</M>. Only they run, and their outputs are blended:
        </p>
        <MB>{'\\cd{\\mathbf y} = \\sum_{e\\in T(\\mathbf x)} g_e\\,\\text{MLP}_e(\\cb{\\mathbf x}), \\qquad g_e = \\frac{p_e}{\\sum_{j\\in T(\\mathbf x)} p_j}'}</MB>
        <p>Read: “run only the chosen experts and mix their answers by the router’s probabilities, rescaled to add to 1”. The other <M>{'E-k'}</M> experts cost nothing for this token.</p>
        <p>
          <strong>Capacity.</strong> With <M>n</M> tokens in a batch, a perfectly fair router gives each expert <M>{'kn/E'}</M> assignments. Each expert reserves a little more:
        </p>
        <MB>{'C = \\left\\lceil \\ca{c_f}\\cdot\\frac{k\\,n}{E}\\right\\rceil'}</MB>
        <p>
          Read: “fair share times a safety margin <M>{'\\ca{c_f}'}</M>, rounded up”. Slots are filled first come, first served (all first choices before any second choice). Fixed slots let the
          hardware use fixed-size arrays; the price is that overflow is dropped and unused slots are wasted work.
        </p>
        <p>
          <strong>The balancing loss.</strong> Nothing in the task loss tells the router to share. So training adds (Switch Transformer, 2021)
        </p>
        <MB>{'\\mathcal L_{\\text{aux}} = E\\sum_{e=1}^{E} f_e\\,P_e, \\qquad f_e = \\frac{\\#\\{\\text{assignments to } e\\}}{k\\,n}, \\quad P_e = \\frac1n\\sum_{t=1}^{n} p_e(\\mathbf x_t)'}</MB>
        <p>
          <M>{'f_e'}</M> is the share of traffic expert <M>e</M> actually received; <M>{'P_e'}</M> is the average probability the router gave it. The total loss is the task loss plus about{' '}
          <M>{'0.01\\,\\mathcal L_{\\text{aux}}'}</M>. Why a product? <M>{'f_e'}</M> comes from counting top-k winners, which has no gradient. <M>{'P_e'}</M> is smooth, and the derivative of the loss with respect to it is{' '}
          <M>{'E f_e'}</M>: the busiest experts get their probabilities pushed down hardest.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Reset Figure 1 and look at the token <b>the</b>, which sits at <M>{'\\mathbf x = (1, 0)'}</M>. The router vectors are <M>{'\\mathbf w_1 = (2, 0.3)'}</M>, <M>{'\\mathbf w_2 = (1, 1.8)'}</M>,{' '}
            <M>{'\\mathbf w_3 = (0, -2)'}</M>, <M>{'\\mathbf w_4 = (-1, 0.6)'}</M>.
          </p>
          <ol>
            <li>
              Scores: with <M>{'\\mathbf x = (1, 0)'}</M> each dot product is just the first component, so <M>{'\\mathbf z = (2, 1, 0, -1)'}</M>.
            </li>
            <li>
              Exponentials: <M>{'e^2 = 7.389,\\ e^1 = 2.718,\\ e^0 = 1,\\ e^{-1} = 0.368'}</M>, total <M>{'11.475'}</M>.
            </li>
            <li>
              Probabilities: <M>{'\\mathbf p = (0.644,\\ 0.237,\\ 0.087,\\ 0.032)'}</M>. With <M>{'k = 1'}</M> the token goes to Expert 1 with gate 1.
            </li>
            <li>
              Switch to <M>{'k = 2'}</M>: Experts 1 and 2, with gates <M>{'0.644/0.881 = 0.731'}</M> and <M>{'0.237/0.881 = 0.269'}</M>.
            </li>
            <li>
              Capacity at <M>{'k = 2,\\ c_f = 1'}</M>: <M>{'C = \\lceil 1\\cdot 2\\cdot 16/4\\rceil = 8'}</M>. The readout and the bucket rims agree.
            </li>
          </ol>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why the balancing loss is smallest when traffic is even">
        <p>
          While training, the router’s soft probabilities and its hard counts move together, so take <M>{'f_e \\approx P_e'}</M>. The probabilities add to 1. Write each as the fair share plus a
          leftover <M>{'\\delta_e'}</M>:
        </p>
        <Steps
          rows={[
            ['\\mathcal L_{\\text{aux}} \\approx E\\sum_e P_e^2', 'Replace each f_e by P_e.'],
            ['P_e = \\tfrac1E + \\delta_e, \\qquad \\sum_e \\delta_e = 0', 'The P_e sum to 1, and so do E copies of 1/E, so the leftovers sum to 0.'],
            ['\\sum_e P_e^2 = \\sum_e \\Big(\\tfrac{1}{E^2} + \\tfrac{2\\delta_e}{E} + \\delta_e^2\\Big) = \\tfrac1E + \\tfrac2E\\sum_e\\delta_e + \\sum_e \\delta_e^2', 'Expand each square like (a + b)².'],
            ['= \\tfrac1E + \\sum_e \\delta_e^2', 'The middle sum is zero.'],
            ['\\mathcal L_{\\text{aux}} \\approx 1 + E\\sum_e \\delta_e^2 \\;\\ge\\; 1', 'Multiply by E. Squares are never negative, so the minimum 1 needs every δ_e = 0: perfectly even routing.'],
          ]}
        />
        <p>
          At the other extreme, one expert with <M>{'P_1 = f_1 = 1'}</M> gives <M>{'\\mathcal L_{\\text{aux}} = E\\cdot 1\\cdot 1 = E'}</M>, here 4. Try the presets in Figure 1 with <M>{'k = 1, c_f = 1'}</M>:{' '}
          <em>Balanced</em> sends 4 tokens to each expert and scores exactly 1; <em>Lopsided</em> drops five tokens and scores about 1.38.
        </p>
      </Section>

      <Section id="cost" no="§5" title="Compute follows k, memory follows E">
        <p>
          Each expert here is a full MLP of <M>{'8d^2'}</M> weights; attention (<M>{'4d^2'}</M>) is shared by every token. Raising <M>E</M> grows what must be stored; only <M>k</M> sets what
          each token computes. Press Play: every token lights a different set of <M>k</M> tiles, yet always the same number.
        </p>
        <CostFigure no="2" />
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Mixtral 8×7B</strong> has 8 experts per layer and routes each token to 2. It stores 46.7 billion parameters but uses about 12.9 billion per token, so it runs at the speed of
            a 13B dense model.
          </p>
          <p>
            <strong>Switch Transformer</strong> used top-1 routing, the capacity factor and the balancing loss of §2, scaling to over a trillion parameters. DeepSeek-V3 stores 671 billion
            parameters and activates 37 billion, with 256 small routed experts (8 per token) plus one shared expert every token uses.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Expert parallelism.</strong> In practice different experts live on different GPUs, and tokens are shipped between them in an all-to-all exchange. Capacity exists so that
            every buffer in that exchange has a fixed size.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Reading “8×7B” as 56B stored and 7B used.</strong> Only the MLPs are copied; attention and embeddings are shared. Mixtral stores 46.7B and uses about 12.9B per token.
            </>,
            <>
              <strong>“MoE saves memory.”</strong> Every expert must be held in memory, so storage grows with <M>E</M>. MoE saves compute per token, not memory.
            </>,
            <>
              <strong>Expecting tidy topic experts.</strong> Studies of some trained routers (including Mixtral’s) find little specialization by subject such as maths or biology:
              routing mostly follows lower-level patterns such as token type. Others, such as OLMoE’s, do find experts that favour certain subjects. It depends on the model, so check before you assume it.
            </>,
            <>
              <strong>Dropping the balancing loss.</strong> An expert that receives more tokens gets more training, gets better, and wins even more tokens. Without the loss routing tends to
              collapse onto a few experts.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="moe-cap"
          prompt={<>A batch of <M>{'n = 1024'}</M> tokens is routed to <M>{'E = 8'}</M> experts with <M>{'k = 2'}</M> and capacity factor 1.25. How many slots does each expert reserve?</>}
          answer={320}
          tol={0}
          hint="Fair share kn/E first, then multiply by 1.25 and round up."
          solution={<M>{'C = \\lceil 1.25\\cdot 2\\cdot 1024/8\\rceil = \\lceil 320\\rceil = 320'}</M>}
        />
        <NumQ
          id="moe-aux"
          prompt={<>Two experts. Traffic shares <M>{'f = (0.75, 0.25)'}</M>, mean router probabilities <M>{'P = (0.6, 0.4)'}</M>. What is <M>{'\\mathcal L_{\\text{aux}}'}</M>?</>}
          answer={1.1}
          tol={0.002}
          hint="E times the sum of f_e·P_e, with E = 2."
          solution={<M>{'2\\,(0.75\\cdot0.6 + 0.25\\cdot0.4) = 2\\,(0.45 + 0.10) = 1.1'}</M>}
        />
        <MCQ
          id="moe-active"
          prompt="A layer has shared attention with S parameters and 8 experts with M parameters each. Routing is top-2. How many parameters does one token use in this layer?"
          choices={[
            { t: 'S + 8M', why: 'That is what is stored. Six of the eight experts never run for this token.' },
            { t: 'S + 2M', ok: true, why: 'Attention is shared by every token; of the experts, only the top 2 run.' },
            { t: '2M', why: 'The token still passes through the shared attention.' },
            { t: '(S + 8M)/4', why: 'Only the expert part is divided; attention runs in full.' },
          ]}
        />
        <MCQ
          id="moe-why"
          prompt={<>Why does the balancing loss multiply the traffic share <M>{'f_e'}</M> by the mean probability <M>{'P_e'}</M>, instead of just penalizing uneven <M>{'f_e'}</M>?</>}
          choices={[
            { t: 'Because f_e is a count, which has no gradient', ok: true, why: 'Gradient descent needs a smooth quantity. f_e only weights how hard each expert’s probability is pushed down.' },
            { t: 'Because P_e is always equal to f_e', why: 'They are close during training but not equal: one is a hard count, the other an average of soft probabilities.' },
            { t: 'To make the loss larger when routing is balanced', why: 'Balanced routing gives exactly 1, the smallest value when f_e and P_e move together (§4).' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Experts and routers still learn from labelled targets. Contrastive learning removes the labels: a model learns useful embeddings just by pulling two views of the same thing together
        and pushing everything else apart.
      </Callout>
    </>
  )
}
