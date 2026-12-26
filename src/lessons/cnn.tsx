import { useRef, useState, type ReactElement } from 'react'
import { convParams, cornerDemo, denseParams, dependencies, layerSizes, pathCounts, receptiveField, type ConvLayer } from '../math/cnn'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { M, MB, fmt, tex } from '../ui/Tex'

/* ---------- Figure 1: the receptive-field cone ---------- */

const N0 = 40
const PRESETS: Record<string, ConvLayer[]> = {
  '3×3 stack': [1, 2, 3].map(() => ({ k: 3, s: 1, d: 1 })),
  Strided: [1, 2, 3].map(() => ({ k: 3, s: 2, d: 1 })),
  Dilated: [1, 2, 4].map((d) => ({ k: 3, s: 1, d })),
  'Worked example': [{ k: 3, s: 1, d: 1 }, { k: 3, s: 2, d: 1 }, { k: 3, s: 1, d: 2 }],
}
const LIM = { k: [1, 7], s: [1, 3], d: [1, 4] } as const
const GLIDE = 'transform 420ms cubic-bezier(.2,.8,.2,1), opacity 300ms'
const lbl = { font: '12px var(--sans)', fill: 'var(--ink-3)' }

function Stepper({ v, min, max, onChange, label }: { v: number; min: number; max: number; onChange: (v: number) => void; label: string }) {
  const b = { height: 24, padding: '0 7px' }
  return (
    <span style={{ display: 'inline-flex', alignItems: 'center' }}>
      <button className="btn ghost" style={b} aria-label={`Decrease ${label}`} disabled={v <= min} onClick={() => onChange(v - 1)}>
        −
      </button>
      <b style={{ minWidth: 14, textAlign: 'center', font: '600 13px var(--mono)', color: 'var(--ca)' }}>{v}</b>
      <button className="btn ghost" style={b} aria-label={`Increase ${label}`} disabled={v >= max} onClick={() => onChange(v + 1)}>
        +
      </button>
    </span>
  )
}

export function RFFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('cnn-rf', { layers: PRESETS['3×3 stack'], paths: true })
  const [hover, setHover] = useState<{ l: number; j: number } | null>(null)
  const [playing, setPlaying] = useState(false)
  const L = st.layers
  const n = layerSizes(N0, L)
  const { r, J } = receptiveField(L)
  const top = [3, 2, 1].find((l) => n[l] > 0) ?? 0
  const sel = hover && hover.l <= top && hover.j < n[hover.l] ? hover : top ? { l: top, j: Math.floor((n[top] - 1) / 2) } : null
  useLoop(() => sel && setHover({ l: sel.l, j: (sel.j + 1) % n[sel.l] }), playing && !!sel, 2.5)

  const W = 760
  const ML = 82
  const cw = (W - ML - 8) / N0
  const ch = 15
  const gap = 70
  const yRow = (m: number) => 22 + (3 - m) * gap
  const cx = (m: number, c: number) => ML + (c * J[m] + (r[m] - 1) / 2 + 0.5) * cw
  const barTop = yRow(0) + ch + 8
  const Ht = barTop + 70

  // The cone is drawn once for cell 0 of the selected layer, then slid sideways: weight sharing means every cell has the same cone.
  const l = sel?.l ?? 0
  const sets = sel ? dependencies(L, l, 0) : []
  const counts = sel ? pathCounts(L, l, 0, N0) : []
  const cmax = Math.max(1, ...counts)
  const shift = sel ? sel.j * J[l] * cw : 0
  const lines: ReactElement[] = []
  if (sel)
    for (let m = l; m >= 1; m--)
      for (const c of sets[m])
        for (let t = 0; t < L[m - 1].k; t++) {
          const c2 = c * L[m - 1].s + t * L[m - 1].d
          lines.push(<line key={`${m}-${c}-${t}`} x1={cx(m, c)} y1={yRow(m) + ch} x2={cx(m - 1, c2)} y2={yRow(m - 1)} stroke="var(--cd)" strokeOpacity={0.5} strokeWidth={1} />)
        }
  const cone = sel
    ? [...Array.from({ length: l + 1 }, (_, m) => [cx(m, sets[m][0]) - (m ? cw * 0.42 : cw / 2), yRow(m) + (m === l ? 0 : ch / 2)]), ...Array.from({ length: l + 1 }, (_, q) => {
        const m = l - q
        return [cx(m, sets[m][sets[m].length - 1]) + (m ? cw * 0.42 : cw / 2), yRow(m) + (m === l ? 0 : ch / 2)]
      })]
        .map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`)
        .join('') + 'Z'
    : ''
  const span = sel ? r[l] : 0
  const connected = sel ? sets[0].length : 0
  const setLayer = (i: number, key: 'k' | 's' | 'd', v: number) => set((s) => ({ ...s, layers: s.layers.map((ly, m) => (m === i ? { ...ly, [key]: v } : ly)) }))

  const sym = Array.from({ length: l }, (_, i) => `(\\ca{k_${i + 1}}-1)\\ca{d_${i + 1}}${i ? Array.from({ length: i }, (_, q) => `\\ca{s_${q + 1}}`).join('') : ''}`)
  const num = Array.from({ length: l }, (_, i) => `${L[i].k - 1}\\cdot${L[i].d}${i ? `\\cdot${J[i]}` : ''}`)
  const formula = sel ? `\\begin{aligned} r_${l} &= 1 + ${sym.join(' + ')} \\\\ &= 1 + ${num.join(' + ')} = \\cd{${r[l]}} \\end{aligned}` : 'r = \\text{undefined}'

  return (
    <Figure
      no={no}
      title="The receptive field: which input pixels can reach one cell"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setHover(null), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div style={{ display: 'grid', gridTemplateColumns: 'auto repeat(3, auto)', gap: '2px 6px', alignItems: 'center', justifyContent: 'start' }}>
            <span />
            {(['k', 's', 'd'] as const).map((q) => (
              <span key={q} style={{ textAlign: 'center' }}>
                <M>{`\\ca{${q}}`}</M>
              </span>
            ))}
            {L.map((ly, i) => (
              <div key={i} style={{ display: 'contents' }}>
                <span style={{ color: 'var(--ink-3)' }}>Layer {i + 1}</span>
                {(['k', 's', 'd'] as const).map((q) => (
                  <Stepper key={q} v={ly[q]} min={LIM[q][0]} max={LIM[q][1]} label={`${q} of layer ${i + 1}`} onChange={(v) => setLayer(i, q, v)} />
                ))}
              </div>
            ))}
          </div>
          <div className="hint" style={{ marginTop: -6 }}>
            <M>{'\\ca{k}'}</M> kernel size, <M>{'\\ca{s}'}</M> stride, <M>{'\\ca{d}'}</M> dilation (gap between taps).
          </div>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(formula, true) }} />
          <Readout
            rows={[
              ['Layer widths', n.join(' → ')],
              [<>Receptive field after each layer <M>{'r_0, r_1, r_2, r_3'}</M></>, r.join(', ')],
              [<>Stride product after each layer <M>{'J_0, J_1, J_2, J_3'}</M></>, J.join(', ')],
              ['Pixels actually wired in', sel ? `${connected} of ${span}` : '…'],
            ]}
          />
          {sel && connected < span && <span className="badge warn">Holes: dilation skips some pixels</span>}
          {top < 3 && <span className="badge warn">Layer {top + 1} has no outputs: its kernel is wider than the layer below.</span>}
        </>
      }
      foot={
        <>
          <Seg value="" label="Presets" options={Object.keys(PRESETS).map((k) => ({ v: k, l: k }))} onChange={(k) => (set((s) => ({ ...s, layers: PRESETS[k] })), setHover(null))} />
          <button className="btn" onClick={() => setPlaying(!playing)} disabled={!sel}>
            <Icon name={playing ? 'pause' : 'play'} size={13} /> {playing ? 'Stop sweep' : 'Sweep across'}
          </button>
          <Toggle checked={st.paths} onChange={(b) => set((s) => ({ ...s, paths: b }))}>
            Count paths
          </Toggle>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${Ht}`} width="100%" role="img" aria-label="Three convolution layers above a row of input pixels; hover a cell to see its receptive field" style={{ display: 'block' }} onMouseLeave={() => !playing && setHover(null)}>
        {[3, 2, 1, 0].map((m) => (
          <g key={m}>
            <text x={4} y={yRow(m) + 11} style={{ ...lbl, fill: 'var(--ink-2)' }}>
              {m ? `layer ${m}` : 'input'}
            </text>
            <text x={4} y={yRow(m) + 26} style={{ ...lbl, fontSize: 10.5 }}>
              {n[m]} cells
            </text>
          </g>
        ))}
        {sel && (
          <g style={{ transform: `translateX(${shift}px)`, transition: GLIDE }}>
            <path d={cone} fill="var(--cd)" fillOpacity={0.09} stroke="var(--cd)" strokeOpacity={0.35} strokeWidth={1} />
            {lines}
            {sets.map((s, m) =>
              s.map((c) => (
                <rect key={`h${m}-${c}`} x={cx(m, c) - (m ? cw * 0.41 : cw / 2 - 0.75)} y={yRow(m)} width={m ? cw * 0.82 : cw - 1.5} height={ch} rx={2} fill="var(--cd)" fillOpacity={m === l ? 1 : 0.55} />
              )),
            )}
            {st.paths &&
              counts.map((v, i) =>
                v ? (
                  <rect key={'p' + i} x={ML + i * cw + 1.5} y={barTop + 36 - (36 * v) / cmax} width={cw - 3} height={(36 * v) / cmax} rx={1.5} fill="var(--cd)" fillOpacity={0.35 + 0.65 * (v / cmax)} />
                ) : null,
              )}
            <path d={`M${ML + sets[0][0] * cw} ${barTop + 44}v6H${ML + (sets[0][sets[0].length - 1] + 1) * cw}v-6`} fill="none" stroke="var(--cd)" />
            <text x={ML + ((sets[0][0] + sets[0][sets[0].length - 1] + 1) / 2) * cw} y={barTop + 50 + 4} dy={8} textAnchor="middle" style={{ font: 'italic 600 13px var(--serif)', fill: 'var(--cd)' }}>
              r = {span}
            </text>
          </g>
        )}
        {[0, 1, 2, 3].map((m) =>
          Array.from({ length: n[m] }, (_, c) => (
            <rect
              key={`c${m}-${c}`}
              x={0}
              y={0}
              width={m ? cw * 0.82 : cw - 1.5}
              height={ch}
              rx={2}
              fill={sel && m === l && c === sel.j ? 'none' : 'var(--ink-4)'}
              fillOpacity={0.16}
              stroke={sel && m === l && c === sel.j ? 'var(--ink)' : 'none'}
              strokeWidth={1.5}
              style={{ transform: `translate(${cx(m, c) - (m ? cw * 0.41 : cw / 2 - 0.75)}px, ${yRow(m)}px)`, transition: GLIDE, cursor: m ? 'pointer' : undefined }}
              onMouseEnter={m ? () => (setPlaying(false), setHover({ l: m, j: c })) : undefined}
              onClick={m ? () => setHover({ l: m, j: c }) : undefined}
            />
          )),
        )}
        {st.paths && sel && (
          <text x={4} y={barTop + 30} style={{ ...lbl, fontSize: 10.5 }}>
            paths
          </text>
        )}
      </svg>
      <p className="hint" style={{ margin: '6px 4px 0' }}>
        Hover any cell in layers 1 to 3. Green cells feed it; the bars under the input count how many routes lead from each pixel up to the outlined cell.
      </p>
    </Figure>
  )
}

/* ---------- Figure 2: weight sharing, counted ---------- */

const big = (x: number) => (x < 1e6 ? x.toLocaleString('en-US').replace(/,/g, '{,}') : `${(x / 10 ** Math.floor(Math.log10(x))).toFixed(2)}\\times10^{${Math.floor(Math.log10(x))}}`)
const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹'
const sci = (x: number) => {
  if (x < 1e6) return Math.round(x).toLocaleString('en-US')
  const e = Math.floor(Math.log10(x))
  return `${(x / 10 ** e).toFixed(1)} × 10${String(e).split('').map((c) => SUP[+c]).join('')}`
}
const bytes = (b: number) => (b >= 1e12 ? `${fmt(b / 1e12, 1)} TB` : b >= 1e9 ? `${fmt(b / 1e9, 1)} GB` : b >= 1e6 ? `${fmt(b / 1e6, 1)} MB` : `${fmt(b / 1e3, 1)} kB`)

export function ParamFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('cnn-params', { h: 224, cin: 3, cout: 64, k: 3 })
  const conv = convParams(st.k, st.cin, st.cout)
  const dense = denseParams(st.h, st.cin, st.cout)
  const W = 640
  const ML = 70
  const lx = (v: number) => ML + (Math.log10(Math.max(1, v)) / 14) * (W - ML - 16)
  const bar = (y: number, v: number, c: string, name: string) => (
    <g>
      <text x={ML - 8} y={y + 17} textAnchor="end" style={{ font: '12.5px var(--sans)', fill: c }}>
        {name}
      </text>
      <rect x={ML} y={y} height={26} rx={3} width={lx(v) - ML} fill={c} fillOpacity={0.85} style={{ transition: 'width 420ms cubic-bezier(.2,.8,.2,1)' }} />
      <text x={Math.min(lx(v) + 6, W - 90)} y={y + 17} style={{ font: '500 11.5px var(--mono)', fill: 'var(--ink)' }}>
        {sci(v)}
      </text>
    </g>
  )
  return (
    <Figure
      no={no}
      title="Parameters: one shared filter bank versus a dense layer"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="H\ \text{(image side, pixels)}" value={st.h} min={8} max={512} log digits={0} color="var(--cb)" onChange={(h) => set((s) => ({ ...s, h: Math.round(h) }))} />
          <div className="ctl">
            <span>
              Kernel <M>{'\\ca{k}'}</M>
            </span>
            <Seg value={st.k} label="Kernel size" options={[1, 3, 5, 7].map((k) => ({ v: k, l: `${k}×${k}` }))} onChange={(k) => set((s) => ({ ...s, k }))} />
          </div>
          <div className="ctl">
            <span>
              Input channels <M>{'C_{in}'}</M>
            </span>
            <Seg value={st.cin} label="Input channels" options={[1, 3, 16].map((c) => ({ v: c, l: String(c) }))} onChange={(cin) => set((s) => ({ ...s, cin }))} />
          </div>
          <div className="ctl">
            <span>
              Output channels <M>{'C_{out}'}</M>
            </span>
            <Seg value={st.cout} label="Output channels" options={[8, 32, 64].map((c) => ({ v: c, l: String(c) }))} onChange={(cout) => set((s) => ({ ...s, cout }))} />
          </div>
          <Readout
            rows={[
              ['Dense ÷ conv', sci(dense / conv)],
              ['Dense weights in memory', bytes(dense * 4)],
            ]}
          />
        </>
      }
    >
      <div
        className="live"
        dangerouslySetInnerHTML={{
          __html: tex(
            `\\begin{aligned} \\cd{\\text{conv}} &= \\ca{k}^2 C_{in}C_{out} + C_{out} = ${st.k}^2\\cdot${st.cin}\\cdot${st.cout} + ${st.cout} = \\cd{${big(conv)}} \\\\ \\text{dense} &= (\\cb{H}^2 C_{in})(\\cb{H}^2 C_{out}) + \\cb{H}^2 C_{out} = ${big(dense)} \\end{aligned}`,
            true,
          ),
        }}
      />
      <svg viewBox={`0 0 ${W} 120`} width="100%" role="img" aria-label="Parameter counts on a logarithmic axis" style={{ display: 'block', marginTop: 8 }}>
        {[0, 2, 4, 6, 8, 10, 12, 14].map((e) => (
          <g key={e}>
            <line x1={lx(10 ** e)} x2={lx(10 ** e)} y1={8} y2={92} stroke="var(--grid)" />
            <text x={lx(10 ** e)} y={108} textAnchor="middle" style={{ font: '10.5px var(--mono)', fill: 'var(--ink-3)' }}>
              {e === 0 ? '1' : sci(10 ** e).replace('1.0 × ', '')}
            </text>
          </g>
        ))}
        {bar(18, conv, 'var(--cd)', 'conv')}
        {bar(56, dense, 'var(--ink-3)', 'dense')}
      </svg>
      <p className="hint" style={{ margin: '4px 4px 0' }}>
        Log axis: each gridline is 100 times the last. Drag <M>{'\\cb{H}'}</M> and watch only the grey bar move.
      </p>
    </Figure>
  )
}

/* ---------- Figure 3: edges, then corners ---------- */

const G = 12
const shape = (f: (i: number, j: number) => boolean) => Array.from({ length: G }, (_, i) => Array.from({ length: G }, (_, j) => (f(i, j) ? 1 : 0)))
const IMAGES: Record<string, number[][]> = {
  Square: shape((i, j) => i >= 3 && i <= 8 && j >= 3 && j <= 8),
  'L shape': shape((i, j) => (j >= 2 && j <= 4 && i >= 2 && i <= 9) || (i >= 7 && i <= 9 && j >= 2 && j <= 9)),
  Plus: shape((i, j) => (i >= 5 && i <= 6 && j >= 1 && j <= 10) || (j >= 5 && j <= 6 && i >= 1 && i <= 10)),
  Diagonal: shape((i, j) => j <= i && i >= 2 && i <= 9 && j >= 2),
}
const KV = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]
const KH = [[-1, -1, -1], [0, 0, 0], [1, 1, 1]]
type Hov = { map: 'e1' | 'e2' | 'c'; i: number; j: number }

function KernelEdit({ K, onChange, name }: { K: number[][]; onChange: (K: number[][]) => void; name: string }) {
  return (
    <div>
      <div style={{ marginBottom: 4 }}>
        <M>{`\\ca{${name}}`}</M> <span className="muted">(click to cycle −1, 0, 1)</span>
      </div>
      <div style={{ display: 'inline-grid', gridTemplateColumns: 'repeat(3, 30px)', gap: 2 }}>
        {K.flatMap((row, a) =>
          row.map((v, b) => (
            <button
              key={a * 3 + b}
              type="button"
              aria-label={`Kernel ${name} row ${a + 1} column ${b + 1}: ${v}`}
              onClick={() => onChange(K.map((r, p) => r.map((w, q) => (p === a && q === b ? (w === 1 ? -1 : w + 1) : w))))}
              style={{ height: 26, border: 0, borderRadius: 3, font: '500 12px var(--mono)', cursor: 'pointer', color: 'var(--ink)', background: v > 0 ? 'color-mix(in oklab, var(--ca) 50%, var(--sheet))' : v < 0 ? 'color-mix(in oklab, var(--ink-3) 40%, var(--sheet))' : 'var(--paper-2)' }}
            >
              {v < 0 ? '−1' : v}
            </button>
          )),
        )}
      </div>
    </div>
  )
}

export function HierarchyFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('cnn-hier', { img: IMAGES.Square, K1: KV, K2: KH })
  const [hov, setHov] = useState<Hov>({ map: 'c', i: 1, j: 1 })
  const paint = useRef<number | null>(null)
  const d = cornerDemo(st.img, st.K1, st.K2)
  const cell = 15
  const X = { img: 8, e1: 222, e2: 392, c: 578 }
  const Y = 40
  const fill = (v: number, c: string) => (v > 0.001 ? `color-mix(in oklab, ${c} ${Math.round(14 + 76 * Math.min(1, v))}%, var(--sheet))` : 'var(--paper-2)')
  const setPix = (i: number, j: number, v: number) => set((s) => ({ ...s, img: s.img.map((r, p) => r.map((w, q) => (p === i && q === j ? v : w))) }))
  const grid = (A: number[][], x0: number, c: string, map?: Hov['map']) =>
    A.map((row, i) =>
      row.map((v, j) => (
        <rect
          key={i * 50 + j}
          x={x0 + j * cell}
          y={Y + i * cell}
          width={cell - 1}
          height={cell - 1}
          rx={1.5}
          fill={fill(v, c)}
          style={{ transition: 'fill 250ms', cursor: 'pointer' }}
          onMouseEnter={map ? () => setHov({ map, i, j }) : () => paint.current !== null && setPix(i, j, paint.current)}
          onPointerDown={
            map
              ? () => setHov({ map, i, j })
              : (e) => {
                  ;(e.currentTarget as Element).releasePointerCapture?.(e.pointerId)
                  paint.current = st.img[i][j] ? 0 : 1
                  setPix(i, j, paint.current)
                }
          }
        />
      )),
    )
  // Highlight boxes: what the hovered unit looks at, in each earlier map.
  const box = (x0: number, i: number, j: number, size: number, c = 'var(--ink)') => <rect x={x0 + j * cell - 1.5} y={Y + i * cell - 1.5} width={size * cell + 2} height={size * cell + 2} rx={3} fill="none" stroke={c} strokeWidth={1.6} pointerEvents="none" />
  const fires = d.c.flat().filter((v) => v > 0).length
  let live = ''
  if (hov.map === 'c') {
    const p1 = d.p1[hov.i]?.[hov.j] ?? 0
    const p2 = d.p2[hov.i]?.[hov.j] ?? 0
    live = `\\begin{aligned} \\cd{c} &= \\mathrm{ReLU}(\\cc{p_1} + \\cc{p_2} - 1) \\\\ &= \\mathrm{ReLU}(${fmt(p1)} + ${fmt(p2)} - 1) = \\cd{${fmt(Math.max(0, p1 + p2 - 1))}} \\end{aligned}`
  } else {
    const k = hov.map === 'e1' ? 1 : 2
    const raw = (k === 1 ? d.raw1 : d.raw2)[hov.i]?.[hov.j] ?? 0
    const m = k === 1 ? d.m1 : d.m2
    live = `\\begin{aligned} \\textstyle\\sum \\ca{K_${k}}\\odot\\cb{P} &= ${fmt(raw, 0)} \\\\ \\cc{e_${k}} = \\min\\!\\left(1, \\tfrac{|${fmt(raw, 0)}|}{${fmt(m, 0)}}\\right) &= \\cc{${fmt(Math.min(1, Math.abs(raw) / m))}} \\end{aligned}`
  }
  const lab = (x: number, t: string, c = 'var(--ink-2)') => (
    <text x={x} y={Y - 10} style={{ font: '12px var(--sans)', fill: c }}>
      {t}
    </text>
  )
  const arrow = (x: number, t: string) => (
    <g>
      <path d={`M${x} ${Y + 75}h22m-6 -4l6 4l-6 4`} fill="none" stroke="var(--ink-4)" strokeWidth={1.2} />
      <text x={x + 11} y={Y + 100} textAnchor="middle" style={{ font: '10.5px var(--sans)', fill: 'var(--ink-3)' }}>
        {t}
      </text>
    </g>
  )
  return (
    <Figure
      no={no}
      title="Hand-set filters: pixels, then edges, then corners"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <KernelEdit K={st.K1} name="K_1" onChange={(K1) => set((s) => ({ ...s, K1 }))} />
          <KernelEdit K={st.K2} name="K_2" onChange={(K2) => set((s) => ({ ...s, K2 }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(live, true) }} />
          <Readout rows={[['Corner units firing', `${fires} of ${d.c.length * (d.c[0]?.length ?? 0)}`]]} />
        </>
      }
      foot={
        <>
          <Seg value="" label="Images" options={Object.keys(IMAGES).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, img: IMAGES[k] }))} />
          <button className="btn ghost" onClick={() => set((s) => ({ ...s, img: shape(() => false) }))}>
            <Icon name="trash" size={13} /> Clear
          </button>
        </>
      }
    >
      <svg viewBox="0 0 710 236" width="100%" role="img" aria-label="Input image, two edge maps and a corner map" style={{ display: 'block', touchAction: 'none', userSelect: 'none' }} onPointerUp={() => (paint.current = null)} onPointerLeave={() => (paint.current = null)}>
        {lab(X.img, 'input (click or drag to paint)', 'var(--cb)')}
        {lab(X.e1, 'edges, filter 1', 'var(--cc)')}
        {lab(X.e2, 'edges, filter 2', 'var(--cc)')}
        {lab(X.c, 'corners', 'var(--cd)')}
        {grid(st.img, X.img, 'var(--cb)')}
        {grid(d.e1, X.e1, 'var(--cc)', 'e1')}
        {grid(d.e2, X.e2, 'var(--cc)', 'e2')}
        {grid(d.c, X.c, 'var(--cd)', 'c')}
        {arrow(X.img + G * cell + 4, 'conv')}
        {arrow(X.e2 + 10 * cell + 6, 'pool, AND')}
        {hov.map === 'c' ? (
          <>
            {box(X.c, hov.i, hov.j, 1)}
            {box(X.e1, hov.i, hov.j, 3)}
            {box(X.e2, hov.i, hov.j, 3)}
            {box(X.img, hov.i, hov.j, 5)}
          </>
        ) : (
          <>
            {box(hov.map === 'e1' ? X.e1 : X.e2, hov.i, hov.j, 1)}
            {box(X.img, hov.i, hov.j, 3)}
          </>
        )}
      </svg>
      <p className="hint" style={{ margin: '4px 4px 0' }}>
        Hover any edge or corner cell. The black boxes show what it looks at: 3×3 pixels for an edge unit, 5×5 pixels for a corner unit one layer up.
      </p>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <RFFigure />
    <HierarchyFigure />
  </>
)

export default function CNN() {
  return (
    <>
      <Question>A convolution layer only ever looks at a 3×3 patch. How does a stack of them end up recognising a whole face?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A convolution layer slides one small filter over the image and records how strongly each patch matches it. Every output cell sees only its own little patch. Now stack a second
          layer on top: each of its cells looks at a 3×3 patch <em>of the first layer</em>, and each of those nine cells already saw 3×3 pixels. Together they cover 5×5 pixels.
        </p>
        <p>
          That patch of input pixels that can influence one cell is its <strong>receptive field</strong>. It grows with every layer, and it grows much faster when layers skip cells (stride)
          or space out their taps (dilation). Deep cells therefore see big regions, which is what lets them respond to big things.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Three 3×3 layers with stride 1 give a layer-3 cell a receptive field of 7 pixels. Change only layer 1 to stride 2. What does the layer-3 field become?
          </>
        }
        answer={2}
        options={['Still 7', '8', '11']}
        reveal="Press + under s for layer 1. Layers 2 and 3 now have their taps 2 input pixels apart, so each adds 4 instead of 2: 1 + 2 + 4 + 4 = 11."
      />
      <RFFigure no="1" />
      <p>
        Press <b>Sweep across</b>: the same green cone slides along the row. That is weight sharing made visible. Every cell of a layer uses the same filter, so every cell has the same
        shape of receptive field, just shifted.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Number the layers <M>{'l = 1, 2, 3'}</M>, with the input as layer 0. Each layer has three settings, shown in red: kernel size <M>{'\\ca{k_l}'}</M> (taps per filter),
          stride <M>{'\\ca{s_l}'}</M> (how far the filter moves between outputs) and dilation <M>{'\\ca{d_l}'}</M> (the spacing between taps; <M>{'d = 1'}</M> means adjacent). Without
          padding, a layer with <M>{'n_{l-1}'}</M> cells below it has
        </p>
        <MB>{'n_l = \\left\\lfloor \\frac{n_{l-1} - \\ca{d_l}(\\ca{k_l}-1) - 1}{\\ca{s_l}} \\right\\rfloor + 1'}</MB>
        <p>
          In words: one filter covers <M>{'d(k-1)+1'}</M> cells; count the positions where it fits when moved <M>{'s'}</M> cells at a time. The brackets <M>{'\\lfloor\\,\\rfloor'}</M>{' '}
          mean round down.
        </p>
        <p>
          Two numbers describe where a layer sits on the input. The <strong>jump</strong> <M>{'J_l'}</M> is the distance in input pixels between neighbouring cells of layer{' '}
          <M>l</M>. Every stride multiplies it. The <strong>receptive field</strong> <M>{'\\cd{r_l}'}</M> is how many input pixels one cell spans.
        </p>
        <MB>{'J_l = \\ca{s_1}\\ca{s_2}\\cdots \\ca{s_l}, \\qquad \\cd{r_l} = \\cd{r_{l-1}} + (\\ca{k_l}-1)\\,\\ca{d_l}\\,J_{l-1}, \\qquad r_0 = J_0 = 1'}</MB>
        <p>
          Read the second equation as: a layer-<M>l</M> cell sees what one cell below it sees, plus the distance from its first tap to its last tap, measured in input pixels. Unrolled:
        </p>
        <MB>{'\\cd{r_L} = 1 + \\sum_{l=1}^{L} (\\ca{k_l}-1)\\,\\ca{d_l} \\prod_{i<l} \\ca{s_i}'}</MB>
        <p>
          Stride in an early layer multiplies every later term. That is why the Predict question jumped from 7 to 11, and why real networks shrink the image early.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Choose the <b>Worked example</b> preset: layer 1 is <M>{'(k,s,d) = (3,1,1)'}</M>, layer 2 is <M>{'(3,2,1)'}</M>, layer 3 is <M>{'(3,1,2)'}</M>, on a 40-pixel input.
          </p>
          <ol>
            <li>
              Layer 1: <M>{'r_1 = 1 + 2\\cdot1\\cdot1 = 3'}</M>, and <M>{'J_1 = 1'}</M>. Width <M>{'\\lfloor(40-3)/1\\rfloor + 1 = 38'}</M>.
            </li>
            <li>
              Layer 2: <M>{'r_2 = 3 + 2\\cdot1\\cdot1 = 5'}</M>. Its stride is 2, so <M>{'J_2 = 2'}</M>. Width <M>{'\\lfloor(38-3)/2\\rfloor + 1 = 18'}</M>.
            </li>
            <li>
              Layer 3: taps 2 cells apart, cells 2 pixels apart: <M>{'r_3 = 5 + 2\\cdot2\\cdot2 = 13'}</M>. Width <M>{'\\lfloor(18-5)/1\\rfloor + 1 = 14'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>The readout should say widths 40 → 38 → 18 → 14 and fields 1, 3, 5, 13, with all 13 pixels wired in.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why the receptive field grows that way">
        <Steps
          rows={[
            ['\\text{taps of cell } c:\\; c\\,s_l + t\\,d_l,\\quad t = 0,\\dots,k_l-1', <>A layer-<M>l</M> cell reads <M>{'k_l'}</M> cells of layer <M>{'l-1'}</M>, spaced <M>{'d_l'}</M> apart. These are the green lines.</>],
            ['\\text{first to last tap} = (k_l-1)\\,d_l \\text{ cells of layer } l-1', <><M>{'k_l'}</M> taps leave <M>{'k_l-1'}</M> gaps of <M>{'d_l'}</M> cells each.</>],
            ['= (k_l-1)\\,d_l\\,J_{l-1} \\text{ input pixels}', <>Neighbouring cells of layer <M>{'l-1'}</M> are <M>{'J_{l-1}'}</M> input pixels apart, so convert cells to pixels.</>],
            ['r_l = r_{l-1} + (k_l-1)\\,d_l\\,J_{l-1}', <>The first tap sees <M>{'r_{l-1}'}</M> pixels and the last tap sees a same-sized block shifted by the distance above. The union runs from the start of one to the end of the other.</>],
            ['r_L = 1 + \\sum_{l=1}^{L}(k_l-1)\\,d_l\\,J_{l-1}', <>Start from <M>{'r_0 = 1'}</M> (a pixel sees itself) and add one term per layer.</>],
          ]}
        />
        <Deeper title="The effective receptive field is smaller than r">
          <p>
            Turn on <b>Count paths</b>. Each bar counts the routes from that pixel up to the chosen cell. With three 3×3 layers the counts are 1, 3, 6, 7, 6, 3, 1: edge pixels reach the
            cell through one route, the centre pixel through seven. A pixel's influence on the output adds up over routes, so the centre dominates and the influence falls off like a bell
            curve. Measured in trained networks, the region that really matters is often much smaller than the theoretical <M>r</M>.
          </p>
          <p style={{ margin: 0 }}>
            Dilation carries the opposite risk: with a dilation larger than the field below, some pixels have zero routes (the holes), so fine detail between taps is invisible. The Dilated preset (1, 2, 4) avoids this, because no dilation is larger than the field below it. Raise layer 2’s dilation to 4 and the holes appear.
          </p>
        </Deeper>
      </Section>

      <Section id="sharing" no="§5" title="Weight sharing: why convolutions are cheap">
        <p>
          A dense (fully connected) layer gives every output its own weight to every input. A conv layer gives every output position the <em>same</em> small filter. Its parameter count
          depends on the filter, not on the image: <M>{'\\ca{k}^2 C_{in} C_{out}'}</M> weights plus <M>{'C_{out}'}</M> biases, where <M>{'C_{in}'}</M> and <M>{'C_{out}'}</M> count
          channels (colour channels or feature maps).
        </p>
        <ParamFigure no="2" />
        <p>
          A 3×3 conv from an RGB 224×224 image to 64 feature maps has 1,792 <Term t="parameter">parameters</Term>. A dense layer producing the same 224×224×64 output needs about{' '}
          <M>{'4.8\\times10^{11}'}</M>, roughly 2 TB of memory. Sharing is not just a trick to save memory: an edge looks like an edge wherever it appears, so one detector that works in
          one place works everywhere. If the input shifts, the output shifts with it (translation equivariance; exact for stride 1 and away from the borders).
        </p>
      </Section>

      <Section id="hierarchy" no="§6" title="From edges to parts to objects">
        <p>
          Trained networks learn the same story at every scale. First-layer filters become edge and colour detectors, because a 3×3 field can see nothing bigger. Middle layers combine
          edges that sit near each other into corners, curves and textures. Deep layers, whose fields cover much of the image, combine parts into eyes, wheels and faces.
        </p>
        <p>Below, two layers are set by hand so you can see the mechanism. Layer 1 has two edge filters. Layer 2 asks “is there a vertical edge nearby <em>and</em> a horizontal edge nearby?”</p>
        <HierarchyFigure no="3" />
        <p>
          The corner unit is <M>{'\\cd{c} = \\mathrm{ReLU}(\\cc{p_1} + \\cc{p_2} - 1)'}</M>, where <M>{'\\cc{p_1}'}</M> and <M>{'\\cc{p_2}'}</M> are the strongest edge responses (0 to 1)
          in a 3×3 window. The sum only exceeds 1 when both edges are present, so the bias of −1 turns addition into a soft AND. Paint a long straight bar: its sides light up the edge maps
          but the corner map stays dark except at the ends. A third layer could, in the same way, fire when four corners appear in a square arrangement.
        </p>
      </Section>

      <Section id="ml" no="§7" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Stacks of 3×3 filters.</strong> VGG is built from 3×3 kernels, and many later networks rely on them too. Two of them see 5×5 pixels with 18 weights per channel pair instead of 25, and get an
            extra nonlinearity in between.
          </p>
          <p>
            <strong>Downsample early.</strong> ResNets start with a stride-2 convolution and a stride-2 pool, so <M>{'J = 4'}</M> before the main stack. Every later 3×3 layer then grows the
            field by at least 8 pixels instead of 2.
          </p>
          <p>
            <strong>Dilation keeps resolution.</strong> DeepLab (segmentation) uses dilation in its last stages so that it does not shrink the image any further. WaveNet (audio) doubles the dilation each layer, up to 512, reaching huge fields while keeping one output per input
            position. Compare the Strided and Dilated presets: both reach <M>{'r = 15'}</M>, but only one keeps 26 cells.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Detection needs coverage.</strong> A unit cannot see the whole of an object larger than its receptive field, which is why detectors read big objects from deep layers.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§8" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Confusing kernel size with receptive field.</strong> A 3×3 kernel in layer 5 reads 3×3 cells of layer 4, but those cells already summarise a much larger patch of
              pixels.
            </>,
            <>
              <strong>Adding strides instead of multiplying.</strong> The jump is <M>{'s_1 s_2\\cdots'}</M>. Three stride-2 layers put cells 8 pixels apart, not 6.
            </>,
            <>
              <strong>Assuming a dilated field is solid.</strong> Dilation spreads taps out. Unless the layer below already covers the gaps, some pixels inside the span are never read.
            </>,
            <>
              <strong>Thinking bigger images need more conv weights.</strong> The filter count stays the same at any image size. Only the number of positions, and so the compute, grows.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§9" title="Check your understanding">
        <NumQ
          id="rf7"
          prompt="Four 3×3 convolution layers, all stride 1, no dilation. How many input pixels wide is the receptive field of a layer-4 cell?"
          answer={9}
          tol={0}
          hint="Each stride-1 3×3 layer adds (3 − 1) = 2 pixels to the field. Start from 1."
          solution={<M>{'r_4 = 1 + 2 + 2 + 2 + 2 = 9'}</M>}
        />
        <NumQ
          id="params"
          prompt="A 3×3 convolution maps 16 input channels to 32 output channels, with one bias per output channel. How many parameters does it have?"
          answer={4640}
          tol={0}
          hint="Each output channel has one 3×3×16 filter and one bias."
          solution={<M>{'3^2\\cdot16\\cdot32 + 32 = 4608 + 32 = 4640'}</M>}
        />
        <MCQ
          id="grow"
          prompt="Start from three 3×3 layers with stride 1 (field 7). Which single change to layer 1 grows the layer-3 field the most?"
          choices={[
            { t: 'Kernel 3 → 5', why: 'Layer 1 now adds 4 instead of 2, so the field is 1 + 4 + 2 + 2 = 9. Only layer 1’s own term changes.' },
            { t: 'Dilation 1 → 2', why: 'Same width as a bigger kernel for layer 1: 1 + 4 + 2 + 2 = 9. Layer 1’s own field has holes, but the layers above fill them.' },
            { t: 'Stride 1 → 2', ok: true, why: 'Stride doubles the jump for every later layer, so layers 2 and 3 each add 4: 1 + 2 + 4 + 4 = 11.' },
            { t: 'They are all equal', why: 'Kernel and dilation change only layer 1’s own term. Stride multiplies every later term.' },
          ]}
        />
        <MCQ
          id="share"
          prompt="Why is it reasonable for a conv layer to use the same filter at every position?"
          choices={[
            { t: 'Backpropagation only works when weights are shared', why: 'Dense layers have no sharing and train with backprop just fine.' },
            { t: 'A useful pattern looks the same wherever it appears', ok: true, why: 'That is translation equivariance. It also cuts parameters from about 10¹¹ to a few thousand.' },
            { t: 'Sharing makes the receptive field larger', why: 'The field depends on k, s and d, not on whether weights are shared.' },
            { t: 'Images are always square', why: 'Shape has nothing to do with it; convolutions work on any width and height.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Stacking more layers grows the receptive field, so why not stack a hundred? Plain networks that deep train worse, not better. Residual networks fix that with one extra addition per
        block.
      </Callout>
    </>
  )
}
