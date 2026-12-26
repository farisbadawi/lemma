import { useState } from 'react'
import { KERNELS, conv1d, conv2d, outSize, pool2d, testImage, windowAt } from '../math/conv'
import type { Mat } from '../math/linalg'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { MatrixView } from '../ui/viz'
import { M, MB, fmt, tex } from '../ui/Tex'

const n1 = (v: number) => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : v.toFixed(2)).replace('-', '−')
/** The same compact number, safe inside TeX (ASCII minus). */
const t1 = (v: number) => n1(v).replace('−', '-')
const heat = (v: number, mx: number) => `color-mix(in oklab, ${v < 0 ? 'var(--ink-3)' : 'var(--cd)'} ${Math.round(8 + Math.min(1, Math.abs(v) / (mx || 1)) * 62)}%, var(--sheet))`
const gray = (v: number) => `color-mix(in oklab, var(--ink) ${Math.round(Math.max(0, Math.min(1, v)) * 82)}%, var(--sheet))`

/* ---------- Figure 1: the 1D warm-up ---------- */
const SIG = [0, 0, 0, 1, 1, 1, 1, 0, 0, 3, 0, 0]
const K1: Record<string, number[]> = { Average: [1 / 3, 1 / 3, 1 / 3], Difference: [-1, 0, 1], Identity: [0, 1, 0] }

export function Conv1DFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('conv-fig1', { k: K1.Difference, i: 2 })
  const [playing, setPlaying] = useState(false)
  const y = conv1d(SIG, st.k)
  const N = y.length
  useLoop(() => set((s) => ({ ...s, i: (s.i + 1) % N })), playing, 2.5)
  const cw = 40
  const x0 = 40
  const [wx] = useGlide([x0 + st.i * cw], 4, 280)
  const bar = (v: number, base: number, scale: number) => ({ y: base - Math.max(0, v) * scale, h: Math.abs(v) * scale, neg: v < 0 })
  const ymx = Math.max(1, ...y.map(Math.abs))
  const terms = st.k.map((kj, j) => `(\\ca{${t1(kj)}})(\\cb{${t1(SIG[st.i + j])}})`).join(' + ')
  return (
    <Figure
      no={no}
      title="1D warm-up: slide a 3-number kernel along a signal"
      actions={
        <button className="btn ghost" onClick={() => (setPlaying(false), reset())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          {[0, 1, 2].map((j) => (
            <Slider key={j} label={`k_${j + 1}\\ \\text{(kernel weight)}`} value={st.k[j]} min={-2} max={2} digits={2} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, k: s.k.map((q, m) => (m === j ? v : q)) }))} />
          ))}
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\cd{y_{${st.i + 1}}} &= ${terms.replace(/ \+ /g, ' \\\\ &\\quad + ')} \\\\ &= \\cd{${t1(y[st.i])}}\\end{aligned}`, true) }} />
          <div className="hint">The difference kernel fires at the start of a step (+) and at its end (−), and is 0 where the signal is flat.</div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={() => set((s) => ({ ...s, i: (s.i + 1) % N }))} onReset={() => (setPlaying(false), set((s) => ({ ...s, i: 0 })))} counter={`output ${st.i + 1} of ${N}`} />
          <Seg value="" label="Kernel presets" options={Object.keys(K1).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, k: K1[k] }))} />
        </>
      }
    >
      <svg viewBox="0 0 560 250" width="100%" role="img" aria-label="A signal, the kernel window over it, and the output" style={{ display: 'block' }}>
        <text x={4} y={70} style={{ font: 'italic 600 14px var(--serif)', fill: 'var(--cb)' }}>x</text>
        <text x={4} y={130} style={{ font: 'italic 600 14px var(--serif)', fill: 'var(--ca)' }}>k</text>
        <text x={4} y={210} style={{ font: 'italic 600 14px var(--serif)', fill: 'var(--cd)' }}>y</text>
        <rect x={wx - 3} y={8} width={3 * cw + 6} height={138} rx={6} fill="var(--ca)" fillOpacity={0.06} stroke="var(--ca)" strokeWidth={1.2} />
        {SIG.map((v, j) => {
          const b = bar(v, 78, 18)
          return (
            <g key={j}>
              <rect x={x0 + j * cw + 8} y={b.y} width={cw - 16} height={Math.max(1, b.h)} rx={2} fill="var(--cb)" fillOpacity={0.75} />
              <text x={x0 + j * cw + cw / 2} y={94} textAnchor="middle" style={{ font: '11px var(--mono)', fill: 'var(--ink-2)' }}>
                {n1(v)}
              </text>
            </g>
          )
        })}
        {st.k.map((kj, j) => (
          <text key={j} x={wx + j * cw + cw / 2} y={128} textAnchor="middle" style={{ font: '600 12px var(--mono)', fill: 'var(--ca)' }}>
            {n1(kj)}
          </text>
        ))}
        <line x1={wx + 1.5 * cw} y1={146} x2={x0 + (st.i + 1) * cw + cw / 2} y2={170} stroke="var(--ink-3)" strokeWidth={1} />
        <line x1={x0} x2={x0 + SIG.length * cw} y1={212} y2={212} stroke="var(--rule)" />
        {y.map((v, i) => {
          const b = bar(v, 212, 34 / ymx)
          const cx = x0 + (i + 1) * cw
          return (
            <g key={i} onClick={() => set((s) => ({ ...s, i }))} style={{ cursor: 'pointer' }}>
              <rect x={cx + 6} y={b.neg ? 212 : b.y} width={cw - 12} height={Math.max(1, b.h)} rx={2} fill={b.neg ? 'var(--ink-3)' : 'var(--cd)'} fillOpacity={i === st.i ? 0.95 : 0.5} />
              <text x={cx + cw / 2} y={b.neg ? 212 + b.h + 13 : b.y - 5} textAnchor="middle" style={{ font: `${i === st.i ? 600 : 400} 11px var(--mono)`, fill: 'var(--ink-2)' }}>
                {n1(v)}
              </text>
            </g>
          )
        })}
      </svg>
    </Figure>
  )
}

/* ---------- Figure 2: the 2D sliding window (signature instrument) ---------- */
function NumIn({ v, label, onChange }: { v: number; label: string; onChange: (v: number) => void }) {
  const [d, setD] = useState<string | null>(null)
  return (
    <input
      className="numin"
      style={{ width: '100%', borderColor: 'var(--rule)', color: 'var(--ca)', textAlign: 'center' }}
      aria-label={label}
      inputMode="decimal"
      value={d ?? n1(v)}
      onChange={(e) => {
        setD(e.target.value)
        const x = parseFloat(e.target.value.replace('−', '-'))
        if (isFinite(x)) onChange(Math.max(-9, Math.min(9, x)))
      }}
      onBlur={() => setD(null)}
      onKeyDown={(e) => {
        if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return
        e.preventDefault()
        setD(null)
        onChange(+(v + (e.key === 'ArrowUp' ? 1 : -1)).toFixed(2))
      }}
    />
  )
}

export function Conv2DFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('conv-fig2', { img: testImage(), K: KERNELS['Edge x'], p: 0, s: 1, t: 16 })
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(4)
  const n = 10
  const H = outSize(n, 3, st.p, st.s)
  const N = H * H
  const t = Math.min(st.t, N - 1)
  const oi = Math.floor(t / H)
  const oj = t % H
  const Y = conv2d(st.img, st.K, st.p, st.s)
  const win = windowAt(st.img, st.K, st.p, st.s, oi, oj)
  const mx = Math.max(1e-9, ...Y.flat().map(Math.abs))
  useLoop(() => set((s) => (Math.min(s.t, N - 1) >= N - 1 ? (setPlaying(false), s) : { ...s, t: Math.min(s.t, N - 1) + 1 })), playing, speed)
  const cs = 18
  const P = st.p
  const gx = 6 + (2 - P) * cs // keep the image in the same place whatever the padding
  const gy = 22 + (2 - P) * cs
  const ox = 6 + 14 * cs + 34
  const oy = 22 + (14 * cs - H * cs) / 2
  const [wx, wy, tx, ty] = useGlide([gx + oj * st.s * cs, gy + oi * st.s * cs, ox + oj * cs, oy + oi * cs], 3, 260)
  const pmx = Math.max(1e-9, ...win.cells.map((c) => Math.abs(c.prod)))
  const toggle = (r: number, c: number) => set((s) => ({ ...s, img: s.img.map((row, a) => row.map((v, b) => (a === r && b === c ? (v > 0.5 ? 0 : 1) : v))) }))
  const preset = Object.keys(KERNELS).find((k) => JSON.stringify(KERNELS[k]) === JSON.stringify(st.K)) ?? ''
  return (
    <Figure
      no={no}
      title="2D convolution: the window, its nine products, and the output map"
      actions={
        <button className="btn ghost" onClick={() => (setPlaying(false), reset())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div>
            <div className="hint" style={{ marginBottom: 4 }}>
              Kernel <M>{'\\ca{K}'}</M> (type to edit)
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 3 }}>
              {st.K.flatMap((row, a) => row.map((v, b) => <NumIn key={`${a}${b}`} v={v} label={`Kernel row ${a + 1} column ${b + 1}`} onChange={(x) => set((s) => ({ ...s, K: s.K.map((r2, i2) => r2.map((q, j2) => (i2 === a && j2 === b ? x : q))) }))} />))}
            </div>
          </div>
          <Slider label="p \text{ (padding)}" value={st.p} min={0} max={2} step={1} digits={0} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, p: Math.round(v) }))} />
          <Slider label="s \text{ (stride)}" value={st.s} min={1} max={3} step={1} digits={0} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, s: Math.round(v) }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\text{out} = \\Big\\lfloor \\frac{10 + 2\\cdot\\ca{${st.p}} - 3}{\\ca{${st.s}}} \\Big\\rfloor + 1 = \\lfloor ${fmt((n + 2 * st.p - 3) / st.s, 2)} \\rfloor + 1 = \\cd{${H}}`, true) }} />
          <div>
            <div className="hint" style={{ marginBottom: 4 }}>
              The nine products <M>{'\\cb{x}\\cdot\\ca{k}'}</M> for output <M>{`(${oi + 1}, ${oj + 1})`}</M>:
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 3 }}>
              {win.cells.map((c, m) => (
                <div key={m} style={{ background: heat(c.prod, pmx), borderRadius: 4, padding: '3px 0', textAlign: 'center', font: '500 12px/1.25 var(--mono)', outline: c.pad ? '1px dashed var(--ink-4)' : undefined, transition: 'background 200ms' }}>
                  <div style={{ fontSize: 10, color: 'var(--ink-3)' }}>
                    {n1(c.x)}×<span style={{ color: 'var(--ca)' }}>{n1(c.k)}</span>
                  </div>
                  {n1(c.prod)}
                </div>
              ))}
            </div>
            <div style={{ marginTop: 6, font: '500 13px var(--mono)' }}>
              sum = <span className="c-d">{n1(win.sum)}</span>
            </div>
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(p) => (p && t >= N - 1 && set((s) => ({ ...s, t: 0 })), setPlaying(p))} onStep={() => set((s) => ({ ...s, t: (Math.min(s.t, N - 1) + 1) % N }))} onReset={() => (setPlaying(false), set((s) => ({ ...s, t: 0 })))} speed={speed} onSpeed={setSpeed} counter={`${t + 1} of ${N}`} />
          <button className="btn ghost" onClick={() => (setPlaying(false), set((s) => ({ ...s, t: N - 1 })))}>
            Fill all
          </button>
          <Seg value={preset} label="Kernel presets" options={Object.keys(KERNELS).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, K: KERNELS[k] }))} />
        </>
      }
    >
      <svg viewBox={`0 0 ${ox + 12 * cs + 8} ${22 + 14 * cs + 30}`} width="100%" role="img" aria-label="Input image with padding and the sliding kernel window, and the output feature map" style={{ display: 'block', userSelect: 'none' }}>
        <text x={6} y={14} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
          input 10×10 {P > 0 ? `+ padding ${P}` : ''} (click pixels to paint)
        </text>
        <text x={ox} y={14} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
          output {H}×{H}
        </text>
        {Array.from({ length: n + 2 * P }, (_, a) =>
          Array.from({ length: n + 2 * P }, (_, b) => {
            const r = a - P
            const c = b - P
            const pad = r < 0 || c < 0 || r >= n || c >= n
            return (
              <rect
                key={`${a}-${b}`}
                x={gx + b * cs}
                y={gy + a * cs}
                width={cs - 1}
                height={cs - 1}
                rx={2}
                fill={pad ? 'var(--paper)' : gray(st.img[r][c])}
                stroke={pad ? 'var(--ink-4)' : 'none'}
                strokeDasharray={pad ? '2 2' : undefined}
                strokeWidth={0.7}
                onClick={pad ? undefined : () => toggle(r, c)}
                style={{ cursor: pad ? undefined : 'pointer', transition: 'fill 150ms' }}
              />
            )
          }),
        )}
        <g style={{ pointerEvents: 'none' }}>
          <rect x={wx - 1.5} y={wy - 1.5} width={3 * cs + 2} height={3 * cs + 2} rx={3} fill="var(--ca)" fillOpacity={0.12} stroke="var(--ca)" strokeWidth={1.6} />
          {st.K.flatMap((row, a) =>
            row.map((k, b) => (
              <text key={`${a}${b}`} x={wx + b * cs + cs / 2 - 0.5} y={wy + a * cs + cs / 2 + 3.5} textAnchor="middle" style={{ font: '600 9px var(--mono)', fill: 'var(--ca)', paintOrder: 'stroke', stroke: 'var(--sheet)', strokeWidth: 2.5 }}>
                {Math.abs(k) < 1 && k !== 0 ? k.toFixed(1).replace('0.', '.').replace('-', '−') : n1(k)}
              </text>
            )),
          )}
          <line x1={wx + 3 * cs} y1={wy + 1.5 * cs} x2={tx} y2={ty + cs / 2} stroke="var(--ink-3)" strokeWidth={0.8} strokeDasharray="3 3" />
        </g>
        {Y.map((row, i) =>
          row.map((v, j) => {
            const k = i * H + j
            const done = k <= t
            return (
              <rect
                key={`${i}-${j}`}
                x={ox + j * cs}
                y={oy + i * cs}
                width={cs - 1}
                height={cs - 1}
                rx={2}
                fill={done ? heat(v, mx) : 'var(--paper)'}
                stroke={done ? 'none' : 'var(--rule)'}
                strokeWidth={0.7}
                onClick={() => (setPlaying(false), set((s) => ({ ...s, t: k })))}
                style={{ cursor: 'pointer', transition: 'fill 200ms' }}
              />
            )
          }),
        )}
        <rect x={tx - 1} y={ty - 1} width={cs + 1} height={cs + 1} rx={2.5} fill="none" stroke="var(--ink)" strokeWidth={1.6} style={{ pointerEvents: 'none' }} />
        <text x={ox} y={oy + H * cs + 16} style={{ font: '10.5px var(--sans)', fill: 'var(--ink-3)' }}>
          <tspan fill="var(--cd)">green = positive</tspan> · grey = negative
        </text>
      </svg>
    </Figure>
  )
}

/* ---------- Figure 3: pooling ---------- */
const FEAT: Mat = conv2d(testImage(), KERNELS['Edge x'], 0, 1).map((r) => r.map((v) => Math.max(0, v)))

export function PoolFigure({ no }: { no?: string }) {
  const [st, set] = usePersistent('conv-fig3', { mode: 'max' as 'max' | 'avg', i: 1, j: 0 })
  const { Y, arg } = pool2d(FEAT, 2, 2, st.mode)
  const inWin = (r: number, c: number) => Math.floor(r / 2) === st.i && Math.floor(c / 2) === st.j
  const vals = [0, 1].flatMap((a) => [0, 1].map((b) => FEAT[2 * st.i + a][2 * st.j + b]))
  const [ar, ac] = arg[st.i][st.j]
  return (
    <Figure
      no={no}
      title="Pooling: summarize each 2 × 2 block of a feature map"
      side={
        <>
          <Seg value={st.mode} label="Pooling" options={[{ v: 'max', l: 'Max' }, { v: 'avg', l: 'Average' }]} onChange={(m) => set((s) => ({ ...s, mode: m }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(st.mode === 'max' ? `\\cd{y} = \\max(${vals.map(t1).join(', ')}) = \\cd{${t1(Y[st.i][st.j])}}` : `\\cd{y} = \\tfrac14(${vals.map(t1).join(' + ')}) = \\cd{${t1(Y[st.i][st.j])}}`, true),
            }}
          />
          <div className="hint">
            Hover or click a cell of the pooled map to see the block it summarizes.{' '}
            {st.mode === 'max' ? `The winner sits at row ${ar + 1}, column ${ac + 1} of the feature map; only it receives gradient in backprop.` : 'Every cell of the block contributes a quarter of the gradient in backprop.'}
          </div>
        </>
      }
    >
      <div style={{ display: 'flex', gap: 20, alignItems: 'center', justifyContent: 'center', flexWrap: 'wrap' }}>
        <MatrixView A={FEAT} color="var(--cd)" digits={0} cell={30} highlight={inWin} label={<M>{'\\text{feature map (edge x, then ReLU)}\\ 8\\times8'}</M>} />
        <span style={{ font: '18px var(--sans)', color: 'var(--ink-3)' }}>→</span>
        <MatrixView A={Y} color="var(--cd)" digits={st.mode === 'max' ? 0 : 2} cell={44} highlight={(i, j) => i === st.i && j === st.j} onCell={(i, j) => set((s) => ({ ...s, i, j }))} label={<M>{`\\text{${st.mode} pool}\\ 4\\times4`}</M>} />
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <Conv2DFigure />
    <PoolFigure />
  </>
)

export default function Conv() {
  return (
    <>
      <Question>How can a network spot the same edge, corner or texture anywhere in an image, without learning a separate detector for every pixel position?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Take a small grid of weights, the <strong>kernel</strong>, and slide it over the input. At each stop, multiply the kernel by the patch underneath, number by number, and add up: a{' '}
          <Term t="dot">dot product</Term>. The sum is large when the patch looks like the kernel. Writing every sum into its own cell produces an output map that lights up wherever the
          pattern appears.
        </p>
        <p>
          The same few weights are reused at every position. That is <strong>weight sharing</strong>: a 3 × 3 kernel has 9 weights whether the image is 10 × 10 or 1000 × 1000, and an edge
          detector learned in one corner works everywhere. Start in one dimension, where everything fits on a line.
        </p>
      </Section>

      <Conv1DFigure no="1" />
      <p>
        For a signal <M>{'\\cb{x}'}</M> and a kernel <M>{'\\ca{k}'}</M> of length 3, output number <M>i</M> is
      </p>
      <MB>{'\\cd{y_i} = \\ca{k_1}\\cb{x_i} + \\ca{k_2}\\cb{x_{i+1}} + \\ca{k_3}\\cb{x_{i+2}} = \\sum_{j=1}^{3} \\ca{k_j}\\,\\cb{x_{i+j-1}}'}</MB>
      <p>
        In words: line the kernel up starting at position <M>i</M>, multiply the three pairs, add. With the difference kernel <M>{'(-1, 0, 1)'}</M> and the step <M>{'(0, 0, 1)'}</M>, the output is{' '}
        <M>{'-0 + 0 + 1 = 1'}</M>: “the signal goes up here”. Over a flat stretch the <M>-1</M> and <M>+1</M> cancel to 0.
      </p>

      <Section id="conv2d" no="§2" title="Convolution in two dimensions">
        <p>
          An image is a grid of numbers (here 0 = dark, 1 = bright). A 2D kernel <M>{'\\ca{K}'}</M> is a small grid of weights, here 3 × 3. Output cell <M>{'(i, j)'}</M> is the sum of the nine
          products between the kernel and the 3 × 3 patch whose top-left corner sits at <M>{'(i, j)'}</M>:
        </p>
        <MB>{'\\cd{Y_{ij}} = \\sum_{a=1}^{3}\\sum_{b=1}^{3} \\ca{K_{ab}}\\;\\cb{X_{i+a-1,\\;j+b-1}}'}</MB>
        <p>
          Read the double sum as “for each of the 3 rows <M>a</M> and each of the 3 columns <M>b</M> of the kernel, multiply and add”. The “Edge x” kernel has negative weights on its left
          column and positive on its right, so it measures <em>right side minus left side</em>: how much brighter the image gets moving left to right.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Figure 2 starts with the “Edge x” kernel. Where in the output will the numbers be far from zero?
          </>
        }
        answer={1}
        why="This kernel compares the pixels on the left with those on the right, so it gives 0 wherever the picture does not change from left to right. Only left and right edges light up."
        options={['Everywhere inside the square', 'Along the left and right sides of the square, and more weakly at the two ends of the bar', 'Along the top and bottom of the square and the bar']}
        reveal="Press Fill all. Then switch to “Edge y” and compare: that kernel subtracts the row above from the row below."
      />
      <Conv2DFigure no="2" />

      <Worked>
        <p style={{ margin: 0 }}>
          Reset Figure 2 and click output cell (3, 1), third row, first column. Its window covers input rows 3 to 5 and columns 1 to 3; column 3 is the left edge of the square.
        </p>
        <ol>
          <li>
            Patch, row by row: <M>{'(0, 0, 1),\\ (0, 0, 1),\\ (0, 0, 1)'}</M>. Kernel rows: <M>{'(-1, 0, 1),\\ (-2, 0, 2),\\ (-1, 0, 1)'}</M>.
          </li>
          <li>
            Products: only the right column is non-zero, giving <M>{'1\\cdot1 + 1\\cdot2 + 1\\cdot1 = 4'}</M>.
          </li>
          <li>
            On the square’s right side the bright pixels meet the <em>negative</em> column instead, so the output there is <M>{'-4'}</M>. Inside the square every product pair cancels: 0.
          </li>
        </ol>
        <p style={{ margin: 0 }}>Compare with the nine products in the side panel.</p>
      </Worked>

      <Section id="padding" no="§3" title="Padding, stride and the output size">
        <p>
          Two settings control where the window may stop. <strong>Padding</strong> <M>{'\\ca{p}'}</M> surrounds the image with <M>{'\\ca{p}'}</M> rings of zeros (the dashed cells), so
          the window can be centred on border pixels. <strong>Stride</strong> <M>{'\\ca{s}'}</M> is how far the window jumps between stops: <M>{'s = 2'}</M> skips every other position and
          roughly halves each side of the output.
        </p>
        <MB>{'\\text{out} = \\left\\lfloor \\frac{n + 2\\ca{p} - k}{\\ca{s}} \\right\\rfloor + 1'}</MB>
        <p>
          Here <M>n</M> is the input width, <M>k</M> the kernel width, and <M>{'\\lfloor\\cdot\\rfloor'}</M> means round down. Where does it come from? Count the places the window’s left edge can
          stop:
        </p>
        <Steps
          rows={[
            ['n + 2p', 'Width of the padded input.'],
            ['0,\\ s,\\ 2s,\\ \\dots,\\ m\\,s \\;\\le\\; n + 2p - k', 'The left edge starts at 0 and moves in jumps of s. The last stop must leave room for all k columns of the kernel.'],
            ['m = \\Big\\lfloor \\frac{n + 2p - k}{s} \\Big\\rfloor', 'The largest whole number of jumps that still fits. Round down because a partial jump is not a stop.'],
            ['\\text{out} = m + 1', 'Stops 0 through m: that is m + 1 positions (counting the first stop at 0).'],
          ]}
        />
        <Worked>
          <p style={{ margin: 0 }}>
            <M>{'n = 10,\\ k = 3,\\ p = 1,\\ s = 2'}</M>: <M>{'\\lfloor (10 + 2 - 3)/2 \\rfloor + 1 = \\lfloor 4.5 \\rfloor + 1 = 5'}</M>. Set the sliders in Figure 2 and count the output columns.
            With <M>{'p = 1, s = 1'}</M> the output is 10 × 10, the same as the input; this “same” padding, <M>{'p = (k-1)/2'}</M> for odd <M>k</M>, is a very common choice, though PyTorch and Keras add no padding unless you ask.
          </p>
        </Worked>
      </Section>

      <Section id="pooling" no="§4" title="Pooling">
        <p>
          Pooling shrinks a feature map by summarizing each block, usually 2 × 2 with stride 2. <strong>Max pooling</strong> keeps the largest number (“was the pattern present anywhere in this
          block?”); <strong>average pooling</strong> keeps the mean. There are no weights to learn.
        </p>
        <MB>{'\\cd{y_{ij}} = \\max\\big(F_{2i,2j},\\ F_{2i,2j+1},\\ F_{2i+1,2j},\\ F_{2i+1,2j+1}\\big)'}</MB>
        <p>
          In words: look at the 2 × 2 block of the feature map <M>F</M> that belongs to output <M>{'(i, j)'}</M> (counting rows and columns from 0) and take the biggest. Half the width, half the
          height, a quarter of the numbers, and a small shift of the pattern inside a block leaves the output unchanged.
        </p>
      </Section>
      <PoolFigure no="3" />

      <Deeper title="Convolution or cross-correlation? And channels">
        <p>
          In signal processing, convolution flips the kernel before sliding it. Deep-learning libraries skip the flip; strictly that is cross-correlation, but everyone calls it convolution, and
          since the kernel is learned the difference does not matter.
        </p>
        <p>
          Real layers work on several channels (red, green, blue, or earlier feature maps). The kernel then has one 3 × 3 slice per input channel; their nine-product sums are added together, so
          one output map costs <M>{'3\\cdot3\\cdot C_{\\text{in}}'}</M> weights, and a layer with <M>{'C_{\\text{out}}'}</M> output maps has <M>{'9\\,C_{\\text{in}}C_{\\text{out}}'}</M> weights
          plus <M>{'C_{\\text{out}}'}</M> biases.
        </p>
      </Deeper>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Convolutional networks.</strong> Image classifiers stack convolution, an <Term t="activation">activation</Term> such as ReLU, and pooling or strided convolution. Trained first
            layers learn kernels that look much like “Edge x”, “Edge y” and colour-blob detectors; later layers combine them into textures, parts and objects.
          </p>
          <p>
            <strong>Downsampling.</strong> Stride 2 and 2 × 2 pooling both halve each side, which lets deeper layers see a larger region of the original image with the same 3 × 3 kernel.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Beyond images.</strong> 1D convolutions run over audio and time series, and over token sequences in some language models; the arithmetic is Figure 1’s.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Off-by-one output sizes.</strong> Forgetting the <M>{'+1'}</M> or the round-down. With <M>{'n = 10, k = 3, s = 2, p = 0'}</M> the answer is <M>{'\\lfloor 3.5 \\rfloor + 1 = 4'}</M>,
              not 3.5 or 5.
            </>,
            <>
              <strong>Forgetting that padding adds fake edges.</strong> Zero padding next to a bright border looks like a bright-to-dark edge to an edge kernel. Paint a pixel in the image’s border
              with <M>{'p = 1'}</M> and watch the output.
            </>,
            <>
              <strong>Expecting a flipped kernel.</strong> Library “convolution” does not flip. A kernel written as <M>{'(-1, 0, 1)'}</M> computes right minus left.
            </>,
            <>
              <strong>Pooling away the information you need.</strong> Max pooling keeps whether a feature appeared, not exactly where. Tasks that need precise positions (segmentation, keypoints)
              use less pooling or recover resolution later.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="size1"
          prompt={
            <>
              A 28 × 28 image, a 5 × 5 kernel, no padding, stride 1. How wide is the output?
            </>
          }
          answer={24}
          tol={0}
          hint="Use ⌊(n + 2p − k)/s⌋ + 1 with n = 28, k = 5, p = 0, s = 1."
          solution={<M>{'\\lfloor (28 + 0 - 5)/1 \\rfloor + 1 = 23 + 1 = 24'}</M>}
        />
        <NumQ
          id="size2"
          prompt={
            <>
              A 32 × 32 input, 3 × 3 kernel, padding 1, stride 2. How wide is the output?
            </>
          }
          answer={16}
          tol={0}
          hint="Compute (32 + 2 − 3)/2 = 15.5 first, round down, then add 1."
          solution={<M>{'\\lfloor 31/2 \\rfloor + 1 = 15 + 1 = 16'}</M>}
        />
        <MCQ
          id="share"
          prompt="A single 3 × 3 kernel (one input channel, one output channel, no bias) is applied to a 1000 × 1000 image. How many weights does the layer have?"
          choices={[
            { t: '9', ok: true, why: 'The same 9 weights are used at every position. That weight sharing is why convolutions need so few parameters.' },
            { t: '9 × 1000 × 1000', why: 'That would be a separate kernel per position. Convolution reuses one kernel everywhere.' },
            { t: '1000 × 1000', why: 'That is the number of input pixels; the weights live in the kernel, not in the image.' },
          ]}
        />
        <MCQ
          id="pool"
          prompt={
            <>
              Max pooling the 2 × 2 block <M>{'\\begin{pmatrix} 1 & 3 \\\\ 2 & 0 \\end{pmatrix}'}</M> gives 3. What does average pooling give?
            </>
          }
          choices={[
            { t: '1.5', ok: true, why: '(1 + 3 + 2 + 0)/4 = 6/4 = 1.5.' },
            { t: '3', why: 'That is the max. Average pooling adds all four numbers and divides by 4.' },
            { t: '6', why: '6 is the sum. Divide by the 4 numbers in the block.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Stacking convolutions, activations and pooling gives a convolutional network, where each layer sees a wider patch of the image than the one before: its receptive field.
      </Callout>
    </>
  )
}
