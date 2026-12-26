import { useMemo, useState, type CSSProperties } from 'react'
import { ALPHA, MAXN, accuracy, decodeAttention, decodeBottleneck, encode, makeCodes, pointerDecode, randomSeq, source, type Task } from '../math/seq2seq'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Plot, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const LBL: CSSProperties = { font: '11px var(--sans)', fill: 'var(--ink-3)' }
const TITLE: CSSProperties = { font: '600 12.5px var(--sans)', fill: 'var(--ink-2)' }
const EASE: CSSProperties = { transition: 'fill 260ms ease-out, opacity 260ms ease-out' }
const tint = (c: string, k: number) => `color-mix(in oklab, ${c} ${Math.round(k)}%, var(--sheet))`

/** A letter in a rounded box. `tone`: data (blue), ok (green), bad (red), plain. */
function Chip({ x, y, s, ch, tone }: { x: number; y: number; s: number; ch: string; tone: 'data' | 'ok' | 'bad' | 'plain' }) {
  const c = tone === 'data' ? 'var(--cb)' : tone === 'ok' ? 'var(--cd)' : tone === 'bad' ? 'var(--neg)' : 'var(--ink-3)'
  return (
    <g style={EASE}>
      <rect x={x - s / 2} y={y - s / 2} width={s} height={s} rx={Math.min(6, s / 4)} fill={tint(c, tone === 'plain' ? 4 : 16)} stroke={c} strokeWidth={1} style={EASE} />
      <text x={x} y={y + Math.min(5, s * 0.22)} textAnchor="middle" style={{ font: `600 ${Math.min(13, s * 0.62)}px var(--mono)`, fill: tone === 'bad' ? 'var(--neg)' : 'var(--ink)' }}>
        {ch}
      </text>
    </g>
  )
}

export function BottleneckFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('seq2seq-main', { n: 8, d: 32, task: 'reverse' as Task, fade: false, seed: 1, row: 0 })
  const [playing, setPlaying] = useState(false)
  useLoop(
    () =>
      set((q) => {
        if (q.n >= MAXN) return (setPlaying(false), q)
        return { ...q, n: q.n + 1 }
      }),
    playing,
    1.6,
  )
  const lambda = st.fade ? 0.9 : 1
  const C = useMemo(() => makeCodes(st.d), [st.d])
  const curve = useMemo(() => Array.from({ length: MAXN - 1 }, (_, k) => accuracy(C, k + 2, st.task, lambda)), [C, st.task, lambda])
  const n = st.n
  const seq = randomSeq(n, st.seed)
  const want = seq.map((_, i) => seq[source(st.task, n, i)])
  const ctx = encode(C, seq, lambda)
  const bn = decodeBottleneck(C, ctx, n, st.task)
  const at = decodeAttention(C, seq, st.task)
  const okB = bn.pred.filter((p, i) => p === want[i]).length
  const okA = at.pred.filter((p, i) => p === want[i]).length
  const row = Math.min(st.row, n - 1)
  const cur = curve[n - 2]
  // Geometry shared by both panels: one row per output step.
  const W = 640
  const H = 372
  const cell = Math.min(34, 260 / n)
  const top = 70 + (260 - n * cell) / 2
  const ry = (i: number) => top + (i + 0.5) * cell
  const chip = Math.min(22, cell - 4)
  const stripH = 120
  const stripY = 70 + (260 - stripH) / 2
  const cmax = Math.max(1e-9, ...ctx.map(Math.abs))
  const ax = 332
  const jx = (j: number) => ax + (j + 0.5) * cell
  const outX = ax + n * cell + 16
  // Live arithmetic for the selected output step.
  const js = source(st.task, n, row)
  const others = at.raw[row].filter((_, j) => j !== js)
  const sc = bn.scores[row]
  const best = sc.map((v, k) => (k === want[row] ? -Infinity : v)).reduce((b, v, k, a) => (v > a[b] ? k : b), 0)
  const liveA =
    `\\textbf{attention, step ${row + 1}:}\\; s_{${js + 1}} = \\frac{\\mathbf p_{${js + 1}}\\cdot\\mathbf p_{${js + 1}}}{\\sqrt{${st.d}}} = \\frac{${st.d}}{${fmt(Math.sqrt(st.d))}} = ${fmt(at.raw[row][js])},\\quad ` +
    (others.length ? `\\max_{\\text{other } j} s_j = ${fmt(Math.max(...others))},\\quad ` : '') +
    `a_{${js + 1}} = \\ce{${fmt(at.weights[row][js], 3)}}` +
    (n <= 8 ? `,\\quad \\mathbf a = (${at.weights[row].map((v) => fmt(v, 3)).join(', ')})` : '')
  const liveB = `\\textbf{one vector, step ${row + 1}:}\\; \\text{score of the right symbol (${ALPHA[want[row]]})} = ${fmt(sc[want[row]])},\\quad \\text{best wrong one (${ALPHA[best]})} = ${fmt(sc[best])} \\;\\Rightarrow\\; \\text{${bn.pred[row] === want[row] ? 'correct' : 'wrong'}}`
  return (
    <Figure
      no={no}
      title="Reversing a sequence: one fixed vector against attention"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\text{length } n" value={n} min={2} max={MAXN} step={1} digits={0} color="var(--ca)" onChange={(v) => set((q) => ({ ...q, n: Math.round(v) }))} />
          <div>
            <div className="hint" style={{ marginBottom: 4 }}>
              Size of the fixed vector <M>d</M>
            </div>
            <Seg value={st.d} label="Vector size" options={[16, 32, 64].map((d) => ({ v: d, l: `d = ${d}` }))} onChange={(d) => set((q) => ({ ...q, d }))} />
          </div>
          <Seg value={st.task} label="Task" options={[{ v: 'reverse' as Task, l: 'Reverse' }, { v: 'copy' as Task, l: 'Copy' }]} onChange={(task) => set((q) => ({ ...q, task }))} />
          <Toggle checked={st.fade} onChange={(fade) => set((q) => ({ ...q, fade }))}>
            Older inputs fade (λ = 0.9)
          </Toggle>
          <Readout
            rows={[
              ['This sequence', `${okB}/${n} vs ${okA}/${n}`],
              [`Average at n = ${n}`, `${Math.round(cur.bottleneck * 100)}% vs ${Math.round(cur.attention * 100)}%`],
              ['Chance', '1 in 8 = 13%'],
            ]}
          />
          <div className="hint">
            Left number: one fixed vector. Right: attention. Click any output row to see its arithmetic. The model is a deliberate simplification, explained in §3.
          </div>
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={() => (playing ? setPlaying(false) : (set((q) => ({ ...q, n: 2 })), setPlaying(true)))}>
            <Icon name={playing ? 'pause' : 'play'} size={14} /> {playing ? 'Stop' : 'Grow the sequence'}
          </button>
          <button className="btn ghost" onClick={() => set((q) => ({ ...q, seed: q.seed + 1 }))}>
            <Icon name="shuffle" size={13} /> New sequence
          </button>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Left: inputs funnel into one fixed vector and are decoded back. Right: attention alignment heatmap between output steps and input positions." style={{ display: 'block' }}>
        <text x={8} y={18} style={TITLE}>
          One fixed vector
        </text>
        <text x={8} y={34} style={LBL}>
          inputs → context c → outputs
        </text>
        <text x={ax} y={18} style={TITLE}>
          Attention
        </text>
        <text x={ax} y={34} style={LBL}>
          each output step looks back at every input
        </text>
        <rect x={252} y={ry(row) - cell / 2} width={60} height={cell} rx={4} fill="color-mix(in oklab, var(--ce) 9%, transparent)" />
        <rect x={ax - 4} y={ry(row) - cell / 2} width={outX - ax + chip / 2 + 8} height={cell} rx={4} fill="color-mix(in oklab, var(--ce) 9%, transparent)" />
        {/* The funnel */}
        {seq.map((_, j) => (
          <path key={'in' + j} d={`M40 ${ry(j)} C 90 ${ry(j)}, 100 ${stripY + ((j + 0.5) / n) * stripH}, 142 ${stripY + ((j + 0.5) / n) * stripH}`} fill="none" stroke="var(--cb)" strokeOpacity={0.35} strokeWidth={0.9} />
        ))}
        {want.map((_, i) => (
          <path key={'out' + i} d={`M162 ${stripY + ((i + 0.5) / n) * stripH} C 204 ${stripY + ((i + 0.5) / n) * stripH}, 214 ${ry(i)}, 256 ${ry(i)}`} fill="none" stroke="var(--cd)" strokeOpacity={0.35} strokeWidth={0.9} />
        ))}
        {ctx.map((v, m) => (
          <rect key={m} x={142} y={stripY + (m * stripH) / st.d} width={20} height={stripH / st.d + 0.3} fill={tint(v < 0 ? 'var(--ink-3)' : 'var(--cd)', 8 + 60 * (Math.abs(v) / cmax))} style={EASE} />
        ))}
        <rect x={142} y={stripY} width={20} height={stripH} fill="none" stroke="var(--ink-2)" strokeWidth={1} rx={2} />
        <text x={152} y={stripY + stripH + 16} textAnchor="middle" style={{ font: 'italic 12px var(--serif)', fill: 'var(--cd)' }}>
          c
        </text>
        <text x={152} y={stripY + stripH + 30} textAnchor="middle" style={LBL}>
          {st.d} numbers
        </text>
        {seq.map((s, j) => (
          <Chip key={'ic' + j} x={26} y={ry(j)} s={chip} ch={ALPHA[s]} tone="data" />
        ))}
        {bn.pred.map((p, i) => (
          <g key={'bo' + i} onClick={() => set((q) => ({ ...q, row: i }))} style={{ cursor: 'pointer' }}>
            <Chip x={270} y={ry(i)} s={chip} ch={ALPHA[p]} tone={p === want[i] ? 'ok' : 'bad'} />
            {p !== want[i] && cell >= 16 && (
              <text x={270 + chip / 2 + 5} y={ry(i) + 4} style={{ font: '10px var(--mono)', fill: 'var(--ink-3)' }}>
                {`≠${ALPHA[want[i]]}`}
              </text>
            )}
          </g>
        ))}
        {/* The alignment heatmap */}
        {seq.map((s, j) => (
          <Chip key={'ac' + j} x={jx(j)} y={top - chip / 2 - 6} s={chip} ch={ALPHA[s]} tone="data" />
        ))}
        {at.weights.map((r, i) => (
          <g key={'ar' + i} onClick={() => set((q) => ({ ...q, row: i }))} style={{ cursor: 'pointer' }}>
            {r.map((w, j) => (
              <rect key={j} x={ax + j * cell + 1} y={top + i * cell + 1} width={cell - 2} height={cell - 2} rx={Math.min(4, cell / 6)} fill={tint('var(--ce)', 4 + 80 * w)} style={EASE}>
                <title>{`output ${i + 1} on input ${j + 1}: ${fmt(w, 3)}`}</title>
              </rect>
            ))}
            <Chip x={outX} y={ry(i)} s={chip} ch={ALPHA[at.pred[i]]} tone={at.pred[i] === want[i] ? 'ok' : 'bad'} />
          </g>
        ))}
        <text x={ax} y={top + n * cell + 16} style={LBL}>
          {`rows: output steps 1 to ${n}; columns: input positions. Darker = more weight.`}
        </text>
      </svg>
      <div className="live" style={{ marginTop: 6 }} dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}&${liveA}\\\\[3pt]&${liveB}\\end{aligned}`, true) }} />
      <div style={{ font: '500 12px var(--sans)', color: 'var(--ink-2)', margin: '12px 0 4px 38px' }}>Share of symbols recovered, averaged over 60 random sequences per length</div>
      <Plot dom={[2, MAXN, 0, 1.05]} aspect={2.6} maxH={210} label="Accuracy against sequence length for the fixed vector and for attention" xlabel="sequence length n" ylabel="accuracy">
        {(s) => (
          <>
            <line x1={s.x(2)} x2={s.x(MAXN)} y1={s.y(0.125)} y2={s.y(0.125)} stroke="var(--ink-4)" strokeDasharray="3 4" />
            <text x={s.x(2) + 4} y={s.y(0.125) - 5} style={LBL}>
              chance
            </text>
            <line x1={s.x(n)} x2={s.x(n)} y1={s.y(0)} y2={s.y(1.05)} stroke="var(--ca)" strokeDasharray="3 3" />
            <path d={pathOf(s, curve.map((c, k) => [k + 2, c.attention]))} fill="none" stroke="var(--ce)" strokeWidth={2} />
            <path d={pathOf(s, curve.map((c, k) => [k + 2, c.bottleneck]))} fill="none" stroke="var(--ink-2)" strokeWidth={2} />
            <circle cx={s.x(n)} cy={s.y(cur.attention)} r={4.5} fill="var(--ce)" />
            <circle cx={s.x(n)} cy={s.y(cur.bottleneck)} r={4.5} fill="var(--ink-2)" />
            <text x={s.x(MAXN) - 4} y={s.y(curve[MAXN - 2].attention) + 15} textAnchor="end" style={{ font: '600 11.5px var(--sans)', fill: 'var(--ce)' }}>
              attention
            </text>
            <text x={s.x(MAXN) - 4} y={s.y(curve[MAXN - 2].bottleneck) - 8} textAnchor="end" style={{ font: '600 11.5px var(--sans)', fill: 'var(--ink-2)' }}>
              {`one fixed vector, d = ${st.d}`}
            </text>
          </>
        )}
      </Plot>
    </Figure>
  )
}

const TN = 6
/** Six distinct symbols, so “find the previous output in the input” is unambiguous. */
const perm = (seed: number) => {
  const r = mulberry32(seed)
  const a = ALPHA.map((_, k) => k)
  for (let k = a.length - 1; k > 0; k--) {
    const j = Math.floor(r() * (k + 1))
    ;[a[k], a[j]] = [a[j], a[k]]
  }
  return a.slice(0, TN)
}
const sym = (k: number) => (k < 0 ? '■' : ALPHA[k])

export function TeacherFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('seq2seq-tf', { err: 1, seed: 2 })
  const [shown, setShown] = useState(TN)
  const [playing, setPlaying] = useState(false)
  useLoop(() => setShown((k) => (k >= TN ? (setPlaying(false), k) : k + 1)), playing, 1.4)
  const seq = perm(st.seed)
  const tf = pointerDecode(seq, true, st.err)
  const fr = pointerDecode(seq, false, st.err)
  const wrong = (o: number[]) => o.filter((v, i) => v !== tf.truth[i]).length
  const W = 640
  const x = (i: number) => 150 + i * 80
  const rowY = [118, 250]
  const rows = [
    { r: tf, title: 'Training', sub: 'teacher forcing', feedTone: () => 'data' as const },
    { r: fr, title: 'Inference', sub: 'free running', feedTone: (i: number) => (fr.out[i - 1] === tf.truth[i - 1] ? ('ok' as const) : ('bad' as const)) },
  ]
  return (
    <Figure
      no={no}
      title="Teacher forcing: what the decoder is fed"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setShown(TN), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div>
            <div className="hint" style={{ marginBottom: 4 }}>
              Force a mistake at step
            </div>
            <Seg value={st.err} label="Mistake step" options={[{ v: -1, l: 'none' }, ...Array.from({ length: TN - 1 }, (_, i) => ({ v: i, l: String(i + 1) }))]} onChange={(err) => (set((q) => ({ ...q, err })), setShown(TN))} />
          </div>
          <Readout
            rows={[
              ['Wrong outputs, training', `${wrong(tf.out)} of ${TN}`],
              ['Wrong outputs, inference', `${wrong(fr.out)} of ${TN}`],
            ]}
          />
          <div className="hint">
            The decoder has learned one rule: find the token it was just fed in the input, and output the symbol to its left. ■ means “end of sequence”.
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={(p) => (p && shown >= TN && setShown(0), setPlaying(p))} onStep={() => setShown((k) => Math.min(TN, k + 1))} onReset={() => (setShown(0), setPlaying(false))} counter={`step ${shown} of ${TN}`} stepLabel="Decode one step" />
          <button className="btn ghost" onClick={() => set((q) => ({ ...q, seed: q.seed + 1 }))}>
            <Icon name="shuffle" size={13} /> New input
          </button>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} 330`} width="100%" role="img" aria-label="Decoder steps with teacher forcing and with free running, showing what is fed in and what comes out" style={{ display: 'block' }}>
        <text x={10} y={26} style={TITLE}>
          input
        </text>
        {seq.map((s, j) => (
          <Chip key={j} x={x(j)} y={22} s={22} ch={ALPHA[s]} tone="data" />
        ))}
        <text x={10} y={58} style={TITLE}>
          target
        </text>
        <text x={10} y={72} style={LBL}>
          (reversed)
        </text>
        {tf.truth.map((s, j) => (
          <Chip key={j} x={x(j)} y={60} s={22} ch={ALPHA[s]} tone="plain" />
        ))}
        {rows.map(({ r, title, sub, feedTone }, k) => (
          <g key={title}>
            <line x1={10} x2={W - 10} y1={rowY[k] - 30} y2={rowY[k] - 30} stroke="var(--rule)" />
            <text x={10} y={rowY[k] + 30} style={TITLE}>
              {title}
            </text>
            <text x={10} y={rowY[k] + 45} style={LBL}>
              {sub}
            </text>
            {r.out.map((o, i) => {
              const on = i < shown
              const fed = r.fed[i]
              return (
                <g key={i} opacity={on ? 1 : 0.12} style={{ transition: 'opacity 280ms ease-out' }}>
                  {i > 0 && k === 1 && <path d={`M${x(i - 1) + 12} ${rowY[k] + 74} C ${x(i - 1) + 44} ${rowY[k] + 74}, ${x(i) - 44} ${rowY[k] - 4}, ${x(i) - 13} ${rowY[k] - 4}`} fill="none" stroke={feedTone(i) === 'bad' ? 'var(--neg)' : 'var(--cd)'} strokeWidth={1.2} strokeDasharray="3 3" />}
                  {i > 0 && k === 0 && <path d={`M${x(i - 1)} 72 C ${x(i - 1)} 84, ${x(i) - 30} 80, ${x(i) - 13} ${rowY[k] - 6}`} fill="none" stroke="var(--cb)" strokeWidth={1} strokeOpacity={0.5} strokeDasharray="3 3" />}
                  {i === 0 ? (
                    <text x={x(i)} y={rowY[k] + 4} textAnchor="middle" style={{ font: '11px var(--mono)', fill: 'var(--ink-3)' }}>
                      start
                    </text>
                  ) : (
                    <Chip x={x(i)} y={rowY[k]} s={20} ch={sym(fed)} tone={feedTone(i)} />
                  )}
                  <line x1={x(i)} x2={x(i)} y1={rowY[k] + 12} y2={rowY[k] + 24} stroke="var(--ink-3)" />
                  <rect x={x(i) - 22} y={rowY[k] + 24} width={44} height={20} rx={6} fill="var(--paper-2)" stroke="var(--ink-3)" />
                  <text x={x(i)} y={rowY[k] + 38} textAnchor="middle" style={{ font: '10.5px var(--sans)', fill: 'var(--ink-2)' }}>
                    {`step ${i + 1}`}
                  </text>
                  <line x1={x(i)} x2={x(i)} y1={rowY[k] + 44} y2={rowY[k] + 62} stroke="var(--ink-3)" />
                  <Chip x={x(i)} y={rowY[k] + 74} s={22} ch={sym(o)} tone={o === tf.truth[i] ? 'ok' : 'bad'} />
                </g>
              )
            })}
          </g>
        ))}
        <text x={x(0) - 30} y={rowY[0] - 14} style={LBL}>
          fed in ↓
        </text>
      </svg>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <BottleneckFigure />
    <TeacherFigure />
  </>
)

export default function Seq2Seq() {
  return (
    <>
      <Question>How can a network turn one sequence into a different one, like a French sentence into English, and why did the first design break down on long sentences?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A sequence-to-sequence model has two recurrent networks. The <strong>encoder</strong> reads the input one token at a time. Its final hidden state, the <strong>context vector</strong>{' '}
          <M>{'\\cd{\\mathbf c}'}</M>, is handed to the <strong>decoder</strong>, which writes the output one token at a time, feeding each token it writes back in as its next input.
        </p>
        <p>
          The weak point is visible in the picture: everything the decoder will ever know about the input must squeeze through <M>{'\\cd{\\mathbf c}'}</M>, a vector whose size is fixed before
          training, whether the sentence has 4 words or 40. <strong>Attention</strong> removes that funnel: the decoder keeps every encoder state and, at each output step, looks back at
          whichever ones it needs.
        </p>
        <p>
          Our toy task is to <em>reverse</em> a string of letters: <span className="c-b">C A F E</span> becomes <span className="c-d">E F A C</span>. It is easy to state, and the right answer
          is never in doubt, so we can watch exactly what each design loses.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            With a fixed vector of <M>{'d = 32'}</M> numbers, grow the input from 2 to 16 letters. What happens to the share of letters each design gets right?
          </>
        }
        answer={2}
        why="A fixed list of 32 numbers has to hold more and more letters, so they blur into each other. With attention every letter keeps its own notes, and the model looks up the one it needs."
        options={['Both stay near 100%', 'Both fall together', 'The fixed vector falls, attention stays near 100%']}
        reveal="Press “Grow the sequence” and watch the red letters appear on the left while the heatmap on the right stays a crisp diagonal."
      />
      <BottleneckFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>The encoder is an RNN (in practice an LSTM) over the inputs <M>{'\\cb{x_1}, \\dots, \\cb{x_n}'}</M>; the decoder is a second RNN with state <M>{'\\mathbf s_i'}</M>:</p>
        <MB>{'\\mathbf h_j = f(\\mathbf h_{j-1}, \\cb{x_j}), \\qquad \\cd{\\mathbf c} = \\mathbf h_n, \\qquad \\mathbf s_i = g(\\mathbf s_{i-1}, y_{i-1}, \\cd{\\mathbf c}), \\qquad p(y_i \\mid \\cdot) = \\text{softmax}(V\\mathbf s_i)'}</MB>
        <p>
          In words: the encoder folds the inputs into its state; the context is its last state; the decoder updates its own state from the previous output token <M>{'y_{i-1}'}</M> and the
          context, then a <Term t="softmax">softmax</Term> turns that state into probabilities for the next token. Training minimises the <Term t="ce">cross-entropy</Term>{' '}
          <M>{'-\\sum_i \\log p(y_i)'}</M> of the correct output tokens.
        </p>
        <p>Attention (Bahdanau, Cho and Bengio, 2014) gives every output step its own context, a weighted average of all encoder states:</p>
        <MB>{'e_{ij} = \\text{score}(\\mathbf s_{i-1}, \\mathbf h_j), \\qquad \\ce{a_{ij}} = \\frac{e^{e_{ij}}}{\\sum_{k} e^{e_{ik}}}, \\qquad \\cd{\\mathbf c_i} = \\sum_j \\ce{a_{ij}}\\,\\mathbf h_j'}</MB>
        <p>
          Read it as: score how relevant each input position <M>j</M> is to output step <M>i</M>, softmax the scores into weights that sum to 1, and average the encoder states with those
          weights. The grid of weights <M>{'\\ce{a_{ij}}'}</M> is the alignment heatmap in Figure 1. The memory now grows with the input: <M>n</M> vectors instead of one.
        </p>
      </Section>

      <Section id="capacity" no="§3" title="The capacity model behind Figure 1">
        <p>
          Training real LSTMs in the browser would be slow and noisy, so Figure 1 uses a <strong>simplified model</strong> that keeps only the storage question. Each letter <M>k</M> has a random
          code <M>{'\\mathbf e_k'}</M> (entries <M>{'\\pm 1/\\sqrt d'}</M>, so length 1) and each position <M>j</M> a random code <M>{'\\mathbf p_j'}</M> (entries <M>{'\\pm 1'}</M>). Real
          encoders learn their codes; random ones are enough to show the limit.
        </p>
        <Steps
          rows={[
            ['\\mathbf c = \\sum_{m=1}^{n} \\mathbf p_m \\odot \\mathbf e_{s_m}', 'Fixed vector: tie each letter to its position by multiplying entry by entry, then add everything into one vector of d numbers.'],
            ['\\mathbf p_j \\odot \\mathbf c = \\mathbf e_{s_j} + \\sum_{m \\ne j} \\mathbf p_j \\odot \\mathbf p_m \\odot \\mathbf e_{s_m}', 'To read position j, multiply by p_j again. Since (±1)² = 1, p_j ⊙ p_j is all ones and the wanted letter comes back exactly; every other letter comes back scrambled.'],
            ['\\mathbf e_k \\cdot (\\mathbf p_j \\odot \\mathbf c) \\approx \\begin{cases} 1 + \\text{noise} & k = s_j \\\\ 0 + \\text{noise} & k \\ne s_j \\end{cases}', 'Score every letter with a dot product. Each scrambled term is a random-sign vector, so its dot product with a code averages 0 with variance 1/d.'],
            ['\\text{noise} \\sim \\sqrt{(n-1)/d}', 'Variances of independent terms add: n − 1 terms of variance 1/d. The standard deviation is the square root.'],
            ['n \\ll d \\;\\Rightarrow\\; \\text{reliable}; \\quad n \\to d \\;\\Rightarrow\\; \\text{errors}', 'The right letter scores about 1. Once the noise is a sizeable fraction of 1, a wrong letter often scores higher.'],
          ]}
        />
        <p>
          Attention keeps the <M>n</M> letter codes separate, so nothing is added on top of anything. It only has to <em>find</em> position <M>j</M>: the query is <M>{'\\mathbf p_j'}</M>, the
          keys are the position codes, and the scaled score is <M>{'\\mathbf p_j\\cdot\\mathbf p_j/\\sqrt d = \\sqrt d'}</M> for the right position against roughly <M>{'\\pm 1'}</M> for the
          others. The softmax turns that gap into a sharp peak.
        </p>
        <Worked>
          <p style={{ margin: 0 }}>Reset Figure 1, then set the length to 4 and <M>{'d = 16'}</M>. The input is F A E H, so output step 1 must find position 4 (H).</p>
          <ol>
            <li>
              Right position: <M>{'\\mathbf p_4\\cdot\\mathbf p_4/\\sqrt{16} = 16/4 = 4'}</M>. The other three scores come out as <M>{'-1,\\ 2,\\ 1.5'}</M>.
            </li>
            <li>
              Exponentiate: <M>{'e^{-1} = 0.37,\\ e^{2} = 7.39,\\ e^{1.5} = 4.48,\\ e^{4} = 54.60'}</M>; the total is 66.84.
            </li>
            <li>
              Weight on H: <M>{'54.60 / 66.84 = 0.817'}</M>. Click output row 1 and check it in the live box.
            </li>
            <li>
              Fixed-vector noise here: <M>{'\\sqrt{3/16} \\approx 0.43'}</M>. At <M>{'n = 16'}</M> it is <M>{'\\sqrt{15/16} \\approx 0.97'}</M>, as large as the signal itself.
            </li>
          </ol>
        </Worked>
        <Deeper title="Why an early seq2seq paper reversed its input">
          <p>
            Sutskever, Vinyals and Le (2014) found their LSTM translated better when the <em>source</em> sentence was fed backwards. A recurrent encoder remembers recent tokens best, and
            reversing put the first source words closest to the first target words. Turn on “Older inputs fade” in Figure 1: on the Reverse task the first outputs (the newest inputs) are
            the safest, while on Copy the early outputs suffer most. Attention made this trick unnecessary.
          </p>
        </Deeper>
      </Section>

      <Section id="teacher" no="§4" title="Teacher forcing">
        <p>
          The decoder feeds its own previous output back in. During <strong>training</strong>, we usually feed it the <em>correct</em> previous token instead, whatever it actually predicted.
          This is <strong>teacher forcing</strong>. It keeps each step’s training signal clean. In a transformer decoder, which has no recurrent state to wait for, it also lets all steps be computed in parallel. A recurrent decoder must still go one step at a time.
        </p>
        <p>
          At <strong>inference</strong> there is no correct answer to feed, so the decoder runs free on its own outputs. A model that never practised recovering from its own mistakes can
          compound one error into many. This gap is called <strong>exposure bias</strong>.
        </p>
        <TeacherFigure no="2" />
        <p>
          With a mistake at step 2, the trained decoder is told the truth at step 3 and recovers immediately: one wrong letter. Running free, it searches the input for its own wrong letter
          and continues from there, so every later step is off. Fixes include scheduled sampling (gradually feeding the model its own predictions during training) and beam search (keeping
          several candidate outputs at inference).
        </p>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Neural machine translation.</strong> Encoder-decoder LSTMs with attention powered Google Translate from 2016. The alignment heatmaps really did line up words across
            languages, crossing over where word order differs.
          </p>
          <p>
            <strong>The transformer keeps the attention and drops the recurrence.</strong> Its encoder-decoder (cross) attention is the same weighted sum, taken over learned projections of the states: <M>{'\\cd{\\mathbf c_i} = \\sum_j \\ce{a_{ij}}\\mathbf h_j'}</M>, with
            the scaled dot product from the attention lesson as the score.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Teacher forcing is everywhere.</strong> GPT-style language models are pretrained with it: predict token <M>{'t+1'}</M> from the true tokens up to <M>t</M>, all positions at once.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>“Just make the context vector bigger.”</strong> A larger <M>d</M> delays the collapse (try <M>{'d = 64'}</M>), but any fixed size is eventually too small, and the cost is
              paid on every input, short or long.
            </>,
            <>
              <strong>Picturing the context vector as slots.</strong> Nothing is stored in a separate place: every input is spread across all <M>d</M> numbers and they overlap. That overlap is
              the noise.
            </>,
            <>
              <strong>Using teacher forcing at test time.</strong> There is no ground truth then. The decoder must consume its own outputs, which is exactly where exposure bias bites.
            </>,
            <>
              <strong>Reading attention weights as a full explanation.</strong> They show where the decoder looked, not why it produced a token. Different weight patterns can give the same
              output.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="noise"
          prompt={
            <>
              In the capacity model, about how large is the read-back noise for <M>{'n = 17'}</M> letters in <M>{'d = 64'}</M> numbers?
            </>
          }
          answer={0.5}
          tol={0.02}
          hint="Use √((n − 1)/d)."
          solution={<M>{'\\sqrt{16/64} = \\sqrt{0.25} = 0.5'}</M>}
        />
        <NumQ
          id="weight"
          prompt={
            <>
              One output step scores four input positions <M>{'(4, 0, 0, 0)'}</M>. What attention weight goes to the first? Give three decimals.
            </>
          }
          answer={0.948}
          tol={0.003}
          hint="Softmax: e⁴ divided by e⁴ + 3e⁰."
          solution={<M>{'\\frac{e^4}{e^4 + 3} = \\frac{54.60}{57.60} = 0.948'}</M>}
        />
        <MCQ
          id="why-attn"
          prompt="Why does attention keep working on long inputs when the fixed context vector fails?"
          choices={[
            { t: 'Its vectors have more dimensions', why: 'In Figure 1 both designs use the same d. The difference is how many vectors are kept.' },
            { t: 'It keeps one vector per input position', ok: true, why: 'n separate vectors means no crosstalk between letters; the decoder only has to look up the right one.' },
            { t: 'It does not use a softmax', why: 'It does: the alignment weights are a softmax over input positions.' },
          ]}
        />
        <MCQ
          id="tf"
          prompt="Training with teacher forcing, the decoder predicts a wrong token at step 2. What is it fed at step 3?"
          choices={[
            { t: 'Its own wrong prediction', why: 'That is free running, used at inference.' },
            { t: 'The correct token for step 2', ok: true, why: 'Teacher forcing always feeds the ground truth, so the mistake cannot cascade during training (Figure 2, top row).' },
            { t: 'Nothing; training stops at the first mistake', why: 'The loss simply counts the mistake; later steps still train.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Once the decoder can attend to every encoder state, the recurrence itself starts to look optional. The transformer keeps only attention, adds residual connections and normalization,
        and processes all positions in parallel.
      </Callout>
    </>
  )
}
