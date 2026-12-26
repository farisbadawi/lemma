import { useMemo, useState } from 'react'
import { analogy, neighbours, oneHot, omega, peSim, posEnc, rowTimes } from '../math/embeddings'
import { norm } from '../math/linalg'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, pathOf, type Scale } from '../ui/Plot'
import { useGlide } from '../ui/motion'
import { MatrixView } from '../ui/viz'
import { M, MB, fmt, tex } from '../ui/Tex'

const WORDS = ['king', 'queen', 'man', 'woman', 'prince', 'princess', 'apple', 'banana', 'cherry']
const E0 = [
  [1.0, 3.0],
  [2.6, 2.4],
  [0.8, 1.0],
  [2.4, 0.4],
  [0.6, 2.2],
  [2.2, 1.6],
  [-2.5, 0.8],
  [-2.8, -0.4],
  [-2.0, 1.6],
]
// a : b :: c : ?   (target = b − a + c)
const ANALOGIES = [
  { a: 2, b: 0, c: 3, l: 'king − man + woman' },
  { a: 3, b: 5, c: 2, l: 'princess − woman + man' },
  { a: 0, b: 1, c: 4, l: 'queen − king + prince' },
]
const W = (i: number) => `\\text{${WORDS[i]}}`

/** A word label that glides with its dot. */
function Label({ s, p, text, color, bold }: { s: Scale; p: number[]; text: string; color: string; bold?: boolean }) {
  const [x, y] = useGlide([s.x(p[0]), s.y(p[1])], 22)
  return (
    <text x={x + 10} y={y - 8} style={{ font: `${bold ? 600 : 400} 13px var(--sans)`, fill: color, paintOrder: 'stroke', stroke: 'var(--sheet)', strokeWidth: 3 }}>
      {text}
    </text>
  )
}

export function WordMapFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('embeddings-fig1', { E: E0, mode: 'nn', sel: 0, an: 0 })
  const E = st.E
  const nn = st.mode === 'nn'
  const ranked = neighbours(E, E[st.sel], [st.sel])
  const top = ranked.slice(0, 3).map((r) => r.i)
  const A = ANALOGIES[st.an]
  const an = analogy(E, A.a, A.b, A.c)
  const move = (i: number) => (x: number, y: number) => set((s) => ({ ...s, sel: s.mode === 'nn' ? i : s.sel, E: s.E.map((e, k) => (k === i ? [+x.toFixed(2), +y.toFixed(2)] : e)) }))
  const tn = norm(an.t) || 1
  const colorOf = (i: number) => (nn ? (i === st.sel ? 'var(--ca)' : top.includes(i) ? 'var(--cd)' : 'var(--cb)') : i === an.best ? 'var(--cd)' : [A.a, A.b, A.c].includes(i) ? 'var(--ca)' : 'var(--cb)')
  return (
    <Figure
      no={no}
      title="A toy embedding: nine words as points in two dimensions"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.mode} label="Mode" options={[{ v: 'nn', l: 'Neighbours' }, { v: 'an', l: 'Analogy' }]} onChange={(m) => set((s) => ({ ...s, mode: m }))} />
          {nn ? (
            <>
              <div className="hint">
                Nearest to <b className="c-a">{WORDS[st.sel]}</b> by cosine similarity (bar length = cos):
              </div>
              <div style={{ display: 'grid', gap: 5 }}>
                {ranked.map((r, k) => (
                  <div key={r.i} style={{ display: 'grid', gridTemplateColumns: '64px 1fr 44px', alignItems: 'center', gap: 6, fontSize: 12.5, opacity: k < 3 ? 1 : 0.55 }}>
                    <span style={{ color: k < 3 ? 'var(--cd)' : 'var(--ink-2)' }}>{WORDS[r.i]}</span>
                    <span style={{ height: 6, borderRadius: 3, background: 'var(--paper-2)', position: 'relative' }}>
                      <span style={{ position: 'absolute', left: r.cos >= 0 ? '50%' : `${50 + r.cos * 50}%`, width: `${Math.abs(r.cos) * 50}%`, top: 0, bottom: 0, borderRadius: 3, background: r.cos >= 0 ? 'var(--cd)' : 'var(--ink-3)', transition: 'all 250ms' }} />
                    </span>
                    <span style={{ font: '500 12px var(--mono)', textAlign: 'right' }}>{fmt(r.cos, 2).replace('-', '−')}</span>
                  </div>
                ))}
              </div>
              <div className="hint">Click or drag any word to make it the query. Drag along its ray (away from the origin): the list does not change.</div>
            </>
          ) : (
            <>
              <div style={{ display: 'grid', gap: 4 }} role="group" aria-label="Analogy">
                {ANALOGIES.map((a, k) => (
                  <button key={k} className={k === st.an ? 'btn' : 'btn ghost'} aria-pressed={k === st.an} style={{ justifyContent: 'flex-start' }} onClick={() => set((s) => ({ ...s, an: k }))}>
                    {a.l}
                  </button>
                ))}
              </div>
              <div
                className="live"
                dangerouslySetInnerHTML={{
                  __html: tex(
                    `\\begin{aligned}\\cd{\\mathbf t} &= \\ca{${W(A.b)}} - \\ca{${W(A.a)}} + \\ca{${W(A.c)}}\\\\ &= (${fmt(an.t[0])}, ${fmt(an.t[1])})\\\\ \\text{nearest} &= \\cd{${an.best >= 0 ? W(an.best) : '?'}}\\;(\\cos = ${fmt(an.cos, 3)})\\end{aligned}`,
                    true,
                  ),
                }}
              />
              <div className="hint">
                The violet arrow is the offset from <b>{WORDS[A.a]}</b> to <b>{WORDS[A.b]}</b>. Copy it onto <b>{WORDS[A.c]}</b> and you land at <b className="c-d">t</b>. Drag{' '}
                {WORDS[A.c]} or {WORDS[A.b]} and watch the parallelogram follow.
              </div>
            </>
          )}
        </>
      }
    >
      <Plot dom={[-3.6, 3.6, -1.4, 3.6]} equal maxH={440} label="Words as points; rays from the origin show direction" xlabel="e₁" ylabel="e₂">
        {(s) => (
          <>
            {E.map((e, i) => {
              const k = 6 / (norm(e) || 1)
              const hot = nn ? i === st.sel || top.includes(i) : false
              return <line key={'r' + i} x1={s.x(0)} y1={s.y(0)} x2={s.x(e[0] * k)} y2={s.y(e[1] * k)} stroke={hot ? colorOf(i) : 'var(--ink-4)'} strokeOpacity={hot ? 0.45 : 0.18} strokeWidth={1} />
            })}
            {!nn && (
              <>
                <line x1={s.x(0)} y1={s.y(0)} x2={s.x((an.t[0] / tn) * 6)} y2={s.y((an.t[1] / tn) * 6)} stroke="var(--cd)" strokeOpacity={0.5} strokeDasharray="3 4" />
                <path d={pathOf(s, [E[A.a], E[A.b], an.t, E[A.c], E[A.a]])} fill="var(--ce)" fillOpacity={0.07} stroke="none" />
                <Arrow s={s} from={E[A.a]} to={E[A.b]} color="var(--ce)" width={1.6} dash="5 4" />
                <Arrow s={s} from={E[A.c]} to={an.t} color="var(--ce)" width={1.8} />
                <circle cx={s.x(an.t[0])} cy={s.y(an.t[1])} r={12} fill="none" stroke="var(--cd)" strokeWidth={1.4} />
                <Label s={s} p={[an.t[0] + 0.15, an.t[1] - 0.35]} text="t" color="var(--cd)" bold />
              </>
            )}
            {E.map((e, i) => (
              <g key={i} onPointerDownCapture={() => nn && set((q) => ({ ...q, sel: i }))}>
                <Handle s={s} x={e[0]} y={e[1]} r={i === st.sel && nn ? 7 : 5.5} color={colorOf(i)} label={`Word ${WORDS[i]}`} onMove={move(i)} />
                <Label s={s} p={e} text={WORDS[i]} color={colorOf(i) === 'var(--cb)' ? 'var(--ink-2)' : colorOf(i)} bold={colorOf(i) !== 'var(--cb)'} />
              </g>
            ))}
          </>
        )}
      </Plot>
    </Figure>
  )
}

export function LookupFigure({ no }: { no?: string }) {
  const [k, setK] = useState(3)
  const x = oneHot(k, WORDS.length)
  const out = rowTimes(x, E0)
  return (
    <Figure no={no} title="One-hot vector times the embedding matrix picks out one row">
      <div style={{ display: 'flex', gap: 14, alignItems: 'center', justifyContent: 'center', flexWrap: 'wrap' }}>
        <MatrixView A={x.map((v) => [v])} color="var(--ca)" rows={WORDS} cols={['x']} digits={0} cell={34} onCell={(i) => setK(i)} highlight={(i) => i === k} label={<M>{'\\ca{\\mathbf x}\\text{ (on its side)}'}</M>} />
        <span style={{ font: '20px var(--serif)', color: 'var(--ink-3)' }}>·</span>
        <MatrixView A={E0} color="var(--cb)" cols={['e₁', 'e₂']} digits={1} cell={44} highlight={(i) => i === k} onCell={(i) => setK(i)} label={<M>{'\\cb{E}\\;(9\\times 2)'}</M>} />
        <span style={{ font: '20px var(--serif)', color: 'var(--ink-3)' }}>=</span>
        <MatrixView A={[out]} color="var(--cd)" cols={['e₁', 'e₂']} digits={1} cell={44} label={<M>{`\\cd{\\mathbf e_{\\text{${WORDS[k]}}}}`}</M>} />
      </div>
      <div className="live" style={{ marginTop: 12 }} dangerouslySetInnerHTML={{ __html: tex(`\\ca{\\mathbf x}\\cb{E} = \\sum_i \\ca{x_i}\\,\\cb{E_{i,:}} = 0\\cdot\\cb{E_{\\text{king},:}} + \\dots + \\ca{1}\\cdot\\cb{E_{${W(k)},:}} + \\dots = \\cd{(${fmt(out[0], 1)}, ${fmt(out[1], 1)})}`, true) }} />
      <div className="hint" style={{ marginTop: 6 }}>Click any row to move the 1. Every term with a 0 vanishes, so the product is exactly the highlighted row.</div>
    </Figure>
  )
}

const P = 64

export function PositionFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('embeddings-fig3', { d: 16, p: 20 })
  const [playing, setPlaying] = useState(false)
  useLoop(() => set((s) => ({ ...s, p: (s.p + 1) % P })), playing, 8)
  const cw = 520 / P
  const ch = Math.min(12, 180 / st.d)
  const HH = st.d * ch
  const heat = useMemo(() => {
    const cells = []
    for (let pos = 0; pos < P; pos++) {
      const pe = posEnc(pos, st.d)
      for (let i = 0; i < st.d; i++) {
        const v = pe[i]
        cells.push(<rect key={pos * 999 + i} x={30 + pos * cw} y={14 + i * ch} width={cw + 0.4} height={ch + 0.4} fill={`color-mix(in oklab, ${v < 0 ? 'var(--ink-3)' : 'var(--cb)'} ${Math.round(Math.abs(v) * 70)}%, var(--sheet))`} />)
      }
    }
    return cells
  }, [st.d, cw, ch])
  const sims = Array.from({ length: P }, (_, q) => [q, peSim(st.p, q, st.d)])
  const pe = posEnc(st.p, st.d)
  return (
    <Figure
      no={no}
      title="Sinusoidal positional encodings and how similar two positions are"
      actions={
        <button className="btn ghost" onClick={() => (setPlaying(false), reset())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.d} label="Dimensions d" options={[4, 8, 16, 32, 64].map((v) => ({ v, l: `d=${v}` }))} onChange={(d) => set((s) => ({ ...s, d }))} />
          <Slider label="p \text{ (position)}" value={st.p} min={0} max={P - 1} step={1} digits={0} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, p: Math.round(v) }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\omega_0 &= 1,\\ \\omega_1 = ${fmt(omega(1, st.d), 3)}\\\\ \\mathrm{PE}(\\ca{${st.p}}) &= (\\sin ${st.p}\\omega_0, \\cos ${st.p}\\omega_0, \\sin ${st.p}\\omega_1, \\dots)\\\\ &= (${pe.slice(0, 4).map((v) => fmt(v, 2)).join(', ')}, \\dots)\\end{aligned}`, true) }} />
          <Readout
            rows={[
              [<M>{'\\text{sim}(p, p\\pm 1)'}</M>, fmt(peSim(st.p, st.p + 1, st.d), 3)],
              [<M>{'\\text{sim}(p, p\\pm 5)'}</M>, fmt(peSim(st.p, st.p + 5, st.d), 3)],
              [<M>{'\\text{sim}(p, p\\pm 20)'}</M>, fmt(peSim(st.p, st.p + 20, st.d), 3)],
            ]}
          />
          <div className="hint">Press Play. The bump slides with p but keeps exactly the same shape: similarity depends only on the distance between positions.</div>
        </>
      }
      foot={<PlayBar playing={playing} onPlay={setPlaying} onReset={() => (setPlaying(false), set((s) => ({ ...s, p: 0 })))} counter={`p = ${st.p}`} />}
    >
      <svg
        viewBox={`0 0 560 ${HH + 34}`}
        width="100%"
        role="img"
        aria-label="Heatmap of positional encodings: position across, dimension down"
        style={{ display: 'block', cursor: 'pointer' }}
        onPointerDown={(e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect()
          const px = ((e.clientX - r.left) / r.width) * 560
          set((s) => ({ ...s, p: Math.max(0, Math.min(P - 1, Math.floor((px - 30) / cw))) }))
        }}
      >
        <text x={30} y={10} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
          position → (click to choose p)
        </text>
        <text x={4} y={18} style={{ font: '10px var(--sans)', fill: 'var(--ink-3)' }}>
          dim
        </text>
        {heat}
        <rect x={30 + st.p * cw - 1} y={12} width={cw + 2} height={HH + 4} fill="none" stroke="var(--ink)" strokeWidth={1.4} rx={1.5} style={{ transition: playing ? undefined : 'x 200ms' }} />
        <text x={24} y={14 + ch * 0.8} textAnchor="end" style={{ font: '9.5px var(--mono)', fill: 'var(--ink-3)' }}>
          0
        </text>
        <text x={24} y={14 + HH} textAnchor="end" style={{ font: '9.5px var(--mono)', fill: 'var(--ink-3)' }}>
          {st.d - 1}
        </text>
        <text x={30} y={HH + 30} style={{ font: '11px var(--sans)', fill: 'var(--ink-3)' }}>
          <tspan fill="var(--cb)">blue = positive</tspan> · <tspan fill="var(--ink-3)">grey = negative</tspan> · top rows wiggle fast, bottom rows slowly
        </text>
      </svg>
      <Plot dom={[0, P - 1, -0.5, 1.05]} aspect={2.6} maxH={220} label="Similarity of position p with every other position" xlabel="position q" ylabel="sim(p, q)">
        {(s) => (
          <>
            <line x1={s.x(st.p)} x2={s.x(st.p)} y1={s.y(-0.5)} y2={s.y(1.05)} stroke="var(--ca)" strokeWidth={1} strokeDasharray="3 3" />
            <path d={pathOf(s, sims)} fill="none" stroke="var(--cd)" strokeWidth={1.8} strokeLinejoin="round" />
            <circle cx={s.x(st.p)} cy={s.y(1)} r={4} fill="var(--cd)" />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <WordMapFigure />
    <PositionFigure />
  </>
)

export default function Embeddings() {
  return (
    <>
      <Question>A network only does arithmetic on numbers. How does it turn the word “queen”, or the fact that a word came third in a sentence, into numbers it can learn from?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Give every word in the vocabulary its own <Term t="vector">vector</Term>, a short list of numbers, and let training move those vectors around. Words used in similar ways get
          pushed in similar directions. That table of learned vectors is an <strong>embedding</strong>.
        </p>
        <p>
          Real embeddings have hundreds of numbers per word. Here each word gets just two, so we can draw them as points. Similarity is measured by <Term t="cosine">cosine similarity</Term>:
          do two arrows from the origin point the same way? Length is ignored.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            In Figure 1, drag <b>apple</b> twice as far from the origin along its own ray. Do its nearest neighbours change?
          </>
        }
        answer={1}
        why="Nearest is judged here by the angle between arrows (cosine similarity), not by distance. Moving straight outward makes the arrow longer but does not change its angle."
        options={['Yes, it moves away from banana and cherry', 'No, nothing in the list changes']}
        reveal="Click apple first so it is the query, then drag it outward along the faint ray through it."
      />
      <WordMapFigure no="1" />

      <Section id="math" no="§2" title="The mathematics of a lookup table">
        <p>
          Number the vocabulary <M>{'1, \\dots, V'}</M> (here <M>{'V = 9'}</M> words). The embedding <Term t="matrix">matrix</Term> <M>{'\\cb{E}'}</M> has <M>V</M> rows and <M>d</M> columns
          (here <M>{'d = 2'}</M>); row <M>i</M>, written <M>{'\\cb{E_{i,:}}'}</M>, is the vector for word <M>i</M>. Looking a word up just means reading its row.
        </p>
        <p>
          On paper, that lookup is a matrix product. Write the word as a <strong>one-hot</strong> vector <M>{'\\ca{\\mathbf x}'}</M>: length <M>V</M>, all zeros except a 1 in the word’s
          position. Then
        </p>
        <MB>{'\\ca{\\mathbf x}\\,\\cb{E} = \\sum_{i=1}^{V} \\ca{x_i}\\,\\cb{E_{i,:}} = \\cb{E_{k,:}} \\quad\\text{when } \\ca{x_k} = 1 \\text{ and every other } \\ca{x_i} = 0'}</MB>
        <p>In words: a row vector times a matrix is a weighted sum of the matrix’s rows. With one weight equal to 1 and the rest 0, the sum is just that one row.</p>
      </Section>
      <LookupFigure no="2" />

      <Section id="similarity" no="§3" title="Neighbours and analogies">
        <p>
          The nearest neighbours of word <M>w</M> are the words whose rows have the highest cosine similarity with <M>{'\\cb{E_{w,:}}'}</M>:
        </p>
        <MB>{'\\cos(\\mathbf u, \\mathbf v) = \\frac{\\mathbf u\\cdot\\mathbf v}{\\|\\mathbf u\\|\\,\\|\\mathbf v\\|}'}</MB>
        <p>
          Read it as: the <Term t="dot">dot product</Term> divided by both lengths, so only the angle between the arrows counts. An analogy “a is to b as c is to ?” adds the offset from a to b
          onto c, then asks which word points most nearly the same way as the result <M>{'\\cd{\\mathbf t}'}</M>:
        </p>
        <MB>{'\\cd{\\mathbf t} = \\cb{\\mathbf e_b} - \\cb{\\mathbf e_a} + \\cb{\\mathbf e_c}, \\qquad \\text{answer} = \\arg\\max_{w \\ne a,b,c} \\cos(\\cd{\\mathbf t}, \\cb{\\mathbf e_w})'}</MB>
        <p>
          The symbol <M>{'\\arg\\max_w'}</M> means “the word <M>w</M> that makes the expression largest”. The three input words are excluded, otherwise the answer is usually one of them.
        </p>
        <Worked>
          <p style={{ margin: 0 }}>Reset Figure 1 and switch to Analogy. The default positions are man (0.8, 1.0), woman (2.4, 0.4), king (1.0, 3.0), queen (2.6, 2.4).</p>
          <ol>
            <li>
              Offset from man to woman: <M>{'(2.4 - 0.8,\\ 0.4 - 1.0) = (1.6, -0.6)'}</M>. This is the violet arrow.
            </li>
            <li>
              Add it to king: <M>{'\\cd{\\mathbf t} = (1.0 + 1.6,\\ 3.0 - 0.6) = (2.6, 2.4)'}</M>.
            </li>
            <li>
              That is exactly queen, so <M>{'\\cos(\\mathbf t, \\text{queen}) = 1'}</M>.
            </li>
            <li>
              In Neighbours mode with king selected: <M>{'\\cos(\\text{king}, \\text{prince}) = \\frac{1.0\\cdot0.6 + 3.0\\cdot2.2}{\\sqrt{10}\\,\\sqrt{5.2}} = \\frac{7.2}{7.21} \\approx 0.998'}</M>.
            </li>
          </ol>
        </Worked>
        <Steps
          rows={[
            ['\\mathbf e_b - \\mathbf e_a = \\mathbf t - \\mathbf e_c', 'Rearrange the target formula. The offset a → b equals the offset c → t.'],
            ['\\text{a, b, t, c form a parallelogram}', 'Two opposite sides are the same arrow, which is the definition of a parallelogram (the violet shading).'],
            ['\\cos(\\mathbf t, \\mathbf e_w) = \\cos(k\\,\\mathbf t, \\mathbf e_w),\\ k > 0', 'Cosine ignores length, so only the direction of t matters: the green dashed ray.'],
          ]}
        />
      </Section>

      <Section id="position" no="§4" title="Where is the word? Positional encodings">
        <p>
          Attention, the core of a transformer, compares every word with every other word but has no built-in sense of order: shuffle the words and each one gets the same comparisons. So a
          vector describing the <em>position</em> is added to each word’s embedding. The original transformer uses sines and cosines at <M>{'d/2'}</M> different speeds:
        </p>
        <MB>{'\\mathrm{PE}(\\ca{p}, 2k) = \\sin(\\ca{p}\\,\\omega_k), \\quad \\mathrm{PE}(\\ca{p}, 2k+1) = \\cos(\\ca{p}\\,\\omega_k), \\quad \\omega_k = \\frac{1}{10000^{2k/d}}'}</MB>
        <p>
          In words: dimension pair <M>k</M> is a point going round a circle as the position <M>{'\\ca{p}'}</M> grows, at speed <M>{'\\omega_k'}</M>. Pair 0 turns fast (one radian per
          step); later pairs turn ever more slowly, like the hands of a clock. Together they give every position a unique pattern, a column of the heatmap below.
        </p>
      </Section>
      <PositionFigure no="3" />
      <Section id="position-math" no="§5" title="Why similarity depends only on distance">
        <p>Take the dot product of the encodings of positions p and q, one sine/cosine pair at a time:</p>
        <Steps
          rows={[
            ['\\mathrm{PE}(p)\\cdot\\mathrm{PE}(q) = \\sum_k \\big[\\sin(p\\omega_k)\\sin(q\\omega_k) + \\cos(p\\omega_k)\\cos(q\\omega_k)\\big]', 'Each pair contributes a sine product and a cosine product.'],
            ['= \\sum_k \\cos\\big((p - q)\\,\\omega_k\\big)', 'The identity cos(A − B) = cos A cos B + sin A sin B, applied to each pair.'],
            ['\\text{sim}(p, q) = \\tfrac{2}{d}\\sum_k \\cos\\big((p-q)\\,\\omega_k\\big)', 'Divide by the number of pairs, d/2, so that sim(p, p) = 1.'],
          ]}
        />
        <p>
          Only the gap <M>{'p - q'}</M> appears, which is why the bump in Figure 3 keeps its shape as it slides. Nearby positions are similar because, for a small gap and all but the fastest few pairs,{' '}
          <M>{'\\cos((p-q)\\omega_k)'}</M> is near 1.
        </p>
        <Worked>
          <p style={{ margin: 0 }}>
            With <M>{'d = 4'}</M> there are two pairs, <M>{'\\omega_0 = 1'}</M> and <M>{'\\omega_1 = 1/10000^{1/2} = 0.01'}</M>. So{' '}
            <M>{'\\mathrm{PE}(1) = (\\sin 1, \\cos 1, \\sin 0.01, \\cos 0.01) = (0.84, 0.54, 0.01, 1.00)'}</M>. Set d = 4 and p = 1 in Figure 3 to check. The similarity of positions 1 and 2 is{' '}
            <M>{'\\tfrac{1}{2}(\\cos 1 + \\cos 0.01) = \\tfrac12(0.540 + 1.000) = 0.770'}</M>.
          </p>
        </Worked>
        <Deeper title="Learned positions and rotary encodings">
          <p>
            Many models (GPT-2, BERT) instead learn a position table, exactly like a word embedding with one row per position. Rotary position embedding (RoPE), used in most recent large
            models, takes the same <M>{'\\omega_k'}</M> and rotates each pair of query and key coordinates by the angle <M>{'p\\,\\omega_k'}</M>. The dot product of a rotated query and key then
            depends on the gap between their positions, for the same reason as the derivation above.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Neural language models start with an embedding lookup.</strong> The vocabulary has tens to hundreds of thousands of tokens and each row has hundreds or thousands of numbers.
            Frameworks index the row directly (<code>nn.Embedding</code>); the one-hot product is the mathematical description, and it explains why the lookup sends gradient only to the rows of
            words that appeared in the batch.
          </p>
          <p>
            <strong>Retrieval runs on cosine neighbours.</strong> Search engines and retrieval-augmented chatbots embed documents and queries, then return the documents with the highest
            cosine similarity to the query.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Word analogies</strong> were the famous demonstration for word2vec embeddings. On real data they work for some relations and fail for many, so treat them as a sign that
            directions carry meaning, not as a reliable reasoning tool.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Ranking neighbours by raw dot product.</strong> Long vectors then tend to win simply because they are long. Divide by the lengths, or normalize the table once.
            </>,
            <>
              <strong>Forgetting to exclude the input words.</strong> The vector nearest to king − man + woman is frequently king itself. Every analogy benchmark removes a, b and c.
            </>,
            <>
              <strong>Reading meaning into single coordinates.</strong> In the toy, the axes look meaningful. In trained embeddings, meaning lives in directions that mix many coordinates.
            </>,
            <>
              <strong>Assuming attention knows word order.</strong> Without positional information, “dog bites man” and “man bites dog” look identical to self-attention.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="lookup"
          prompt={
            <>
              <M>{'E = \\begin{pmatrix} 1 & 4 \\\\ 2 & 5 \\\\ 3 & 6 \\end{pmatrix}'}</M> and <M>{'\\mathbf x = (0, 0, 1)'}</M>. What is the second number of <M>{'\\mathbf x E'}</M>?
            </>
          }
          answer={6}
          tol={0}
          hint="The 1 sits in position 3, so x E is row 3 of E."
          solution={<M>{'\\mathbf x E = 0\\cdot(1,4) + 0\\cdot(2,5) + 1\\cdot(3,6) = (3, 6)'}</M>}
        />
        <NumQ
          id="pe2"
          prompt={
            <>
              With <M>{'d = 2'}</M>, <M>{'\\mathrm{PE}(p) = (\\sin p, \\cos p)'}</M>. Compute <M>{'\\mathrm{PE}(3)\\cdot\\mathrm{PE}(5)'}</M> to three decimals (radians).
            </>
          }
          answer={Math.cos(2)}
          tol={0.003}
          hint="Use the derivation: the dot product is cos((p − q) ω) with ω = 1."
          solution={<M>{'\\sin3\\sin5 + \\cos3\\cos5 = \\cos(3-5) = \\cos 2 \\approx -0.416'}</M>}
        />
        <MCQ
          id="scale"
          prompt="One word’s embedding is multiplied by 3 (same direction, three times longer). What happens to its cosine-similarity neighbours?"
          choices={[
            { t: 'They are unchanged', ok: true, why: 'Cosine divides by the length, so the factor 3 cancels. Only direction matters, as the Predict experiment showed.' },
            { t: 'The word becomes more similar to everything', why: 'That is what happens to the raw dot product, not to cosine similarity.' },
            { t: 'It depends on the other words’ lengths', why: 'Other words’ lengths also cancel out of their own cosines; nothing about the ranking changes.' },
          ]}
        />
        <MCQ
          id="order"
          prompt="Why does a transformer add positional encodings to the token embeddings?"
          choices={[
            { t: 'To make the vectors longer so attention scores are larger', why: 'Length is not the goal; the encodings carry position information.' },
            { t: 'Because attention on its own treats the input as an unordered set', ok: true, why: 'Shuffling the tokens just shuffles the attention outputs. Adding a position-dependent vector lets the model tell first from third.' },
            { t: 'To normalize the embeddings', why: 'Normalization is done by layer norm, a separate step.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Embeddings plus positions are the input to the transformer block, where attention compares these vectors with dot products and layer norm and residuals keep the deep stack trainable.
      </Callout>
    </>
  )
}
