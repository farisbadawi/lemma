import { useState } from 'react'
import { alignment, anchorLoss, infoNCE, infoNCEGrad, sphereStep, tangent, uniformity, unit } from '../math/contrastive'
import type { Mat } from '../math/linalg'
import { mulberry32 } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, fnPath, pathOf } from '../ui/Plot'
import { BarChart, MatrixView } from '../ui/viz'
import { M, MB, fmt, tex } from '../ui/Tex'

/* ---------- Six photos, two augmented views each, embedded on the unit circle ---------- */
const NAMES = ['cat', 'boat', 'tree', 'cup', 'bike', 'shoe']
const PC = ['var(--ca)', 'var(--cb)', 'var(--cc)', 'var(--cd)', 'var(--ce)', 'var(--ink-2)']
const LR = 0.1
const ang = (t: number) => [Math.cos(t), Math.sin(t)]
function start(seed: number) {
  const r = mulberry32(seed)
  const A = NAMES.map(() => ang(r() * 2 * Math.PI))
  const B = NAMES.map(() => ang(r() * 2 * Math.PI))
  return { A, B, t: 0, hist: [infoNCE(A, B, 0.2).loss] }
}
type Run = { A: Mat; B: Mat; t: number; hist: number[] }

function LossCurve({ hist }: { hist: number[] }) {
  const hi = Math.max(0.5, ...hist)
  return (
    <Plot dom={[0, Math.max(10, hist.length - 1), 0, hi * 1.08]} aspect={2.3} maxH={120} label="InfoNCE loss during training" xlabel="step" ylabel="loss">
      {(s) => <path d={pathOf(s, hist.map((v, i) => [i, v]))} fill="none" stroke="var(--cd)" strokeWidth={1.6} />}
    </Plot>
  )
}

export function ContrastiveFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('contrastive', { tau: 0.2, seed: 2, forces: true })
  const [run, setRun] = useState<Run>(() => start(st.seed))
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(40)
  const [sel, setSel] = useState(0)
  const g = infoNCEGrad(run.A, run.B, st.tau)
  const step = () =>
    setRun((r) => {
      const s = sphereStep(r.A, r.B, st.tau, LR)
      const L = infoNCE(s.A, s.B, st.tau).loss
      return { A: s.A, B: s.B, t: r.t + 1, hist: [...r.hist, L].slice(-1500) }
    })
  useLoop(step, playing, speed)
  const restart = (seed: number) => (setPlaying(false), setRun(start(seed)))
  const move = (side: 'A' | 'B', i: number, x: number, y: number) =>
    setRun((r) => {
      const next = r[side].map((z, k) => (k === i ? unit([x, y]) : z))
      const A = side === 'A' ? next : r.A
      const B = side === 'B' ? next : r.B
      return { ...r, A, B, hist: [...r.hist, infoNCE(A, B, st.tau).loss].slice(-1500) }
    })
  const pos = g.S.map((r, i) => r[i])
  const neg = g.S.flatMap((r, i) => r.filter((_, j) => j !== i))
  const avg = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length
  const s = g.S[sel]
  const live = `\\ell_{\\text{${NAMES[sel]}}} = -\\log\\frac{e^{s_{ii}/\\tau}}{\\sum_j e^{s_{ij}/\\tau}} = -\\log\\frac{e^{${fmt(s[sel], 2)}/${fmt(st.tau, 2)}}}{${s.map((v) => `e^{${fmt(v, 2)}/${fmt(st.tau, 2)}}`).slice(0, 2).join('+')}+\\dots} = -\\log ${fmt(g.Pr[sel][sel], 3)} = ${fmt(g.rowLoss[sel], 3)}`
  const force = (z: number[], gz: number[]) => {
    const t = tangent(z, gz)
    const k = Math.min(0.45, 0.9 * Math.hypot(...t)) / (Math.hypot(...t) || 1)
    return [z[0] - t[0] * k, z[1] - t[1] * k]
  }
  return (
    <Figure
      no={no}
      title="Training embeddings with InfoNCE"
      actions={
        <button className="btn ghost" onClick={() => (reset(), restart(2), setSel(0))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\tau\ \text{(temperature)}" value={st.tau} min={0.05} max={1} log digits={2} color="var(--ca)" onChange={(tau) => set((q) => ({ ...q, tau }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(live, true) }} />
          <Readout
            rows={[
              [<>Loss <M>L</M> (all rows and columns)</>, <b>{fmt(g.loss, 3)}</b>],
              ['Mean positive similarity', fmt(avg(pos), 3)],
              ['Mean negative similarity', fmt(avg(neg), 3)],
              ['Alignment (lower is closer)', fmt(alignment(run.A, run.B), 3)],
              ['Uniformity (lower is more spread)', fmt(uniformity([...run.A, ...run.B]), 3)],
            ]}
          />
          <LossCurve hist={run.hist} />
          <div className="hint">
            Random embeddings score near <M>{'\\log 6 \\approx 1.79'}</M> per row at large <M>\tau</M>. On a circle a point cannot step around its neighbours, so a pair can get stuck behind another;
            drag a view past it. In hundreds of dimensions there is room to go around.
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={step} stepLabel="Gradient step" onReset={() => restart(st.seed)} speed={speed} onSpeed={setSpeed} counter={`step ${run.t}`} />
          <button className="btn ghost" onClick={() => (set((q) => ({ ...q, seed: q.seed + 1 })), restart(st.seed + 1))}>
            <Icon name="shuffle" size={13} /> New start
          </button>
          <Toggle checked={st.forces} onChange={(forces) => set((q) => ({ ...q, forces }))}>
            Show each step’s push
          </Toggle>
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, alignItems: 'flex-start' }}>
        <div style={{ flex: '1 1 280px', maxWidth: 380, minWidth: 0 }}>
          <Plot dom={[-1.45, 1.45, -1.45, 1.45]} equal maxH={380} label="Embeddings on the unit circle" axes={false} grid={false}>
            {(sc) => (
              <>
                <circle cx={sc.x(0)} cy={sc.y(0)} r={sc.x(1) - sc.x(0)} fill="none" stroke="var(--rule)" strokeWidth={1} />
                {run.A.map((a, i) => (
                  <line key={'c' + i} x1={sc.x(a[0])} y1={sc.y(a[1])} x2={sc.x(run.B[i][0])} y2={sc.y(run.B[i][1])} stroke={PC[i]} strokeOpacity={i === sel ? 0.75 : 0.4} strokeWidth={i === sel ? 2.2 : 1.4} />
                ))}
                {st.forces &&
                  [...run.A.map((a, i) => [a, g.gA[i]]), ...run.B.map((b, i) => [b, g.gB[i]])].map(([z, gz], k) => (
                    <Arrow key={'f' + k} s={sc} from={z} to={force(z, gz)} color="var(--ink-3)" width={1.1} head={6} />
                  ))}
                {run.A.map((a, i) => (
                  <g key={'a' + i}>
                    <Handle s={sc} x={a[0]} y={a[1]} r={6} color={PC[i]} label={`${NAMES[i]}, view a`} onMove={(x, y) => (setSel(i), move('A', i, x, y))} />
                    <text x={sc.x(a[0] * 1.2)} y={sc.y(a[1] * 1.2) + 4} textAnchor="middle" style={{ font: `${i === sel ? 600 : 400} 11px var(--sans)`, fill: PC[i] }}>
                      {NAMES[i]}
                    </text>
                  </g>
                ))}
                {run.B.map((b, i) => (
                  <Handle key={'b' + i} s={sc} x={b[0]} y={b[1]} r={5.5} shape="square" color={PC[i]} label={`${NAMES[i]}, view b`} onMove={(x, y) => (setSel(i), move('B', i, x, y))} />
                ))}
              </>
            )}
          </Plot>
          <div className="hint" style={{ textAlign: 'center' }}>
            Circle and square of one colour: two augmented views of the same photo. Every other point is a negative.
          </div>
        </div>
        <div style={{ flex: '1 1 250px', minWidth: 0 }}>
          <MatrixView
            A={g.S}
            color="var(--cd)"
            rows={NAMES.map((n) => n + ' a')}
            cols={NAMES}
            cell={40}
            highlight={(i, j) => i === j}
            onCell={(i) => setSel(i)}
            label={
              <>
                Similarity matrix <M>{'S_{ij} = \\mathbf a_i\\cdot\\mathbf b_j'}</M>; boxed diagonal = positives
              </>
            }
          />
          <div style={{ fontSize: 13, margin: '14px 0 2px' }}>
            Row <b style={{ color: PC[sel] }}>{NAMES[sel]}</b> after softmax: which b-view it picks
          </div>
          <BarChart values={g.Pr[sel]} labels={NAMES} colors={NAMES.map((_, j) => (j === sel ? PC[sel] : 'var(--ink-4)'))} max={1} height={130} ariaLabel={`Softmax over row ${NAMES[sel]}`} />
        </div>
      </div>
    </Figure>
  )
}

/* ---------- One anchor: temperature decides which negatives get pushed ---------- */
const NEG_NAMES = ['hard', 'medium', 'easy']
export function TemperatureFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('contrastive-temp', { tau: 0.5, s: [0.9, 0.6, 0.1, -0.5] })
  const a = anchorLoss(st.s[0], st.s.slice(1), st.tau)
  const Z = st.s.reduce((acc, v) => acc + Math.exp(v / st.tau), 0)
  const cols = ['var(--cd)', 'var(--ink-2)', 'var(--ink-2)', 'var(--ink-2)']
  const terms = st.s.map((v) => `e^{${fmt(v, 1)}/${fmt(st.tau, 2)}}`).join('+')
  return (
    <Figure
      no={no}
      title="One anchor: who gets pushed, and how hard"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="\tau\ \text{(temperature)}" value={st.tau} min={0.05} max={1.5} log digits={2} color="var(--ca)" onChange={(tau) => set((q) => ({ ...q, tau }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\ell &= -\\log\\frac{e^{${fmt(st.s[0], 1)}/${fmt(st.tau, 2)}}}{${terms}}\\\\ &= -\\log ${fmt(a.p[0], 3)} = \\mathbf{${fmt(a.loss, 3)}}\\end{aligned}`, true) }} />
          <Readout
            rows={[
              [<span className="c-d">Pull on the positive, (1 − p)/τ</span>, fmt(a.pull, 3)],
              ...a.push.map((v, j): [string, string] => [`Push on the ${NEG_NAMES[j]} negative, p/τ`, fmt(v, 3)]),
              ['Hard ÷ easy push', fmt(a.push[0] / a.push[2], 1) + '×'],
            ]}
          />
          <div className="hint">Drag the markers along the axis to change similarities.</div>
        </>
      }
      foot={
        <>
          <span>Temperature</span>
          <Seg value={st.tau} label="Temperature presets" options={[0.1, 0.5, 1].map((v) => ({ v, l: `τ = ${v}` }))} onChange={(tau) => set((q) => ({ ...q, tau }))} />
        </>
      }
    >
      <Plot dom={[-1.08, 1.08, 0, 1.05]} aspect={2.3} maxH={260} label="Softmax share of each candidate against its similarity to the anchor" xlabel="similarity to the anchor" ylabel="softmax share">
        {(sc) => (
          <>
            <path d={fnPath(sc, (x) => Math.exp(x / st.tau) / Z)} fill="none" stroke="var(--ce)" strokeWidth={1.4} strokeDasharray="5 4" />
            <text x={sc.x(-1.02)} y={sc.y(0.97)} style={{ font: '10.5px var(--sans)', fill: 'var(--ce)' }}>
              dashed: the share any similarity would get
            </text>
            {st.s.map((v, j) => {
              const p = a.p[j]
              return (
                <g key={j}>
                  <rect x={sc.x(v) - 9} y={sc.y(p)} width={18} height={Math.max(0, sc.y(0) - sc.y(p))} rx={2} fill={cols[j]} fillOpacity={j === 0 ? 0.8 : 0.45} style={{ transition: 'y 300ms var(--ease), height 300ms var(--ease)' }} />
                  <text x={sc.x(v)} y={sc.y(p) - 6} textAnchor="middle" style={{ font: '600 11px var(--mono)', fill: cols[j] }}>
                    {fmt(p, 2)}
                  </text>
                  <Handle s={sc} x={v} y={0.02} r={6} shape={j === 0 ? 'circle' : 'square'} color={cols[j]} label={j === 0 ? 'Positive similarity' : `${NEG_NAMES[j - 1]} negative similarity`} onMove={(x) => set((q) => ({ ...q, s: q.s.map((u, k) => (k === j ? +Math.max(-1, Math.min(1, x)).toFixed(2) : u)) }))} />
                </g>
              )
            })}
          </>
        )}
      </Plot>
      <div className="hint" style={{ marginTop: 6 }}>
        Green circle: the positive. Grey squares: three negatives. Bar height is each candidate’s softmax share <M>{'p_j'}</M>; the gradient pushes each negative in proportion to it.
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <ContrastiveFigure />
    <TemperatureFigure />
  </>
)

export default function Contrastive() {
  return (
    <>
      <Question>How can a model learn that two photos show the same kind of thing when nobody has labelled a single photo?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Take a photo and make two altered copies: crop one, recolour the other. These are two <em>views</em>. Whatever the photo shows, both views still show it. So ask an encoder to place
          the two views close together in embedding space, and far from the views of every other photo in the batch.
        </p>
        <p>
          No labels are needed: the pairing itself is the label. Each batch becomes a matching game in which every view must pick out its partner. To win, the encoder has to keep what survives
          cropping and recolouring (shape, object identity) and ignore what does not (exact colour, position).
        </p>
      </Section>

      <Predict
        prompt="Figure 1 starts from random embeddings. Press Play. Where will the six coloured pairs end up on the circle?"
        answer={1}
        why="The loss pulls the two halves of a pair together and pushes different pairs apart. On a circle, the way to be far from everyone at once is to spread out evenly."
        options={['All twelve points bunched together', 'Each pair together, the pairs spread evenly around the circle', 'Each pair together, all pairs crowded on one side']}
        reveal="Watch the coloured chords shrink (positives pulled together) while the pairs drift apart (negatives pushed away). The diagonal of the similarity matrix turns dark as it trains."
      />
      <ContrastiveFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          An encoder <M>f</M> maps each view to a vector, which we scale to length 1: <M>{'\\mathbf z = f(x)/\\|f(x)\\|'}</M>. For unit vectors the dot product is the{' '}
          <Term t="cosine">cosine similarity</Term>, between −1 and 1. Here the vectors live on a circle so you can see them; real encoders use hundreds of dimensions.
        </p>
        <p>
          A batch holds <M>N</M> photos with views <M>{'\\mathbf a_i'}</M> and <M>{'\\mathbf b_i'}</M>. Collect every similarity in a matrix:
        </p>
        <MB>{'S_{ij} = \\mathbf a_i\\cdot\\mathbf b_j \\qquad (i, j = 1,\\dots,N)'}</MB>
        <p>
          Read: “row <M>i</M>, column <M>j</M> is how similar view a of photo <M>i</M> is to view b of photo <M>j</M>”. The diagonal <M>{'S_{ii}'}</M> holds the positives; every other entry is
          a negative. The InfoNCE loss for row <M>i</M> treats the row as a classification problem whose right answer is column <M>i</M>:
        </p>
        <MB>{'\\ell_i = -\\log \\frac{e^{\\cd{S_{ii}}/\\ca{\\tau}}}{\\sum_{j=1}^{N} e^{S_{ij}/\\ca{\\tau}}}'}</MB>
        <p>
          Read: “softmax the row with temperature <M>{'\\ca{\\tau}'}</M>, and pay minus the log of the probability given to the true partner”. It is exactly the{' '}
          <Term t="ce">cross-entropy</Term> of an <M>N</M>-way classifier. If all similarities are equal the softmax is uniform and <M>{'\\ell_i = \\log N'}</M>; the further the true partner stands above the rest, the closer the loss gets to 0.
        </p>
        <p>
          The symmetric version used by CLIP and in Figure 1 also scores every column (each b-view must pick its a-view) and averages all <M>2N</M> terms:{' '}
          <M>{'L = \\frac{1}{2N}\\sum_i (\\ell_i^{\\text{row}} + \\ell_i^{\\text{col}})'}</M>. A small <M>\tau</M> (roughly 0.01 to 0.5 in practice) sharpens the softmax, as in Figure 2.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example: one anchor">
        <p>
          Zoom in on a single row. The anchor has similarity 0.9 to its positive and 0.6, 0.1 and −0.5 to three negatives: one hard (close to the anchor), one medium, one easy.
        </p>
        <TemperatureFigure no="2" />
        <Worked>
          <p style={{ margin: 0 }}>Reset Figure 2 (<M>{'\\tau = 0.5'}</M>).</p>
          <ol>
            <li>
              Divide by <M>\tau</M>: <M>{'(0.9, 0.6, 0.1, -0.5)/0.5 = (1.8, 1.2, 0.2, -1.0)'}</M>.
            </li>
            <li>
              Exponentiate: <M>{'e^{1.8} = 6.050,\\ e^{1.2} = 3.320,\\ e^{0.2} = 1.221,\\ e^{-1} = 0.368'}</M>. Total <M>{'10.959'}</M>.
            </li>
            <li>
              Softmax shares: <M>{'p = (0.552,\\ 0.303,\\ 0.111,\\ 0.034)'}</M>, the four bar heights.
            </li>
            <li>
              Loss: <M>{'\\ell = -\\ln 0.552 = 0.594'}</M>.
            </li>
            <li>
              Pushes (§4): <M>{'p_j/\\tau = 0.606,\\ 0.223,\\ 0.067'}</M>. The hard negative is pushed 9 times harder than the easy one. Drop <M>\tau</M> to 0.1 and it takes almost all the push.
            </li>
          </ol>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Where the pull and push come from">
        <p>
          Write <M>{'s_j = S_{ij}'}</M> for the anchor’s row and <M>{'p_j'}</M> for its softmax shares. Differentiate the loss with respect to each similarity:
        </p>
        <Steps
          rows={[
            ['\\ell = -\\frac{s_i}{\\tau} + \\log\\sum_j e^{s_j/\\tau}', 'Split the log of a fraction into a difference.'],
            ['\\frac{\\partial \\ell}{\\partial s_j} = -\\frac{[j = i]}{\\tau} + \\frac{e^{s_j/\\tau}}{\\tau\\sum_m e^{s_m/\\tau}} = \\frac{p_j - [j=i]}{\\tau}', 'The derivative of log Σ e^{s/τ} is the softmax share divided by τ. [j = i] is 1 for the positive, 0 otherwise.'],
            ['\\text{positive: } -\\frac{1-p_i}{\\tau} < 0, \\qquad \\text{negative } j: \\; +\\frac{p_j}{\\tau} > 0', 'Gradient descent raises the positive’s similarity and lowers each negative’s, in proportion to its share p_j.'],
            ['\\frac{\\partial s_j}{\\partial \\mathbf a_i} = \\mathbf b_j \\;\\Rightarrow\\; \\nabla_{\\mathbf a_i}\\ell = \\frac1\\tau\\Big(\\sum_j p_j\\,\\mathbf b_j - \\mathbf b_i\\Big)', 'Chain rule through s_j = a_i · b_j, then collect terms.'],
          ]}
        />
        <p>
          So a step <em>against</em> the gradient moves the anchor toward its partner <M>{'\\mathbf b_i'}</M> and away from <M>{'\\sum_j p_j\\mathbf b_j'}</M>, the softmax-weighted average of
          all candidates. Negatives the anchor already finds similar carry the biggest weights. Finally the step is projected onto the circle (its component along <M>{'\\mathbf a_i'}</M> is
          removed) and the vector rescaled to length 1. The grey arrows in Figure 1 show these steps for the symmetric loss, which adds the matching column terms, with lengths rescaled for drawing.
        </p>
        <Deeper title="Why normalize, and why negatives are essential">
          <p>
            Without the length-1 constraint the loss could shrink just by stretching vectors: doubling every vector multiplies every similarity by 4, which acts like dividing <M>\tau</M> by 4. Normalizing
            leaves direction as the only thing to learn.
          </p>
          <p>
            Without negatives the loss would be only the pull, <M>{'-S_{ii}/\\tau'}</M>, and an encoder that maps every image to the same point scores perfectly while learning nothing. The
            denominator prevents this collapse. Wang and Isola (2020) showed the loss balances two forces: <em>alignment</em> (positives close) and <em>uniformity</em> (all points spread over the
            sphere), the two diagnostics in Figure 1’s readout.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>SimCLR</strong> trains image encoders in nearly this way, with crops, colour jitter and blur as the augmentations, very large batches, and every other view in the batch as a
            negative. A linear classifier trained on the frozen embeddings then rivals fully supervised training.
          </p>
          <p>
            <strong>CLIP</strong> uses the symmetric loss of Figure 1 on hundreds of millions of image and caption pairs: row <M>i</M> is an image, column <M>i</M> its caption. Its temperature is a
            learned parameter. The result powers zero-shot classification and text-to-image retrieval.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Retrieval and search.</strong> Sentence-embedding models are trained with InfoNCE on question and answer pairs; at query time, search returns the stored vectors with the highest
            cosine similarity.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Thinking negatives are chosen by hand.</strong> They are simply the other items in the batch. Some may even show the same kind of object (false negatives), which is one
              reason very low temperatures hurt.
            </>,
            <>
              <strong>“Lower τ is always better.”</strong> Low <M>\tau</M> pours the push onto the hardest negatives and makes training jumpy; high <M>\tau</M> pushes everything weakly and the
              embeddings spread poorly. Typical values run from about 0.01 to 0.5.
            </>,
            <>
              <strong>Dropping the negatives.</strong> Pulling positives together alone is solved by collapsing everything to one point. Methods without explicit negatives (BYOL, DINO) need other
              tricks to avoid this.
            </>,
            <>
              <strong>Forgetting to normalize.</strong> Raw dot products can grow by inflating vector lengths instead of learning directions.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="con-loss"
          prompt={<>An anchor has similarity 0.8 to its positive and 0.2 to a single negative. With <M>{'\\tau = 0.5'}</M>, what is its InfoNCE loss? Three decimals.</>}
          answer={0.263}
          tol={0.004}
          hint="Divide both similarities by 0.5, softmax them, and take minus the natural log of the positive’s share."
          solution={<M>{'-\\ln\\frac{e^{1.6}}{e^{1.6}+e^{0.4}} = \\ln(1 + e^{-1.2}) \\approx 0.263'}</M>}
        />
        <NumQ
          id="con-logn"
          prompt="A batch has 64 pairs and the encoder is untrained: every similarity in a row is the same. What is each row’s loss? Three decimals."
          answer={4.159}
          tol={0.002}
          hint="Equal similarities give a uniform softmax over 64 candidates."
          solution={<M>{'-\\ln\\tfrac{1}{64} = \\ln 64 \\approx 4.159'}</M>}
        />
        <MCQ
          id="con-tau"
          prompt="You lower τ from 0.5 to 0.05. What happens to the push on the negatives?"
          choices={[
            { t: 'All negatives are pushed equally', why: 'Equal pushes happen at large τ, where the softmax flattens.' },
            { t: 'The most similar negatives get almost all of it', ok: true, why: 'The push on negative j is p_j/τ, and a small τ makes the softmax concentrate on the largest similarity. Figure 2 at τ = 0.1 shows it.' },
            { t: 'The easiest negatives get the most push', why: 'Easy negatives have low similarity, so their softmax shares become negligible.' },
          ]}
        />
        <MCQ
          id="con-diag"
          prompt="In the similarity matrix S, what should training do to the diagonal and to the rest?"
          choices={[
            { t: 'Raise the diagonal, lower the off-diagonal entries', ok: true, why: 'The diagonal holds the positive pairs (two views of one photo); everything else is a negative.' },
            { t: 'Raise every entry', why: 'Raising every entry leaves each softmax unchanged at best: the loss depends on the diagonal relative to the rest.' },
            { t: 'Make the matrix the identity exactly', why: 'On a circle with six pairs, negatives cannot all reach similarity 0; they settle at evenly spaced angles. The loss only needs the diagonal to stand out.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Contrastive learning builds good embeddings but cannot create new images. Variational autoencoders learn a latent space you can sample from, and decode the samples back into data.
      </Callout>
    </>
  )
}
