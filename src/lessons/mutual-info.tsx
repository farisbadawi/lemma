import { useRef } from 'react'
import { PRESETS, channel, contributions, infoMeasures, normalize2, product, randomGrid, type Grid } from '../math/mutual-info'
import { entropy } from '../math/ml'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Plot, fnPath } from '../ui/Plot'
import { useGlide } from '../ui/motion'
import { MatrixView } from '../ui/viz'
import { M, MB, fmt, tex } from '../ui/Tex'

const SYM = ['A', 'B', 'C', 'D']
const small = { font: '11px var(--sans)', fill: 'var(--ink-3)' }
const mono = { font: '500 11px var(--mono)' }

/* ---------- The joint table: editable heat cells with marginal bars on the left (p(x)) and top (p(y)) ---------- */
function JointGrid({ W, setCell }: { W: Grid; setCell: (i: number, j: number, w: number) => void }) {
  const P = normalize2(W)
  const g = useGlide(P.flat(), 0.02)
  const G = [0, 1, 2, 3].map((i) => g.slice(i * 4, i * 4 + 4))
  const px = G.map((r) => r.reduce((a, b) => a + b, 0))
  const py = [0, 1, 2, 3].map((j) => G.reduce((a, r) => a + r[j], 0))
  const pmax = Math.max(1e-9, ...g)
  const gx = 112
  const gy = 104
  const c = 76
  const L = 64
  const drag = useRef<{ i: number; j: number; y0: number; w0: number; moved: boolean } | null>(null)
  return (
    <svg viewBox={`0 0 ${gx + 4 * c + 8} ${gy + 4 * c + 8}`} width="100%" style={{ display: 'block', maxWidth: 440, margin: '0 auto', touchAction: 'none', userSelect: 'none' }} role="group" aria-label="Joint distribution table. Drag a cell up or down, or click it, to change its weight.">
      <text x={8} y={16} style={{ ...small, fill: 'var(--cb)' }}>
        rows: X, sent
      </text>
      <text x={8} y={31} style={{ ...small, fill: 'var(--ce)' }}>
        columns: Y, received
      </text>
      <text x={gx - 30} y={gy - 30} textAnchor="end" style={small}>
        bars: marginals
      </text>
      {px.map((p, i) => (
        <g key={'x' + i}>
          <rect x={gx - 24 - p * L} y={gy + i * c + c / 2 - 7} width={p * L} height={14} rx={2} fill="var(--cb)" fillOpacity={0.75} />
          <text x={gx - 28 - p * L} y={gy + i * c + c / 2 + 4} textAnchor="end" style={{ ...mono, fill: 'var(--cb)' }}>
            {p.toFixed(2)}
          </text>
          <text x={gx - 9} y={gy + i * c + c / 2 + 5} textAnchor="end" style={{ font: '600 14px var(--serif)', fill: 'var(--cb)' }}>
            {SYM[i]}
          </text>
        </g>
      ))}
      {py.map((p, j) => (
        <g key={'y' + j}>
          <rect x={gx + j * c + c / 2 - 7} y={gy - 24 - p * L} width={14} height={p * L} rx={2} fill="var(--ce)" fillOpacity={0.75} />
          <text x={gx + j * c + c / 2} y={gy - 28 - p * L} textAnchor="middle" style={{ ...mono, fill: 'var(--ce)' }}>
            {p.toFixed(2)}
          </text>
          <text x={gx + j * c + c / 2} y={gy - 8} textAnchor="middle" style={{ font: '600 14px var(--serif)', fill: 'var(--ce)' }}>
            {SYM[j]}
          </text>
        </g>
      ))}
      {G.map((row, i) =>
        row.map((p, j) => {
          const a = 0.04 + 0.82 * (p / pmax)
          return (
            <g
              key={`${i}${j}`}
              tabIndex={0}
              role="slider"
              aria-label={`p(X = ${SYM[i]}, Y = ${SYM[j]})`}
              aria-valuenow={+p.toFixed(3)}
              style={{ cursor: 'ns-resize', outline: 'none' }}
              onPointerDown={(e) => {
                ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
                drag.current = { i, j, y0: e.clientY, w0: W[i][j], moved: false }
              }}
              onPointerMove={(e) => {
                const d = drag.current
                if (!d || !e.buttons) return
                const dy = d.y0 - e.clientY
                if (Math.abs(dy) > 3) d.moved = true
                if (d.moved) setCell(i, j, Math.max(0, Math.min(20, +(d.w0 + dy / 22).toFixed(2))))
              }}
              onPointerUp={() => {
                const d = drag.current
                if (d && !d.moved) setCell(i, j, Math.min(20, W[i][j] + 1))
                drag.current = null
              }}
              onKeyDown={(e) => {
                const k = e.key === 'ArrowUp' ? 0.5 : e.key === 'ArrowDown' ? -0.5 : 0
                if (k) (e.preventDefault(), setCell(i, j, Math.max(0, Math.min(20, W[i][j] + k))))
              }}
            >
              <rect x={gx + j * c + 1} y={gy + i * c + 1} width={c - 2} height={c - 2} rx={4} fill="var(--ca)" fillOpacity={a} stroke="var(--rule)" />
              <text x={gx + j * c + c / 2} y={gy + i * c + c / 2 + 4} textAnchor="middle" style={{ ...mono, font: '500 12.5px var(--mono)', fill: a > 0.55 ? 'var(--sheet)' : 'var(--ink)' }}>
                {p < 0.0005 ? '0' : p.toFixed(3).replace(/^0/, '')}
              </text>
            </g>
          )
        }),
      )}
    </svg>
  )
}

/* ---------- Entropies as aligned bars: H(X) from the left, H(Y) from the right of H(X,Y); the overlap is I ---------- */
function InfoBars({ Hx, Hy, Hxy }: { Hx: number; Hy: number; Hxy: number }) {
  const [a, b, j] = useGlide([Hx, Hy, Hxy], 0.03)
  const I = Math.max(0, a + b - j)
  const W = 600
  const x = (v: number) => 74 + (v / 4) * (W - 100)
  const yStart = j - b
  const lab = (from: number, to: number, y: number, t: string, col: string) =>
    x(to) - x(from) > 46 ? (
      <text x={(x(from) + x(to)) / 2} y={y} textAnchor="middle" style={{ font: '600 11.5px var(--sans)', fill: col }}>
        {t}
      </text>
    ) : null
  return (
    <svg viewBox={`0 0 ${W} 176`} width="100%" role="img" aria-label={`H(X) ${Hx.toFixed(2)}, H(Y) ${Hy.toFixed(2)}, H(X,Y) ${Hxy.toFixed(2)}, mutual information ${(Hx + Hy - Hxy).toFixed(2)} bits`} style={{ display: 'block' }}>
      {[0, 1, 2, 3, 4].map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={10} y2={150} stroke="var(--grid)" />
          <text x={x(t)} y={166} textAnchor="middle" style={{ ...small, font: '10px var(--mono)' }}>
            {t} bit{t === 1 ? '' : 's'}
          </text>
        </g>
      ))}
      <rect x={x(yStart)} y={54} width={Math.max(0, x(a) - x(yStart))} height={70} fill="var(--cd)" fillOpacity={0.14} stroke="var(--cd)" strokeDasharray={I > 0.01 ? undefined : '2 3'} />
      <rect x={x(0)} y={14} width={x(j) - x(0)} height={22} rx={3} fill="var(--ink-4)" fillOpacity={0.45} />
      <rect x={x(0)} y={60} width={x(a) - x(0)} height={22} rx={3} fill="var(--cb)" fillOpacity={0.8} />
      <rect x={x(yStart)} y={96} width={x(j) - x(yStart)} height={22} rx={3} fill="var(--ce)" fillOpacity={0.8} />
      <text x={66} y={29} textAnchor="end" style={{ font: '600 12px var(--sans)', fill: 'var(--ink-2)' }}>
        H(X,Y)
      </text>
      <text x={66} y={75} textAnchor="end" style={{ font: '600 12px var(--sans)', fill: 'var(--cb)' }}>
        H(X)
      </text>
      <text x={66} y={111} textAnchor="end" style={{ font: '600 12px var(--sans)', fill: 'var(--ce)' }}>
        H(Y)
      </text>
      <text x={x(j) + 6} y={29} style={{ ...mono, fill: 'var(--ink-2)' }}>
        {j.toFixed(2)}
      </text>
      <text x={x(a) - 6} y={75} textAnchor="end" style={{ ...mono, fill: 'var(--sheet)' }}>
        {a.toFixed(2)}
      </text>
      <text x={x(j) - 6} y={111} textAnchor="end" style={{ ...mono, fill: 'var(--sheet)' }}>
        {b.toFixed(2)}
      </text>
      {lab(0, yStart, 142, 'H(X | Y)', 'var(--cb)')}
      {lab(a, j, 142, 'H(Y | X)', 'var(--ce)')}
      {x(a) - x(yStart) > 46 ? (
        lab(yStart, a, 142, `I(X;Y) = ${I.toFixed(2)}`, 'var(--cd)')
      ) : (
        <text x={x(yStart)} y={49} textAnchor="middle" style={{ font: '600 11.5px var(--sans)', fill: 'var(--cd)' }}>
          I = {I.toFixed(2)}
        </text>
      )}
    </svg>
  )
}

export function JointFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('mutual-info', { W: PRESETS.noisy.W(), seed: 1 })
  const P = normalize2(st.W)
  const m = infoMeasures(P)
  const setCell = (i: number, j: number, w: number) => set((s) => ({ ...s, W: s.W.map((r, a) => r.map((v, b) => (a === i && b === j ? w : v))) }))
  return (
    <Figure
      no={no}
      title="A joint distribution and the entropies it implies"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\cd{I(X;Y)} = \\cb{${fmt(m.Hx, 2)}} + \\ce{${fmt(m.Hy, 2)}} - ${fmt(m.Hxy, 2)} = \\cd{${fmt(m.I, 3)}}\\text{ bits}`, true) }} />
          <Readout
            rows={[
              [<Key c="cb" name="Entropy of X">{'H(X)'}</Key>, fmt(m.Hx, 3)],
              [<Key c="ce" name="Entropy of Y">{'H(Y)'}</Key>, fmt(m.Hy, 3)],
              [<>Joint entropy <M>{'H(X,Y)'}</M></>, fmt(m.Hxy, 3)],
              [<>Entropy of X once Y is known <M>{'H(X\\mid Y)'}</M></>, fmt(m.HxGy, 3)],
              [<Key c="cd" name="Mutual information">{'I(X;Y)'}</Key>, fmt(m.I, 3)],
            ]}
          />
          <div className="hint">
            Seeing the received symbol removes <b className="c-d">{m.Hx > 1e-9 ? `${fmt((100 * m.I) / m.Hx, 0)}%` : '0%'}</b> of the uncertainty about what was sent.
          </div>
          <div className="hint">Drag a cell up or down to change its weight, or click it to add one unit. The table is renormalized so it always sums to 1.</div>
        </>
      }
      foot={
        <>
          <Seg value="" label="Presets" options={Object.keys(PRESETS).map((v) => ({ v, l: PRESETS[v].l }))} onChange={(v) => set((s) => ({ ...s, W: PRESETS[v].W() }))} />
          <button className="btn ghost" onClick={() => set((s) => ({ ...s, seed: s.seed + 1, W: randomGrid(s.seed + 1) }))}>
            <Icon name="shuffle" size={13} /> Random table
          </button>
        </>
      }
    >
      <JointGrid W={st.W} setCell={setCell} />
      <div style={{ fontSize: 12.5, color: 'var(--ink-3)', margin: '12px 0 2px' }}>
        <span className="c-b">H(X)</span> is drawn from the left and <span className="c-e">H(Y)</span> ends where <M>{'H(X,Y)'}</M> ends. Their overlap is the mutual information.
      </div>
      <InfoBars Hx={m.Hx} Hy={m.Hy} Hxy={m.Hxy} />
    </Figure>
  )
}

export function KLFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('mutual-info-kl', { eps: 0.3, pA: 0.25 })
  const P = channel(st.eps, st.pA)
  const Q = product(P)
  const C = contributions(P)
  const m = infoMeasures(P)
  const Hx = entropy(m.px)
  const top = Math.max(2.05, Hx + 0.1)
  return (
    <Figure
      no={no}
      title="Mutual information is the KL divergence from independence"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\sum_{x,y} \\ca{p(x,y)}\\log_2\\frac{\\ca{p(x,y)}}{\\cb{p(x)p(y)}} = \\cd{${fmt(m.I, 3)}}\\text{ bits}`, true) }} />
          <Slider label="\varepsilon \text{ (noise)}" value={st.eps} min={0} max={1} step={0.01} color="var(--ca)" onChange={(eps) => set((s) => ({ ...s, eps }))} />
          <Slider label="P(X = A)" value={st.pA} min={0.05} max={0.85} step={0.01} color="var(--cb)" onChange={(pA) => set((s) => ({ ...s, pA }))} />
          <Readout
            rows={[
              [<Key c="cd" name="Mutual information">{'I(X;Y)'}</Key>, fmt(m.I, 3)],
              [<>Entropy of X <M>{'H(X)'}</M></>, fmt(Hx, 3)],
              ['Most informative pair', (() => {
                let b = [0, 0]
                C.forEach((r, i) => r.forEach((v, j) => v > C[b[0]][b[1]] && (b = [i, j])))
                return C[b[0]][b[1]] > 1e-9 ? `${SYM[b[0]]} sent, ${SYM[b[1]]} received` : 'none (I = 0)'
              })()],
            ]}
          />
          <div className="hint">
            Each symbol arrives intact with probability <M>{'1-\\varepsilon'}</M>; otherwise one of the other three arrives at random. Grey cells in the right table are negative terms: pairs that happen
            less often than independence predicts.
          </div>
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 18, justifyContent: 'center', padding: '4px 0 10px' }}>
        <MatrixView A={P} color="var(--ca)" rows={SYM} cols={SYM} digits={3} cell={46} label={<M>{'\\ca{p(x,y)}\\text{ (actual)}'}</M>} />
        <MatrixView A={Q} color="var(--cb)" cols={SYM} digits={3} cell={46} label={<M>{'\\cb{p(x)\\,p(y)}\\text{ (if independent)}'}</M>} />
        <MatrixView A={C} color="var(--cd)" cols={SYM} digits={3} cell={46} label={<M>{'\\cd{p\\log_2\\tfrac{p}{p(x)p(y)}}'}</M>} />
      </div>
      <div style={{ fontSize: 12.5, color: 'var(--ink-3)', margin: '4px 0 0' }}>
        <M>{'I(X;Y)'}</M> as the noise <M>{'\\varepsilon'}</M> varies, for the current sender
      </div>
      <Plot dom={[0, 1, 0, top]} aspect={2.8} maxH={190} label="Mutual information against channel noise" xlabel="noise ε" ylabel="bits">
        {(s) => (
          <>
            <line x1={s.x(0)} x2={s.x(1)} y1={s.y(Hx)} y2={s.y(Hx)} stroke="var(--cb)" strokeDasharray="4 4" />
            <text x={s.x(0.98)} y={s.y(Hx) - 5} textAnchor="end" style={{ ...small, fill: 'var(--cb)' }}>
              H(X): a perfect line
            </text>
            <line x1={s.x(0.75)} x2={s.x(0.75)} y1={s.y(0)} y2={s.y(top)} stroke="var(--ink-4)" strokeDasharray="3 3" />
            <text x={s.x(0.75) - 5} y={s.y(top * 0.55)} textAnchor="end" style={small}>
              pure guessing
            </text>
            <path d={fnPath(s, (e) => infoMeasures(channel(e, st.pA)).I, 200)} fill="none" stroke="var(--cd)" strokeWidth={1.8} />
            <circle cx={s.x(st.eps)} cy={s.y(m.I)} r={5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.5} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <JointFigure />
    <KLFigure />
  </>
)

export default function MutualInfo() {
  return (
    <>
      <Question>If you learn the value of one variable, how much does that tell you about another, and can you measure it in bits?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A symbol <M>X</M> (A, B, C or D) is sent down a noisy line and a symbol <M>Y</M> comes out. Before you look at <M>Y</M>, your uncertainty about <M>X</M> is its{' '}
          <Term t="entropy">entropy</Term> <M>{'H(X)'}</M>, at most 2 bits for four symbols. After you see <M>Y</M>, some of that uncertainty is gone.
        </p>
        <p>
          <strong>Mutual information</strong> <M>{'I(X;Y)'}</M> is the number of bits that disappear. A perfect line removes all of them. A dead line, whose output ignores its input, removes none.
          Everything in between is a noisy channel, and the whole story is written in one table: how often each (sent, received) pair occurs.
        </p>
      </Section>

      <Predict
        prompt="A line delivers A and B perfectly, but C and D come out as C or D at random. X is uniform, so H(X) = 2 bits. How many bits about X does seeing Y give you?"
        answer={2}
        why="Half the time you receive A or B and learn all 2 bits. The other half you receive C or D and learn only 1 bit, because a coin flip is left. The average is 0.5 × 2 + 0.5 × 1 = 1.5."
        options={['0 bits', '1 bit', '1.5 bits', '2 bits']}
        reveal="Load the Worked example preset. Receiving A or B pins down the symbol; receiving C or D still leaves a coin flip, and that happens half the time."
      />
      <JointFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          The table holds the <strong>joint distribution</strong> <M>{'\\ca{p(x,y)}'}</M>: the probability that <M>{'X = x'}</M> and <M>{'Y = y'}</M> together. Summing a row gives the{' '}
          <strong>marginal</strong> <M>{'\\cb{p(x)} = \\sum_y p(x,y)'}</M> (the blue bars); summing a column gives <M>{'\\ce{p(y)}'}</M> (the violet bars). From these come three entropies:
        </p>
        <MB>{'\\cb{H(X)} = -\\sum_x p(x)\\log_2 p(x), \\qquad \\ce{H(Y)} = -\\sum_y p(y)\\log_2 p(y), \\qquad H(X,Y) = -\\sum_{x,y} p(x,y)\\log_2 p(x,y)'}</MB>
        <p>
          <M>{'H(X,Y)'}</M> is the uncertainty about the pair. The <strong>conditional entropy</strong> <M>{'H(X\\mid Y) = H(X,Y) - H(Y)'}</M> is what remains unknown about <M>X</M> once{' '}
          <M>Y</M> is known. Mutual information is the drop:
        </p>
        <MB>{'\\cd{I(X;Y)} = \\cb{H(X)} - H(X\\mid Y) = \\cb{H(X)} + \\ce{H(Y)} - H(X,Y)'}</MB>
        <p>
          Read the second form off the bars in Figure 1: lay <M>{'H(X)'}</M> and <M>{'H(Y)'}</M> inside <M>{'H(X,Y)'}</M> from opposite ends, and the amount by which they must overlap to fit is{' '}
          <M>{'I'}</M>. It is symmetric (<M>{'I(X;Y) = I(Y;X)'}</M>), never negative, never larger than either entropy, and zero exactly when <M>X</M> and <M>Y</M> are independent.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            The garbled line: <M>{'p(A,A) = p(B,B) = \\tfrac14'}</M>, and the four cells where C or D is sent and C or D received each hold <M>{'\\tfrac18'}</M>.
          </p>
          <ol>
            <li>
              Marginals: every row and every column sums to <M>{'\\tfrac14'}</M>, so <M>{'H(X) = H(Y) = \\log_2 4 = 2'}</M> bits.
            </li>
            <li>
              Joint: <M>{'H(X,Y) = 2\\cdot\\tfrac14\\log_2 4 + 4\\cdot\\tfrac18\\log_2 8 = 1 + 1.5 = 2.5'}</M> bits.
            </li>
            <li>
              Mutual information: <M>{'2 + 2 - 2.5 = 1.5'}</M> bits. The missing half bit is <M>{'H(X\\mid Y)'}</M>: half the time you receive C or D and one bit (a coin flip) remains.
            </li>
            <li>
              Cell by cell (Section 4): each diagonal A or B cell gives <M>{'\\tfrac14\\log_2\\frac{1/4}{1/16} = 0.5'}</M> and each C/D cell gives <M>{'\\tfrac18\\log_2\\frac{1/8}{1/16} = 0.125'}</M>.
              Total <M>{'0.5 + 0.5 + 4(0.125) = 1.5'}</M>, the same answer.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Load the Worked example preset and match every number in the readout and the bars.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Mutual information is a KL divergence">
        <p>
          If <M>X</M> and <M>Y</M> were independent, the table would be <M>{'\\cb{p(x)p(y)}'}</M>: each row’s total times each column’s total. Mutual information measures how far the real table
          is from that, using the <Term t="kl">KL divergence</Term>.
        </p>
        <Steps
          rows={[
            ['I = H(X) + H(Y) - H(X,Y)', 'The definition from Section 2.'],
            ['H(X) = -\\sum_{x,y} p(x,y)\\log_2 p(x)', 'Write H(X) as an average over the whole table. Summing p(x,y) over y gives back p(x), so nothing changes.'],
            ['I = -\\sum_{x,y} p(x,y)\\big[\\log_2 p(x) + \\log_2 p(y) - \\log_2 p(x,y)\\big]', 'Do the same for H(Y), and use the definition of H(X,Y). All three are now sums over the same cells.'],
            ['I = \\sum_{x,y} p(x,y)\\log_2\\frac{p(x,y)}{p(x)\\,p(y)}', 'Combine the logs: adding logs multiplies, subtracting divides. The minus sign flips the fraction.'],
            ['I = \\text{KL}\\big(p(x,y)\\,\\|\\,p(x)p(y)\\big) \\;\\ge\\; 0', 'This is exactly the KL divergence of the joint table from the product table. KL is never negative and is 0 only when the two tables are identical, which is independence.'],
          ]}
        />
        <Deeper title="Why H(X | Y) = H(X,Y) − H(Y)">
          <Steps
            rows={[
              ['p(x,y) = p(y)\\,p(x\\mid y)', 'The probability of a pair is the probability of y times the probability of x given y.'],
              ['-\\log_2 p(x,y) = -\\log_2 p(y) - \\log_2 p(x\\mid y)', 'Take −log₂: surprise adds. Being surprised by the pair is being surprised by y, then by x given y.'],
              ['H(X,Y) = H(Y) + H(X\\mid Y)', 'Average both sides over the table. The left is H(X,Y); the right is H(Y) plus the average remaining surprise about X, which is H(X | Y).'],
            ]}
          />
        </Deeper>
        <p>Figure 2 shows the three tables side by side for a noisy line. Each term in the right table is one cell’s share of the sum; individual terms can be negative, but their total cannot.</p>
        <KLFigure no="2" />
        <p>
          Slide the noise to <M>{'\\varepsilon = 0.75'}</M>: every received symbol is then equally likely whatever was sent, the actual table equals the independent one, and <M>I</M> hits 0. Push past
          it to <M>{'\\varepsilon = 1'}</M> and <M>I</M> rises again: a line that always lies still tells you which symbol was <em>not</em> sent.
        </p>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Information gain is mutual information.</strong> The gain of a decision-tree split is <M>{'I(\\text{side};\\text{label})'}</M>: how many bits about the label you learn from
            which side of the threshold a point falls.
          </p>
          <p>
            <strong>Feature selection.</strong> Ranking features by their mutual information with the target catches any kind of dependence, not just straight-line trends.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Representation learning.</strong> Contrastive objectives such as InfoNCE, used to train image and text embeddings, are built as lower bounds on the mutual information between
            two views of the same item.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Treating it as correlation.</strong> Correlation only detects straight-line relationships. If <M>{'Y = X^2'}</M> with <M>X</M> symmetric around 0, the correlation is 0 but the
              mutual information is large.
            </>,
            <>
              <strong>Expecting every cell to contribute positively.</strong> Cells rarer than independence predicts give negative terms. Only the total is guaranteed to be at least 0.
            </>,
            <>
              <strong>Estimating from too few samples.</strong> A table filled from a handful of counts has lumpy cells that look like dependence, so the plug-in estimate is biased upward.
            </>,
            <>
              <strong>Forgetting the ceiling.</strong> <M>{'I(X;Y) \\le \\min(H(X), H(Y))'}</M>. A yes-or-no label can share at most 1 bit with any feature, however rich the feature is.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="fromH"
          prompt={
            <>
              <M>{'H(X) = 1.5'}</M>, <M>{'H(Y) = 1'}</M> and <M>{'H(X,Y) = 2'}</M> bits. What is <M>{'I(X;Y)'}</M>?
            </>
          }
          answer={0.5}
          tol={0.001}
          hint="Add the two single entropies and subtract the joint entropy."
          solution={<M>{'1.5 + 1 - 2 = 0.5'}</M>}
        />
        <NumQ
          id="bsc"
          prompt="X is a fair coin. Y equals X 90% of the time and is flipped 10% of the time. What is I(X;Y) in bits? Give three decimals."
          answer={0.531}
          tol={0.01}
          hint="Use I = H(Y) − H(Y | X). Y is still a fair coin, so H(Y) = 1. Given X, Y is a biased coin with p = 0.1."
          solution={
            <>
              <M>{'H(0.1) = 0.1\\log_2 10 + 0.9\\log_2\\tfrac{1}{0.9} \\approx 0.332 + 0.137 = 0.469'}</M>, so <M>{'I = 1 - 0.469 = 0.531'}</M> bits.
            </>
          }
        />
        <MCQ
          id="square"
          prompt="X is −1, 0 or 1 with equal probability, and Y = X². Their correlation is exactly 0. What is I(X;Y)?"
          choices={[
            { t: '0, because they are uncorrelated', why: 'Zero correlation only rules out a straight-line trend. Y is completely determined by X, which is a strong dependence.' },
            { t: 'H(Y) ≈ 0.918 bits', ok: true, why: 'Knowing X fixes Y, so H(Y | X) = 0 and I = H(Y). Y is 0 with probability 1/3 and 1 with probability 2/3, giving about 0.918 bits.' },
            { t: 'H(X) ≈ 1.585 bits', why: 'I cannot exceed H(Y). Seeing Y = 1 still leaves X as −1 or 1, so not all of H(X) is recovered.' },
          ]}
        />
        <MCQ
          id="negative"
          prompt="One cell of the joint table has p(x,y) smaller than p(x)p(y), so its term in the KL sum is negative. Can I(X;Y) itself be negative?"
          choices={[
            { t: 'Yes, if enough cells are negative', why: 'The whole sum is a KL divergence, which is never negative. Negative cells are always outweighed by positive ones.' },
            { t: 'No, the total is a KL divergence and so at least 0', ok: true, why: 'Whenever some pairs are rarer than independence predicts, others must be more common, and those positive terms always win. The total is 0 only at independence.' },
            { t: 'Only when X and Y are independent', why: 'At independence every term is exactly 0 (each fraction is 1), so the total is 0, not negative.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Many decision trees choose each question by its information gain, which is the mutual information between the answer and the label. The trees lesson puts this to work, one split at a time.
      </Callout>
    </>
  )
}
