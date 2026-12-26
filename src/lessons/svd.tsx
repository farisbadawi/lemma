import { useMemo, useRef, useState } from 'react'
import { matvec, type Mat } from '../math/linalg'
import { IMG, diffFrob, frob, lowRank, pattern, svd, svd2Rot, svdStage, type Pattern } from '../math/svd'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Arrow, Plot, pathOf, type Scale } from '../ui/Plot'
import { BarChart } from '../ui/viz'
import { M, MB, clean, fmt, tex } from '../ui/Tex'

const DEG = 180 / Math.PI
const pm = (A: Mat, c: string, d = 2) => `\\${c}{\\begin{pmatrix} ${fmt(A[0][0], d)} & ${fmt(A[0][1], d)} \\\\ ${fmt(A[1][0], d)} & ${fmt(A[1][1], d)} \\end{pmatrix}}`
const lab = (fill: string, size = 12.5, italic = false) => ({ font: `${italic ? 'italic ' : ''}600 ${size}px ${italic ? 'var(--serif)' : 'var(--sans)'}`, fill })
const ring = (s: Scale, A: Mat) => pathOf(s, Array.from({ length: 97 }, (_, i) => matvec(A, [Math.cos((i * Math.PI) / 48), Math.sin((i * Math.PI) / 48)])))

function gridLines(A: Mat, n = 8) {
  const out: number[][][] = []
  for (let k = -n; k <= n; k++) {
    out.push([matvec(A, [k, -n]), matvec(A, [k, n])])
    out.push([matvec(A, [-n, k]), matvec(A, [n, k])])
  }
  return out
}

/* ---------- Figure 1: rotate, stretch, rotate ---------- */

const PRE: Record<string, Mat> = { Shear: [[1, 1], [0, 1]], Worked: [[3, 0], [4, 5]], Squash: [[2, 0.5], [1, 0.25]], Mirror: [[0.5, 1.5], [1.5, 0.5]], Rotation: [[0.8, -0.6], [0.6, 0.8]] }
const STAGES = ['Vᵀ rotates', 'Σ stretches', 'U rotates']

export function SvdFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('svd-fig1', { A: PRE.Shear, t: 3 })
  const [playing, setPlaying] = useState(false)
  useLoop(() => set((s) => (s.t >= 3 ? (setPlaying(false), s) : { ...s, t: Math.min(3, +(s.t + 0.02).toFixed(3)) })), playing, 50)
  const g = useGlide(st.A.flat(), 0.2)
  const A: Mat = [[g[0], g[1]], [g[2], g[3]]]
  const [t] = useGlide([st.t], 0.3, 600)
  const P = svd2Rot(A)
  const Mt = svdStage(P, t)
  const [ext] = useGlide([Math.max(2.2, 1.18 * Math.max(1, P.s1))], 0.3)
  const [v1, v2] = P.v
  const m1 = matvec(Mt, v1)
  const m2 = matvec(Mt, v2)
  const stage = Math.min(2, Math.floor(t))
  const U = [[P.u[0][0], P.u[1][0]], [P.u[0][1], P.u[1][1]]]
  const Vt = [P.v[0], P.v[1]]
  const sq = 0.14 * ext
  const n1 = Math.hypot(...m1) || 1
  const n2 = Math.hypot(...m2) || 1
  const corner = [m1[0] / n1 * sq, m1[1] / n1 * sq, m2[0] / n2 * sq, m2[1] / n2 * sq]
  const setA = (i: number, j: number, x: number) => set((s) => ({ ...s, A: s.A.map((r, a) => r.map((y, b) => (a === i && b === j ? x : y))) }))
  const ghost = (s: Scale, to: number[], color: string, text: string) => (
    <>
      <Arrow s={s} from={[0, 0]} to={to} color={color} width={1.2} dash="4 4" head={7} />
      <text x={s.x(to[0] * 1.12)} y={s.y(to[1] * 1.12) + 4} textAnchor="middle" style={lab(color, 13, true)}>
        {text}
      </text>
    </>
  )
  return (
    <Figure
      no={no}
      title="Every 2×2 matrix is a rotation, a stretch along the axes, and another rotation"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\ca{A} = ${pm(U, 'cd')}${pm([[P.s1, 0], [0, P.s2]], 'ce')}${pm(Vt, 'cb')}`, true) }} />
          <div style={{ display: 'grid', gap: 6 }}>
            {[
              <>
                <M>{'\\cb{V^{\\top}}'}</M> rotates by {fmt(-P.phiV * DEG, 1)}°: <span className="c-b">v₁</span> lands on the x-axis.
              </>,
              <>
                <M>{'\\ce{\\Sigma}'}</M> stretches the axes by <M>{`\\ce{${fmt(P.s1)}}`}</M> and <M>{`\\ce{${fmt(P.s2)}}`}</M>.
              </>,
              <>
                <M>{'\\cd{U}'}</M> rotates by {fmt(P.phiU * DEG, 1)}° onto the ellipse's axes.
              </>,
            ].map((txt, i) => (
              <div key={i} style={{ padding: '6px 8px', borderRadius: 5, background: i === stage && t > 0 && t < 3 ? 'color-mix(in oklab, var(--ce) 12%, transparent)' : 'transparent', color: i === stage || t >= 3 ? 'var(--ink)' : 'var(--ink-3)' }}>
                <b>{i + 1}.</b> {txt}
              </div>
            ))}
          </div>
          <Readout
            rows={[
              [<Key c="ce" name="Largest stretch">{'\\sigma_1'}</Key>, fmt(P.sigma[0], 3)],
              [<Key c="ce" name="Smallest stretch">{'\\sigma_2'}</Key>, fmt(P.sigma[1], 3)],
              [<>Determinant <M>{'\\det A = \\pm\\sigma_1\\sigma_2'}</M></>, fmt(P.s1 * P.s2, 3)],
            ]}
          />
          {P.s2 < -1e-9 && <div className="hint">det A is negative, so A includes a mirror. Here the mirror is played as a negative second stretch: watch the circle flatten and flip.</div>}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px 14px' }}>
            {[0, 1].flatMap((i) => [0, 1].map((j) => <Slider key={`${i}${j}`} label={`a_{${i + 1}${j + 1}}`} value={st.A[i][j]} min={-3} max={5} step={0.05} color="var(--ca)" onChange={(x) => setA(i, j, x)} />))}
          </div>
        </>
      }
      foot={
        <>
          <PlayBar
            playing={playing}
            onPlay={(p) => (p && st.t >= 3 && set((s) => ({ ...s, t: 0 })), setPlaying(p))}
            onStep={() => set((s) => ({ ...s, t: s.t >= 3 ? 0 : Math.min(3, Math.floor(s.t + 1e-6) + 1) }))}
            stepLabel="Next stage"
            onReset={() => (setPlaying(false), set((s) => ({ ...s, t: 0 })))}
            counter={t >= 3 ? 'A applied' : `stage ${stage + 1}: ${STAGES[stage]}`}
          />
          <div style={{ width: 190 }}>
            <Slider label="t\ \text{(progress)}" value={st.t} min={0} max={3} step={0.01} onChange={(v) => (setPlaying(false), set((s) => ({ ...s, t: v })))} />
          </div>
          <Seg value="" label="Matrix presets" options={Object.keys(PRE).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, A: PRE[k] }))} />
        </>
      }
    >
      <Plot dom={[-ext, ext, -ext, ext]} equal maxH={450} label="The unit circle being rotated, stretched and rotated into an ellipse" xlabel="x₁" ylabel="x₂">
        {(s) => (
          <>
            {gridLines(Mt).map(([a, b], i) => (
              <line key={i} x1={s.x(a[0])} y1={s.y(a[1])} x2={s.x(b[0])} y2={s.y(b[1])} stroke="var(--ink-3)" strokeOpacity={0.12} />
            ))}
            <path d={ring(s, [[1, 0], [0, 1]])} fill="none" stroke="var(--ink-4)" strokeDasharray="2 4" />
            <path d={ring(s, Mt)} fill="color-mix(in oklab, var(--cd) 9%, transparent)" stroke="var(--cd)" strokeWidth={1.6} />
            {ghost(s, v1, 'var(--cb)', 'v₁')}
            {ghost(s, v2, 'var(--cb)', 'v₂')}
            {t > 2.5 && ghost(s, [P.u[0][0] * P.s1, P.u[0][1] * P.s1], 'var(--cd)', 'σ₁u₁')}
            {t > 2.5 && ghost(s, [P.u[1][0] * P.s2, P.u[1][1] * P.s2], 'var(--cd)', 'σ₂u₂')}
            <path
              d={`M${s.x(corner[0])} ${s.y(corner[1])} L${s.x(corner[0] + corner[2])} ${s.y(corner[1] + corner[3])} L${s.x(corner[2])} ${s.y(corner[3])}`}
              fill="none"
              stroke="var(--ce)"
              strokeWidth={1.2}
            />
            <Arrow s={s} from={[0, 0]} to={m1} color="var(--ce)" width={2.4} />
            <Arrow s={s} from={[0, 0]} to={m2} color="var(--ce)" width={1.8} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 2: low-rank images ---------- */

const PATTERNS: Pattern[] = ['Smiley', 'Plaid', 'Noise', 'Blank']

function Cells({ A, label, signed, onPaint }: { A: Mat; label: string; signed?: boolean; onPaint?: (i: number, j: number, first: boolean) => void }) {
  const ref = useRef<SVGSVGElement>(null)
  const mx = signed ? Math.max(1e-9, ...A.flat().map(Math.abs)) : 1
  const at = (e: React.PointerEvent) => {
    const r = ref.current!.getBoundingClientRect()
    return [Math.floor(((e.clientY - r.top) / r.height) * IMG), Math.floor(((e.clientX - r.left) / r.width) * IMG)]
  }
  return (
    <svg
      ref={ref}
      viewBox={`0 0 ${IMG} ${IMG}`}
      width="100%"
      role="img"
      aria-label={label}
      style={{ display: 'block', background: 'var(--sheet)', borderRadius: 4, outline: '1px solid var(--rule)', touchAction: 'none', cursor: onPaint ? 'crosshair' : undefined }}
      onPointerDown={
        onPaint &&
        ((e) => {
          ;(e.currentTarget as Element).setPointerCapture(e.pointerId)
          const [i, j] = at(e)
          onPaint(i, j, true)
        })
      }
      onPointerMove={onPaint && ((e) => e.buttons && onPaint(...(at(e) as [number, number]), false))}
    >
      {A.map((r, i) =>
        r.map((x, j) => (
          <rect key={i * IMG + j} x={j} y={i} width={1.03} height={1.03} fill={signed && x < 0 ? 'var(--neg)' : 'var(--ink)'} fillOpacity={Math.max(0, Math.min(1, Math.abs(x) / mx))} />
        )),
      )}
    </svg>
  )
}

/** A rank-1 layer drawn as an outer product: the column u on the left, the row v on top, their product in the middle. */
function Layer({ u, v, s }: { u: number[]; v: number[]; s: number }) {
  const mu = Math.max(1e-9, ...u.map(Math.abs))
  const mv = Math.max(1e-9, ...v.map(Math.abs))
  const L = u.map((a) => v.map((b) => s * a * b))
  const ml = Math.max(1e-9, ...L.flat().map(Math.abs))
  const c = (x: number, pos: string) => (x < 0 ? 'var(--neg)' : pos)
  return (
    <svg viewBox={`-3 -3 ${IMG + 3} ${IMG + 3}`} width="100%" role="img" aria-label="The current layer as an outer product of a column and a row" style={{ display: 'block' }}>
      {v.map((b, j) => (
        <rect key={'v' + j} x={j} y={-2.6} width={1.03} height={1.8} fill={c(b, 'var(--cb)')} fillOpacity={Math.abs(b) / mv} />
      ))}
      {u.map((a, i) => (
        <rect key={'u' + i} x={-2.6} y={i} width={1.8} height={1.03} fill={c(a, 'var(--cd)')} fillOpacity={Math.abs(a) / mu} />
      ))}
      <rect x={0} y={0} width={IMG} height={IMG} fill="var(--sheet)" stroke="var(--rule)" strokeWidth={0.08} />
      {L.map((r, i) => r.map((x, j) => <rect key={i * IMG + j} x={j} y={i} width={1.03} height={1.03} fill={c(x, 'var(--ink)')} fillOpacity={Math.abs(x) / ml} />))}
    </svg>
  )
}

export function ImageFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('svd-fig2', { kind: 'Smiley' as Pattern | 'Painted', img: pattern('Smiley'), k: 3 })
  const paintVal = useRef(1)
  const d = useMemo(() => svd(st.img), [st.img])
  const k = Math.max(1, Math.min(IMG, Math.round(st.k)))
  const Ak = lowRank(d, k, IMG, IMG)
  const err = clean(diffFrob(Ak, st.img))
  const total = frob(st.img)
  const tail = Math.sqrt(d.S.slice(k).reduce((a, x) => a + x * x, 0))
  const kept = total > 0 ? d.S.slice(0, k).reduce((a, x) => a + x * x, 0) / (total * total) : 1
  const paint = (i: number, j: number, first: boolean) => {
    if (i < 0 || j < 0 || i >= IMG || j >= IMG) return
    if (first) paintVal.current = st.img[i][j] > 0.5 ? 0 : 1
    const v = paintVal.current
    if (st.img[i][j] === v) return
    set((s) => ({ ...s, kind: 'Painted', img: s.img.map((r, a) => (a === i ? r.map((x, b) => (b === j ? v : x)) : r)) }))
  }
  const cap = (txt: React.ReactNode) => <div style={{ fontSize: 12.5, color: 'var(--ink-2)', margin: '0 0 6px', minHeight: 20 }}>{txt}</div>
  return (
    <Figure
      no={no}
      title="Rebuild an image one rank-1 layer at a time"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="k\ \text{(layers kept)}" value={k} min={1} max={IMG} step={1} digits={0} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, k: v }))} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\|A - A_{${k}}\\|_F = \\sqrt{\\textstyle\\sum_{i>${k}}\\ce{\\sigma_i}^2} = ${fmt(tail, 3)}`, true) }} />
          <Readout
            rows={[
              [<Key c="ce" name={`Strength of layer ${k}`}>{`\\sigma_{${k}}`}</Key>, fmt(d.S[k - 1], 3)],
              ['Error measured directly', fmt(err, 3)],
              ['Relative error', `${fmt(total > 0 ? (100 * err) / total : 0, 1)}%`],
              ['Energy kept (Σσ² share)', `${fmt(100 * kept, 1)}%`],
              ['Numbers stored', `${k * (2 * IMG + 1)} of ${IMG * IMG}`],
            ]}
          />
          <div className="hint">
            {st.kind === 'Plaid'
              ? 'Plaid is built from two separable layers, so σ₃ onward are zero and k = 2 is already perfect.'
              : st.kind === 'Noise'
                ? 'The first layer captures the average grey (a constant image is rank 1). After that, noise has no shared structure: the singular values decay slowly and each layer buys only a little.'
                : 'Paint on the original (click or drag) and watch the singular values and the approximation update.'}
          </div>
        </>
      }
      foot={
        <>
          <Seg value={st.kind} label="Image" options={PATTERNS.map((p) => ({ v: p, l: p }))} onChange={(kind) => set((s) => ({ ...s, kind, img: pattern(kind as Pattern) }))} />
          <span>
            Each layer <M>{'\\ce{\\sigma_k}\\cd{\\mathbf u_k}\\cb{\\mathbf v_k^{\\top}}'}</M> is a column times a row.
          </span>
        </>
      }
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 14, alignItems: 'end' }}>
        <div>
          {cap(<>Original A (paint here)</>)}
          <Cells A={st.img} label="Original image, paintable" onPaint={paint} />
        </div>
        <div>
          {cap(
            <>
              Rank-{k} approximation <M>{`A_{${k}}`}</M>
            </>,
          )}
          <Cells A={Ak} label={`Rank ${k} approximation`} />
        </div>
        <div>
          {cap(
            <>
              Layer {k}: <M>{`\\ce{${fmt(d.S[k - 1], 2)}}\\,\\cd{\\mathbf u_{${k}}}\\cb{\\mathbf v_{${k}}^{\\top}}`}</M>
            </>,
          )}
          <Layer u={d.U[k - 1]} v={d.V[k - 1]} s={d.S[k - 1]} />
        </div>
      </div>
      <div style={{ marginTop: 14 }}>
        {cap(<>Singular values σ₁ ≥ σ₂ ≥ … (violet bars are kept)</>)}
        <BarChart values={d.S} colors={d.S.map((_, i) => (i < k ? 'var(--ce)' : 'var(--ink-4)'))} height={120} ariaLabel="Singular values of the image, kept ones highlighted" />
      </div>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <SvdFigure />
    <ImageFigure />
  </>
)

export default function SVDLesson() {
  return (
    <>
      <Question>Eigenvectors needed a square, ideally symmetric, matrix. Can every matrix, of any shape, be understood as nothing more than stretching along perpendicular directions?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Apply a matrix <M>{'\\ca{A}'}</M> to every point of the unit circle. Whatever <M>{'\\ca{A}'}</M> is, the circle becomes an <span className="c-d">ellipse</span> (possibly squashed flat to a
          line segment). An ellipse has two perpendicular axes, and their half-lengths are the <span className="c-e">singular values</span> <M>{'\\ce{\\sigma_1} \\ge \\ce{\\sigma_2}'}</M>.
        </p>
        <p>
          Those axes come from somewhere: two perpendicular input directions <M>{'\\cb{\\mathbf v_1}, \\cb{\\mathbf v_2}'}</M> that <M>{'\\ca{A}'}</M> sends exactly onto the axes. So any
          matrix does three simple things in a row: rotate the inputs so <M>{'\\cb{\\mathbf v_1}, \\cb{\\mathbf v_2}'}</M> line up with the coordinate axes, stretch each axis by its{' '}
          <M>{'\\ce{\\sigma}'}</M>, then rotate onto the ellipse.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            The shear <M>{'\\begin{pmatrix} 1 & 1 \\\\ 0 & 1 \\end{pmatrix}'}</M> slides the top of the plane sideways. What does it do to the unit circle?
          </>
        }
        answer={1}
        why="A matrix always turns a circle into an ellipse, or a flat line if it squashes one direction away. It is the square that turns into a parallelogram."
        options={['Keeps it a circle', 'Makes an ellipse', 'Makes a parallelogram']}
        reveal="Press Play and watch the three stages. The violet arrows stay perpendicular throughout; only their lengths and directions change."
      />
      <SvdFigure no="1" />
      <p>
        The violet arrows start on <M>{'\\cb{\\mathbf v_1}, \\cb{\\mathbf v_2}'}</M> and end on the ellipse's axes <M>{'\\ce{\\sigma_1}\\cd{\\mathbf u_1}'}</M> and{' '}
        <M>{'\\ce{\\sigma_2}\\cd{\\mathbf u_2}'}</M>. The small square between them stays a right angle at every moment: that perpendicular pair is what the decomposition finds.
      </p>

      <Section id="math" no="§2" title="The mathematics">
        <p>For any <M>m \times n</M> matrix (m rows, n columns), the singular value decomposition is</p>
        <MB>{'\\ca{A} = \\cd{U}\\,\\ce{\\Sigma}\\,\\cb{V^{\\top}}'}</MB>
        <ul>
          <li>
            <M>{'\\cb{V}'}</M> (<M>n \times n</M>) and <M>{'\\cd{U}'}</M> (<M>m \times m</M>) are orthogonal matrices: their columns are perpendicular unit vectors, so{' '}
            <M>{'V^{\\top}V = I'}</M>. Geometrically each is a rotation, possibly with a mirror.
          </li>
          <li>
            <M>{'\\ce{\\Sigma}'}</M> is zero except on its diagonal, which holds <M>{'\\ce{\\sigma_1} \\ge \\ce{\\sigma_2} \\ge \\dots \\ge 0'}</M>, the singular values.
          </li>
        </ul>
        <p>Read the product right to left, as the figure plays it: rotate, stretch, rotate. Column by column it says the same thing as the picture:</p>
        <MB>{'\\ca{A}\\,\\cb{\\mathbf v_i} = \\ce{\\sigma_i}\\,\\cd{\\mathbf u_i}'}</MB>
        <p>
          In words: the i-th input direction is sent to the i-th output direction, stretched by <M>{'\\ce{\\sigma_i}'}</M>. Multiplying out the product gives a sum of simple layers:
        </p>
        <MB>{'\\ca{A} = \\ce{\\sigma_1}\\cd{\\mathbf u_1}\\cb{\\mathbf v_1^{\\top}} + \\ce{\\sigma_2}\\cd{\\mathbf u_2}\\cb{\\mathbf v_2^{\\top}} + \\dots + \\ce{\\sigma_r}\\cd{\\mathbf u_r}\\cb{\\mathbf v_r^{\\top}}'}</MB>
        <p>
          Each <M>{'\\cd{\\mathbf u}\\cb{\\mathbf v^{\\top}}'}</M> is an outer product: a column times a row, giving a whole matrix whose entry <M>(a, b)</M> is <M>{'u_a v_b'}</M>. Its rank is
          1 (every row is a multiple of the same row). <M>r</M> is the number of nonzero singular values: the rank of <M>{'\\ca{A}'}</M>.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Decompose <M>{'A = \\begin{pmatrix} 3 & 0 \\\\ 4 & 5 \\end{pmatrix}'}</M> (the Worked preset).
          </p>
          <ol>
            <li>
              <M>{'A^{\\top}A = \\begin{pmatrix} 3 & 4 \\\\ 0 & 5 \\end{pmatrix}\\begin{pmatrix} 3 & 0 \\\\ 4 & 5 \\end{pmatrix} = \\begin{pmatrix} 25 & 20 \\\\ 20 & 25 \\end{pmatrix}'}</M>.
            </li>
            <li>
              Its eigenvalues: trace 50, determinant <M>{'625 - 400 = 225'}</M>, so <M>{'\\lambda^2 - 50\\lambda + 225 = 0'}</M> gives <M>{'\\lambda = 45, 5'}</M>. Singular values:{' '}
              <M>{'\\sigma_1 = \\sqrt{45} \\approx 6.71'}</M>, <M>{'\\sigma_2 = \\sqrt5 \\approx 2.24'}</M>.
            </li>
            <li>
              Eigenvectors of <M>{'A^{\\top}A'}</M>: <M>{'\\mathbf v_1 = (0.71, 0.71)'}</M> (45°) and <M>{'\\mathbf v_2 = (-0.71, 0.71)'}</M>.
            </li>
            <li>
              <M>{'\\mathbf u_1 = A\\mathbf v_1/\\sigma_1 = (2.12, 6.36)/6.71 = (0.32, 0.95)'}</M>, about 71.6°. <M>{'\\mathbf u_2 = A\\mathbf v_2/\\sigma_2 = (-2.12, 0.71)/2.24 = (-0.95, 0.32)'}</M>.
            </li>
            <li>
              Check: <M>{'\\sigma_1\\sigma_2 = \\sqrt{225} = 15 = \\det A'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Pick the Worked preset: the side panel shows a −45.0° rotation, stretches 6.71 and 2.24, and a 71.6° rotation.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why AᵀA gives the decomposition">
        <p>
          The trick is to cancel <M>U</M>. Multiplying <M>A</M> by its own transpose does it, and leaves a symmetric matrix whose eigenvectors the eigenvectors lesson already showed how to find.
        </p>
        <Steps
          rows={[
            ['A^{\\top}A = (U\\Sigma V^{\\top})^{\\top}(U\\Sigma V^{\\top})', 'Substitute the decomposition.'],
            ['= V\\Sigma^{\\top}U^{\\top}U\\Sigma V^{\\top}', 'Transposing a product reverses its order: (XY)ᵀ = YᵀXᵀ.'],
            ['= V\\,\\Sigma^{\\top}\\Sigma\\,V^{\\top}', 'UᵀU = I because the columns of U are perpendicular unit vectors.'],
            ['A^{\\top}A\\,\\mathbf v_i = \\sigma_i^2\\,\\mathbf v_i', 'So the vᵢ are eigenvectors of the symmetric matrix AᵀA, with eigenvalues σᵢ². Take square roots for σᵢ.'],
            ['\\mathbf u_i = A\\mathbf v_i / \\sigma_i', 'Rearrange Avᵢ = σᵢuᵢ (needs σᵢ > 0).'],
          ]}
        />
        <p>The uᵢ found this way are automatically perpendicular unit vectors:</p>
        <Steps
          rows={[
            ['\\mathbf u_i\\cdot\\mathbf u_j = \\frac{(A\\mathbf v_i)\\cdot(A\\mathbf v_j)}{\\sigma_i\\sigma_j} = \\frac{\\mathbf v_i^{\\top}A^{\\top}A\\,\\mathbf v_j}{\\sigma_i\\sigma_j}', 'Definition of uᵢ; a dot product written as a row times a column.'],
            ['= \\frac{\\sigma_j^2\\,(\\mathbf v_i\\cdot\\mathbf v_j)}{\\sigma_i\\sigma_j}', 'vⱼ is an eigenvector of AᵀA with eigenvalue σⱼ².'],
            ['= \\begin{cases} 1 & i = j \\\\ 0 & i \\ne j \\end{cases}', 'The vᵢ are orthonormal (AᵀA is symmetric), so the fraction is 1 on the diagonal and 0 off it.'],
          ]}
        />
        <Deeper title="Why real libraries do not form AᵀA">
          <p>
            Forming <M>{'A^{\\top}A'}</M> squares every singular value. If <M>{'\\sigma = 10^{-9}'}</M> next to <M>{'\\sigma_1 = 1'}</M>, the eigenvalue is <M>{'10^{-18}'}</M>, below what
            double precision can resolve next to 1, so it is lost. This lesson's code uses the <M>{'A^{\\top}A'}</M> route because the matrices are tiny and well behaved. Libraries
            (LAPACK, NumPy) instead reduce <M>A</M> to a two-diagonal form with reflections and iterate on that, without ever forming <M>{'A^{\\top}A'}</M>. The lesson on conditioning shows why squaring hurts.
          </p>
        </Deeper>
        <Deeper title="Singular values are not eigenvalues">
          <p>
            The shear <M>{'\\begin{pmatrix} 1 & 1 \\\\ 0 & 1 \\end{pmatrix}'}</M> has eigenvalues 1 and 1 but singular values 1.618 and 0.618. Eigenvalues describe directions that keep
            their line; singular values describe the ellipse. They coincide for symmetric PSD matrices, and for any symmetric matrix <M>{'\\sigma_i = |\\lambda_i|'}</M>.
          </p>
        </Deeper>
      </Section>

      <Section id="lowrank" no="§5" title="Keeping only the biggest layers">
        <p>
          The sum of layers is ordered by importance: <M>{'\\ce{\\sigma_1}'}</M> is the largest. Keep the first <M>{'\\ca{k}'}</M> layers and you get <M>{'A_k'}</M>, a rank-
          <M>{'\\ca{k}'}</M> matrix. The Eckart-Young theorem says no rank-<M>k</M> matrix is closer to <M>A</M>, and the error is exactly the discarded singular values:
        </p>
        <MB>{'\\|A - A_{\\ca{k}}\\|_F = \\sqrt{\\ce{\\sigma_{k+1}}^2 + \\ce{\\sigma_{k+2}}^2 + \\dots + \\ce{\\sigma_r}^2}'}</MB>
        <p>
          The Frobenius norm <M>{'\\|\\cdot\\|_F'}</M> is the square root of the sum of all squared entries: the ordinary length of the matrix treated as one long vector. A grayscale image
          is just a matrix of brightnesses, so you can watch this happen.
        </p>
        <ImageFigure no="2" />
        <p>
          The smiley is recognisable at <M>k = 6</M> (16% error) while storing about half the numbers of the original, and by <M>k = 10</M> the error is essentially zero: its
          symmetric design has only ten independent layers. The third panel is the layer just added: the green column{' '}
          <M>{'\\cd{\\mathbf u_k}'}</M> says which rows it paints, the blue row <M>{'\\cb{\\mathbf v_k^{\\top}}'}</M> which columns, and red cells are negative corrections.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>PCA is an SVD.</strong> Centre the data matrix <M>X</M> (one row per example) and take <M>{'X = U\\Sigma V^{\\top}'}</M>. The columns of <M>V</M> are the principal
            directions and <M>{'\\sigma_i^2/(n-1)'}</M> are the variances along them, without ever forming the covariance matrix.
          </p>
          <p>
            <strong>Low-rank structure everywhere.</strong> Recommender systems model the user-by-item ratings matrix as approximately low rank (user tastes times item traits). LoRA
            fine-tunes large language models by learning a weight update <M>{'\\Delta W = BA'}</M> of small rank, for example 4 to 64, instead of a full matrix.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Least squares and stability.</strong> The pseudo-inverse <M>{'A^{+} = V\\Sigma^{+}U^{\\top}'}</M> (invert the nonzero σ) solves least-squares problems, and the ratio{' '}
            <M>{'\\sigma_1/\\sigma_r'}</M> measures how sensitive a linear system is to noise.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Using eigenvalues and singular values interchangeably.</strong> They agree only for symmetric PSD matrices. A shear has eigenvalues 1, 1 and singular values 1.618, 0.618.
            </>,
            <>
              <strong>Expecting U and V to be the same.</strong> V lives in the input space, U in the output space. For a non-square matrix they are not even the same size.
            </>,
            <>
              <strong>Comparing singular vectors across libraries by sign.</strong> Flipping both <M>{'\\mathbf u_i'}</M> and <M>{'\\mathbf v_i'}</M> leaves <M>{'\\sigma_i\\mathbf u_i\\mathbf v_i^{\\top}'}</M>{' '}
              unchanged, so either sign is correct.
            </>,
            <>
              <strong>Assuming low rank always compresses.</strong> A rank-<M>k</M> approximation of an <M>m \times n</M> matrix stores <M>k(m + n + 1)</M> numbers. That only beats{' '}
              <M>mn</M> when <M>k</M> is small; for the 24×24 image, k = 12 already stores more than the original.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="svd-diag"
          prompt={
            <>
              What is the smaller singular value of <M>{'\\begin{pmatrix} 3 & 0 \\\\ 0 & -2 \\end{pmatrix}'}</M>?
            </>
          }
          answer={2}
          tol={0}
          hint="Singular values are lengths of the ellipse's half-axes, so they are never negative. What does the matrix do to (0, 1)?"
          solution={
            <>
              <M>{'A^{\\top}A = \\operatorname{diag}(9, 4)'}</M>, so <M>{'\\sigma = 3, 2'}</M>. The minus sign is a mirror, which goes into <M>U</M> (or <M>V</M>), not into <M>{'\\Sigma'}</M>.
            </>
          }
        />
        <NumQ
          id="svd-err"
          prompt="A matrix has singular values 4, 2 and 1. Keep only the first layer. What is the relative error ‖A − A₁‖_F / ‖A‖_F? Give three decimals."
          answer={0.488}
          tol={0.01}
          hint="The error is the square root of the discarded σ² (2² + 1²). The total is the square root of all three σ²."
          solution={<M>{'\\sqrt{4 + 1}/\\sqrt{16 + 4 + 1} = \\sqrt5/\\sqrt{21} \\approx 2.236/4.583 \\approx 0.488'}</M>}
        />
        <MCQ
          id="svd-rot"
          prompt={
            <>
              What are the singular values of a rotation matrix <M>{'\\begin{pmatrix} \\cos\\theta & -\\sin\\theta \\\\ \\sin\\theta & \\cos\\theta \\end{pmatrix}'}</M>?
            </>
          }
          choices={[
            { t: <M>{'\\cos\\theta \\text{ and } \\sin\\theta'}</M>, why: 'Those are entries, not stretch factors. A rotation does not change any length.' },
            { t: 'Both equal 1', ok: true, why: 'A rotation maps the unit circle to itself, so both half-axes have length 1. Try the Rotation preset: Σ stays the identity.' },
            { t: 'They do not exist, because the eigenvalues are complex', why: 'Every real matrix has an SVD with real, nonnegative singular values. That is the point of the SVD.' },
          ]}
        />
        <MCQ
          id="svd-store"
          prompt="How many numbers does a rank-10 approximation of a 1000 × 500 matrix need to store?"
          choices={[
            { t: '500,000', why: 'That is the full matrix (1000 × 500).' },
            { t: '15,010', ok: true, why: 'Each layer stores a 1000-long u, a 500-long v and one σ: 10 × (1000 + 500 + 1) = 15,010, about 3% of the original.' },
            { t: '5,000', why: 'That counts only 10 columns of length 500. Each layer also needs its u (1000 numbers) and σ.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        The ratio σ₁/σ₂ hints at how fragile a matrix is: a very thin ellipse means some directions are nearly crushed. Least squares and conditioning both build on this: the first finds the
        best answer when no exact one exists, the second asks how much that answer can be trusted.
      </Callout>
    </>
  )
}
