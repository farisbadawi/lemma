import { useMemo, useState } from 'react'
import { eigSym2, matmul, matvec, norm, transpose, type Mat } from '../math/linalg'
import { cond2, featureHessian, gdQuad, nearlyParallel, perturb, sing2, solutionEllipse, worstNudge } from '../math/conditioning'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { contours, geoLevels, segPath } from '../ui/contour'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Arrow, Handle, Plot, fnPath, pathOf, type Scale } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const lab = (fill: string, size = 12, italic = false) => ({ font: `${italic ? 'italic ' : ''}600 ${size}px ${italic ? 'var(--serif)' : 'var(--sans)'}`, fill })
const pct = (x: number) => (x >= 10 ? `${fmt(100 * x, 0)}%` : x >= 0.001 ? `${fmt(100 * x, x < 0.01 ? 2 : 1)}%` : `${fmt(100 * x, 4)}%`)
const ringOf = (s: Scale, A: Mat) => pathOf(s, Array.from({ length: 121 }, (_, i) => matvec(A, [Math.cos((i * Math.PI) / 60), Math.sin((i * Math.PI) / 60)])))
const inv2 = (A: Mat): Mat => {
  const d = A[0][0] * A[1][1] - A[0][1] * A[1][0]
  return [[A[1][1] / d, -A[0][1] / d], [-A[1][0] / d, A[0][0] / d]]
}
const X0 = [1, 1]

/* ---------- Figure 1: nudge b, watch x jump ---------- */

export function SensitivityFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('conditioning-fig1', { eps: 0.01, db: [0, 0.01] })
  const [spin, setSpin] = useState(false)
  useLoop(
    () =>
      set((s) => {
        const r = Math.hypot(s.db[0], s.db[1]) || 0.01
        const a = Math.atan2(s.db[1], s.db[0]) + (3 * Math.PI) / 180
        return { ...s, db: [+(r * Math.cos(a)).toFixed(5), +(r * Math.sin(a)).toFixed(5)] }
      }),
    spin,
    30,
  )
  const A = nearlyParallel(st.eps)
  const b = matvec(A, X0)
  const p = perturb(A, b, st.db)!
  const r = norm(st.db)
  const worst = worstNudge(A)
  const ell = solutionEllipse(A, X0, r)
  const off = Math.abs(p.xp[0] - 1) > 4 || Math.abs(p.xp[1] - 1) > 4
  const bp = [b[0] + st.db[0], b[1] + st.db[1]]
  const line = (s: Scale, row: number[], rhs: number, color: string, dash?: string, w = 1.6) => <path d={fnPath(s, (x) => (rhs - row[0] * x) / row[1])} fill="none" stroke={color} strokeDasharray={dash} strokeWidth={w} />
  return (
    <Figure
      no={no}
      title="A tiny nudge to b, a large jump in x"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setSpin(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(
                `\\underbrace{\\frac{\\|\\cd{\\delta\\mathbf x}\\|}{\\|\\mathbf x\\|}}_{${pct(p.relX).replace('%', '\\%')}} \\le \\underbrace{\\kappa}_{${fmt(p.kappa, 0)}}\\cdot\\underbrace{\\frac{\\|\\ca{\\delta\\mathbf b}\\|}{\\|\\mathbf b\\|}}_{${pct(p.relB).replace('%', '\\%')}}`,
                true,
              ),
            }}
          />
          <Slider label="\varepsilon\ \text{(how far from parallel)}" value={st.eps} min={0.002} max={1} log digits={3} color="var(--ca)" onChange={(eps) => set((s) => ({ ...s, eps }))} />
          <Readout
            rows={[
              [<>Condition number <M>{'\\kappa(A) = \\sigma_{\\max}/\\sigma_{\\min}'}</M></>, fmt(p.kappa, 1)],
              [<Key c="ca" name="Relative change in b">{'\\|\\delta\\mathbf b\\|/\\|\\mathbf b\\|'}</Key>, pct(p.relB)],
              [<Key c="cd" name="Relative change in x">{'\\|\\delta\\mathbf x\\|/\\|\\mathbf x\\|'}</Key>, pct(p.relX)],
              ['Amplification', `× ${fmt(p.amp, 1)}`],
              [<>Leftover error <M>{'\\|A(\\mathbf x + \\delta\\mathbf x) - \\mathbf b\\|'}</M></>, fmt(r, 4)],
            ]}
          />
          <div className="hint">
            {off ? `The new solution (${fmt(p.xp[0], 1)}, ${fmt(p.xp[1], 1)}) is off the chart. ` : ''}
            The last row is how badly the new x fails the original equations: only {fmt(r, 3)}. A tiny residual does not mean an accurate answer.
          </div>
        </>
      }
      foot={
        <>
          <button className="btn" onClick={() => (setSpin(false), set((s) => ({ ...s, db: worst.map((v) => +(v * (Math.hypot(s.db[0], s.db[1]) || 0.01)).toFixed(5)) })))}>
            <Icon name="target" size={13} /> Worst direction
          </button>
          <button className="btn ghost" onClick={() => setSpin((q) => !q)}>
            <Icon name={spin ? 'pause' : 'play'} size={13} /> {spin ? 'Stop' : 'Spin the nudge'}
          </button>
          <span>Drag the red dot on the left. Its length is the size of the nudge.</span>
        </>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, alignItems: 'flex-start' }}>
        <div style={{ flex: '1 1 170px', minWidth: 0, maxWidth: 240 }}>
          <div style={{ fontSize: 12.5, color: 'var(--ink-2)', marginBottom: 4 }}>
            The nudge <M>{'\\ca{\\delta\\mathbf b}'}</M>
          </div>
          <Plot dom={[-0.05, 0.05, -0.05, 0.05]} equal maxH={240} label="Perturbation of b" xlabel="δb₁" ylabel="δb₂">
            {(s) => (
              <>
                <line x1={s.x(-worst[0])} y1={s.y(-worst[1])} x2={s.x(worst[0])} y2={s.y(worst[1])} stroke="var(--ce)" strokeDasharray="4 4" strokeOpacity={0.7} />
                <circle cx={s.x(0)} cy={s.y(0)} r={s.x(r) - s.x(0)} fill="none" stroke="var(--ca)" strokeOpacity={0.4} strokeDasharray="2 3" />
                <Arrow s={s} from={[0, 0]} to={st.db} color="var(--ca)" width={2} head={7} />
                <Handle s={s} x={st.db[0]} y={st.db[1]} r={6} color="var(--ca)" label="Nudge to b" onMove={(x, y) => (setSpin(false), set((q) => ({ ...q, db: [+x.toFixed(4), +y.toFixed(4)] })))} />
              </>
            )}
          </Plot>
          <div className="hint" style={{ marginTop: 6 }}>
            Violet dashes: the nudge direction that moves x the most.
          </div>
        </div>
        <div style={{ flex: '3 1 300px', minWidth: 0 }}>
          <Plot dom={[-3, 5, -3, 5]} equal maxH={400} label="The two lines, the original solution and the solution after the nudge" xlabel="x₁" ylabel="x₂">
            {(s) => (
              <>
                {line(s, A[0], b[0], 'var(--cb)', '4 4', 1.1)}
                {line(s, A[1], b[1], 'var(--cb)', '4 4', 1.1)}
                {line(s, A[0], bp[0], 'var(--cb)')}
                {line(s, A[1], bp[1], 'var(--cb)')}
                <path d={pathOf(s, ell)} fill="color-mix(in oklab, var(--ce) 10%, transparent)" stroke="var(--ce)" strokeWidth={1.2} />
                <Arrow s={s} from={X0} to={p.xp} color="var(--cd)" width={1.8} />
                <circle cx={s.x(1)} cy={s.y(1)} r={5} fill="var(--sheet)" stroke="var(--ink)" strokeWidth={1.6} />
                <text x={s.x(1) + 10} y={s.y(1) + 16} style={lab('var(--ink-2)', 13, true)}>
                  x
                </text>
                {!off && (
                  <>
                    <circle cx={s.x(p.xp[0])} cy={s.y(p.xp[1])} r={5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.5} />
                    <text x={s.x(p.xp[0]) + 9} y={s.y(p.xp[1]) - 8} style={lab('var(--cd)', 13, true)}>
                      x + δx
                    </text>
                  </>
                )}
                <text x={s.x(-2.85)} y={s.y(4.6)} style={lab('var(--cb)', 11.5)}>
                  the two equations, drawn as lines
                </text>
              </>
            )}
          </Plot>
        </div>
      </div>
    </Figure>
  )
}

/* ---------- Figure 2: size is not shape ---------- */

const PRE2: Record<string, Mat> = {
  'Nearly parallel': [[1, 1], [1, 1.05]],
  Stretched: [[3, 0], [0, 0.3]],
  'Tiny but round': [[0.2, 0], [0, 0.2]],
  Shear: [[1, 2], [0, 1]],
  Rotation: [[0.8, -0.6], [0.6, 0.8]],
}

export function ShapeFigure({ no }: { no?: string }) {
  const [st, set] = usePersistent('conditioning-fig2', { k: 'Stretched', inv: false })
  const g = useGlide(PRE2[st.k].flat(), 0.05)
  const A: Mat = [[g[0], g[1]], [g[2], g[3]]]
  const Mx = st.inv ? inv2(A) : A
  const [s1, s2] = sing2(Mx)
  const det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
  const [ext] = useGlide([Math.min(9, Math.max(1.6, 1.15 * s1))], 0.2)
  // The images of the right singular vectors (eigenvectors of MᵀM) are the ellipse's half-axes.
  const ax = eigSym2(matmul(transpose(Mx), Mx)).vectors.map((v) => matvec(Mx, v))
  const k = cond2(A)
  return (
    <Figure
      no={no}
      title="Conditioning is the shape of the ellipse, not its size"
      side={
        <>
          <Readout
            rows={[
              [<Key c="ce" name="Largest stretch">{'\\sigma_{\\max}'}</Key>, fmt(s1, 3)],
              [<Key c="ce" name="Smallest stretch">{'\\sigma_{\\min}'}</Key>, fmt(s2, 3)],
              [<>Condition number <M>{'\\kappa = \\sigma_{\\max}/\\sigma_{\\min}'}</M></>, isFinite(k) ? fmt(k, 1) : '∞'],
              [<>Determinant <M>{'\\det A'}</M></>, fmt(det, 3)],
            ]}
          />
          <div className="hint">
            {st.k === 'Tiny but round'
              ? 'det A is only 0.04, yet κ = 1: every direction shrinks by the same factor, so relative errors pass through unchanged. A small determinant does not mean trouble.'
              : st.k === 'Rotation'
                ? 'A rotation keeps the circle a circle: κ = 1, the best possible.'
                : 'The thinner the ellipse, the larger κ. Switching to A⁻¹ swaps the roles: the short axis becomes the long one, with the same κ.'}
          </div>
        </>
      }
      foot={
        <>
          <Seg value={st.k} label="Matrix" options={Object.keys(PRE2).map((q) => ({ v: q, l: q }))} onChange={(q) => set((s) => ({ ...s, k: q }))} />
          <Seg value={st.inv ? 'i' : 'a'} label="Map" options={[{ v: 'a', l: 'Apply A' }, { v: 'i', l: 'Apply A⁻¹' }]} onChange={(v) => set((s) => ({ ...s, inv: v === 'i' }))} />
        </>
      }
    >
      <Plot dom={[-ext, ext, -ext, ext]} equal maxH={380} label="The unit circle and its image ellipse" xlabel="x₁" ylabel="x₂">
        {(s) => (
          <>
            {Array.from({ length: 21 }, (_, i) => i - 10).flatMap((q) => [
              [matvec(Mx, [q, -10]), matvec(Mx, [q, 10])],
              [matvec(Mx, [-10, q]), matvec(Mx, [10, q])],
            ]).map(([a, c], i) => (
              <line key={i} x1={s.x(a[0])} y1={s.y(a[1])} x2={s.x(c[0])} y2={s.y(c[1])} stroke="var(--cb)" strokeOpacity={0.12} />
            ))}
            <path d={ringOf(s, [[1, 0], [0, 1]])} fill="none" stroke="var(--ink-4)" strokeDasharray="2 4" />
            <path d={ringOf(s, Mx)} fill="color-mix(in oklab, var(--ce) 10%, transparent)" stroke="var(--ce)" strokeWidth={1.6} />
            {ax.map((a, i) => (
              <g key={i}>
                <Arrow s={s} from={[0, 0]} to={a} color="var(--ce)" width={1.4} head={7} />
                <text x={s.x(a[0] * 1.08) + 4} y={s.y(a[1] * 1.08) - 4} style={lab('var(--ce)', 12.5)}>
                  {i ? 'σmin' : 'σmax'}
                </text>
              </g>
            ))}
          </>
        )}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 3: ill-conditioned loss surfaces ---------- */

export function LossFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('conditioning-fig3', { s: 5, rho: 0, w0: [-2.5, 0.5] })
  const [k, setK] = useState<number | null>(null)
  const [playing, setPlaying] = useState(false)
  const [s, rho] = useGlide([st.s, st.rho], 0.3, 700)
  const H = featureHessian(s, rho)
  const E = eigSym2(H)
  const [l1, l2] = E.values
  const kap = l1 / l2
  const path = useMemo(() => gdQuad(H, st.w0), [s, rho, st.w0[0], st.w0[1]]) // eslint-disable-line react-hooks/exhaustive-deps
  const shown = k === null ? path.length - 1 : Math.min(k, path.length - 1)
  const f = (a: number, b: number) => 0.5 * (H[0][0] * a * a + 2 * H[0][1] * a * b + H[1][1] * b * b)
  const iso = contours(f, [-3, 3, -3, 3], geoLevels(0.002, Math.max(f(3, 3), f(-3, 3), f(3, -3)), 13), 60)
  useLoop(() => setK((q) => (q === null || q >= path.length - 1 ? (setPlaying(false), path.length - 1) : q + 1)), playing, 14)
  const cur = path[shown]
  const change = (patch: Partial<typeof st>) => (setK(null), setPlaying(false), set((q) => ({ ...q, ...patch })))
  return (
    <Figure
      no={no}
      title="Feature scales set the loss surface's condition number"
      actions={
        <button className="btn ghost" onClick={() => (reset(), setK(null), setPlaying(false))}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider label="s\ \text{(scale of feature 2)}" value={st.s} min={1} max={10} step={0.1} digits={1} color="var(--ca)" onChange={(v) => change({ s: v })} />
          <Slider label="\rho\ \text{(feature correlation)}" value={st.rho} min={0} max={0.95} step={0.01} color="var(--ca)" onChange={(v) => change({ rho: v })} />
          <button className="btn" onClick={() => change({ s: 1 })} disabled={st.s === 1}>
            Standardize features (s = 1)
          </button>
          <Readout
            rows={[
              [<>Largest and smallest curvature <M>{'\\lambda_{\\max}, \\lambda_{\\min}\\ \\text{of } H'}</M></>, `${fmt(l1, 2)}, ${fmt(l2, 3)}`],
              [<>Condition number <M>{'\\kappa(H)'}</M></>, fmt(kap, 1)],
              [<M>{'\\text{shrink per step } \\tfrac{\\kappa-1}{\\kappa+1}'}</M>, fmt((kap - 1) / (kap + 1), 3)],
              [<Key c="cc">{'\\text{steps to reach } \\mathbf w^\\star'}</Key>, path.length - 1 >= 4000 ? '4000+' : String(path.length - 1)],
            ]}
          />
          <div className="hint">
            {kap < 1.05
              ? 'A round bowl: the gradient points straight at the minimum and one step of the right size lands on it.'
              : st.s > 1.05 && st.rho < 0.05
                ? 'Feature 2 is measured on a larger scale, so the bowl is steep across and flat along. Standardizing makes it round.'
                : st.s <= 1.05
                  ? 'Standardized, but the features are correlated: the bowl is tilted and still thin. Scaling alone cannot fix correlation.'
                  : 'Both a scale mismatch and correlation. Standardize first and see how much remains.'}
          </div>
        </>
      }
      foot={<PlayBar playing={playing} onPlay={(p) => (p && (k === null || k >= path.length - 1) && setK(0), setPlaying(p))} onReset={() => (setPlaying(false), setK(0))} counter={`step ${shown} of ${path.length - 1}`} />}
    >
      <Plot
        dom={[-3, 3, -3, 3]}
        equal
        maxH={420}
        label="Loss contours over two weights with the gradient descent path"
        xlabel="w₁"
        ylabel="w₂"
        heat={{ key: `${s.toFixed(3)},${rho.toFixed(3)}`, f: (a, b) => Math.log1p(f(a, b)) / Math.log1p(f(3, 3) + 1e-9), colors: ['--paper', '--cb'], alpha: 0.24 }}
      >
        {(sc) => (
          <>
            {iso.map((c, i) => (
              <path key={i} d={segPath(sc, c.segs)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.38} strokeWidth={0.9} />
            ))}
            <path d={pathOf(sc, path)} fill="none" stroke="var(--cc)" strokeOpacity={0.25} strokeWidth={1.2} />
            <path d={pathOf(sc, path.slice(0, shown + 1))} fill="none" stroke="var(--cc)" strokeWidth={1.6} strokeLinejoin="round" />
            {shown < 200 && path.slice(0, shown + 1).map((q, i) => <circle key={i} cx={sc.x(q[0])} cy={sc.y(q[1])} r={1.9} fill="var(--cc)" />)}
            <circle cx={sc.x(cur[0])} cy={sc.y(cur[1])} r={4} fill="var(--cc)" stroke="var(--sheet)" strokeWidth={1.4} />
            <circle cx={sc.x(0)} cy={sc.y(0)} r={5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.5} />
            <text x={sc.x(0) + 8} y={sc.y(0) + 16} style={lab('var(--cd)', 13, true)}>
              w*
            </text>
            <Handle s={sc} x={st.w0[0]} y={st.w0[1]} shape="diamond" color="var(--ink)" r={6} label="Starting weights" onMove={(a, b) => change({ w0: [+a.toFixed(2), +b.toFixed(2)] })} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <SensitivityFigure />
    <ShapeFigure />
    <LossFigure />
  </>
)

export default function Conditioning() {
  return (
    <>
      <Question>Your measurements are good to three decimal places. You solve a linear system with them. How many decimal places of the answer can you trust?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Two equations in two unknowns are two lines; the solution is where they cross. If the lines cross at a healthy angle, nudging one of them moves the crossing a little. If they are
          nearly parallel, the crossing point is barely pinned down: shift one line a hair and the intersection slides far along them.
        </p>
        <p>
          That sensitivity belongs to the problem, not to the solver. No algorithm can recover digits that a tiny change in the data can wipe out. The condition number{' '}
          <M>{'\\kappa'}</M> (kappa) measures it with a single number: the worst-case factor by which relative errors in the data are magnified in the answer.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            The lines start nearly parallel (<M>{'\\varepsilon = 0.01'}</M>), crossing at <M>(1, 1)</M>. The nudge changes <M>{'b_2'}</M> by 0.01, about 0.35% of <M>{'\\mathbf b'}</M>. How far
            does the solution move, relative to its size?
          </>
        }
        answer={2}
        why="The two lines are almost parallel, so shifting one by a hair slides their crossing point a long way. A tiny change in the data becomes a change as big as the answer itself."
        options={['About 0.35%', 'About 10%', 'About 100%']}
        reveal="The default figure is exactly this case. Then press 'Spin the nudge' and watch the solution race around the long violet ellipse."
      />
      <SensitivityFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          We solve <M>{'A\\mathbf x = \\mathbf b'}</M>. The data <M>{'\\mathbf b'}</M> get a small error <M>{'\\ca{\\delta\\mathbf b}'}</M> (δ, "delta", means "a small change in"), so we
          actually solve <M>{'A(\\mathbf x + \\cd{\\delta\\mathbf x}) = \\mathbf b + \\ca{\\delta\\mathbf b}'}</M>. Errors are compared relative to the size of what they spoil:
        </p>
        <MB>{'\\frac{\\|\\cd{\\delta\\mathbf x}\\|}{\\|\\mathbf x\\|} \\;\\le\\; \\kappa(A)\\,\\frac{\\|\\ca{\\delta\\mathbf b}\\|}{\\|\\mathbf b\\|}, \\qquad \\kappa(A) = \\frac{\\ce{\\sigma_{\\max}}}{\\ce{\\sigma_{\\min}}}'}</MB>
        <p>
          In words: the relative error in the answer is at most <M>{'\\kappa'}</M> times the relative error in the data. Here <M>{'\\ce{\\sigma_{\\max}}'}</M> and{' '}
          <M>{'\\ce{\\sigma_{\\min}}'}</M> are the largest and smallest singular values of <M>A</M>: the longest and shortest half-axes of the ellipse that <M>A</M> makes from the unit
          circle. <M>{'\\kappa \\ge 1'}</M> always; <M>{'\\kappa = 1'}</M> is perfect, and a singular matrix has <M>{'\\kappa = \\infty'}</M>.
        </p>
        <p>
          A handy rule of thumb: you lose about <M>{'\\log_{10}\\kappa'}</M> decimal digits. Data good to 3 digits and <M>{'\\kappa = 400'}</M> (<M>{'\\log_{10} 400 \\approx 2.6'}</M>) leaves
          you less than one trustworthy digit.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            <M>{'A = \\begin{pmatrix} 1 & 1 \\\\ 1 & 1.01 \\end{pmatrix}'}</M>, <M>{'\\mathbf b = (2, 2.01)'}</M>, so <M>{'\\mathbf x = (1, 1)'}</M>. Nudge <M>{'\\delta\\mathbf b = (0, 0.01)'}</M>.
          </p>
          <ol>
            <li>
              New system: <M>{'x_1 + x_2 = 2'}</M> and <M>{'x_1 + 1.01x_2 = 2.02'}</M>. Subtract: <M>{'0.01x_2 = 0.02'}</M>, so <M>{'x_2 = 2'}</M> and <M>{'x_1 = 0'}</M>.
            </li>
            <li>
              Data error: <M>{'0.01/\\|(2, 2.01)\\| = 0.01/2.836 \\approx 0.35\\%'}</M>. Answer error: <M>{'\\|(-1, 1)\\|/\\|(1, 1)\\| = 100\\%'}</M>. Amplified about 284 times.
            </li>
            <li>
              Condition number: <M>A</M> is symmetric with positive eigenvalues, so its singular values are its eigenvalues. Trace 2.01, determinant 0.01, giving <M>{'\\lambda \\approx 2.005'}</M> and{' '}
              <M>{'0.004988'}</M>. So <M>{'\\kappa \\approx 402'}</M>.
            </li>
            <li>
              Bound check: <M>{'402 \\times 0.35\\% \\approx 142\\% \\ge 100\\%'}</M>. The bound holds, and this nudge got within a factor 1.4 of the worst case.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Reset Figure 1 to see these numbers; then press "Worst direction" and the amplification climbs to about 402.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Where the bound comes from">
        <p>
          Two facts about singular values do all the work: <M>A</M> never stretches a vector by more than <M>{'\\sigma_{\\max}'}</M>, and <M>{'A^{-1}'}</M> never stretches one by more than{' '}
          <M>{'1/\\sigma_{\\min}'}</M> (it undoes the shortest axis).
        </p>
        <Steps
          rows={[
            ['A\\,\\delta\\mathbf x = \\delta\\mathbf b', 'Subtract Ax = b from A(x + δx) = b + δb.'],
            ['\\|\\delta\\mathbf x\\| = \\|A^{-1}\\delta\\mathbf b\\| \\le \\tfrac{1}{\\sigma_{\\min}}\\|\\delta\\mathbf b\\|', 'Solve for δx; A⁻¹ stretches by at most 1/σmin.'],
            ['\\|\\mathbf b\\| = \\|A\\mathbf x\\| \\le \\sigma_{\\max}\\|\\mathbf x\\| \\;\\Rightarrow\\; \\tfrac{1}{\\|\\mathbf x\\|} \\le \\tfrac{\\sigma_{\\max}}{\\|\\mathbf b\\|}', 'A stretches by at most σmax; then flip both sides (all positive).'],
            ['\\frac{\\|\\delta\\mathbf x\\|}{\\|\\mathbf x\\|} \\le \\frac{\\sigma_{\\max}}{\\sigma_{\\min}}\\,\\frac{\\|\\delta\\mathbf b\\|}{\\|\\mathbf b\\|}', 'Multiply the two inequalities.'],
          ]}
        />
        <p>
          Equality needs bad luck twice: <M>{'\\mathbf b'}</M> along the long axis and <M>{'\\delta\\mathbf b'}</M> along the short one. The violet ellipse in Figure 1 is the set of all
          solutions for nudges of a fixed size: its long half-axis is <M>{'\\|\\delta\\mathbf b\\|/\\sigma_{\\min}'}</M>. Figure 2 isolates the shape itself.
        </p>
        <ShapeFigure no="2" />
        <Deeper title="Forming AᵀA squares κ">
          <p>
            The singular values of <M>{'A^{\\top}A'}</M> are <M>{'\\sigma_i^2'}</M>, so <M>{'\\kappa(A^{\\top}A) = \\kappa(A)^2'}</M>. Solving least squares through the normal equation turns a
            design matrix with <M>{'\\kappa = 10^4'}</M> into a system with <M>{'\\kappa = 10^8'}</M>, losing about eight of double precision's sixteen digits. That is why libraries solve
            least squares with QR or SVD instead. Ridge regression helps from the other side: adding <M>{'\\lambda I'}</M> turns <M>{'\\sigma_i^2'}</M> into{' '}
            <M>{'\\sigma_i^2 + \\lambda'}</M>, shrinking <M>{'\\kappa'}</M> to <M>{'(\\sigma_{\\max}^2 + \\lambda)/(\\sigma_{\\min}^2 + \\lambda)'}</M>.
          </p>
        </Deeper>
      </Section>

      <Section id="loss" no="§5" title="Ill-conditioned loss surfaces">
        <p>
          The same number governs training speed. Near its minimum a loss looks like a bowl <M>{'\\tfrac12\\mathbf w^{\\top}H\\mathbf w'}</M>, where the Hessian <M>H</M> holds the second
          derivatives. For linear regression with centred features, <M>H</M> is proportional to the features' covariance, so a feature measured in big units makes the bowl steep in one direction and flat in another. Its condition
          number <M>{'\\kappa(H) = \\lambda_{\\max}/\\lambda_{\\min}'}</M> is that steep-to-flat ratio.
        </p>
        <p>
          Gradient descent must keep its step small enough for the steepest direction, so it crawls along the flattest. Even with the best fixed learning rate, each step only shrinks the error
          by <M>{'(\\kappa - 1)/(\\kappa + 1)'}</M>, so the number of steps grows roughly in proportion to <M>{'\\kappa'}</M>.
        </p>
        <LossFigure no="3" />
        <p>
          With <M>s = 5</M> the bowl has <M>{'\\kappa = 25'}</M> and takes 98 steps; at <M>s = 10</M>, <M>{'\\kappa = 100'}</M> and 393 steps. Press Standardize: <M>{'\\kappa = 1'}</M>, one
          step. Now raise the correlation to 0.9: <M>{'\\kappa = 19'}</M> again, and no amount of rescaling individual features will round it out.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Feature scaling.</strong> Standardizing inputs (subtract the mean, divide by the standard deviation) is the cheapest conditioning fix there is, and why it is the default
            first step for linear models, SVMs and neural networks trained with gradient descent.
          </p>
          <p>
            <strong>Preconditioning in optimizers and layers.</strong> Adam and RMSProp rescale each coordinate by a running estimate of its gradient size, a rough diagonal fix for a badly
            scaled <M>H</M>. Batch and layer normalization keep activations on similar scales inside the network for the same reason.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Numerical stability.</strong> Inverting a nearly singular covariance (Gaussian models, Kalman filters) or solving normal equations with collinear features gives garbage
            digits. Adding a small multiple of <M>I</M> (ridge, "jitter") lowers <M>{'\\kappa'}</M>, trading a little bias for a lot of stability.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>"A small determinant means ill-conditioned."</strong> <M>{'0.001\\,I'}</M> has determinant <M>{'10^{-6}'}</M> in 2D but <M>{'\\kappa = 1'}</M>. The determinant measures
              size; κ measures shape (Figure 2, "Tiny but round").
            </>,
            <>
              <strong>"A tiny residual means an accurate answer."</strong> In Figure 1 the jumped solution misses the original equations by only <M>{'\\|\\delta\\mathbf b\\|'}</M>, yet it is 100%
              wrong. For ill-conditioned systems, residuals hide errors.
            </>,
            <>
              <strong>Blaming the algorithm.</strong> A large κ limits every method. Better algorithms (QR instead of normal equations) avoid making it worse; they cannot make it better.
            </>,
            <>
              <strong>Expecting scaling to fix everything.</strong> Standardizing equalizes feature spreads but leaves correlation. Strongly correlated features still give a thin, tilted
              bowl.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="cond-diag"
          prompt={
            <>
              What is the condition number of <M>{'\\begin{pmatrix} 10 & 0 \\\\ 0 & 0.1 \\end{pmatrix}'}</M>?
            </>
          }
          answer={100}
          tol={0}
          hint="For a diagonal matrix the singular values are the absolute values of the diagonal entries."
          solution={<M>{'\\kappa = \\sigma_{\\max}/\\sigma_{\\min} = 10/0.1 = 100'}</M>}
        />
        <NumQ
          id="cond-bound"
          prompt="A system has κ = 1000. The data b carry a relative error of 10⁻⁶. What is the largest possible relative error in x? (Type 0.001 or 1e-3.)"
          answer={0.001}
          tol={0.00001}
          hint="Multiply the data's relative error by κ."
          solution={
            <>
              <M>{'1000 \\times 10^{-6} = 10^{-3}'}</M>: about three of the data's six good digits survive, matching <M>{'\\log_{10}1000 = 3'}</M> digits lost.
            </>
          }
        />
        <MCQ
          id="cond-tiny"
          prompt={
            <>
              Is <M>{'A = 0.001\\,I'}</M> (the 2×2 identity times 0.001) ill-conditioned?
            </>
          }
          choices={[
            { t: 'Yes, its determinant is tiny', why: 'The determinant measures area scaling, not distortion. Every direction shrinks by the same factor.' },
            { t: 'No, κ = 1', ok: true, why: 'σmax = σmin = 0.001, so κ = 1. Solving with it just multiplies by 1000, which scales absolute errors but leaves relative errors untouched.' },
            { t: 'It is singular', why: 'Its determinant is 10⁻⁶, not 0, and it inverts cleanly to 1000 I.' },
          ]}
        />
        <MCQ
          id="cond-gd"
          prompt="Gradient descent on a linear model is crawling. One feature is income in dollars, another is age in years. What should you try first?"
          choices={[
            { t: 'A larger learning rate', why: 'The steep direction (income) already limits the step; going bigger makes it oscillate or diverge.' },
            { t: 'Standardize the features', ok: true, why: 'Income varies in the tens of thousands and age in tens, so κ(H) is enormous. Standardizing brings both to unit spread and rounds the bowl.' },
            { t: 'Train for more epochs', why: 'That eventually works but wastes time: the number of steps grows with κ, and κ here could be in the millions.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        κ told us how a bowl's shape slows gradient descent. The optimization lessons take this further: momentum and adaptive methods are ways of moving through thin valleys faster
        without fixing the data first.
      </Callout>
    </>
  )
}
