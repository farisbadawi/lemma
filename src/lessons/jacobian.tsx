import { useId, useMemo, useState } from 'react'
import { HSURFS, WARPS, bbox, blend, cellScales, classify, detJ, gridLines, mismatch, polyArea, quadModel, squareBoundary, type Box } from '../math/jacobian'
import type { Vec } from '../math/linalg'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { contours, segPath } from '../ui/contour'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Handle, Plot, pathOf, type Scale } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const ResetBtn = ({ onClick }: { onClick: () => void }) => (
  <button className="btn ghost" onClick={onClick} aria-label="Reset">
    <Icon name="reset" size={13} /> Reset
  </button>
)
const poly = (s: Scale, pts: Vec[]) => pathOf(s, pts) + 'Z'
const tag = (c: string) => ({ font: 'italic 600 12px var(--serif)', fill: c, paintOrder: 'stroke' as const, stroke: 'var(--sheet)', strokeWidth: 3 })

/* ---------- Figure 1: a warp, a square, and the Jacobian's parallelogram ---------- */
export function WarpFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('jac1', { warp: 'polar', p: [2, 0.5], h: 0.3, s: 1, zoom: false })
  const [anim, setAnim] = useState<null | 'morph' | 'zoom'>(null)
  const Wp = WARPS.find((w) => w.id === st.warp) ?? WARPS[0]
  const { F, J: Jf } = blend(Wp, st.s)
  const J = Jf(st.p)
  const det = detJ(J)
  const h = st.h
  const Fp = F(st.p)
  const img = squareBoundary(st.p, h, 24).map(F)
  const ratio = polyArea(img) / (h * h)
  const bend = mismatch(F, J, st.p, h)
  const lines = useMemo(() => gridLines(Wp.dom, Wp.step, F, 120), [Wp, st.s]) // eslint-disable-line react-hooks/exhaustive-deps
  const cells = useMemo(() => cellScales(Wp.dom, Wp.step, F), [Wp, st.s]) // eslint-disable-line react-hooks/exhaustive-deps
  const inDom = useMemo(() => bbox([[Wp.dom[0], Wp.dom[2]], [Wp.dom[1], Wp.dom[3]]], 0.06), [Wp])
  const fullOut = useMemo(() => bbox([...gridLines(Wp.dom, Wp.step, Wp.F, 24).flat(), [Wp.dom[0], Wp.dom[2]], [Wp.dom[1], Wp.dom[3]]], 0.05), [Wp])
  const lin = (d: Vec): Vec => [Fp[0] + J[0][0] * d[0] + J[0][1] * d[1], Fp[1] + J[1][0] * d[0] + J[1][1] * d[1]]
  const par = [lin([0, 0]), lin([h, 0]), lin([h, h]), lin([0, h])]
  const zoomBox = (): Box => {
    const pb = bbox([...par, ...img], 0)
    const c = [(pb[0] + pb[1]) / 2, (pb[2] + pb[3]) / 2]
    const r = Math.max(pb[1] - pb[0], pb[3] - pb[2]) * 0.85
    const ax = (fullOut[1] - fullOut[0]) / (fullOut[3] - fullOut[2])
    return [c[0] - r * Math.max(1, ax), c[0] + r * Math.max(1, ax), c[1] - r / Math.min(1, ax), c[1] + r / Math.min(1, ax)]
  }
  const outDom = useGlide(st.zoom ? zoomBox() : fullOut, 0.15, 650) as Box
  useLoop(
    () => {
      if (anim === 'morph') set((q) => (q.s >= 1 ? (setAnim(null), q) : { ...q, s: Math.min(1, +(q.s + 0.02).toFixed(3)) }))
      if (anim === 'zoom') set((q) => (q.h <= 0.031 ? (setAnim(null), q) : { ...q, h: Math.max(0.03, +(q.h * 0.96).toFixed(4)) }))
    },
    anim !== null,
    30,
  )
  const tint = (r: number) => {
    const k = Math.min(0.5, 0.32 * Math.abs(Math.log2(Math.max(1e-6, Math.abs(r)))))
    return k < 0.02 ? 'none' : `color-mix(in oklab, ${r > 1 ? 'var(--cc)' : 'var(--cb)'} ${Math.round(k * 100)}%, transparent)`
  }
  const growth = ratio > 1.02 ? 'grows' : ratio < 0.98 ? 'shrinks' : 'keeps its area'
  return (
    <Figure
      no={no}
      title="Zoom in on a warp and it becomes a matrix"
      actions={
        <>
          <Seg value={st.warp} label="Warp" options={WARPS.map((w) => ({ v: w.id, l: w.label }))} onChange={(warp) => (setAnim(null), set((q) => ({ ...q, warp, p: WARPS.find((w) => w.id === warp)!.p0, h: WARPS.find((w) => w.id === warp)!.h0, zoom: false })))} />
          <ResetBtn onClick={() => (setAnim(null), reset())} />
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={() => (set((q) => ({ ...q, s: q.s >= 1 ? 0 : q.s })), setAnim(anim === 'morph' ? null : 'morph'))}>
            <Icon name={anim === 'morph' ? 'pause' : 'play'} size={14} /> Play the warp
          </button>
          <button className="btn" onClick={() => (set((q) => ({ ...q, zoom: true, s: 1, h: q.h < 0.05 ? Wp.h0 : q.h })), setAnim(anim === 'zoom' ? null : 'zoom'))}>
            <Icon name="target" size={14} /> Zoom in
          </button>
          <div style={{ width: 170 }}>
            <Slider label="\text{warp } s" value={st.s} min={0} max={1} color="var(--ce)" onChange={(s) => set((q) => ({ ...q, s }))} />
          </div>
          <div style={{ width: 170 }}>
            <Slider label="\text{square side } h" value={st.h} min={0.03} max={0.8} log digits={3} color="var(--ca)" onChange={(hh) => set((q) => ({ ...q, h: hh }))} />
          </div>
          <Toggle checked={st.zoom} onChange={(zoom) => set((q) => ({ ...q, zoom }))}>
            Zoom output on the square
          </Toggle>
        </>
      }
    >
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 10, alignItems: 'end' }}>
        <div>
          <div className="hint" style={{ textAlign: 'center', marginBottom: 4 }}>
            Before: the input plane
          </div>
          <Plot dom={inDom} equal maxH={330} label="Input plane with a small square" xlabel="x" ylabel="y">
            {(s) => (
              <>
                {gridLines(Wp.dom, Wp.step, (p) => p, 2).map((l, i) => (
                  <path key={i} d={pathOf(s, l)} fill="none" stroke="var(--ink-4)" strokeWidth={0.7} />
                ))}
                <rect x={s.x(st.p[0])} y={s.y(st.p[1] + h)} width={s.x(st.p[0] + h) - s.x(st.p[0])} height={s.y(st.p[1]) - s.y(st.p[1] + h)} fill="color-mix(in oklab, var(--cd) 22%, transparent)" stroke="var(--cd)" strokeWidth={1.2} />
                <line x1={s.x(st.p[0])} y1={s.y(st.p[1])} x2={s.x(st.p[0] + h)} y2={s.y(st.p[1])} stroke="var(--ca)" strokeWidth={3} strokeLinecap="round" />
                <line x1={s.x(st.p[0])} y1={s.y(st.p[1])} x2={s.x(st.p[0])} y2={s.y(st.p[1] + h)} stroke="var(--cb)" strokeWidth={3} strokeLinecap="round" />
                <Handle s={s} x={st.p[0]} y={st.p[1]} color="var(--ink)" r={6} label="Corner p of the small square" onMove={(x, y) => set((q) => ({ ...q, p: [+Math.min(Wp.dom[1] - h, Math.max(Wp.dom[0], x)).toFixed(2), +Math.min(Wp.dom[3] - h, Math.max(Wp.dom[2], y)).toFixed(2)] }))} />
                <text x={s.x(st.p[0]) + 10} y={s.y(st.p[1]) + 16} style={tag('var(--ink-2)')}>
                  p
                </text>
              </>
            )}
          </Plot>
        </div>
        <div>
          <div className="hint" style={{ textAlign: 'center', marginBottom: 4 }}>
            After: the warped plane{st.zoom ? ' (zoomed on the square)' : ''}
          </div>
          <Plot dom={outDom} equal maxH={330} label="Warped plane with the image of the square and the Jacobian parallelogram" xlabel="F₁" ylabel="F₂">
            {(s) => (
              <>
                {cells.map((c, i) => {
                  const t = tint(c.ratio)
                  return t === 'none' ? null : <path key={i} d={poly(s, c.quad)} fill={t} stroke="none" />
                })}
                {lines.map((l, i) => (
                  <path key={i} d={pathOf(s, l)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.7} strokeWidth={0.8} />
                ))}
                <path d={poly(s, img)} fill="color-mix(in oklab, var(--cd) 26%, transparent)" stroke="var(--cd)" strokeWidth={1.4} />
                <path d={poly(s, par)} fill="none" stroke="var(--cc)" strokeWidth={1.8} strokeDasharray="5 4" />
                <line x1={s.x(Fp[0])} y1={s.y(Fp[1])} x2={s.x(par[1][0])} y2={s.y(par[1][1])} stroke="var(--ca)" strokeWidth={3} strokeLinecap="round" />
                <line x1={s.x(Fp[0])} y1={s.y(Fp[1])} x2={s.x(par[3][0])} y2={s.y(par[3][1])} stroke="var(--cb)" strokeWidth={3} strokeLinecap="round" />
                <circle cx={s.x(Fp[0])} cy={s.y(Fp[1])} r={4} fill="var(--ink)" />
                {st.zoom && (
                  <>
                    <text x={s.x(par[1][0]) + 6} y={s.y(par[1][1]) + 4} style={tag('var(--ca)')}>
                      J·(h, 0)
                    </text>
                    <text x={s.x(par[3][0]) + 6} y={s.y(par[3][1]) - 4} style={tag('var(--cb)')}>
                      J·(0, h)
                    </text>
                  </>
                )}
              </>
            )}
          </Plot>
        </div>
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', gap: 12, marginTop: 12, alignItems: 'start' }}>
        <div className="live">
          <div dangerouslySetInnerHTML={{ __html: tex(`J = \\begin{pmatrix} \\ca{${fmt(J[0][0])}} & \\cb{${fmt(J[0][1])}} \\\\ \\ca{${fmt(J[1][0])}} & \\cb{${fmt(J[1][1])}} \\end{pmatrix}`, true) }} />
          <div dangerouslySetInnerHTML={{ __html: tex(`\\det J = (\\ca{${fmt(J[0][0])}})(\\cb{${fmt(J[1][1])}}) - (\\cb{${fmt(J[0][1])}})(\\ca{${fmt(J[1][0])}}) = \\cc{${fmt(det, 3)}}`, true) }} />
        </div>
        <div>
          <Readout
            rows={[
              [<Key c="cd">{'\\text{area of image} / h^2'}</Key>, fmt(ratio, 3)],
              [<Key c="cc" name="Area scale factor">{'\\det J'}</Key>, fmt(det, 3)],
              ['Bend: gap to the parallelogram', `${fmt(bend * 100, 1)}% of its size`],
            ]}
          />
          <div className="hint" style={{ marginTop: 8 }}>
            The green patch {growth}. {Wp.note} Tint: gold cells grew, blue cells shrank.
          </div>
        </div>
      </div>
    </Figure>
  )
}

/* ---------- Figure 2: the Hessian as local curvature ---------- */
function Slice({ f, q, lam, label, color }: { f: (t: number) => number; q: (t: number) => number; lam: number; label: string; color: string }) {
  const [W, H, T] = [248, 86, 1.6]
  const ts = Array.from({ length: 81 }, (_, i) => -T + (2 * T * i) / 80)
  const fv = ts.map(f)
  const qv = ts.map(q)
  const lo = Math.min(...fv, ...qv.filter((_, i) => Math.abs(ts[i]) < 1))
  const hi = Math.max(...fv, ...qv.filter((_, i) => Math.abs(ts[i]) < 1))
  const pad = (hi - lo) * 0.12 + 1e-3
  const sx = (t: number) => 8 + ((t + T) / (2 * T)) * (W - 16)
  const sy = (v: number) => H - 6 - ((v - (lo - pad)) / (hi - lo + 2 * pad)) * (H - 26)
  const d = (vals: number[]) => {
    let out = ''
    let pen = false
    vals.forEach((v, i) => {
      if (v < lo - pad * 1.5 || v > hi + pad * 1.5) return void (pen = false)
      out += `${pen ? 'L' : 'M'}${sx(ts[i]).toFixed(1)} ${sy(v).toFixed(1)}`
      pen = true
    })
    return out
  }
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`${label}: curvature ${fmt(lam, 2)}`} style={{ display: 'block', background: 'var(--paper)', border: '1px solid var(--rule-2)', borderRadius: 6 }}>
      <text x={8} y={14} style={{ font: '500 11.5px var(--sans)', fill: color }}>
        {label}: λ = {fmt(lam, 2)} {lam > 0.05 ? '(curves up)' : lam < -0.05 ? '(curves down)' : '(flat)'}
      </text>
      <line x1={sx(0)} x2={sx(0)} y1={20} y2={H - 4} stroke="var(--rule)" />
      <path d={d(fv)} fill="none" stroke="var(--ink)" strokeWidth={1.6} />
      <path d={d(qv)} fill="none" stroke="var(--ce)" strokeWidth={1.6} strokeDasharray="5 3" />
    </svg>
  )
}

export function HessianFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('jac2', { surf: 'egg', p: [-1.2, 0.4], r: 1.3 })
  const S = HSURFS.find((x) => x.id === st.surf) ?? HSURFS[0]
  const p = st.p
  const g = S.grad(p)
  const H = S.hess(p)
  const c = classify(H)
  const q = quadModel(S, p)
  const iso = useMemo(() => contours((x, y) => S.f([x, y]), S.dom, S.levels, 90), [S])
  const win: Box = [p[0] - st.r, p[0] + st.r, p[1] - st.r, p[1] + st.r]
  const isoQ = contours((x, y) => q([x, y]), win, S.levels, 50)
  const clip = 'hq' + useId().replace(/:/g, '')
  const gn = Math.hypot(g[0], g[1])
  const words = { bowl: 'Bowl: curves up in every direction', cap: 'Cap: curves down in every direction', saddle: 'Saddle: up along one axis, down along the other', flat: 'Nearly flat along one axis: the curvature test is inconclusive' }[c.kind]
  const along = (v: Vec) => (t: number) => S.f([p[0] + t * v[0], p[1] + t * v[1]])
  const alongQ = (v: Vec) => (t: number) => q([p[0] + t * v[0], p[1] + t * v[1]])
  return (
    <Figure
      no={no}
      title="The Hessian: the shape of a surface near a point"
      actions={
        <>
          <Seg value={st.surf} label="Surface" options={HSURFS.map((x) => ({ v: x.id, l: x.label }))} onChange={(surf) => set((k) => ({ ...k, surf, p: HSURFS.find((x) => x.id === surf)!.p0 }))} />
          <ResetBtn onClick={reset} />
        </>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`H = \\begin{pmatrix} ${fmt(H[0][0])} & ${fmt(H[0][1])} \\\\ ${fmt(H[1][0])} & ${fmt(H[1][1])}\\end{pmatrix},\\; \\lambda = ${fmt(c.l1)},\\ ${fmt(c.l2)}`, true) }} />
          <span className={'badge ' + (c.kind === 'saddle' ? 'warn' : c.kind === 'flat' ? '' : 'ok')} style={{ alignSelf: 'flex-start' }}>
            {words}
          </span>
          <Slice f={along(c.v1)} q={alongQ(c.v1)} lam={c.l1} label="Along axis 1" color="var(--cc)" />
          <Slice f={along(c.v2)} q={alongQ(c.v2)} lam={c.l2} label="Along axis 2" color="var(--cc)" />
          <Slider label="\text{model radius}" value={st.r} min={0.3} max={2.5} color="var(--ce)" onChange={(r) => set((k) => ({ ...k, r }))} />
          <div className="hint">
            {gn < 0.05
              ? `∇f ≈ 0 here, so this is a stationary point and the shape decides it: ${c.kind === 'bowl' ? 'a local minimum' : c.kind === 'cap' ? 'a local maximum' : c.kind === 'saddle' ? 'a saddle point' : 'undecided by second derivatives'}.`
              : `Here ‖∇f‖ = ${fmt(gn)}, so the surface is still sloping: the eigenvalues describe its bend, not a minimum or maximum. Slices: solid is f, dashed violet is the model.`}
          </div>
        </>
      }
    >
      <Plot dom={S.dom} equal maxH={460} label="Contours of f with the quadratic model near a point" xlabel="x" ylabel="y">
        {(s) => (
          <>
            <defs>
              <clipPath id={clip}>
                <circle cx={s.x(p[0])} cy={s.y(p[1])} r={s.x(p[0] + st.r) - s.x(p[0])} />
              </clipPath>
            </defs>
            {iso.map((k, i) => (
              <path key={i} d={segPath(s, k.segs)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.55} strokeWidth={1} />
            ))}
            <circle cx={s.x(p[0])} cy={s.y(p[1])} r={s.x(p[0] + st.r) - s.x(p[0])} fill="color-mix(in oklab, var(--ce) 7%, transparent)" stroke="var(--ce)" strokeOpacity={0.4} />
            <g clipPath={`url(#${clip})`}>
              {isoQ.map((k, i) => (
                <path key={i} d={segPath(s, k.segs)} fill="none" stroke="var(--ce)" strokeWidth={1.4} strokeDasharray="4 3" />
              ))}
            </g>
            {[
              [c.v1, c.l1, '1'],
              [c.v2, c.l2, '2'],
            ].map(([v, l, k]) => {
              const u = v as Vec
              const L = st.r * 0.9
              const a = [p[0] - u[0] * L, p[1] - u[1] * L]
              const b = [p[0] + u[0] * L, p[1] + u[1] * L]
              return (
                <g key={k as string}>
                  <line x1={s.x(a[0])} y1={s.y(a[1])} x2={s.x(b[0])} y2={s.y(b[1])} stroke="var(--cc)" strokeWidth={1.8} strokeDasharray={(l as number) < 0 ? '2 4' : undefined} strokeLinecap="round" />
                  <text x={s.x(b[0]) + 5} y={s.y(b[1]) - 5} style={tag('var(--cc)')}>
                    λ{k === '1' ? '₁' : '₂'} = {fmt(l as number, 2)}
                  </text>
                </g>
              )
            })}
            <Handle s={s} x={p[0]} y={p[1]} color="var(--ca)" label="Point p" onMove={(x, y) => set((k) => ({ ...k, p: [+x.toFixed(2), +y.toFixed(2)] }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <WarpFigure />
    <HessianFigure />
  </>
)

export default function Jacobian() {
  return (
    <>
      <Question>A neural layer bends and stretches space in complicated ways. Near any one point, can a single small matrix describe what it does? And what does the second derivative add?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A matrix moves every point of the plane by the same rule, so straight grid lines stay straight. A nonlinear warp bends them. But zoom in far enough on any smooth warp and the bending
          disappears: a tiny square comes out as a tiny parallelogram. Locally, the warp <em>is</em> a matrix. That matrix is the <strong>Jacobian</strong>, <M>J</M>.
        </p>
        <p>
          Its two columns are easy to see. The <span className="c-a">red</span> edge of the square is a small step along <M>x</M>; the first column of <M>J</M> says where that step goes. The{' '}
          <span className="c-b">blue</span> edge is a step along <M>y</M>; the second column says where it goes. And the area of the parallelogram compared with the square is the size, ignoring the sign, of the determinant,{' '}
          <M>{'\\det J'}</M>.
        </p>
      </Section>

      <Predict
        prompt="Pick the Swirl warp and press Play. The green square gets twisted and sheared. What happens to its area?"
        answer={2}
        why="A swirl turns each ring of points by its own angle. Pieces slide past each other, but nothing is squeezed or spread out overall, so the area stays the same."
        options={['It grows', 'It shrinks', 'It stays exactly the same']}
        reveal="Compare the green area ratio with det J as you drag the square around the swirl."
      />
      <WarpFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Write the warp as <M>{'F(x, y) = (F_1(x, y),\\, F_2(x, y))'}</M>: two outputs, each depending on both inputs. Collect all four <Term t="partial">partial derivatives</Term> in a grid, one row
          per output and one column per input:
        </p>
        <MB>{'J = \\begin{pmatrix} \\ca{\\partial F_1/\\partial x} & \\cb{\\partial F_1/\\partial y} \\\\ \\ca{\\partial F_2/\\partial x} & \\cb{\\partial F_2/\\partial y} \\end{pmatrix}'}</MB>
        <p>
          Read entry <M>{'(i, j)'}</M> as “how fast output <M>i</M> changes when input <M>j</M> moves”. Column <M>j</M> is the velocity of the image point when you walk along input <M>j</M>. The
          Jacobian earns its keep through the linear approximation:
        </p>
        <MB>{'F(\\mathbf p + \\mathbf d) \\approx F(\\mathbf p) + J\\,\\mathbf d'}</MB>
        <p>
          In words: near <M>{'\\mathbf p'}</M>, moving the input by a small step <M>{'\\mathbf d'}</M> moves the output by <M>{'J\\mathbf d'}</M>. The error shrinks faster than <M>{'\\mathbf d'}</M>{' '}
          does, which is why the “bend” readout falls as you shrink the square. Areas scale by <M>{'|\\det J|'}</M>, where <M>{'\\det J = J_{11}J_{22} - J_{12}J_{21}'}</M>. A negative determinant means
          the warp also flips orientation, like a mirror.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            The Polar warp sends <M>{'(x, y)'}</M> to <M>{'(x\\cos y,\\, x\\sin y)'}</M>: <M>x</M> acts as a radius, <M>y</M> as an angle. Take the default corner <M>{'\\mathbf p = (2, 0.5)'}</M>.
          </p>
          <ol>
            <li>
              Partials: <M>{'\\partial F_1/\\partial x = \\cos y'}</M>, <M>{'\\partial F_1/\\partial y = -x\\sin y'}</M>, <M>{'\\partial F_2/\\partial x = \\sin y'}</M>,{' '}
              <M>{'\\partial F_2/\\partial y = x\\cos y'}</M>.
            </li>
            <li>
              At <M>{'(2, 0.5)'}</M>: <M>{'J = \\begin{pmatrix} 0.88 & -0.96 \\\\ 0.48 & 1.76\\end{pmatrix}'}</M>.
            </li>
            <li>
              Determinant: <M>{'x\\cos^2 y + x\\sin^2 y = x = 2'}</M>. Every small square at radius 2 doubles its area, whatever its angle.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Reset Figure 1 and compare with the live matrix. Drag the square towards x = 0.2 and det J falls to 0.2: the cells near the centre are tinted blue.</p>
        </Worked>
        <p>
          Why is the area of the parallelogram <M>{'|ad - bc|'}</M>? Call its sides <M>{'\\mathbf a = (a, c)'}</M> and <M>{'\\mathbf b = (b, d)'}</M> (the columns of <M>J</M>), with angle{' '}
          <M>{'\\theta'}</M> between them:
        </p>
        <Steps
          rows={[
            ['\\text{Area} = \\|\\mathbf a\\|\\,\\|\\mathbf b\\|\\sin\\theta', 'Base times height: the height is ‖b‖ sin θ.'],
            ['\\text{Area}^2 = \\|\\mathbf a\\|^2\\|\\mathbf b\\|^2 - \\|\\mathbf a\\|^2\\|\\mathbf b\\|^2\\cos^2\\theta', 'Square both sides and use sin²θ = 1 − cos²θ.'],
            ['= \\|\\mathbf a\\|^2\\|\\mathbf b\\|^2 - (\\mathbf a\\cdot\\mathbf b)^2', 'From the dot product lesson, a · b = ‖a‖‖b‖ cos θ.'],
            ['= (a^2 + c^2)(b^2 + d^2) - (ab + cd)^2', 'Write everything in components.'],
            ['= a^2d^2 + b^2c^2 - 2abcd = (ad - bc)^2', 'Expand; the a²b² and c²d² terms cancel. Take the square root: Area = |ad − bc|.'],
          ]}
        />
      </Section>

      <Section id="hessian" no="§4" title="The Hessian: second derivatives as a matrix">
        <p>
          Now take a single-output function, a surface <M>{'f(x, y)'}</M>. Its first derivatives form the <Term t="gradient">gradient</Term>, which says which way is uphill. Its second derivatives
          say how the uphill direction itself changes as you move: they describe the <em>bend</em>. Collect them in the Hessian:
        </p>
        <MB>{'H = \\begin{pmatrix} \\partial^2 f/\\partial x^2 & \\partial^2 f/\\partial x\\,\\partial y \\\\ \\partial^2 f/\\partial y\\,\\partial x & \\partial^2 f/\\partial y^2\\end{pmatrix}'}</MB>
        <p>
          Read <M>{'\\partial^2 f/\\partial x\\,\\partial y'}</M> as “how the slope in <M>y</M> changes when you move in <M>x</M>”. For smooth functions the two off-diagonal entries are equal, so{' '}
          <M>H</M> is symmetric. In fact <M>H</M> is the Jacobian of the gradient. With it, the best quadratic model of <M>f</M> near <M>{'\\mathbf p'}</M> is:
        </p>
        <MB>{'f(\\mathbf p + \\mathbf d) \\approx f(\\mathbf p) + \\nabla f\\cdot\\mathbf d + \\tfrac12\\,\\mathbf d^\\top H\\,\\mathbf d'}</MB>
        <p>
          In words: height now, plus slope times step, plus half the curvature times step squared. Along a unit <Term t="eigenvector">eigenvector</Term> of <M>H</M> the last term is{' '}
          <M>{'\\tfrac12\\lambda t^2'}</M>, so each eigenvalue <M>{'\\lambda'}</M> is the curvature along its axis. Both positive: a bowl. Both negative: a cap. Mixed signs: a{' '}
          <Term t="saddle">saddle</Term>.
        </p>
        <HessianFigure no="2" />
        <Worked>
          <p style={{ margin: 0 }}>
            Choose <M>{'x^2 + 3xy + y^2'}</M>. Second derivatives: <M>{'f_{xx} = 2'}</M>, <M>{'f_{yy} = 2'}</M>, <M>{'f_{xy} = 3'}</M>, so <M>{'H = \\begin{pmatrix}2 & 3\\\\ 3 & 2\\end{pmatrix}'}</M>{' '}
            everywhere. Both diagonal entries are positive, which tempts you to call it a bowl. The eigenvalues say otherwise: <M>{'\\lambda = 2 \\pm 3'}</M>, that is 5 and −1. Along{' '}
            <M>{'x = y'}</M> the function is <M>{'5t^2'}</M> (up); along <M>{'x = -y'}</M> it is <M>{'-t^2'}</M> (down). A saddle, as the figure shows. Because this <M>f</M> is itself quadratic, the
            violet model matches the true contours exactly at any radius.
          </p>
        </Worked>
        <Deeper title="Why the off-diagonal entries are equal">
          <p>
            Both mixed partials measure the same thing: the “twist” <M>{'f(x+h, y+k) - f(x+h, y) - f(x, y+k) + f(x, y)'}</M>, divided by <M>{'hk'}</M>. Group it as a change in x-slope over a
            y-step, or as a change in y-slope over an x-step; it is the same four numbers. When <M>f</M> has continuous second derivatives the two limits agree (Schwarz's theorem).
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Backprop multiplies Jacobians.</strong> Each layer has a Jacobian with respect to its input; the chain rule multiplies them. Write <M>{'\\mathbf z = A\\vx + \\mathbf b'}</M>. A sigmoid layer has Jacobian <M>{'\\operatorname{diag}\\big(\\sigma(\\mathbf z)(1-\\sigma(\\mathbf z))\\big)\\,A'}</M>, and a softplus layer has{' '}
            <M>{'\\operatorname{diag}(\\sigma(\\mathbf z))\\,A'}</M>, which is how saturated units squash gradients.
          </p>
          <p>
            <strong>Normalizing flows track determinants.</strong> A flow warps simple noise into data. Probability density changes by the factor <M>{'1/|\\det J|'}</M>, so flows are designed so that{' '}
            <M>{'\\det J'}</M> is cheap (for example triangular Jacobians, whose determinant is the product of the diagonal).
          </p>
          <p style={{ margin: 0 }}>
            <strong>The Hessian sets the learning rate.</strong> Gradient descent on a direction with curvature <M>{'\\lambda'}</M> diverges if the step size exceeds <M>{'2/\\lambda'}</M>, so the largest
            eigenvalue of the loss Hessian caps the usable learning rate. In high dimensions most stationary points of neural network losses are thought to be saddles, not minima.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Swapping rows and columns.</strong> Rows are outputs, columns are inputs. A map from <M>{'\\R^3'}</M> to <M>{'\\R^2'}</M> has a 2 × 3 Jacobian.
            </>,
            <>
              <strong>Reading the determinant's sign as size.</strong> The area factor is <M>{'|\\det J|'}</M>. A negative sign means a mirror flip, not shrinkage.
            </>,
            <>
              <strong>Classifying by the diagonal.</strong> Positive diagonal entries do not make a bowl, as <M>{'x^2 + 3xy + y^2'}</M> shows. Use the eigenvalues.
            </>,
            <>
              <strong>Calling any bowl-shaped point a minimum.</strong> The eigenvalue test decides min, max or saddle only where <M>{'\\nabla f = \\mathbf 0'}</M>. Elsewhere the surface is still sloping.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="area-factor"
          prompt={
            <>
              The linear map <M>{'F(x, y) = (2x + y,\\; x - y)'}</M> scales every area by the same factor. What is it?
            </>
          }
          answer={3}
          tol={0}
          hint="The Jacobian is [[2, 1], [1, −1]]. Compute ad − bc, then take the absolute value."
          solution={
            <>
              <M>{'\\det J = 2(-1) - 1\\cdot 1 = -3'}</M>, so areas scale by 3 (and the plane is flipped).
            </>
          }
        />
        <NumQ
          id="det-hess"
          prompt={
            <>
              For <M>{'f(x, y) = x^2 y'}</M>, compute <M>{'\\det H'}</M> at <M>{'(1, 2)'}</M>.
            </>
          }
          answer={-4}
          tol={0}
          hint="f_xx = 2y, f_xy = 2x, f_yy = 0. Evaluate at (1, 2), then ad − bc."
          solution={
            <>
              <M>{'H = \\begin{pmatrix}4 & 2\\\\ 2 & 0\\end{pmatrix}'}</M>, <M>{'\\det H = 0 - 4 = -4'}</M>. A negative determinant means the eigenvalues have opposite signs: saddle-shaped.
            </>
          }
        />
        <MCQ
          id="classify"
          prompt="At a point where ∇f = 0, the Hessian has eigenvalues 3 and 0.5. What is the point?"
          choices={[
            { t: 'A local minimum', ok: true, why: 'Both curvatures are positive, so f rises in every direction from a flat point: a bowl bottom.' },
            { t: 'A saddle, because the eigenvalues differ', why: 'A saddle needs opposite signs. Different sizes only make the bowl elongated.' },
            { t: 'A local maximum', why: 'That needs both eigenvalues negative.' },
          ]}
        />
        <MCQ
          id="det-zero"
          prompt="At some point a warp has det J = 0. What does it do to a tiny square there?"
          choices={[
            { t: 'Leaves it unchanged', why: 'Unchanged area means det J = 1 (or −1), not 0.' },
            { t: 'Flattens it, to first order', ok: true, why: 'Zero area means the columns of J are parallel (or zero). To first order, information about one direction is lost, so there is no differentiable inverse around that point.' },
            { t: 'Flips it over', why: 'A flip is a negative determinant. Zero sits exactly between flipped and unflipped.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        The Jacobian is a first-order model of a map, and the Hessian adds the second-order term. Taylor polynomials keep going: they add as many terms as we like, and the quadratic model turns
        into an algorithm, Newton's method.
      </Callout>
    </>
  )
}
