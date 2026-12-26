import { useMemo, useState } from 'react'
import { dot, norm, sub, transpose, type Mat, type Vec } from '../math/linalg'
import { condXtX, design, maxStableLR, mse, mseGrad, normalEq, residual } from '../math/normal-eq'
import { mulberry32, randn } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { contours, geoLevels, segPath } from '../ui/contour'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Arrow, Handle, Plot, fnPath, pathOf, type Scale } from '../ui/Plot'
import { MatrixView } from '../ui/viz'
import { M, MB, clean, fmt, tex } from '../ui/Tex'

const lab = (fill: string, size = 12.5, italic = false) => ({ font: `${italic ? 'italic ' : ''}600 ${size}px ${italic ? 'var(--serif)' : 'var(--sans)'}`, fill })
const vecTex = (v: number[], c: string, d = 2) => `\\begin{pmatrix} ${v.map((x) => `\\${c}{${fmt(x, d)}}`).join(' \\\\ ')} \\end{pmatrix}`
const matTex = (A: Mat, c: string, d = 1) => `\\${c}{\\begin{pmatrix} ${A.map((r) => r.map((x) => fmt(x, d)).join(' & ')).join(' \\\\ ')} \\end{pmatrix}}`
const evalPoly = (th: Vec, x: number) => th.reduce((a, c, k) => a + c * x ** k, 0)
const COLS = ['\\mathbf 1', '\\mathbf x', '\\mathbf x^2']

/* ---------- Figure 1: from points to X, XᵀX, Xᵀy and θ̂ ---------- */

const P0 = [[0.6, 1.2], [1.5, 2.6], [2.4, 2.3], [3.5, 4.1], [4.6, 4.0], [5.8, 5.6]]

export function NormalFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('normal-eq-fig1', { pts: P0, deg: 1 })
  const [hov, setHov] = useState<number | null>(null)
  const xs = st.pts.map((p) => p[0])
  const ys = st.pts.map((p) => p[1])
  const X = design(xs, st.deg)
  const { XtX, Xty, theta } = normalEq(X, ys)
  const r = theta ? residual(X, ys, theta) : null
  const names = ['1', 'x', 'x²'].slice(0, st.deg + 1)
  const label = (t: string) => <span dangerouslySetInnerHTML={{ __html: tex(t) }} />
  const arrow = <span style={{ color: 'var(--ink-3)', fontSize: 18, alignSelf: 'center' }}>→</span>
  return (
    <Figure
      no={no}
      title="Stack the data into X and y, then solve one small system"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          {theta ? (
            <div className="live" dangerouslySetInnerHTML={{ __html: tex(`${matTex(XtX, 'cb')}\\cd{\\hat\\theta} = ${vecTex(Xty, 'cb', 1)} \\;\\Rightarrow\\; \\cd{\\hat\\theta} = ${vecTex(theta, 'cd', 3)}`, true) }} />
          ) : (
            <div className="hint">XᵀX is singular (two points share an x, or there are too few points for this many features). There is no unique θ̂.</div>
          )}
          {r && (
            <Readout
              rows={[
                ['MSE at θ̂', fmt(dot(r, r) / r.length, 3)],
                ...names.map((_, k): [React.ReactNode, React.ReactNode] => [<M>{`\\text{column } ${COLS[k]}\\cdot\\ce{\\mathbf r}`}</M>, fmt(clean(dot(transpose(X)[k], r)), 4)]),
              ]}
            />
          )}
          <div className="hint">
            Drag any point. The fit changes, but every column of X stays perpendicular to the <span className="c-e">residual vector</span>: each dot product above stays at zero. Hover a
            row of X to find its point.
          </div>
        </>
      }
      foot={
        <>
          <Seg value={st.deg} label="Features" options={[{ v: 1, l: 'Line: 1, x' }, { v: 2, l: 'Parabola: 1, x, x²' }]} onChange={(deg) => set((s) => ({ ...s, deg }))} />
          <button className="btn ghost" disabled={st.pts.length <= 3} onClick={() => set((s) => ({ ...s, pts: s.pts.slice(0, -1) }))}>
            <Icon name="trash" size={13} /> Remove last point
          </button>
          <span>Click empty space to add a point (up to 9).</span>
        </>
      }
    >
      <Plot
        dom={[-0.3, 6.8, -0.5, 7]}
        aspect={1.7}
        maxH={340}
        label="Data points with the least-squares fit and residuals"
        xlabel="x"
        ylabel="y"
        onBackground={(x, y) => st.pts.length < 9 && set((s) => ({ ...s, pts: [...s.pts, [+x.toFixed(2), +y.toFixed(2)]] }))}
      >
        {(s) => (
          <>
            {theta && <path d={fnPath(s, (x) => evalPoly(theta, x))} fill="none" stroke="var(--cd)" strokeWidth={2} />}
            {theta &&
              st.pts.map((p, i) => <line key={'r' + i} x1={s.x(p[0])} x2={s.x(p[0])} y1={s.y(p[1])} y2={s.y(evalPoly(theta, p[0]))} stroke="var(--ce)" strokeWidth={1.4} />)}
            {hov !== null && st.pts[hov] && <circle cx={s.x(st.pts[hov][0])} cy={s.y(st.pts[hov][1])} r={13} fill="none" stroke="var(--ink)" strokeWidth={1.2} />}
            {st.pts.map((p, i) => (
              <Handle key={i} s={s} x={p[0]} y={p[1]} r={5.5} color="var(--cb)" label={`Data point ${i + 1}`} onMove={(x, y) => set((q) => ({ ...q, pts: q.pts.map((o, j) => (j === i ? [+x.toFixed(2), +y.toFixed(2)] : o)) }))} />
            ))}
          </>
        )}
      </Plot>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, alignItems: 'flex-end', justifyContent: 'center', marginTop: 10 }} onMouseLeave={() => setHov(null)}>
        <MatrixView A={X} color="var(--cb)" cols={names} digits={1} cell={40} label={label('\\cb{X}')} highlight={(i) => i === hov} onCell={(i) => setHov(i)} />
        <MatrixView A={ys.map((v) => [v])} color="var(--cb)" cols={['y']} digits={1} cell={40} label={label('\\cb{\\mathbf y}')} highlight={(i) => i === hov} onCell={(i) => setHov(i)} />
        {arrow}
        <MatrixView A={XtX} color="var(--cb)" digits={1} cell={52} label={label('\\cb{X^{\\top}X}')} />
        <MatrixView A={Xty.map((v) => [v])} color="var(--cb)" digits={1} cell={52} label={label('\\cb{X^{\\top}\\mathbf y}')} />
        {arrow}
        {theta && <MatrixView A={theta.map((v) => [v])} color="var(--cd)" digits={3} cell={56} label={label('\\cd{\\hat\\theta}')} />}
        {r && <MatrixView A={r.map((v) => [v])} color="var(--ce)" digits={2} cell={46} label={label('\\ce{\\mathbf r}')} highlight={(i) => i === hov} onCell={(i) => setHov(i)} />}
      </div>
    </Figure>
  )
}

/* ---------- Figure 2: the geometry in R³ ---------- */

const XG = [0, 1, 2]
const C1 = [1, 1, 1]
const C2 = XG

/** Orthographic view of R³: turn about the vertical axis by yaw, then look down at a fixed elevation. */
const viewOf = (yawDeg: number, elDeg = 24) => {
  const a = (yawDeg * Math.PI) / 180
  const e = (elDeg * Math.PI) / 180
  return (p: number[]) => {
    const xp = p[0] * Math.cos(a) - p[1] * Math.sin(a)
    const yp = p[0] * Math.sin(a) + p[1] * Math.cos(a)
    return [xp, p[2] * Math.cos(e) + yp * Math.sin(e)]
  }
}
const comb = (a: number, b: number) => C1.map((c, i) => a * c + b * C2[i])
// An orthonormal basis of the column space, used to draw a tidy patch of the plane.
const E1 = [1, 1, 1].map((v) => v / Math.sqrt(3))
const E2 = [-1, 0, 1].map((v) => v / Math.SQRT2)
const inPlane = (a: number, b: number) => E1.map((v, i) => a * v + b * E2[i])

export function GeometryFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('normal-eq-fig2', { y: [1, 3, 2], th: [0.6, 1.1], yaw: 35 })
  const X = design(XG, 1)
  const best = normalEq(X, st.y).theta ?? [0, 0]
  const th = useGlide(st.th, 0.15)
  const P = viewOf(st.yaw)
  const p = comb(th[0], th[1]) // the candidate Xθ
  const yh = comb(best[0], best[1]) // the projection Xθ̂
  const r = sub(st.y, p)
  const rh = sub(st.y, yh)
  const at = Math.hypot(th[0] - best[0], th[1] - best[1]) < 0.02
  const [ah, bh, ap, bp] = [dot(yh, E1), dot(yh, E2), dot(p, E1), dot(p, E2)]
  const [a0, a1] = [Math.min(-0.3, ah - 0.6, ap - 0.4), Math.max(4, ah + 0.6, ap + 0.4)]
  const [b0, b1] = [Math.min(-1.3, bh - 0.5, bp - 0.4), Math.max(1.3, bh + 0.5, bp + 0.4)]
  const nr = norm(rh)
  const rU = nr > 1e-6 ? rh.map((v) => v / nr) : [0, 0, 0]
  const cU = C1.map((v) => v / Math.sqrt(3))
  const q = 0.25
  const L = (s: Scale, pts: number[][]) => pathOf(s, pts.map(P))
  return (
    <Figure
      no={no}
      title="The same fit in two pictures: three points in the plane, or one vector y in 3D"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\ce{\\mathbf r} = \\cb{\\mathbf y} - X\\ca{\\theta} = ${vecTex(r, 'ce')}`, true) }} />
          <Slider label="\theta_0\ \text{(intercept)}" value={st.th[0]} min={-1} max={4} step={0.01} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, th: [v, s.th[1]] }))} />
          <Slider label="\theta_1\ \text{(slope)}" value={st.th[1]} min={-1.5} max={2.5} step={0.01} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, th: [s.th[0], v] }))} />
          <Readout
            rows={[
              [<>Residuals added up <M>{'\\cb{\\mathbf 1}\\cdot\\ce{\\mathbf r}'}</M></>, fmt(clean(dot(C1, r)), 3)],
              [<>Residuals weighted by x <M>{'\\cb{\\mathbf x}\\cdot\\ce{\\mathbf r}'}</M></>, fmt(clean(dot(C2, r)), 3)],
              [<>Squared error <M>{'\\|\\ce{\\mathbf r}\\|^2'}</M></>, fmt(dot(r, r), 3)],
              [<Key c="cd" name="Smallest possible error">{'\\|\\mathbf y - X\\hat\\theta\\|^2'}</Key>, fmt(dot(rh, rh), 3)],
            ]}
          />
          <button className="btn" onClick={() => set((s) => ({ ...s, th: best.map((v) => +v.toFixed(4)) }))}>
            <Icon name="target" size={13} /> Snap to least squares
          </button>
          <div className="hint">
            {at ? (
              <>
                <span className="badge ok">Perpendicular</span> Both dot products are zero: <span className="c-e">r</span> stands at a right angle to the plane, and its length is the
                smallest possible.
              </>
            ) : (
              'Nudge θ to make the violet residual as short as you can. Watch both dot products: they reach zero at the same moment.'
            )}
          </div>
        </>
      }
      foot={
        <div style={{ width: 230 }}>
          <Slider label="\text{Turn the 3D view}" value={st.yaw} min={-30} max={110} step={1} digits={0} onChange={(yaw) => set((s) => ({ ...s, yaw }))} />
        </div>
      }
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12 }}>
        <div style={{ flex: '3 1 300px', minWidth: 0 }}>
          <Plot dom={[-3.6, 3.6, -1.4, 5.6]} equal maxH={400} axes={false} grid={false} label="The vector y, the plane of all predictions Xθ, and the residual">
            {(s) => (
              <>
                {[0, 1, 2].map((k) => {
                  const e = [0, 0, 0]
                  e[k] = 3.6
                  const tip = P(e)
                  return (
                    <g key={k}>
                      <path d={L(s, [[0, 0, 0], e])} stroke="var(--ink-4)" strokeWidth={1} />
                      <text x={s.x(tip[0])} y={s.y(tip[1]) - 6} textAnchor={tip[0] > 0.5 ? 'end' : tip[0] < -0.5 ? 'start' : 'middle'} style={lab('var(--ink-3)', 11)}>
                        point {k + 1}
                      </text>
                    </g>
                  )
                })}
                <path d={L(s, [inPlane(a0, b0), inPlane(a1, b0), inPlane(a1, b1), inPlane(a0, b1)]) + 'Z'} fill="color-mix(in oklab, var(--cb) 9%, transparent)" stroke="var(--cb)" strokeOpacity={0.35} />
                {[0.25, 0.5, 0.75].map((f) => (
                  <g key={f}>
                    <path d={L(s, [inPlane(a0 + f * (a1 - a0), b0), inPlane(a0 + f * (a1 - a0), b1)])} stroke="var(--cb)" strokeOpacity={0.15} />
                    <path d={L(s, [inPlane(a0, b0 + f * (b1 - b0)), inPlane(a1, b0 + f * (b1 - b0))])} stroke="var(--cb)" strokeOpacity={0.15} />
                  </g>
                ))}
                <text x={s.x(P(inPlane(a1, b0))[0]) + 4} y={s.y(P(inPlane(a1, b0))[1]) + 14} style={lab('var(--cb)', 11)}>
                  all predictions Xθ
                </text>
                <Arrow s={s} from={[0, 0]} to={P(C1)} color="var(--cb)" width={1.4} head={7} />
                <Arrow s={s} from={[0, 0]} to={P(C2)} color="var(--cb)" width={1.4} head={7} />
                <text x={s.x(P(C1)[0]) + 6} y={s.y(P(C1)[1]) + 12} style={lab('var(--cb)', 13, true)}>
                  1
                </text>
                <text x={s.x(P(C2)[0]) - 12} y={s.y(P(C2)[1]) + 4} style={lab('var(--cb)', 13, true)}>
                  x
                </text>
                {nr > 0.05 && (
                  <path
                    d={L(s, [yh.map((v, i) => v + q * rU[i]), yh.map((v, i) => v + q * rU[i] + q * cU[i]), yh.map((v, i) => v + q * cU[i])])}
                    fill="none"
                    stroke="var(--cd)"
                    strokeWidth={1.1}
                  />
                )}
                <path d={L(s, [st.y, yh])} stroke="var(--cd)" strokeDasharray="4 4" strokeWidth={1.2} />
                <Arrow s={s} from={[0, 0]} to={P(st.y)} color="var(--cb)" width={2.4} />
                <text x={s.x(P(st.y)[0]) - 8} y={s.y(P(st.y)[1]) - 8} textAnchor="end" style={lab('var(--cb)', 15, true)}>
                  y
                </text>
                <path d={L(s, [p, st.y])} stroke="var(--ce)" strokeWidth={2} />
                <circle cx={s.x(P(yh)[0])} cy={s.y(P(yh)[1])} r={4.5} fill="var(--cd)" />
                <text x={s.x(P(yh)[0]) + 8} y={s.y(P(yh)[1]) + 16} style={lab('var(--cd)', 13, true)}>
                  Xθ̂
                </text>
                <circle cx={s.x(P(p)[0])} cy={s.y(P(p)[1])} r={5} fill="var(--ca)" stroke="var(--sheet)" strokeWidth={1.5} />
                {!at && (
                  <text x={s.x(P(p)[0]) - 8} y={s.y(P(p)[1]) + 16} textAnchor="end" style={lab('var(--ca)', 13, true)}>
                    Xθ
                  </text>
                )}
              </>
            )}
          </Plot>
        </div>
        <div style={{ flex: '2 1 200px', minWidth: 0 }}>
          <Plot dom={[-0.5, 2.5, -1, 5]} aspect={0.85} maxH={400} label="The three data points with your line and the least-squares line" xlabel="x" ylabel="y">
            {(s) => (
              <>
                <path d={fnPath(s, (x) => best[0] + best[1] * x)} fill="none" stroke="var(--cd)" strokeDasharray="5 4" strokeWidth={1.4} />
                <path d={fnPath(s, (x) => th[0] + th[1] * x)} fill="none" stroke="var(--ca)" strokeWidth={2} />
                {XG.map((x, i) => (
                  <g key={i}>
                    <line x1={s.x(x)} x2={s.x(x)} y1={s.y(st.y[i])} y2={s.y(p[i])} stroke="var(--ce)" strokeWidth={2} />
                    <text x={s.x(x) + 8} y={s.y((st.y[i] + p[i]) / 2) + 4} style={lab('var(--ce)', 11.5, true)}>
                      r{i + 1}
                    </text>
                  </g>
                ))}
                {XG.map((x, i) => (
                  <Handle key={i} s={s} x={x} y={st.y[i]} r={5.5} color="var(--cb)" label={`Data point ${i + 1} (drag up or down)`} onMove={(_, yv) => set((z) => ({ ...z, y: z.y.map((o, j) => (j === i ? +yv.toFixed(2) : o)) }))} />
                ))}
              </>
            )}
          </Plot>
        </div>
      </div>
    </Figure>
  )
}

/* ---------- Figure 3: gradient descent walks to the same θ̂ ---------- */

const XR = [1, 1.5, 2, 2.5, 3, 3.5, 4]
const YR = (() => {
  const r = mulberry32(11)
  return XR.map((x) => +(1 + 0.6 * x + 0.3 * randn(r)).toFixed(2))
})()

export function GDFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('normal-eq-fig3', { centred: false, lr: 0.1, off: [-2.3, 1.3] })
  const xs = st.centred ? XR.map((x) => x - 2.5) : XR
  const X = design(xs, 1)
  const best = normalEq(X, YR).theta!
  const start = [best[0] + st.off[0], best[1] + st.off[1]]
  const [path, setPath] = useState<Vec[]>([start])
  const [playing, setPlaying] = useState(false)
  const restart = (s0: Vec = start) => (setPlaying(false), setPath([s0]))
  const cur = path[path.length - 1]
  const dist = Math.hypot(cur[0] - best[0], cur[1] - best[1])
  const bad = !cur.every((v) => isFinite(v) && Math.abs(v) < 1e3)
  const done = dist < 1e-3
  const step = () =>
    setPath((pp) => {
      const c = pp[pp.length - 1]
      if (!c.every((v) => isFinite(v) && Math.abs(v) < 1e3) || Math.hypot(c[0] - best[0], c[1] - best[1]) < 1e-3 || pp.length > 3000) {
        setPlaying(false)
        return pp
      }
      const g = mseGrad(X, YR, c)
      return [...pp, [c[0] - st.lr * g[0], c[1] - st.lr * g[1]]]
    })
  useLoop(step, playing, 40)
  const dom: [number, number, number, number] = [best[0] - 3, best[0] + 3, best[1] - 2, best[1] + 2]
  const { iso, lo, hi } = useMemo(() => {
    const f = (a: number, b: number) => mse(X, YR, [a, b])
    const lo = f(best[0], best[1])
    const hi = Math.max(f(dom[0], dom[2]), f(dom[1], dom[3]), f(dom[0], dom[3]), f(dom[1], dom[2]))
    return { iso: contours(f, dom, geoLevels(lo, hi, 14), 60), lo, hi }
  }, [st.centred]) // eslint-disable-line react-hooks/exhaustive-deps
  const lrMax = maxStableLR(X)
  const g = mseGrad(X, YR, cur)
  return (
    <Figure
      no={no}
      title="Gradient descent walks to the point the normal equation jumps to"
      actions={
        <Seg
          value={st.centred ? 'c' : 'r'}
          label="x values"
          options={[{ v: 'r', l: 'Raw x (1 to 4)' }, { v: 'c', l: 'Centred x' }]}
          onChange={(v) => {
            const centred = v === 'c'
            set((s) => ({ ...s, centred }))
            const b = normalEq(design(centred ? XR.map((x) => x - 2.5) : XR, 1), YR).theta!
            restart([b[0] + st.off[0], b[1] + st.off[1]])
          }}
        />
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\cc{\\nabla L} = -\\tfrac{2}{n}X^{\\top}(\\mathbf y - X\\theta_k) = ${vecTex(bad ? [NaN, NaN] : g, 'cc')}`, true) }} />
          <Slider label="\eta\ \text{(learning rate)}" value={st.lr} min={0.005} max={1.2} log digits={3} color="var(--ca)" onChange={(lr) => (set((s) => ({ ...s, lr })), restart())} />
          <Readout
            rows={[
              [<Key c="cc" name="Current parameters">{'\\theta_k'}</Key>, bad ? '∞' : `(${fmt(cur[0], 3)}, ${fmt(cur[1], 3)})`],
              [<Key c="cd">{'\\hat\\theta\\ \\text{(normal eq.)}'}</Key>, `(${fmt(best[0], 3)}, ${fmt(best[1], 3)})`],
              [<>Distance to the answer <M>{'\\|\\theta_k - \\hat\\theta\\|'}</M></>, bad ? '∞' : fmt(dist, 4)],
              [<>Condition number <M>{'\\kappa(X^{\\top}X)'}</M></>, fmt(condXtX(X), 1)],
              ['Largest stable η', fmt(lrMax, 3)],
            ]}
          />
          <div className="hint">
            {bad
              ? `Diverged: η is above ${fmt(lrMax, 3)}, so each step overshoots the steep direction by more than it corrects.`
              : done
                ? `Converged after ${path.length - 1} steps to the same θ̂ the normal equation found in one solve.`
                : st.centred
                  ? 'Centred x: the bowl is round, so the gradient points straight at θ̂.'
                  : 'Raw x: intercept and slope are tangled (shifting one can be undone by the other), so the bowl is a long thin valley and GD zigzags.'}
          </div>
        </>
      }
      foot={
        <PlayBar
          playing={playing}
          onPlay={(p) => (done || bad ? (restart(), setPlaying(p)) : setPlaying(p))}
          onStep={step}
          onReset={() => (reset(), restart(normalEq(design(XR, 1), YR).theta!.map((b, i) => b + [-2.3, 1.3][i])))}
          counter={bad ? <span className="badge warn">Diverged</span> : done ? <span className="badge ok">Converged</span> : `step ${path.length - 1}`}
        />
      }
    >
      <Plot dom={dom} equal maxH={420} label="Contours of the mean squared error over intercept and slope, with the gradient descent path" xlabel="θ₀ (intercept)" ylabel="θ₁ (slope)" heat={{ key: String(st.centred), f: (a, b) => Math.log1p(mse(X, YR, [a, b]) - lo) / Math.log1p(hi - lo), colors: ['--paper', '--cb'], alpha: 0.24 }}>
        {(s) => (
          <>
            {iso.map((c, i) => (
              <path key={i} d={segPath(s, c.segs)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.38} strokeWidth={0.9} />
            ))}
            <path d={pathOf(s, path)} fill="none" stroke="var(--cc)" strokeWidth={1.6} strokeLinejoin="round" />
            {path.length < 160 && path.map((q, i) => <circle key={i} cx={s.x(q[0])} cy={s.y(q[1])} r={2.2} fill="var(--cc)" />)}
            <circle cx={s.x(best[0])} cy={s.y(best[1])} r={5.5} fill="var(--cd)" stroke="var(--sheet)" strokeWidth={1.5} />
            <text x={s.x(best[0]) + 9} y={s.y(best[1]) - 8} style={lab('var(--cd)', 12.5)}>
              θ̂ from XᵀXθ̂ = Xᵀy
            </text>
            <Handle
              s={s}
              x={start[0]}
              y={start[1]}
              shape="diamond"
              color="var(--ink)"
              r={6}
              label="Starting parameters"
              onMove={(a, b) => {
                const off = [+(a - best[0]).toFixed(2), +(b - best[1]).toFixed(2)]
                set((z) => ({ ...z, off }))
                restart([best[0] + off[0], best[1] + off[1]])
              }}
            />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <NormalFigure />
    <GeometryFigure />
    <GDFigure />
  </>
)

export default function NormalEq() {
  return (
    <>
      <Question>Gradient descent creeps toward the best line one step at a time. For least squares, can we jump straight to the answer, and what does that answer look like?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Put the data in a table. Each row is one example; each column is one feature (a constant 1 for the intercept, then x, maybe x²). That table is the design matrix{' '}
          <M>{'\\cb{X}'}</M>, and the targets form a column <M>{'\\cb{\\mathbf y}'}</M>. A parameter vector <M>{'\\theta'}</M> predicts all targets at once: <M>{'X\\theta'}</M>.
        </p>
        <p>
          The best <M>{'\\theta'}</M> leaves a <Term t="residual">residual</Term> vector <M>{'\\ce{\\mathbf r} = \\mathbf y - X\\theta'}</M> (target minus prediction, the opposite sign to the linear regression lesson) that no feature can shrink any further. That
          happens exactly when <M>{'\\ce{\\mathbf r}'}</M> is <Term t="orthogonal">orthogonal</Term> to every column of <M>X</M>: if it leaned along a column at all, adding a bit more of that
          column would shorten it. This one condition gives a formula for the answer.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            At the least-squares line, what is the dot product of the residual vector <M>{'\\ce{\\mathbf r}'}</M> with the column of x-values?
          </>
        }
        answer={1}
        why="If the misses still lined up with the x-values in any way, tilting the line would reduce the error. At the best line no such improvement is left, so the dot product is zero whatever the data."
        options={['Positive', 'Exactly zero', 'It depends on the data']}
        reveal="Drag the points around wildly. The 'column · r' readouts never leave zero."
      />
      <NormalFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          With <M>n</M> examples and <M>p</M> features, <M>{'\\cb{X}'}</M> is <M>{'n \\times p'}</M>, <M>{'\\cb{\\mathbf y}'}</M> has <M>n</M> entries and <M>{'\\theta'}</M> has{' '}
          <M>p</M>. The loss is the mean squared error:
        </p>
        <MB>{'L(\\theta) = \\frac{1}{n}\\,\\|\\cb{\\mathbf y} - \\cb{X}\\theta\\|^2 = \\frac1n\\sum_{i=1}^{n}\\big(y_i - \\mathbf x_i\\cdot\\theta\\big)^2'}</MB>
        <p>
          Here <M>{'\\mathbf x_i'}</M> is row <M>i</M> of <M>X</M>, so each term is one squared residual. Setting the residual orthogonal to every column (derived in §4) gives the{' '}
          <b>normal equation</b>:
        </p>
        <MB>{'\\cb{X^{\\top}X}\\,\\cd{\\hat\\theta} = \\cb{X^{\\top}\\mathbf y} \\qquad\\Longrightarrow\\qquad \\cd{\\hat\\theta} = (\\cb{X^{\\top}X})^{-1}\\cb{X^{\\top}\\mathbf y}'}</MB>
        <p>
          Read it as: a small <M>{'p \\times p'}</M> system, whatever the number of data points. <M>{'X^{\\top}X'}</M> holds the dot products of the columns with each other; for a line its
          entries are <M>n</M>, <M>{'\\sum x_i'}</M> and <M>{'\\sum x_i^2'}</M>. <M>{'X^{\\top}\\mathbf y'}</M> holds each column dotted with the targets: <M>{'\\sum y_i'}</M> and{' '}
          <M>{'\\sum x_iy_i'}</M>. The hat on <M>{'\\hat\\theta'}</M> marks "the best-fitting value".
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Fit a line to the points <M>(0, 1)</M>, <M>(1, 3)</M>, <M>(2, 2)</M>, the default of Figure 2.
          </p>
          <ol>
            <li>
              <M>{'X = \\begin{pmatrix} 1 & 0 \\\\ 1 & 1 \\\\ 1 & 2 \\end{pmatrix}'}</M>, <M>{'\\mathbf y = (1, 3, 2)'}</M>.
            </li>
            <li>
              <M>{'X^{\\top}X = \\begin{pmatrix} 3 & 3 \\\\ 3 & 5 \\end{pmatrix}'}</M> (n = 3, Σx = 3, Σx² = 5) and <M>{'X^{\\top}\\mathbf y = (6, 7)'}</M> (Σy = 6, Σxy = 0 + 3 + 4 = 7).
            </li>
            <li>
              Solve <M>{'3\\theta_0 + 3\\theta_1 = 6'}</M>, <M>{'3\\theta_0 + 5\\theta_1 = 7'}</M>. Subtracting gives <M>{'2\\theta_1 = 1'}</M>, so <M>{'\\theta_1 = 0.5'}</M> and{' '}
              <M>{'\\theta_0 = 1.5'}</M>.
            </li>
            <li>
              Predictions <M>{'X\\hat\\theta = (1.5, 2, 2.5)'}</M>; residual <M>{'\\mathbf r = (-0.5, 1, -0.5)'}</M>. Check: <M>{'\\mathbf 1\\cdot\\mathbf r = 0'}</M> and{' '}
              <M>{'\\mathbf x\\cdot\\mathbf r = 0 + 1 - 1 = 0'}</M>. Squared length <M>{'\\|\\mathbf r\\|^2 = 1.5'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>In Figure 2, press "Snap to least squares": the sliders land on 1.50 and 0.50, and ‖r‖² reads 1.500.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Two routes to the same equation">
        <p>
          <b>Route 1, geometry.</b> The best residual is perpendicular to every column of <M>X</M>. Stacking "column <M>j</M> dotted with <M>{'\\mathbf r'}</M> is zero" for all <M>j</M> is
          one matrix equation:
        </p>
        <Steps
          rows={[
            ['X^{\\top}\\mathbf r = \\mathbf 0', 'Row j of Xᵀ is column j of X, so entry j of Xᵀr is (column j)·r.'],
            ['X^{\\top}(\\mathbf y - X\\hat\\theta) = \\mathbf 0', 'Substitute r = y − Xθ̂.'],
            ['X^{\\top}X\\,\\hat\\theta = X^{\\top}\\mathbf y', 'Distribute Xᵀ and move one term across. This is the normal equation. (“Normal” can mean perpendicular, which is a good way to remember it.)'],
          ]}
        />
        <p>
          <b>Route 2, calculus.</b> The minimum of a smooth bowl is where the <Term t="gradient">gradient</Term> vanishes:
        </p>
        <Steps
          rows={[
            ['L(\\theta) = \\tfrac1n(\\mathbf y - X\\theta)^{\\top}(\\mathbf y - X\\theta)', 'Squared length written as a dot product with itself.'],
            ['= \\tfrac1n\\big(\\mathbf y^{\\top}\\mathbf y - 2\\theta^{\\top}X^{\\top}\\mathbf y + \\theta^{\\top}X^{\\top}X\\theta\\big)', 'Expand like (a − b)². The two cross terms are equal numbers, so they combine.'],
            ['\\nabla L = \\tfrac1n\\big(-2X^{\\top}\\mathbf y + 2X^{\\top}X\\theta\\big)', 'Differentiate term by term: θᵀc gives c, and θᵀAθ gives 2Aθ for symmetric A.'],
            ['\\nabla L = \\mathbf 0 \\iff X^{\\top}X\\theta = X^{\\top}\\mathbf y', 'Set the gradient to zero and divide by 2/n.'],
          ]}
        />
        <Deeper title="When XᵀX cannot be inverted">
          <p>
            If two columns are copies of each other (or more generally one column is a combination of others), or there are fewer points than features, <M>{'X^{\\top}X'}</M> is singular:
            infinitely many <M>{'\\theta'}</M> fit equally well. Ridge regression adds a positive number <M>{'\\lambda'}</M> to every diagonal entry (written <M>{'\\lambda I'}</M>, with <M>I</M> the identity matrix), which always makes it invertible,{' '}
            <M>{'\\hat\\theta = (X^{\\top}X + \\lambda I)^{-1}X^{\\top}\\mathbf y'}</M>, which picks the smallest-norm-ish answer. The SVD-based pseudo-inverse picks exactly the smallest one.
          </p>
        </Deeper>
      </Section>

      <Section id="geometry" no="§5" title="Least squares is a projection">
        <p>
          Here is the change of viewpoint that makes this click. With three data points, <M>{'\\cb{\\mathbf y}'}</M> is one arrow in 3D: its first coordinate is the first point's y-value,
          and so on. Every possible prediction <M>{'X\\theta = \\theta_0\\mathbf 1 + \\theta_1\\mathbf x'}</M> is a combination of the two column arrows, so all predictions together form a
          flat plane through the origin (the column space of <M>X</M>).
        </p>
        <p>
          Usually <M>{'\\cb{\\mathbf y}'}</M> sticks out of that plane: no line passes through all three points. The closest point of the plane is the foot of the perpendicular from{' '}
          <M>{'\\cb{\\mathbf y}'}</M>, which is <M>{'\\cd{X\\hat\\theta}'}</M>. Least squares is the <Term t="projection">projection</Term> from the vectors lesson, one dimension up.
        </p>
        <GeometryFigure no="2" />
        <p>
          Drag a data point in the right panel and watch <M>{'\\cb{\\mathbf y}'}</M> move in the left one. The three violet gaps <M>{'r_1, r_2, r_3'}</M> on the right are exactly the three
          coordinates of the single violet segment on the left, which is why minimising the sum of squared gaps means minimising the length of one vector.
        </p>
      </Section>

      <Section id="gd" no="§6" title="Normal equation versus gradient descent">
        <p>
          The normal equation is one linear solve. Gradient descent takes many cheap steps <M>{'\\theta_{k+1} = \\theta_k - \\ca{\\eta}\\,\\cc{\\nabla L(\\theta_k)}'}</M> down the same
          bowl. If the learning rate <M>{'\\ca{\\eta}'}</M> (the step size) is small enough, they arrive at the same place: the bottom is where the gradient is zero, which is the normal equation.
        </p>
        <GDFigure no="3" />
        <p>
          With raw x the valley is about 66 times steeper across than along (the condition number of <M>{'X^{\\top}X'}</M>), and gradient descent spends hundreds of steps creeping along
          it. Centring x untangles intercept from slope, the bowl turns round, and it takes a few dozen. The normal equation does not care: it solves either version in one go.
        </p>
        <p>
          So why ever use gradient descent? Solving costs roughly <M>{'np^2 + p^3'}</M> operations, which explodes when there are millions of features, and the normal equation only exists
          for linear least squares. Logistic regression and neural networks have no closed form at all.
        </p>
      </Section>

      <Section id="ml" no="§7" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Every linear regression library.</strong> scikit-learn's <code>LinearRegression</code> and NumPy's <code>lstsq</code> solve this problem directly, using a QR or SVD
            factorization of <M>X</M> rather than forming <M>{'X^{\\top}X'}</M>, for numerical safety.
          </p>
          <p>
            <strong>Features make it flexible.</strong> The model is linear in <M>{'\\theta'}</M>, not in x. Polynomial, spline or random-Fourier features all feed the same normal equation;
            the last layer of a trained network is often refit this way.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Ridge and kernels.</strong> Ridge regression is the normal equation plus <M>{'\\lambda I'}</M>. Kernel ridge regression and Gaussian processes solve the same kind of
            system in a feature space you never write down.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§8" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Forgetting the column of ones.</strong> Without it the fitted line is forced through the origin. The intercept is just the weight on a constant feature.
            </>,
            <>
              <strong>Computing the inverse explicitly.</strong> <M>{'(X^{\\top}X)^{-1}'}</M> is notation. In code, solve the system (or use <code>lstsq</code>); inverting is slower and less
              accurate.
            </>,
            <>
              <strong>Feeding duplicate or collinear features.</strong> Two columns that carry the same information make <M>{'X^{\\top}X'}</M> singular or nearly so, and{' '}
              <M>{'\\hat\\theta'}</M> becomes huge and unstable.
            </>,
            <>
              <strong>Thinking the residuals should be zero.</strong> With more points than features they almost never are. Orthogonal to the columns is the goal, not zero.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§9" title="Check your understanding">
        <NumQ
          id="ne-xtx"
          prompt={
            <>
              For x-values 1, 2, 3 and features [1, x], what is the bottom-right entry of <M>{'X^{\\top}X'}</M>?
            </>
          }
          answer={14}
          tol={0}
          hint="The bottom-right entry is the x column dotted with itself."
          solution={<M>{'1^2 + 2^2 + 3^2 = 14'}</M>}
        />
        <NumQ
          id="ne-slope"
          prompt="Fit a line to (0, 0), (1, 2), (2, 2) with the normal equation. What is the slope θ₁?"
          answer={1}
          tol={0.001}
          hint="X is the same as in the worked example, so XᵀX = [[3, 3], [3, 5]]. Now Xᵀy = (Σy, Σxy) = (4, 6)."
          solution={
            <>
              <M>{'3\\theta_0 + 3\\theta_1 = 4'}</M> and <M>{'3\\theta_0 + 5\\theta_1 = 6'}</M>; subtracting gives <M>{'2\\theta_1 = 2'}</M>, so <M>{'\\theta_1 = 1'}</M> and{' '}
              <M>{'\\theta_0 = 1/3'}</M>.
            </>
          }
        />
        <MCQ
          id="ne-sum"
          prompt="After a least-squares fit that includes an intercept, what is the sum of the residuals?"
          choices={[
            { t: 'Exactly zero', ok: true, why: 'The intercept column is all ones, and the residual is orthogonal to it: 1·r = r₁ + … + rₙ = 0. Over- and under-predictions balance.' },
            { t: 'The MSE times n', why: 'That is the sum of squared residuals. The plain sum lets positive and negative residuals cancel.' },
            { t: 'It depends on how noisy the data are', why: 'Noise changes the individual residuals, but orthogonality to the ones column forces their sum to zero every time.' },
          ]}
        />
        <MCQ
          id="ne-dup"
          prompt="You accidentally include the same feature twice (two identical columns in X). What happens to the normal equation?"
          choices={[
            { t: 'Nothing; the duplicate is ignored', why: 'Nothing in the formula ignores duplicates. Both columns get their own entries in XᵀX.' },
            { t: 'Infinitely many θ fit equally well', ok: true, why: 'Any split of the weight between the twin columns gives the same predictions. Ridge regularization or dropping a column fixes it.' },
            { t: 'The fit gets twice as good', why: 'The column space does not change, so the projection and the residual are identical.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        The raw-x valley in Figure 3 was a mild case of a serious problem. When <M>{'X^{\\top}X'}</M> is badly conditioned, tiny changes in the data can swing the solution wildly. The lesson on conditioning
        measures that sensitivity with a single number.
      </Callout>
    </>
  )
}
