import { useId, useMemo, useState } from 'react'
import { FNS, SURFS, chordAt, chordGap, classify, etaFor, gdPath, gdSteps, momentumSteps, newtonCritical, type Kind, type Rule } from '../math/convexity'
import { usePersistent } from '../lib/store'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { contours, geoLevels, segPath } from '../ui/contour'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, fnPath, pathOf, type Dom, type Scale } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const lab = { font: '500 11.5px var(--sans)', paintOrder: 'stroke', stroke: 'var(--paper)', strokeWidth: 3 } as const
const sgnColor = (l: number) => (Math.abs(l) < 1e-3 ? 'var(--ink-3)' : l > 0 ? 'var(--cd)' : 'var(--ce)')

/* ---------- Figure 1: the chord test ---------- */
export function ChordFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('convexity-chord', { fn: 'wells', a: -1.5, b: 1.4, t: 0.5, bands: true })
  const F = FNS.find((q) => q.id === st.fn)!
  const { x: xt, chord } = chordAt(F.f, st.a, st.b, st.t)
  const fx = F.f(xt)
  const ok = fx <= chord + 1e-9
  const gap = chordGap(F.f, st.a, st.b)
  const passes = gap.maxGap <= 1e-9
  const bands = useMemo(() => {
    const out: number[][] = []
    const n = 300
    let open: number | null = null
    for (let i = 0; i <= n; i++) {
      const x = F.dom[0] + ((F.dom[1] - F.dom[0]) * i) / n
      const neg = F.d2(x) < -1e-9
      if (neg && open === null) open = x
      if ((!neg || i === n) && open !== null) (out.push([open, x]), (open = null))
    }
    return out
  }, [F])
  const lo = Math.min(st.a, st.b)
  const hi = Math.max(st.a, st.b)
  const fills = (s: Scale) => {
    let good = ''
    let bad = ''
    const n = 120
    for (let i = 0; i < n; i++) {
      const x0 = lo + ((hi - lo) * i) / n
      const x1 = lo + ((hi - lo) * (i + 1)) / n
      const c = (x: number) => F.f(st.a) + ((F.f(st.b) - F.f(st.a)) * (x - st.a)) / (st.b - st.a || 1)
      const q = `M${s.x(x0)} ${s.y(F.f(x0))}L${s.x(x1)} ${s.y(F.f(x1))}L${s.x(x1)} ${s.y(c(x1))}L${s.x(x0)} ${s.y(c(x0))}Z`
      if (F.f((x0 + x1) / 2) > c((x0 + x1) / 2)) bad += q
      else good += q
    }
    return { good, bad }
  }
  return (
    <Figure
      no={no}
      title="The chord test"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`f(\\ca{x_t}) = ${fmt(fx)} \\;${ok ? '\\le' : '>'}\\; (1-t)f(\\ca a) + t\\,f(\\ca b) = ${fmt(chord)}`, true) }} />
          <Slider label="t\ \text{(along the chord)}" value={st.t} min={0} max={1} digits={2} color="var(--ca)" onChange={(t) => set((s) => ({ ...s, t }))} />
          <Readout
            rows={[
              [<>Chord endpoints <M>{'\\ca a,\\ \\ca b'}</M></>, `${fmt(st.a)}, ${fmt(st.b)}`],
              [<>Point between them <M>{'\\ca{x_t} = (1-t)a + tb'}</M></>, fmt(xt)],
              [<>Graph height at <M>{'x_t'}</M></>, fmt(fx, 3)],
              [<>Chord height at <M>{'x_t'}</M></>, fmt(chord, 3)],
            ]}
          />
          <div>
            <span className={'badge ' + (passes ? 'ok' : 'warn')}>{passes ? 'This chord stays on or above the graph' : 'This chord dips below the graph'}</span>
          </div>
          <div className="hint">
            {passes
              ? F.convex
                ? `Every chord of ${F.label.toLowerCase()} passes. Try to break it: you cannot.`
                : 'This chord passes, but convexity needs every chord to pass. Stretch it across a violet band.'
              : `At x = ${fmt(gap.at)} the graph is ${fmt(gap.maxGap, 3)} above the chord. One failing chord proves the function is not convex.`}
          </div>
        </>
      }
      foot={
        <>
          <Seg value={st.fn} label="Function" options={FNS.map((q) => ({ v: q.id, l: q.label }))} onChange={(fn) => { const G = FNS.find((q) => q.id === fn)!; set((s) => ({ ...s, fn, a: G.a, b: G.b })) }} />
          <Toggle checked={st.bands} onChange={(bands) => set((s) => ({ ...s, bands }))}>
            Show where <M>{"f''(x) < 0"}</M>
          </Toggle>
        </>
      }
    >
      <Plot dom={F.dom} aspect={1.5} maxH={420} label="Graph of f with a chord between two draggable points" xlabel="x" ylabel="f(x)">
        {(s) => {
          const { good, bad } = fills(s)
          return (
            <>
              {st.bands &&
                bands.map(([u, v], i) => (
                  <g key={i}>
                    <rect x={s.x(u)} y={s.y(F.dom[3])} width={s.x(v) - s.x(u)} height={s.y(F.dom[2]) - s.y(F.dom[3])} fill="color-mix(in oklab, var(--ce) 9%, transparent)" />
                    <text x={(s.x(u) + s.x(v)) / 2} y={s.y(F.dom[3]) + 16} textAnchor="middle" style={{ ...lab, fill: 'var(--ce)' }}>
                      f″ &lt; 0
                    </text>
                  </g>
                ))}
              <path d={good} fill="color-mix(in oklab, var(--cd) 20%, transparent)" />
              <path d={bad} fill="color-mix(in oklab, var(--neg) 38%, transparent)" />
              <path d={fnPath(s, F.f)} fill="none" stroke="var(--ink)" strokeWidth={1.8} />
              <line x1={s.x(st.a)} y1={s.y(F.f(st.a))} x2={s.x(st.b)} y2={s.y(F.f(st.b))} stroke="var(--ink-2)" strokeWidth={1.4} />
              <line x1={s.x(xt)} y1={s.y(fx)} x2={s.x(xt)} y2={s.y(chord)} stroke={ok ? 'var(--cd)' : 'var(--neg)'} strokeWidth={2.2} />
              <circle cx={s.x(xt)} cy={s.y(chord)} r={3.5} fill="var(--ink-2)" />
              <circle cx={s.x(xt)} cy={s.y(fx)} r={3.5} fill="var(--ink)" />
              <text x={s.x(xt) + 7} y={(s.y(fx) + s.y(chord)) / 2 + 4} style={{ ...lab, fill: ok ? 'var(--cd)' : 'var(--neg)' }}>
                {ok ? 'chord above' : 'chord below'}
              </text>
              <Handle s={s} x={st.a} y={F.f(st.a)} label="Chord end a" onMove={(x) => set((q) => ({ ...q, a: +x.toFixed(2) }))} />
              <Handle s={s} x={st.b} y={F.f(st.b)} label="Chord end b" onMove={(x) => set((q) => ({ ...q, b: +x.toFixed(2) }))} />
            </>
          )
        }}
      </Plot>
    </Figure>
  )
}

/* ---------- Figure 2: the curvature lens ---------- */
const VERDICT: Record<Kind, string> = {
  min: 'Flat point, curving up in every direction: a local minimum.',
  max: 'Flat point, curving down in every direction: a local maximum.',
  saddle: 'Flat point, up along one axis and down along the other: a saddle point.',
  flat: 'Flat point with a zero curvature: the second-derivative test cannot decide here.',
  bowl: 'Not a flat point (the gradient is not zero), so not a minimum. Locally the surface is bowl-shaped.',
  dome: 'Not a flat point, so not a maximum. Locally the surface is dome-shaped.',
  'saddle-shaped': 'Not a flat point, so not a saddle point, but locally the surface is saddle-shaped.',
  'flat-ish': 'Not a flat point. One curvature is almost zero: the surface is nearly straight along that axis.',
}
const BADGE: Partial<Record<Kind, string>> = { min: 'Minimum', max: 'Maximum', saddle: 'Saddle point', flat: 'Undecided' }

function Slice({ f, p, v, l, g, T, name }: { f: (x: number, y: number) => number; p: number[]; v: number[]; l: number; g: number[]; T: number; name: string }) {
  const h = (t: number) => f(p[0] + t * v[0], p[1] + t * v[1])
  const q = (t: number) => h(0) + (g[0] * v[0] + g[1] * v[1]) * t + 0.5 * l * t * t
  const ys = Array.from({ length: 41 }, (_, i) => h(-T + (2 * T * i) / 40))
  let y0 = Math.min(...ys)
  let y1 = Math.max(...ys)
  const pad = Math.max(0.05, (y1 - y0) * 0.15)
  y0 -= pad
  y1 += pad
  const c = sgnColor(l)
  return (
    <div>
      <div className="hint" style={{ marginBottom: 2 }}>
        <span style={{ color: c, fontWeight: 600 }}>{name}</span>: {Math.abs(l) < 1e-3 ? 'nearly straight' : l > 0 ? 'curves up' : 'curves down'}
      </div>
      <Plot dom={[-T, T, y0, y1]} aspect={1.7} maxH={120} axes={false} label={`Slice of the surface along ${name}`}>
        {(s) => (
          <>
            <path d={fnPath(s, q)} fill="none" stroke="var(--ink-4)" strokeDasharray="3 3" strokeWidth={1} />
            <path d={fnPath(s, h)} fill="none" stroke={c} strokeWidth={1.8} />
            <circle cx={s.x(0)} cy={s.y(h(0))} r={3.5} fill="var(--ca)" />
          </>
        )}
      </Plot>
    </div>
  )
}

export function LensFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('convexity-lens', { surf: 'wells', p: [0.15, 0.5] })
  const S = SURFS.find((q) => q.id === st.surf)!
  const p = st.p
  const g = S.grad(p[0], p[1])
  const H = S.hess(p[0], p[1])
  const c = classify(H, g)
  const W = S.dom[1] - S.dom[0]
  const R = 0.16 * W
  const clip = 'lens' + useId().replace(/:/g, '')
  const { iso, lo, hi } = useMemo(() => {
    const [a, b, cc, d] = S.dom
    const vals: number[] = []
    for (let i = 0; i <= 40; i++) for (let j = 0; j <= 40; j++) vals.push(S.f(a + ((b - a) * i) / 40, cc + ((d - cc) * j) / 40))
    const lo = Math.min(...vals)
    const hi = Math.max(...vals)
    const levels = S.geo ? geoLevels(lo, hi, 14) : Array.from({ length: 15 }, (_, i) => lo + ((hi - lo) * (i + 0.5)) / 15)
    return { iso: contours(S.f, S.dom, levels, 70), lo, hi }
  }, [S])
  const mx = Math.max(Math.abs(c.l1), Math.abs(c.l2))
  const lens = useMemo(() => {
    if (mx < 1e-6) return []
    const q = (x: number, y: number) => {
      const u = x - p[0]
      const v = y - p[1]
      return H[0][0] * u * u + 2 * H[0][1] * u * v + H[1][1] * v * v
    }
    const m = mx * R * R
    const levels: number[] = []
    for (let j = 1; j <= 5; j++) {
      if (c.l1 > 1e-6) levels.push(m * (j / 5.5) ** 2)
      if (c.l2 < -1e-6) levels.push(-m * (j / 5.5) ** 2)
    }
    return contours(q, [p[0] - R, p[0] + R, p[1] - R, p[1] + R], levels, 40)
  }, [p[0], p[1], st.surf]) // eslint-disable-line react-hooks/exhaustive-deps
  const axes = [
    { l: c.l1, v: c.v1, name: 'axis 1' },
    { l: c.l2, v: c.v2, name: 'axis 2' },
  ]
  const gn = Math.hypot(g[0], g[1])
  const gs = gn > 1e-9 ? Math.min(0.3, (0.8 * R) / gn) : 0
  return (
    <Figure
      no={no}
      title="The curvature lens: what the Hessian sees at a point"
      actions={<Seg value={st.surf} label="Surface" options={SURFS.map((q) => ({ v: q.id, l: q.label }))} onChange={(surf) => set({ surf, p: SURFS.find((q) => q.id === surf)!.start })} />}
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`f = ${S.tex}`, true) + tex(`H = \\begin{pmatrix} ${fmt(H[0][0])} & ${fmt(H[0][1])} \\\\ ${fmt(H[1][0])} & ${fmt(H[1][1])} \\end{pmatrix}`, true) }} />
          <Readout
            rows={[
              [<span style={{ color: sgnColor(c.l1) }}>{'Curvature on axis 1, λ₁'}</span>, fmt(c.l1, 3)],
              [<span style={{ color: sgnColor(c.l2) }}>{'Curvature on axis 2, λ₂'}</span>, fmt(c.l2, 3)],
              [<span className="c-c">Slope ‖∇f‖</span>, fmt(gn, 3)],
            ]}
          />
          <div>
            {BADGE[c.kind] ? <span className="badge ok">{BADGE[c.kind]}</span> : <span className="badge">Not a flat point</span>}
          </div>
          <div className="hint">{VERDICT[c.kind]}</div>
          <button className="btn" onClick={() => set((s) => ({ ...s, p: newtonCritical(S, s.p).map((v) => +v.toFixed(4)) }))}>
            <Icon name="target" size={13} /> Slide to the nearest flat point
          </button>
          <button className="btn ghost" onClick={reset}>
            <Icon name="reset" size={13} /> Reset
          </button>
        </>
      }
    >
      <Plot dom={S.dom} equal maxH={430} label="Contours of the surface with a draggable curvature lens" xlabel="x" ylabel="y" heat={{ key: 'cvx-' + S.id, f: (x, y) => (S.f(x, y) - lo) / (hi - lo || 1), colors: ['--paper', '--cb'], alpha: 0.22 }}>
        {(s) => {
          const rp = s.x(R) - s.x(0)
          return (
            <>
              {iso.map((q, i) => (
                <path key={i} d={segPath(s, q.segs)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.35} strokeWidth={0.9} />
              ))}
              <defs>
                <clipPath id={clip}>
                  <circle cx={s.x(p[0])} cy={s.y(p[1])} r={rp} />
                </clipPath>
              </defs>
              <circle cx={s.x(p[0])} cy={s.y(p[1])} r={rp} fill="var(--sheet)" fillOpacity={0.88} stroke="var(--ink-3)" strokeWidth={1} />
              <g clipPath={`url(#${clip})`}>
                {lens.map((q, i) => (
                  <path key={i} d={segPath(s, q.segs)} fill="none" stroke={q.level > 0 ? 'var(--cd)' : 'var(--ce)'} strokeWidth={1.1} strokeOpacity={0.85} />
                ))}
              </g>
              {axes.map((a, i) => {
                const len = R * (0.3 + 0.7 * (mx > 1e-9 ? Math.abs(a.l) / mx : 0))
                const e = [p[0] + len * a.v[0], p[1] + len * a.v[1]]
                return (
                  <g key={i}>
                    <line x1={s.x(p[0] - len * a.v[0])} y1={s.y(p[1] - len * a.v[1])} x2={s.x(e[0])} y2={s.y(e[1])} stroke={sgnColor(a.l)} strokeWidth={2.2} strokeLinecap="round" />
                    <text x={s.x(p[0] + (len + 0.06 * W) * a.v[0])} y={s.y(p[1] + (len + 0.06 * W) * a.v[1]) + 4} textAnchor="middle" style={{ ...lab, fill: sgnColor(a.l) }}>
                      {i === 0 ? 'λ₁' : 'λ₂'} {fmt(a.l, 1)}
                    </text>
                  </g>
                )
              })}
              {gs > 0 && <Arrow s={s} from={p} to={[p[0] - gs * g[0], p[1] - gs * g[1]]} color="var(--cc)" width={1.6} head={8} />}
              <Handle s={s} x={p[0]} y={p[1]} label="Point where the Hessian is evaluated" onMove={(x, y) => set((q) => ({ ...q, p: [+x.toFixed(3), +y.toFixed(3)] }))} />
            </>
          )
        }}
      </Plot>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14, marginTop: 8 }}>
        {axes.map((a, i) => (
          <Slice key={i} f={S.f} p={p} v={a.v} l={a.l} g={g} T={1.4 * R} name={a.name} />
        ))}
      </div>
      <div className="hint" style={{ marginTop: 4 }}>
        Inside the lens: level curves of the curvature term alone. Closed rings mean a bowl or dome; crossing curves mean a saddle. Axis lengths are proportional to |λ|. The gold arrow
        points downhill. Below: the surface sliced along each axis, with its parabola approximation dashed.
      </div>
    </Figure>
  )
}

/* ---------- Figure 3: condition number against steps ---------- */
const START = [-2.6, 1.2]
const CDOM: Dom = [-3, 3, -2, 2]

export function ConditionFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('convexity-cond', { kappa: 10, rule: 'best' as Rule })
  const eta = etaFor(st.kappa, st.rule)
  const total = gdSteps(st.kappa, START, eta)
  const path = useMemo(() => gdPath(st.kappa, START, eta, Math.min(total, 400)), [st.kappa, eta, total])
  const [shown, setShown] = useState<number | null>(null)
  const [playing, setPlaying] = useState(false)
  const k = shown ?? path.length - 1
  useLoop(() => setShown((n) => ((n ?? 0) >= path.length - 1 ? (setPlaying(false), path.length - 1) : (n ?? 0) + 1)), playing, 14)
  const f = (x: number, y: number) => 0.5 * (x * x + st.kappa * y * y)
  const iso = useMemo(() => contours(f, CDOM, geoLevels(0, f(3, 2), 12), 70), [st.kappa]) // eslint-disable-line react-hooks/exhaustive-deps
  const curves = useMemo(() => {
    const ks = Array.from({ length: 100 }, (_, i) => i + 1)
    return {
      gd: ks.map((q) => [q, gdSteps(q, START, etaFor(q, st.rule))]),
      mom: ks.map((q) => [q, momentumSteps(q, START)]),
    }
  }, [st.rule])
  const ymax = curves.gd[99][1] * 1.08
  const rho = Math.max(Math.abs(1 - eta), Math.abs(1 - eta * st.kappa))
  const change = (p: Partial<typeof st>) => (set((s) => ({ ...s, ...p })), setPlaying(false), setShown(null))
  return (
    <Figure
      no={no}
      title="Stretch the bowl, count the steps"
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`f = \\tfrac12\\big(x^2 + \\ca{${fmt(st.kappa, 1)}}\\,y^2\\big),\\quad \\kappa = \\frac{\\lambda_{\\max}}{\\lambda_{\\min}} = \\ca{${fmt(st.kappa, 1)}}`, true) }} />
          <Slider label="\kappa\ \text{(condition number)}" hint="How many times steeper the bowl is in its steepest direction than in its flattest." value={st.kappa} min={1} max={100} log digits={1} color="var(--ca)" onChange={(kappa) => change({ kappa })} />
          <Seg value={st.rule} label="Learning rate" options={[{ v: 'best', l: 'Best fixed η' }, { v: 'safe', l: 'η = 1/λmax' }]} onChange={(rule) => change({ rule })} />
          <Readout
            rows={[
              [<>Learning rate <M>\eta</M></>, fmt(eta, 4)],
              ['Shrink per step (slowest direction)', fmt(rho, 3)],
              ['Steps to get 100× closer', String(total)],
            ]}
          />
          <div>
            <div className="eyebrow" style={{ marginBottom: 4 }}>Steps needed against κ</div>
            <Plot dom={[0, 100, 0, ymax]} aspect={1.5} maxH={170} label="Steps to converge against condition number" xlabel="condition number κ" ylabel="steps">
              {(s) => (
                <>
                  <path d={pathOf(s, curves.gd)} fill="none" stroke="var(--ca)" strokeWidth={1.6} />
                  <path d={pathOf(s, curves.mom)} fill="none" stroke="var(--cb)" strokeWidth={1.4} strokeDasharray="4 3" />
                  <text x={s.x(96)} y={s.y(curves.mom[95][1]) - 6} textAnchor="end" style={{ ...lab, fill: 'var(--cb)' }}>
                    momentum
                  </text>
                  <text x={s.x(60)} y={s.y(curves.gd[59][1]) - 8} textAnchor="end" style={{ ...lab, fill: 'var(--ca)' }}>
                    gradient descent
                  </text>
                  <circle cx={s.x(st.kappa)} cy={s.y(total)} r={4.5} fill="var(--ca)" stroke="var(--sheet)" strokeWidth={1.5} />
                </>
              )}
            </Plot>
          </div>
        </>
      }
      foot={
        <PlayBar
          playing={playing}
          onPlay={(v) => (v && k >= path.length - 1 && setShown(0), setPlaying(v))}
          onStep={() => setShown((n) => Math.min(path.length - 1, (n ?? path.length - 1) >= path.length - 1 ? 1 : (n ?? 0) + 1))}
          onReset={() => (reset(), setPlaying(false), setShown(null))}
          counter={`step ${k} of ${total}${total > 400 ? ' (first 400 drawn)' : ''}`}
        />
      }
    >
      <Plot dom={CDOM} equal maxH={380} label="Elliptical contours with the gradient descent path" xlabel="x" ylabel="y">
        {(s) => (
          <>
            {iso.map((q, i) => (
              <path key={i} d={segPath(s, q.segs)} fill="none" stroke="var(--ink-3)" strokeOpacity={0.4} strokeWidth={0.9} />
            ))}
            <path d={pathOf(s, path.slice(0, k + 1))} fill="none" stroke="var(--ca)" strokeWidth={1.4} strokeLinejoin="round" />
            {path.slice(0, Math.min(k + 1, 120)).map((q, i) => (
              <circle key={i} cx={s.x(q[0])} cy={s.y(q[1])} r={2.2} fill="var(--ca)" />
            ))}
            <circle cx={s.x(0)} cy={s.y(0)} r={4} fill="var(--cd)" />
            <circle cx={s.x(START[0])} cy={s.y(START[1])} r={4} fill="var(--ink)" />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <LensFigure />
    <ChordFigure />
    <ConditionFigure />
  </>
)

export default function Convexity() {
  return (
    <>
      <Question>Why does gradient descent glide straight to the answer on some problems, yet stall, get trapped or crawl on others?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Gradient descent only ever sees the ground under its feet. On a single smooth bowl that is enough: every downhill step leads toward the one bottom. On a bumpy landscape a downhill
          step can lead into the wrong dip, or onto a flat pass between two hills.
        </p>
        <p>
          A clean test tells bowls from bumpy landscapes. Pick two points on the graph and stretch a string between them. If the string never passes under the graph, wherever you pick the
          points, the function is <Term t="convex">convex</Term>.
        </p>
      </Section>

      <Predict
        prompt={<>On the Two wells function, put one end of the chord in each well. Where does the chord sit relative to the hump in the middle?</>}
        answer={1}
        why="The chord is a straight string between two low points, and the hump rises up between them. So the string runs below the graph there. One string like that is enough to show the function is not convex."
        options={['Above the graph everywhere', 'Below the graph around the hump', 'Exactly on the graph']}
        reveal="Then switch to the Parabola and try to make any chord fail."
      />
      <ChordFigure no="1" />

      <Section id="convexity" no="§2" title="Convexity, precisely">
        <p>
          Take two inputs <M>a</M> and <M>b</M>. The point a fraction <M>t</M> of the way from <M>a</M> to <M>b</M> is <M>{'x_t = (1-t)a + tb'}</M>, with <M>t</M> between 0 and 1. The chord's
          height there is the same mix of the two end heights. Convexity says the graph never rises above the chord:
        </p>
        <MB>{'f\\big((1-t)\\ca a + t\\ca b\\big) \\;\\le\\; (1-t)\\,f(\\ca a) + t\\,f(\\ca b) \\qquad \\text{for all } a,\\ b \\text{ and all } t\\in[0,1]'}</MB>
        <p>
          Read it as: the function at a blend of two inputs is at most the same blend of the two outputs. For smooth functions there is an easier check. The second derivative{' '}
          <M>{"f''"}</M> measures how the slope changes; convexity is the same as <M>{"f''(x) \\ge 0"}</M> everywhere. The violet bands in Figure 1 are where it fails, and every failing chord
          spans one.
        </p>
        <Worked>
          <p style={{ margin: 0 }}>
            <M>{'f(x) = x^2'}</M>, <M>{'a = -1'}</M>, <M>{'b = 2'}</M>, <M>{'t = 1/3'}</M>.
          </p>
          <ol>
            <li>
              The blended input: <M>{'x_t = \\tfrac23(-1) + \\tfrac13(2) = 0'}</M>, so the graph height is <M>{'f(0) = 0'}</M>.
            </li>
            <li>
              The chord height: <M>{'\\tfrac23 f(-1) + \\tfrac13 f(2) = \\tfrac23(1) + \\tfrac13(4) = 2'}</M>.
            </li>
            <li>
              <M>{'0 \\le 2'}</M>: this chord passes, by a margin of 2.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Choose the Parabola in Figure 1, drag the ends to −1 and 2, and set t = 0.33.</p>
        </Worked>
        <h3>Why convexity makes optimization safe</h3>
        <p>On a convex function, any local minimum (lowest in its neighbourhood) is the global minimum (lowest anywhere). Suppose not, and follow the chord:</p>
        <Steps
          rows={[
            ['f(y) < f(x^\\star)', 'Assume x* is a local minimum, yet some other point y is lower.'],
            ['f\\big((1-t)x^\\star + ty\\big) \\le (1-t)f(x^\\star) + t f(y)', 'Convexity, on the chord from x* to y.'],
            ['< (1-t)f(x^\\star) + t f(x^\\star) = f(x^\\star)', 'Replace f(y) by the larger f(x*). Holds for every t between 0 and 1.'],
            ['t \\to 0:\\ \\text{points next to } x^\\star \\text{ are lower than } x^\\star', 'Small t gives points as close to x* as we like, all strictly lower.'],
            ['\\text{Contradiction} \\Rightarrow \\text{every local minimum is global}', 'That contradicts x* being a local minimum, so no such y exists.'],
          ]}
        />
      </Section>

      <Section id="curvature" no="§3" title="Curvature in two dimensions: min, max or saddle">
        <p>
          With two inputs, a surface can curve differently in different directions. All four second derivatives go into one table, the <strong>Hessian</strong>:
        </p>
        <MB>{'H = \\begin{pmatrix} \\dfrac{\\partial^2 f}{\\partial x^2} & \\dfrac{\\partial^2 f}{\\partial x\\,\\partial y} \\\\[2mm] \\dfrac{\\partial^2 f}{\\partial y\\,\\partial x} & \\dfrac{\\partial^2 f}{\\partial y^2} \\end{pmatrix}'}</MB>
        <p>
          Each entry is a <Term t="partial">partial derivative</Term> taken twice: the top-left says how the slope in <M>x</M> changes as you move in <M>x</M>. The two off-diagonal entries are
          equal for smooth functions, so <M>H</M> is symmetric.
        </p>
        <p>
          A symmetric matrix has two special perpendicular directions, its <Term t="eigenvector">eigenvectors</Term> <M>{'\\mathbf v'}</M>, which it only stretches: <M>{'H\\mathbf v = \\lambda\\mathbf v'}</M>.
          The stretch factor <M>\lambda</M> (an eigenvalue) is the surface's curvature along that direction. Their signs decide everything:
        </p>
        <ul>
          <li>
            Both positive: curves up every way, a bowl. At a flat point (<M>{'\\nabla f = \\mathbf 0'}</M>) that is a <span className="c-d">local minimum</span>.
          </li>
          <li>
            Both negative: a dome. At a flat point, a <span className="c-e">local maximum</span>.
          </li>
          <li>
            Opposite signs: up one way, down the other, a <Term t="saddle">saddle point</Term>.
          </li>
        </ul>
        <LensFigure no="2" />
        <p>
          Start on the saddle between the two wells, then drag into a well. The lens morphs from crossing curves into closed rings as the violet axis turns green: the moment where{' '}
          <M>{'\\lambda_2'}</M> changes sign is the edge of the convex region.
        </p>
        <Worked title="Worked example: the sneaky saddle">
          <p style={{ margin: 0 }}>
            <M>{'f = x^2 + 3xy + y^2'}</M> at the origin. Both squared terms are positive, so it looks like a bowl. It is not.
          </p>
          <ol>
            <li>
              Second derivatives: <M>{'f_{xx} = 2'}</M>, <M>{'f_{yy} = 2'}</M>, <M>{'f_{xy} = 3'}</M>, so <M>{'H = \\begin{pmatrix}2&3\\\\3&2\\end{pmatrix}'}</M>.
            </li>
            <li>
              Eigenvalues of a symmetric 2×2 matrix: <M>{'\\lambda = \\tfrac{a+c}{2} \\pm \\sqrt{\\big(\\tfrac{a-c}{2}\\big)^2 + b^2} = 2 \\pm \\sqrt{0 + 9} = 5 \\text{ and } -1'}</M>.
            </li>
            <li>
              Check the directions: <M>{'H(1,1) = (5,5) = 5\\cdot(1,1)'}</M> and <M>{'H(1,-1) = (-1,1) = -1\\cdot(1,-1)'}</M>.
            </li>
            <li>Opposite signs: a saddle. Along the diagonal y = x the surface rises; along y = −x it falls.</li>
          </ol>
          <p style={{ margin: 0 }}>Choose Sneaky saddle in Figure 2 (the point starts at the origin) and read λ₁ = 5, λ₂ = −1.</p>
        </Worked>
        <h3>Why the eigenvalues decide</h3>
        <Steps
          rows={[
            ['f(\\mathbf p + \\mathbf h) \\approx f(\\mathbf p) + \\nabla f\\cdot\\mathbf h + \\tfrac12\\,\\mathbf h^\\top H\\,\\mathbf h', 'Second-order Taylor approximation: the 2D version of f(x + h) ≈ f(x) + f′h + ½f″h².'],
            ['f(\\mathbf p + \\mathbf h) - f(\\mathbf p) \\approx \\tfrac12\\,\\mathbf h^\\top H\\,\\mathbf h', 'At a flat point ∇f = 0, so only the curvature term is left.'],
            ['\\mathbf h = r\\mathbf v \\;\\Rightarrow\\; \\mathbf h^\\top H\\mathbf h = r^2\\,\\mathbf v^\\top(\\lambda\\mathbf v) = \\lambda r^2', 'Step a distance r along a unit eigenvector: Hv = λv and v·v = 1.'],
            ['\\mathbf h = a\\mathbf v_1 + b\\mathbf v_2 \\;\\Rightarrow\\; \\mathbf h^\\top H\\mathbf h = \\lambda_1 a^2 + \\lambda_2 b^2', 'Any step mixes the two perpendicular eigenvectors; the cross terms vanish because v₁·v₂ = 0.'],
            ['\\lambda_1,\\lambda_2 > 0 \\Rightarrow \\text{min};\\quad \\lambda_1 > 0 > \\lambda_2 \\Rightarrow \\text{saddle}', 'Both positive: every step goes up. Opposite signs: some steps go up, others down. This sum is what the lens draws.'],
          ]}
        />
        <Deeper title="Convexity in many dimensions, and when the test fails">
          <p>
            A smooth function of many inputs is convex exactly when its Hessian has no negative eigenvalue anywhere (it is <em>positive semidefinite</em>). That is the many-dimensional
            version of <M>{"f'' \\ge 0"}</M>.
          </p>
          <p>
            If an eigenvalue is exactly zero at a flat point, the test is silent: <M>{'x^4'}</M>, <M>{'-x^4'}</M> and <M>{'x^3'}</M> all have zero second derivative at 0, yet they give a
            minimum, a maximum and neither. Higher derivatives decide.
          </p>
        </Deeper>
      </Section>

      <Section id="conditioning" no="§4" title="Conditioning: when the bowl is stretched">
        <p>
          Even a perfect convex bowl can be slow. What matters is the ratio of its strongest to weakest curvature, the <strong>condition number</strong>{' '}
          <M>{'\\kappa = \\lambda_{\\max}/\\lambda_{\\min}'}</M> (kappa). A round bowl has <M>{'\\kappa = 1'}</M>; a long narrow valley has a large <M>\kappa</M>.
        </p>
        <ConditionFigure no="3" />
        <p>
          The red curve in the chart is close to a straight line: ten times the stretch, about ten times the steps. With the best fixed rate the path zig-zags across the valley; with{' '}
          <M>{'\\eta = 1/\\lambda_{\\max}'}</M> it drops into the valley at once and then crawls along it. Either way, the shallow direction sets the pace.
        </p>
        <Steps
          rows={[
            ['f = \\tfrac12(x^2 + \\kappa y^2),\\quad \\nabla f = (x,\\ \\kappa y)', 'A bowl with curvature 1 along x and κ along y.'],
            ['x_{t+1} = (1-\\eta)\\,x_t,\\qquad y_{t+1} = (1-\\eta\\kappa)\\,y_t', 'One gradient step multiplies each coordinate by its own factor.'],
            ['|1-\\eta\\kappa| < 1 \\iff \\eta < 2/\\kappa', 'The steep direction must not blow up, which caps the learning rate.'],
            ['1-\\eta > 1 - 2/\\kappa', 'So the shallow direction can shrink by at most a factor of about 1 − 2/κ per step.'],
            ['\\text{steps} \\approx \\tfrac{\\kappa}{2}\\ln\\tfrac{1}{\\varepsilon}', 'Shrinking by a factor ε needs (1 − 2/κ)ⁿ ≈ ε. Since ln(1 − u) ≈ −u for small u, n ≈ (κ/2) ln(1/ε): proportional to κ.'],
          ]}
        />
        <p>
          With <M>{'\\kappa = 100'}</M> and <M>{'\\varepsilon = 0.01'}</M> that is about <M>{'50 \\times 4.6 = 230'}</M> steps; Figure 3 counts 231 with the best fixed rate. For momentum (blue dashes) the count grows like{' '}
          <M>{'\\sqrt\\kappa'}</M> instead of <M>\kappa</M>: 41 steps instead of 231, which is a large part of why momentum exists.
        </p>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Linear and logistic regression are convex.</strong> Their losses have no false bottoms, so gradient descent, Newton's method or any other sound solver heads for the same lowest loss. The best weights are unique too, provided no feature is a combination of the others and, for logistic regression, no boundary separates the classes perfectly (otherwise the weights grow without limit). Adding an L2 penalty <M>{'\\lambda\\|\\mathbf w\\|^2'}</M> keeps the loss convex and adds <M>{'2\\lambda'}</M> to every Hessian eigenvalue, which also lowers{' '}
            <M>\kappa</M>.
          </p>
          <p>
            <strong>Neural network losses are not convex.</strong> But with millions of parameters, a flat point is a minimum only if not one of millions of curvatures is negative. Most flat points
            are saddles, and noisy gradients slide off them.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Poor conditioning is fought everywhere.</strong> Feature scaling, batch normalization, Adam and second-order methods aim to make the effective
            bowl rounder. Momentum leaves the bowl as it is but crosses a stretched one in far fewer steps.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>“Convex means it has a minimum.”</strong> <M>{'e^x'}</M> is convex and keeps decreasing to the left forever. Convexity guarantees a local minimum is global{' '}
              <em>if</em> one exists.
            </>,
            <>
              <strong>“Zero gradient means minimum.”</strong> Maxima and saddle points are flat too. Check the curvature.
            </>,
            <>
              <strong>“Positive diagonal entries mean a bowl.”</strong> The sneaky saddle has 2 and 2 on its diagonal. The off-diagonal 3 makes one eigenvalue negative.
            </>,
            <>
              <strong>“A convex problem is a fast problem.”</strong> A convex bowl with <M>{'\\kappa = 10^4'}</M> still costs gradient descent thousands of steps per factor of progress.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="kappa"
          prompt={
            <>
              A bowl has Hessian <M>{'\\begin{pmatrix}8&0\\\\0&2\\end{pmatrix}'}</M>. What is its condition number?
            </>
          }
          answer={4}
          tol={0}
          hint="For a diagonal matrix the eigenvalues are the diagonal entries. Divide the largest by the smallest."
          solution={<M>{'\\kappa = 8/2 = 4'}</M>}
        />
        <NumQ
          id="eig"
          prompt={
            <>
              What is the smaller eigenvalue of <M>{'\\begin{pmatrix}1&2\\\\2&1\\end{pmatrix}'}</M>?
            </>
          }
          answer={-1}
          tol={0}
          hint="Use λ = (a+c)/2 ± √(((a−c)/2)² + b²) with a = c = 1 and b = 2."
          solution={
            <>
              <M>{'1 \\pm \\sqrt{0 + 4} = 3 \\text{ or } -1'}</M>. The smaller is −1, so a flat point with this Hessian would be a saddle.
            </>
          }
        />
        <MCQ
          id="classify"
          prompt="At a point where the gradient is zero, the Hessian has eigenvalues 4 and −0.5. What is the point?"
          choices={[
            { t: 'A local minimum, because the larger curvature is positive', why: 'Every direction must curve up for a minimum. The −0.5 direction curves down.' },
            { t: 'A saddle point', ok: true, why: 'Opposite signs: the surface rises along one eigenvector and falls along the other.' },
            { t: 'A local maximum', why: 'A maximum needs both curvatures negative.' },
            { t: 'Impossible to tell without more derivatives', why: 'The test is only silent when an eigenvalue is zero. Here both are clearly non-zero.' },
          ]}
        />
        <MCQ
          id="sum"
          prompt="A convex loss L(w) gets an extra penalty 0.1‖w‖², which is also convex. Is the total convex?"
          choices={[
            { t: 'Yes: a sum of convex functions is convex', ok: true, why: 'Write the chord inequality for each function and add them; the sum satisfies it too. Penalized regressions stay safe to optimize.' },
            { t: 'Only if the two minima are at the same place', why: 'Where the minima are does not matter; the chord inequality simply adds.' },
            { t: 'No: adding terms can create new local minima', why: 'Adding a non-convex term could, but adding a convex one cannot.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        A stretched bowl is slow, and one of the commonest causes is mundane: input features measured in very different units. The feature scaling lesson shows how standardizing features rounds the bowl.
      </Callout>
    </>
  )
}
