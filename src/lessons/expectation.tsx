import { usePersistent } from '../lib/store'
import { covStats, diceJoint, diceSum, expect, msdAbout, setProb, variance, type Coupling, type Pt } from '../math/expectation'
import { Icon, Readout, Seg } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { useGlide } from '../ui/motion'
import { Handle, Plot, pathOf } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'
import { BarChart, MatrixView } from '../ui/viz'

const MASSES: Record<string, { xs: number[]; ps: number[] }> = {
  'Equal weights': { xs: [2, 3, 5, 6, 9], ps: [0.2, 0.2, 0.2, 0.2, 0.2] },
  'One light outlier': { xs: [2, 2.8, 3.5, 4.2, 9.6], ps: [0.24, 0.24, 0.24, 0.24, 0.04] },
  'Two clusters': { xs: [1.5, 2, 2.5, 7.5, 8.5], ps: [0.15, 0.2, 0.15, 0.25, 0.25] },
}
const BY = 1.5 // height of the beam's pivot in Figure 1
const SMALL = { font: '500 11px var(--mono)' }

export function BalanceFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('expectation', { ...MASSES['Equal weights'], f: 4 })
  const mu = expect(st.xs, st.ps)
  const v = variance(st.xs, st.ps)
  const tilt = -Math.max(-0.12, Math.min(0.12, (mu - st.f) * 0.08)) // heavier side goes down
  const [f, th] = useGlide([st.f, tilt], 0.25)
  const msd = msdAbout(st.xs, st.ps, f)
  const balanced = Math.abs(mu - st.f) < 0.03
  const terms = st.xs.map((x, i) => `\\cb{${fmt(x, 1)}}(${fmt(st.ps[i])})`).join('+')
  return (
    <Figure
      no={no}
      title="The mean is the balance point; the variance is the average square"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\E[X] &= ${terms}\\\\ &= \\cd{${fmt(mu, 2)}}\\end{aligned}`, true) }} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\textstyle\\sum_i p_i(x_i - \\ca{f}) &= \\cd{${fmt(mu)}} - \\ca{${fmt(st.f)}} = ${fmt(mu - st.f)}\\\\ \\E[(X-\\ca{f})^2] &= \\underbrace{${fmt(v)}}_{\\mathrm{Var}} + \\underbrace{${fmt((mu - st.f) ** 2)}}_{(\\mu - f)^2} = \\ce{${fmt(v + (mu - st.f) ** 2)}}\\end{aligned}`, true) }} />
          <div>
            <div className="hint" style={{ marginBottom: 4 }}>Probabilities (drag a bar; the rest rescale to keep the total 1)</div>
            <BarChart values={st.ps} labels={st.xs.map((x) => fmt(x, 1))} max={1} height={120} ariaLabel="Probability of each mass" onChange={(i, p) => set((s) => ({ ...s, ps: setProb(s.ps, i, p) }))} />
          </div>
          <Readout rows={[[<Key c="cd" name="Variance">{'\\mathrm{Var}(X)'}</Key>, fmt(v, 3)], [<Key c="cd" name="Standard deviation">{'\\sigma = \\sqrt{\\mathrm{Var}}'}</Key>, fmt(Math.sqrt(v), 3)]]} />
          <span className={'badge ' + (balanced ? 'ok' : 'warn')}>{balanced ? 'Balanced: the fulcrum is at E[X]' : `Tips ${mu > st.f ? 'right' : 'left'}: net pull ${fmt(mu - st.f)}`}</span>
        </>
      }
      foot={
        <>
          <button className="btn primary" onClick={() => set((s) => ({ ...s, f: +expect(s.xs, s.ps).toFixed(2) }))}>
            <Icon name="target" size={13} /> Balance it
          </button>
          <Seg value="" label="Presets" options={Object.keys(MASSES).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, ...MASSES[k] }))} />
        </>
      }
    >
      <Plot dom={[0, 10, -5.3, 3.3]} equal axes={false} grid={false} maxH={460} label="Masses on a beam balanced on a fulcrum, with squared distances drawn below">
        {(s) => {
          const u = s.x(1) - s.x(0)
          const at = (d: number, off = 0) => [f + d * Math.cos(th) - off * Math.sin(th), BY + d * Math.sin(th) + off * Math.cos(th)]
          const side = Math.sqrt(msd)
          return (
            <>
              {st.xs.map((x, i) => {
                const d = Math.abs(x - f)
                return <rect key={'sq' + i} x={s.x(Math.min(x, f))} y={s.y(0)} width={d * u} height={d * u} fill="var(--ce)" fillOpacity={0.05 + 0.5 * st.ps[i]} stroke="var(--ce)" strokeOpacity={0.5} />
              })}
              <rect x={s.x(f - side / 2)} y={s.y(0)} width={side * u} height={side * u} fill="none" stroke="var(--cd)" strokeWidth={2} />
              <text x={s.x(f)} y={s.y(-side) + 15} textAnchor="middle" style={{ ...SMALL, fill: 'var(--cd)' }}>
                average area {fmt(msd)}
              </text>
              <line x1={s.x(0.1)} x2={s.x(9.9)} y1={s.y(0)} y2={s.y(0)} stroke="var(--ink-3)" />
              {Array.from({ length: 11 }, (_, k) => (
                <g key={'t' + k}>
                  <line x1={s.x(k)} x2={s.x(k)} y1={s.y(0)} y2={s.y(0) - 5} stroke="var(--ink-3)" />
                  {k > 0 && k < 10 && <text x={s.x(k)} y={s.y(0) - 8} textAnchor="middle" style={{ ...SMALL, fill: 'var(--ink-3)' }}>{k}</text>}
                </g>
              ))}
              <path d={pathOf(s, [at(0.2 - f), at(9.8 - f)])} stroke="var(--ink)" strokeWidth={4} strokeLinecap="round" />
              {st.xs.map((x, i) => {
                const r = 5 + 20 * Math.sqrt(st.ps[i])
                const [cx, cy] = at(x - f, r / u + 0.05)
                return (
                  <g key={'m' + i}>
                    <line x1={s.x(cx)} x2={s.x(x)} y1={s.y(cy)} y2={s.y(0)} stroke="var(--cb)" strokeOpacity={0.3} strokeDasharray="2 3" />
                    <circle cx={s.x(cx)} cy={s.y(cy)} r={r} fill="var(--cb)" fillOpacity={0.85} />
                    {r > 13 && <text x={s.x(cx)} y={s.y(cy) + 4} textAnchor="middle" style={{ ...SMALL, fill: 'var(--sheet)' }}>{fmt(st.ps[i])}</text>}
                  </g>
                )
              })}
              <path d={`M${s.x(f)} ${s.y(BY) + 3}L${s.x(f - 0.32)} ${s.y(BY - 0.62)}L${s.x(f + 0.32)} ${s.y(BY - 0.62)}Z`} fill="var(--ca)" />
              <line x1={s.x(mu)} x2={s.x(mu)} y1={s.y(0)} y2={s.y(BY - 0.75)} stroke="var(--cd)" strokeWidth={1.4} strokeDasharray="4 3" />
              <text x={s.x(mu) + 5} y={s.y(BY - 0.9)} style={{ font: 'italic 600 13px var(--serif)', fill: 'var(--cd)' }}>E[X]</text>
              {st.xs.map((x, i) => (
                <Handle key={'h' + i} s={s} x={x} y={0} r={5} color="var(--cb)" label={`Position of mass ${i + 1}`} onMove={(nx) => set((q) => ({ ...q, xs: q.xs.map((o, k) => (k === i ? +Math.max(0.3, Math.min(9.7, nx)).toFixed(1) : o)) }))} />
              ))}
              <Handle s={s} x={st.f} y={BY - 0.62} shape="square" r={6} color="var(--ca)" label="Fulcrum position" onMove={(nx) => set((q) => ({ ...q, f: +Math.max(0.3, Math.min(9.7, nx)).toFixed(2) }))} />
            </>
          )
        }}
      </Plot>
    </Figure>
  )
}

const COUPLINGS: { v: Coupling; l: string }[] = [
  { v: 'indep', l: 'Two independent dice' },
  { v: 'same', l: 'One die read twice (Y = X)' },
  { v: 'opposite', l: 'Opposite faces (Y = 7 − X)' },
]

export function DiceFigure({ no }: { no?: string }) {
  const [st, set] = usePersistent('expectation-dice', { c: 'indep' as Coupling })
  const r = diceSum(st.c)
  const bars = useGlide(r.pmf, 0.01)
  const sd = useGlide([Math.sqrt(r.variance)], 0.01)[0]
  const J = diceJoint(st.c)
  const vd = 35 / 12
  return (
    <Figure
      no={no}
      title="Linearity: the mean of X + Y never moves, the spread does"
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\E[X+Y] &= 3.5 + 3.5 = \\cd{7}\\\\ \\mathrm{Var}(X+Y) &= ${fmt(vd)} + ${fmt(vd)} + 2(\\ce{${fmt(r.cov)}})\\\\ &= \\cd{${fmt(r.variance)}}\\end{aligned}`, true) }} />
          <div>
            <div className="hint" style={{ marginBottom: 6 }}>The joint of (X, Y): a dot for each possible pair</div>
            <svg viewBox="0 0 132 132" width={132} role="img" aria-label="Which pairs of faces can occur">
              {J.map((row, i) =>
                row.map((p, j) => <circle key={`${i}${j}`} cx={14 + j * 21} cy={14 + i * 21} r={p > 0 ? 3 + 18 * Math.sqrt(p) * 0.5 : 1.5} fill={p > 0 ? 'var(--cb)' : 'var(--ink-4)'} style={{ transition: 'r .4s' }} />),
              )}
            </svg>
          </div>
          <Readout rows={[[<Key c="ce" name="Covariance">{'\\mathrm{Cov}(X,Y)'}</Key>, fmt(r.cov, 3)], [<Key c="cd" name="Standard deviation of">{'X+Y'}</Key>, fmt(Math.sqrt(r.variance), 3)]]} />
          <div className="hint">Means add no matter how X and Y are linked. Variances add only when the covariance is 0.</div>
        </>
      }
      foot={<Seg value={st.c} label="How the dice are linked" options={COUPLINGS} onChange={(c) => set({ c })} />}
    >
      <Plot dom={[1.2, 12.8, -0.06, 0.42]} aspect={2} maxH={320} label="Distribution of the sum of two dice" xlabel="sum of the two dice" ylabel="P(X + Y)">
        {(s) => (
          <>
            {bars.map((p, k) => (
              <g key={k}>
                <rect x={s.x(k + 2 - 0.36)} y={s.y(Math.min(p, 0.45))} width={s.x(0.72) - s.x(0)} height={Math.max(0, s.y(0) - s.y(Math.min(p, 0.45)))} rx={2} fill="var(--cb)" fillOpacity={0.75} />
                {p > 0.4 && <text x={s.x(k + 2) + 16} y={s.y(0.38)} style={{ ...SMALL, fill: 'var(--cb)' }}>{fmt(p)} (off the chart)</text>}
              </g>
            ))}
            <path d={`M${s.x(7)} ${s.y(0)}L${s.x(7) - 9} ${s.y(0) + 13}L${s.x(7) + 9} ${s.y(0) + 13}Z`} fill="var(--cd)" />
            <text x={s.x(7) + 13} y={s.y(0) + 12} style={{ font: 'italic 600 13px var(--serif)', fill: 'var(--cd)' }}>E = 7</text>
            {sd > 0.01 && <path d={`M${s.x(7 - sd)} ${s.y(0.33) - 5}v10M${s.x(7 - sd)} ${s.y(0.33)}H${s.x(7 + sd)}M${s.x(7 + sd)} ${s.y(0.33) - 5}v10`} stroke="var(--cd)" strokeWidth={1.5} fill="none" />}
            {sd > 0.01 && <text x={s.x(7 + sd) + 6} y={s.y(0.33) + 4} style={{ font: 'italic 13px var(--serif)', fill: 'var(--cd)' }}>±σ</text>}
          </>
        )}
      </Plot>
    </Figure>
  )
}

const CLOUDS: Record<string, Pt[]> = {
  Rising: [[-2.2, -1.5], [-1.3, -1.6], [-0.6, 0.1], [0.2, -0.4], [0.8, 1.1], [1.5, 0.7], [2.2, 2]],
  Falling: [[-2.2, 1.8], [-1.4, 1.2], [-0.6, 0.9], [0.1, -0.3], [0.9, -0.5], [1.5, -1.6], [2.3, -1.4]],
  'No link': [[-2, 0.8], [-1.4, -1.3], [-0.5, 1.6], [0.1, -0.2], [0.6, -1.5], [1.4, 1.2], [2.1, -0.6]],
  'U shape': [[-2.1, 2], [-1.4, 0.4], [-0.7, -0.8], [0, -1.2], [0.7, -0.8], [1.4, 0.4], [2.1, 2]],
}

export function CovFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('expectation-cov', { P: CLOUDS.Rising })
  const c = covStats(st.P)
  const g = useGlide(st.P.flat(), 0.3)
  const G: Pt[] = st.P.map((_, i) => [g[2 * i], g[2 * i + 1]])
  const cg = covStats(G)
  const pos = c.prods.filter((v) => v > 0).reduce((a, b) => a + b, 0)
  const neg = -c.prods.filter((v) => v < 0).reduce((a, b) => a + b, 0)
  return (
    <Figure
      no={no}
      title="Covariance: the average signed rectangle"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\mathrm{Cov}(X,Y) &= \\tfrac{1}{n}\\textstyle\\sum_i (x_i-\\bar x)(y_i-\\bar y)\\\\ &= \\frac{\\htmlClass{pos}{${fmt(pos)}} - \\htmlClass{neg}{${fmt(neg)}}}{${st.P.length}} = \\cd{${fmt(c.cov, 3)}}\\end{aligned}`, true) }} />
          <MatrixView A={c.matrix} rows={['x', 'y']} cols={['x', 'y']} color="var(--cd)" cell={60} label={<M>{'\\Sigma = \\begin{pmatrix}\\mathrm{Var}(X) & \\mathrm{Cov}\\\\ \\mathrm{Cov} & \\mathrm{Var}(Y)\\end{pmatrix}'}</M>} />
          <Readout
            rows={[
              [<>Correlation <M>{'\\rho = \\frac{\\mathrm{Cov}}{\\sigma_X\\sigma_Y}'}</M></>, isNaN(c.corr) ? 'undefined' : fmt(c.corr, 3)],
              [<Key c="cb">{'n \\text{ points}'}</Key>, String(st.P.length)],
            ]}
          />
          <div className="hint">Drag the points. Green rectangles (top right, bottom left of the centre) add; red ones subtract. Click empty space to add a point.</div>
        </>
      }
      foot={
        <>
          <Seg value="" label="Point clouds" options={Object.keys(CLOUDS).map((k) => ({ v: k, l: k }))} onChange={(k) => set({ P: CLOUDS[k] })} />
          <button className="btn ghost" disabled={st.P.length <= 3} onClick={() => set((s) => ({ P: s.P.slice(0, -1) }))}>
            <Icon name="trash" size={13} /> Remove last point
          </button>
        </>
      }
    >
      <Plot dom={[-3.2, 3.2, -3.2, 3.2]} equal maxH={440} label="Scatter with covariance rectangles" xlabel="x" ylabel="y" onBackground={(x, y) => st.P.length < 14 && set((s) => ({ P: [...s.P, [+x.toFixed(2), +y.toFixed(2)]] }))}>
        {(s) => (
          <>
            <style>{'.katex .pos{color:var(--pos)}.katex .neg{color:var(--neg)}'}</style>
            {G.map(([x, y], i) => {
              const col = cg.prods[i] >= 0 ? 'var(--pos)' : 'var(--neg)'
              return <rect key={'r' + i} x={s.x(Math.min(x, cg.mx))} y={s.y(Math.max(y, cg.my))} width={Math.abs(s.x(x) - s.x(cg.mx))} height={Math.abs(s.y(y) - s.y(cg.my))} fill={col} fillOpacity={0.13} stroke={col} strokeOpacity={0.55} pointerEvents="none" />
            })}
            <line x1={s.x(cg.mx)} x2={s.x(cg.mx)} y1={s.y(-3.2)} y2={s.y(3.2)} stroke="var(--ink-3)" strokeDasharray="4 4" pointerEvents="none" />
            <line x1={s.x(-3.2)} x2={s.x(3.2)} y1={s.y(cg.my)} y2={s.y(cg.my)} stroke="var(--ink-3)" strokeDasharray="4 4" pointerEvents="none" />
            {[[1, 1], [-1, -1], [-1, 1], [1, -1]].map(([a, b], k) => (
              <text key={k} x={s.x(cg.mx + a * 2.6)} y={s.y(cg.my + b * 2.6) + 6} textAnchor="middle" pointerEvents="none" style={{ font: '600 20px var(--sans)', fill: a * b > 0 ? 'var(--pos)' : 'var(--neg)', opacity: 0.45 }}>
                {a * b > 0 ? '+' : '−'}
              </text>
            ))}
            <text x={s.x(cg.mx) + 6} y={s.y(3.2) + 14} style={{ font: 'italic 12px var(--serif)', fill: 'var(--ink-3)' }} pointerEvents="none">x̄</text>
            <text x={s.x(3.2) - 12} y={s.y(cg.my) - 6} style={{ font: 'italic 12px var(--serif)', fill: 'var(--ink-3)' }} pointerEvents="none">ȳ</text>
            {G.map(([x, y], i) => (
              <Handle key={i} s={s} x={x} y={y} r={5.5} color="var(--cb)" label={`Point ${i + 1}`} onMove={(nx, ny) => set((q) => ({ P: q.P.map((p, k) => (k === i ? [+nx.toFixed(2), +ny.toFixed(2)] : p)) }))} />
            ))}
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <BalanceFigure />
    <CovFigure />
  </>
)

export default function Expectation() {
  return (
    <>
      <Question>A model’s guesses scatter around the truth. Which single number says where they are centred, which says how widely they spread, and which says whether two quantities rise together?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Put a weight at each value a random variable can take, heavier for more likely values, and lay them on a ruler. The <b>expectation</b> (or mean) is the point where the ruler
          balances on a fulcrum. It is an average in which likely values count more.
        </p>
        <p>
          The <b>variance</b> measures spread. Take each value’s distance from the mean, square it (draw an actual square on it), and average those areas with the same weights. Far
          values make huge squares, so variance is very sensitive to outliers.
        </p>
      </Section>

      <Predict
        prompt={<>Five equal weights sit at 2, 3, 5, 6 and 9. Where must the fulcrum go so the beam balances?</>}
        answer={1}
        why="Balancing means the pulls on both sides cancel, and that happens at the average: (2 + 3 + 5 + 6 + 9) ÷ 5 = 5."
        options={['5.5, halfway between the ends', '5, the average', '6, nearer the far weight']}
        reveal="Press “Balance it” or drag the red fulcrum. Only at 5 do the pulls on each side cancel, and the green average square is smallest there too."
      />
      <BalanceFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          For a discrete random variable <M>X</M> taking values <M>{'x_i'}</M> with probabilities <M>{'p_i'}</M> (the masses), the expectation is the probability-weighted sum:
        </p>
        <MB>{'\\cd{\\mu} = \\E[X] = \\sum_i \\cb{x_i}\\,p_i'}</MB>
        <p>
          Read: “multiply each value by its probability, then add.” Why the balance point? A weight at <M>{'x_i'}</M> pulls on a fulcrum at <M>{'\\ca{f}'}</M> with strength{' '}
          <M>{'p_i(x_i - f)'}</M>. The total pull is <M>{'\\sum_i p_i x_i - f\\sum_i p_i = \\mu - f'}</M>, which is zero only when <M>{'f = \\mu'}</M>.
        </p>
        <p>The variance averages squared distances from the mean, and the standard deviation undoes the square so the units match <M>X</M>:</p>
        <MB>{'\\mathrm{Var}(X) = \\E\\big[(X-\\mu)^2\\big] = \\sum_i (\\cb{x_i}-\\cd{\\mu})^2\\,p_i, \\qquad \\sigma = \\sqrt{\\mathrm{Var}(X)}'}</MB>
        <p>
          Read: “the variance is the weighted average area of the squares; <M>{'\\sigma'}</M> is the side of the average square.” In Figure 1 each violet square has side{' '}
          <M>{'|x_i - f|'}</M>; once the fulcrum sits at the mean, the green square’s area is exactly the variance.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>Equal weights (0.2 each) at 2, 3, 5, 6, 9: Figure 1’s default.</p>
          <ol>
            <li>
              Mean: <M>{'0.2\\,(2 + 3 + 5 + 6 + 9) = 0.2 \\times 25 = 5'}</M>.
            </li>
            <li>
              Distances from 5: <M>{'-3, -2, 0, 1, 4'}</M>. Squares: <M>{'9, 4, 0, 1, 16'}</M>.
            </li>
            <li>
              Variance: <M>{'0.2\\,(9 + 4 + 0 + 1 + 16) = 0.2 \\times 30 = 6'}</M>, so <M>{'\\sigma = \\sqrt 6 \\approx 2.45'}</M>.
            </li>
            <li>
              Shortcut check: <M>{'\\E[X^2] = 0.2\\,(4 + 9 + 25 + 36 + 81) = 31'}</M>, and <M>{'31 - 5^2 = 6'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Press “Balance it” and read 5.00 and 6.00 in the panel. The weight at 9 alone supplies 16 of the 30: far values dominate variance.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="The variance shortcut">
        <Steps
          rows={[
            ['\\mathrm{Var}(X) = \\sum_i (x_i - \\mu)^2 p_i', 'Definition.'],
            ['= \\sum_i (x_i^2 - 2\\mu x_i + \\mu^2)\\,p_i', 'Expand the square, (a − b)² = a² − 2ab + b².'],
            ['= \\sum_i x_i^2 p_i - 2\\mu\\sum_i x_i p_i + \\mu^2 \\sum_i p_i', 'Split the sum into three; μ is a constant so it moves outside.'],
            ['= \\E[X^2] - 2\\mu\\cdot\\mu + \\mu^2\\cdot 1', 'Recognize E[X²], E[X] = μ, and probabilities summing to 1.'],
            ['= \\E[X^2] - \\mu^2', 'Collect terms: “mean of the square minus square of the mean”.'],
          ]}
        />
        <Deeper title="Why the mean is the best single guess under squared error">
          <p>Measure squares from any point <M>c</M> instead of the mean. The same expansion, with <M>{'x_i - c = (x_i - \\mu) + (\\mu - c)'}</M>, gives</p>
          <MB>{'\\E[(X - c)^2] = \\mathrm{Var}(X) + (\\mu - c)^2'}</MB>
          <p>
            The cross term vanishes because <M>{'\\sum_i (x_i-\\mu)p_i = 0'}</M>, the balance condition. The second term is never negative and is zero only at <M>{'c = \\mu'}</M>. Drag the
            fulcrum off balance and watch the green square grow by exactly <M>{'(\\mu - f)^2'}</M>. This is why a model trained with mean squared error learns to predict a mean.
          </p>
        </Deeper>
      </Section>

      <Section id="linearity" no="§5" title="Linearity of expectation">
        <p>Expectation passes straight through sums and scalings. The variables do not need to be independent; the means only have to exist:</p>
        <MB>{'\\E[aX + b] = a\\,\\E[X] + b, \\qquad \\E[X + Y] = \\E[X] + \\E[Y]'}</MB>
        <p>
          Read: “scale and shift the values, and the mean is scaled and shifted the same way; the mean of a sum is the sum of the means, even when <M>X</M> and <M>Y</M> are linked.” Variance
          behaves differently: <M>{'\\mathrm{Var}(aX + b) = a^2\\,\\mathrm{Var}(X)'}</M> (shifting moves no distances), and for sums a new term appears:
        </p>
        <MB>{'\\mathrm{Var}(X + Y) = \\mathrm{Var}(X) + \\mathrm{Var}(Y) + 2\\,\\ce{\\mathrm{Cov}(X, Y)}'}</MB>
        <Predict
          prompt={<>Two dice: instead of rolling two, you read one die twice, so Y = X. What happens to the average of X + Y?</>}
          answer={0}
          options={['Still 7', 'It doubles', 'It becomes random']}
          reveal="Means always add: 3.5 + 3.5 = 7. The spread is what changes, because the two readings now move together."
        />
        <DiceFigure no="2" />
      </Section>

      <Section id="covariance" no="§6" title="Covariance and correlation">
        <p>
          Covariance asks whether two quantities move together. For each data point draw the rectangle from the centre <M>{'(\\bar x, \\bar y)'}</M> to the point. Its signed area{' '}
          <M>{'(x_i - \\bar x)(y_i - \\bar y)'}</M> is positive when the point is above-and-right or below-and-left (both above average or both below), negative otherwise:
        </p>
        <MB>{'\\ce{\\mathrm{Cov}(X,Y)} = \\E\\big[(X - \\mu_X)(Y - \\mu_Y)\\big] \\approx \\frac{1}{n}\\sum_{i=1}^{n} (x_i - \\bar x)(y_i - \\bar y)'}</MB>
        <p>
          Read: “covariance is the average signed rectangle.” Its size depends on units, so we also divide by both standard deviations to get the <b>correlation</b>{' '}
          <M>{'\\rho = \\mathrm{Cov}(X,Y)/(\\sigma_X\\sigma_Y)'}</M>, always between −1 and 1. The variances and covariance together form the <Term t="covariance">covariance matrix</Term>{' '}
          <M>{'\\Sigma'}</M>: variances on the diagonal, covariances off it.
        </p>
        <CovFigure no="3" />
        <p>
          Try the U shape: <M>y</M> clearly depends on <M>x</M>, yet the green and red rectangles cancel and the covariance is 0. Covariance only detects straight-line (linear) trends.
        </p>
      </Section>

      <Section id="ml" no="§7" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Losses are expectations.</strong> Training minimizes the expected loss over the data, estimated by averaging over a mini-batch. Under squared error the best constant
            prediction is the mean (§4), which is why regression predicts conditional means.
          </p>
          <p>
            <strong>Normalization uses mean and variance.</strong> Standardizing features and batch normalization subtract <M>{'\\mu'}</M> and divide by <M>{'\\sigma'}</M> so every input
            has mean 0 and variance 1.
          </p>
          <p style={{ margin: 0 }}>
            <strong>The covariance matrix is central to PCA and Gaussians.</strong> PCA finds the directions of largest variance by taking the eigenvectors of <M>{'\\Sigma'}</M>, and a
            multivariate Gaussian’s shape is set entirely by its mean and <M>{'\\Sigma'}</M>.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§8" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>
                Assuming <M>{'\\E[X^2] = (\\E[X])^2'}</M>.
              </strong>{' '}
              The gap between them is the variance, which is never negative. Likewise, <M>{'\\E[f(X)]'}</M> and <M>{'f(\\E[X])'}</M> usually differ when <M>f</M> is curved.
            </>,
            <>
              <strong>Adding variances of linked variables.</strong> <M>{'\\mathrm{Var}(X+Y) = \\mathrm{Var}(X) + \\mathrm{Var}(Y)'}</M> only when the covariance is 0. One die read twice has
              double the variance of two separate dice: 11.67 against 5.83.
            </>,
            <>
              <strong>Reading zero covariance as independence.</strong> The U shape has covariance 0 and strong dependence. Independence implies zero covariance, not the reverse.
            </>,
            <>
              <strong>Comparing covariances across units.</strong> Measure height in centimetres instead of metres and the covariance grows 100 times. Correlation does not change.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§9" title="Check your understanding">
        <NumQ
          id="die"
          prompt={<>What is the expected value of one roll of a fair six-sided die?</>}
          answer={3.5}
          tol={0.001}
          hint="Each face 1 to 6 has probability 1/6. Multiply each by 1/6 and add."
          solution={<M>{'\\tfrac16(1+2+3+4+5+6) = 21/6 = 3.5'}</M>}
        />
        <NumQ
          id="shortcut"
          prompt={<>A variable has <M>{'\\E[X] = 2'}</M> and <M>{'\\E[X^2] = 7'}</M>. What is <M>{'\\mathrm{Var}(2X + 5)'}</M>?</>}
          answer={12}
          tol={0.001}
          hint="First Var(X) = E[X²] − (E[X])². Then scaling by 2 multiplies the variance by 2², and adding 5 changes nothing."
          solution={<M>{'\\mathrm{Var}(X) = 7 - 4 = 3,\\quad \\mathrm{Var}(2X+5) = 4 \\times 3 = 12'}</M>}
        />
        <MCQ
          id="zero-cov"
          prompt={<>Two variables have covariance exactly 0. What can you conclude?</>}
          choices={[
            { t: 'They are independent', why: 'The U-shaped cloud in Figure 3 has zero covariance but y is determined by x.' },
            { t: 'There is no straight-line trend between them', ok: true, why: 'Covariance measures linear co-movement only. Curved dependence can still be present.' },
            { t: 'One of them has zero variance', why: 'That would force zero covariance, but zero covariance does not require it.' },
          ]}
        />
        <MCQ
          id="units"
          prompt={<>You convert x from metres to centimetres (multiply by 100). What happens to Cov(X, Y) and to the correlation?</>}
          choices={[
            { t: 'Both grow 100 times', why: 'Correlation divides by σ_X, which also grows 100 times, so it is unchanged.' },
            { t: 'Only the covariance grows', ok: true, why: 'Every rectangle is 100 times wider, so the covariance scales; dividing by σ_X cancels it in the correlation.' },
            { t: 'Neither changes', why: 'Each (x − x̄) is 100 times larger, so the covariance must change.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        For continuous variables every sum on this page becomes an integral, the area under a curve. The integrals lesson makes that precise and shows how areas under a density give probabilities and means.
      </Callout>
    </>
  )
}
