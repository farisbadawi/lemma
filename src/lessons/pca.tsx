import { pca2 } from '../math/ml'
import { dot, mean, sub, type Vec } from '../math/linalg'
import { mulberry32, randn } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, Toggle } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

type Kind = 'Elongated' | 'Round' | 'Cross'
const KINDS: Kind[] = ['Elongated', 'Round', 'Cross']
const clamp = (v: number) => Math.max(-3.7, Math.min(3.7, v))

/** 20 points around (0.9, 0.6): a stretched cloud, a round cloud, or two thin perpendicular arms. */
function cloud(kind: Kind, seed: number): Vec[] {
  const r = mulberry32(seed)
  return Array.from({ length: 20 }, (_, i) => {
    const [a, sa, sb] = kind === 'Round' ? [0, 1, 1] : kind === 'Elongated' ? [0.5, 1.5, 0.4] : [i % 2 ? 0.6 : 0.6 + Math.PI / 2, 1.4, 0.1]
    const p = randn(r) * sa
    const q = randn(r) * sb
    return [0.9 + p * Math.cos(a) - q * Math.sin(a), 0.6 + p * Math.sin(a) + q * Math.cos(a)].map((v) => +clamp(v).toFixed(2))
  })
}

const INIT = { pts: cloud('Elongated', 7), kind: 'Elongated' as Kind, seed: 7, center: false, th: 100, mode: 'u' as 'pc1' | 'u' }

/** In the centred view the mean moves with every edit; solve for the raw point that lands exactly under the cursor. */
function place(s: typeof INIT, i: number, c: number[]) {
  if (!s.center) return c.map((v) => +v.toFixed(2))
  const m = mean(s.pts)
  const N = s.pts.length
  const raw = i < N ? c.map((v, d) => (v + m[d] - s.pts[i][d] / N) / (1 - 1 / N)) : c.map((v, d) => m[d] + (v * (N + 1)) / N)
  return raw.map((v) => +v.toFixed(2))
}

export function PCAFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('pca', INIT)
  const X = st.pts
  const n = X.length
  const P = pca2(X)
  // pca2 divides by n − 1; rescale by (n − 1)/n so every number here averages over n and the readouts add up exactly.
  const k = (n - 1) / n
  const C = P.C.map((r) => r.map((v) => v * k))
  const [l1, l2] = P.values.map((v) => Math.max(0, v * k))
  const [v1, v2] = P.vectors
  const mu = P.mu
  const total = C[0][0] + C[1][1]
  const th = (st.th * Math.PI) / 180
  const u = [Math.cos(th), Math.sin(th)]
  const t = X.map((x) => dot(sub(x, mu), u))
  const uProj = X.map((_, i) => [mu[0] + t[i] * u[0], mu[1] + t[i] * u[1]])
  const varU = t.reduce((s, ti) => s + ti * ti, 0) / n
  const errU = X.reduce((s, x, i) => s + (x[0] - uProj[i][0]) ** 2 + (x[1] - uProj[i][1]) ** 2, 0) / n
  const a1 = (((Math.atan2(v1[1], v1[0]) * 180) / Math.PI) % 180 + 180) % 180
  const dd = (((st.th - a1) % 180) + 180) % 180
  const gap = Math.min(dd, 180 - dd)
  const off = st.center ? mu : [0, 0]
  const D = (p: number[]) => [p[0] - off[0], p[1] - off[1]]
  const proj = st.mode === 'pc1' ? P.proj : uProj
  const pc = st.mode === 'pc1' ? 'var(--ca)' : 'var(--ce)'
  const setTh = (x: number, y: number) => {
    const m = D(mu)
    const a = (Math.atan2(y - m[1], x - m[0]) * 180) / Math.PI
    set((s) => ({ ...s, mode: 'u', th: +((((a % 180) + 180) % 180).toFixed(1)) }))
  }
  return (
    <Figure
      no={no}
      title="Principal directions, projections and reconstruction error"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`C = \\begin{pmatrix} ${fmt(C[0][0])} & ${fmt(C[0][1])} \\\\ ${fmt(C[1][0])} & ${fmt(C[1][1])} \\end{pmatrix}`, true) }} />
          <Readout
            rows={[
              [<Key c="ca" name="Variance along PC1">{'\\lambda_1'}</Key>, fmt(l1, 3)],
              [<Key c="cb" name="Variance along PC2">{'\\lambda_2'}</Key>, fmt(l2, 3)],
              [<>Total variance <M>{'\\operatorname{tr} C = \\lambda_1 + \\lambda_2'}</M></>, fmt(total, 3)],
              ['Explained by PC1', `${fmt(P.explained * 100, 1)}%`],
            ]}
          />
          <Slider label="\theta\ \text{(angle of the line)}" value={st.th} min={0} max={180} step={1} digits={0} color="var(--ce)" onChange={(v) => set((s) => ({ ...s, th: v, mode: 'u' }))} />
          <table className="readout">
            <tbody>
              {[
                ['', 'variance', 'error'],
                [<Key c="ce">{'\\text{your }\\vu'}</Key>, fmt(varU, 3), fmt(errU, 3)],
                [<Key c="ca" name="First principal direction">{'\\text{PC1 }\\vv_1'}</Key>, fmt(l1, 3), fmt(P.reconErr, 3)],
              ].map((r, i) => (
                <tr key={i}>
                  <td>{r[0]}</td>
                  <td style={{ textAlign: 'right', font: i ? '500 12.5px/1.2 var(--mono)' : undefined, color: i ? undefined : 'var(--ink-3)' }}>{r[1]}</td>
                  <td style={i ? undefined : { font: 'inherit', color: 'var(--ink-3)' }}>{r[2]}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <Readout rows={[[<>Variance kept + error lost <M>{'\\vu^\\top C\\vu + E(\\vu)'}</M></>, fmt(varU + errU, 3)]]} />
          <div className="hint">
            {gap < 0.5
              ? 'Your line sits on PC1: variance is at its maximum and reconstruction error at its minimum.'
              : `Your line is ${fmt(gap, 0)}° off PC1. It captures ${fmt(l1 - varU, 3)} less variance and pays ${fmt(errU - P.reconErr, 3)} more error: the same amount.`}
          </div>
        </>
      }
      foot={
        <>
          <Seg value={st.kind} label="Dataset" options={KINDS.map((q) => ({ v: q, l: q }))} onChange={(kind) => set((s) => ({ ...s, kind, pts: cloud(kind, s.seed) }))} />
          <button className="btn ghost" onClick={() => set((s) => ({ ...s, seed: s.seed + 1, pts: cloud(s.kind, s.seed + 1) }))}>
            <Icon name="shuffle" size={13} /> New data
          </button>
          <Toggle checked={st.center} onChange={(center) => set((s) => ({ ...s, center }))}>
            Center the data
          </Toggle>
          <Seg value={st.mode} label="Residuals to" options={[{ v: 'pc1', l: 'Residuals to PC1' }, { v: 'u', l: 'To your line' }]} onChange={(mode) => set((s) => ({ ...s, mode }))} />
          <button className="btn ghost" onClick={() => set((s) => ({ ...s, th: +a1.toFixed(1), mode: 'u' }))}>
            <Icon name="target" size={13} /> Snap to PC1
          </button>
        </>
      }
    >
      <Plot dom={[-4, 4, -4, 4]} equal maxH={470} label="Data points with mean, principal directions and projections" xlabel="x₁" ylabel="x₂" onBackground={(x, y) => set((s) => ({ ...s, pts: [...s.pts, place(s, s.pts.length, [x, y])] }))}>
        {(s) => {
          const m = D(mu)
          const full = (d: number[], color: string, w: number, op: number) => <line x1={s.x(m[0] - d[0] * 12)} y1={s.y(m[1] - d[1] * 12)} x2={s.x(m[0] + d[0] * 12)} y2={s.y(m[1] + d[1] * 12)} stroke={color} strokeWidth={w} strokeOpacity={op} />
          const tip = (d: number[], len: number) => [m[0] + d[0] * len, m[1] + d[1] * len]
          const lab = (d: number[], len: number, txt: string, color: string) => (
            <text x={s.x(tip(d, len + 0.35)[0])} y={s.y(tip(d, len + 0.35)[1]) + 4} textAnchor="middle" style={{ font: '600 13px var(--sans)', fill: color }}>
              {txt}
            </text>
          )
          return (
            <>
              {full(v1, 'var(--ca)', 1.5, 0.3)}
              {full(u, 'var(--ce)', 1.5, 0.75)}
              {X.map((x, i) => (
                <line key={'r' + i} x1={s.x(D(x)[0])} y1={s.y(D(x)[1])} x2={s.x(D(proj[i])[0])} y2={s.y(D(proj[i])[1])} stroke="var(--ink-3)" strokeDasharray="3 3" />
              ))}
              {proj.map((p, i) => (
                <circle key={'p' + i} cx={s.x(D(p)[0])} cy={s.y(D(p)[1])} r={3} fill={pc} />
              ))}
              {X.map((x, i) => (
                <Handle key={i} s={s} x={D(x)[0]} y={D(x)[1]} r={5} color="var(--ink-2)" label={`Point ${i + 1}`} onMove={(a, b) => set((o) => ({ ...o, pts: o.pts.map((p, j) => (j === i ? place(o, i, [a, b]) : p)) }))} />
              ))}
              <Arrow s={s} from={m} to={tip(v2, Math.sqrt(l2))} color="var(--cb)" width={3} />
              <Arrow s={s} from={m} to={tip(v1, Math.sqrt(l1))} color="var(--ca)" width={3} />
              {lab(v1, Math.sqrt(l1), 'PC1', 'var(--ca)')}
              {lab(v2, Math.sqrt(l2), 'PC2', 'var(--cb)')}
              <path d={`M${s.x(m[0]) - 6} ${s.y(m[1]) - 6}l12 12m0 -12l-12 12`} stroke="var(--sheet)" strokeWidth={5} strokeLinecap="round" />
              <path d={`M${s.x(m[0]) - 6} ${s.y(m[1]) - 6}l12 12m0 -12l-12 12`} stroke="var(--ink)" strokeWidth={2.2} strokeLinecap="round" />
              {[1, -1].map((sg) => (
                <Handle key={sg} s={s} x={tip(u, 2.6 * sg)[0]} y={tip(u, 2.6 * sg)[1]} r={6} shape="diamond" color="var(--ce)" label="Your direction (rotate)" onMove={setTh} />
              ))}
            </>
          )
        }}
      </Plot>
    </Figure>
  )
}

export const Lab = () => <PCAFigure />

export default function PCA() {
  return (
    <>
      <Question>A dataset has 768 numbers per example. Which few directions carry most of the information, and how do we find them without any labels?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Shine a light on a cloud of points so each one casts a shadow onto a line. The shadow is a one-number summary of a two-number point. On some lines the shadows stay well spread out;
          on others they pile up, and points that were far apart land on top of each other. One way to pick the best line: the one whose shadows are most spread out, that is, with the
          largest variance.
        </p>
        <p>
          A second way: draw the dashed gap from each point to its shadow. That gap is what the summary throws away. The best line could also be the one with the shortest gaps on average.
          Are these the same line? Principal component analysis (PCA) says yes, and the line it finds is the first <Term t="pc">principal component</Term>.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Rotate the <span className="c-e">violet line</span> (drag a diamond or use the <M>\theta</M> slider). At the angle where the dashed gaps are shortest, what is the variance along the
            line doing?
          </>
        }
        answer={0}
        why="Each point's distance from the centre is fixed. Whatever is not used up by the gap has to lie along the line. So the shortest gaps come with the largest spread along the line."
        options={['It is at its largest', 'It is at its smallest', 'No particular relation']}
        reveal="Watch the last violet readout row: variance plus error never changes, so when one is smallest the other is largest. Snap to PC1 lands on that angle."
      />
      <PCAFigure no="1" />

      <Section id="covariance" no="§2" title="Centering and the covariance matrix">
        <p>
          We have <M>n</M> data points <M>{'\\vx_1, \\dots, \\vx_n'}</M>, each a vector in <M>{'\\R^d'}</M> (<M>d</M> features; the figure has <M>n = 20</M>, <M>d = 2</M>). Their mean is{' '}
          <M>{'\\boldsymbol\\mu = \\frac1n\\sum_i \\vx_i'}</M> (the black cross). <strong>Centering</strong> subtracts it: <M>{'\\tilde{\\vx}_i = \\vx_i - \\boldsymbol\\mu'}</M>. Tick “Center the
          data” to see this: the cloud slides so its mean sits at the origin, and its shape does not change. We center because we care about how points spread around their middle, not
          where the middle is.
        </p>
        <p>
          The <Term t="covariance">covariance</Term> matrix collects every pairwise spread into one <M>d\times d</M> grid:
        </p>
        <MB>{'C = \\frac1n\\sum_{i=1}^n \\tilde{\\vx}_i\\tilde{\\vx}_i^{\\top}, \\qquad C_{jk} = \\frac1n\\sum_{i=1}^n \\tilde x_{ij}\\,\\tilde x_{ik}'}</MB>
        <p>
          Here <M>{'\\tilde x_{ij}'}</M> is feature <M>j</M> of centered point <M>i</M>, and <M>{'\\tilde{\\vx}\\tilde{\\vx}^\\top'}</M> is the outer product, the <M>d\times d</M> matrix whose
          entry <M>(j, k)</M> is <M>{'\\tilde x_j\\tilde x_k'}</M>. The diagonal entry <M>{'C_{jj}'}</M> is the variance of feature <M>j</M>. An off-diagonal entry is positive when two features
          rise together and negative when one rises as the other falls. <M>C</M> is symmetric, <M>{'C_{jk} = C_{kj}'}</M>, because multiplication does not care about order. Many libraries
          divide by <M>n - 1</M> instead of <M>n</M>; that scales every entry by the same factor and changes no direction.
        </p>
        <p>
          Now pick a unit direction <M>{'\\ce{\\vu}'}</M> (length 1, the violet line). The shadow of point <M>i</M> sits at signed distance <M>{'t_i = \\ce{\\vu}^\\top\\tilde{\\vx}_i'}</M> along
          it (the <Term t="projection">projection</Term> from the vectors lesson, simplified because <M>{'\\|\\vu\\| = 1'}</M>). The shadows have mean zero, since{' '}
          <M>{'\\frac1n\\sum_i \\vu^\\top\\tilde{\\vx}_i = \\vu^\\top\\big(\\frac1n\\sum_i\\tilde{\\vx}_i\\big) = \\vu^\\top\\mathbf 0'}</M>, so their variance is the mean of <M>{'t_i^2'}</M>:
        </p>
        <Steps
          rows={[
            ['\\tfrac1n\\textstyle\\sum_i t_i^2 = \\tfrac1n\\sum_i (\\ce{\\vu}^\\top\\tilde{\\vx}_i)(\\tilde{\\vx}_i^\\top\\ce{\\vu})', 'Write tᵢ² as tᵢ · tᵢ, and flip the second dot product: uᵀx̃ = x̃ᵀu.'],
            ['= \\ce{\\vu}^\\top\\Big(\\tfrac1n\\textstyle\\sum_i \\tilde{\\vx}_i\\tilde{\\vx}_i^\\top\\Big)\\ce{\\vu}', 'u is the same for every i, so it factors out of the sum (matrix products distribute over addition).'],
            ['= \\ce{\\vu}^\\top C\\,\\ce{\\vu}', 'The bracket is exactly the definition of C. One matrix answers “how spread out?” for every direction.'],
          ]}
        />
      </Section>

      <Section id="eigen" no="§3" title="Why the best direction is the top eigenvector">
        <p>
          We want the unit <M>{'\\vu'}</M> that makes <M>{'\\vu^\\top C\\vu'}</M> largest. One fact from linear algebra does the heavy lifting. The spectral theorem: a symmetric matrix has{' '}
          <M>d</M> <Term t="eigenvector">eigenvectors</Term> <M>{'\\vv_1, \\dots, \\vv_d'}</M> that are unit length and mutually <Term t="orthogonal">orthogonal</Term>, with real eigenvalues{' '}
          <M>{'\\ca{\\lambda_1} \\ge \\cb{\\lambda_2} \\ge \\dots \\ge \\lambda_d'}</M>, where <M>{'C\\vv_i = \\lambda_i\\vv_i'}</M>. Each <M>{'\\lambda_i = \\vv_i^\\top C\\vv_i'}</M> is the
          variance along <M>{'\\vv_i'}</M> (by §2), so none is negative.
        </p>
        <Steps
          rows={[
            ['C = \\textstyle\\sum_{i=1}^{d} \\lambda_i\\,\\vv_i\\vv_i^{\\top}', 'Rebuild C from its eigenvectors. Check: multiply both sides by v_j. Every term with i ≠ j dies because vᵢᵀvⱼ = 0, leaving λⱼvⱼ = Cvⱼ. Both sides agree on a basis, so they are equal.'],
            ['\\ce{\\vu} = \\textstyle\\sum_i c_i\\vv_i, \\quad c_i = \\vv_i^{\\top}\\ce{\\vu}', 'The eigenvectors form a basis, so u is some mix of them. Dot both sides with vᵢ: orthogonality kills every other term, leaving cᵢ.'],
            ['\\textstyle\\sum_i c_i^2 = \\ce{\\vu}^{\\top}\\ce{\\vu} = 1', 'Expand uᵀu = Σᵢ Σⱼ cᵢcⱼ vᵢᵀvⱼ. Only the i = j terms survive, each with vᵢᵀvᵢ = 1. Pythagoras in the eigenbasis; it equals 1 because u is a unit vector.'],
            ['\\ce{\\vu}^{\\top}C\\ce{\\vu} = \\textstyle\\sum_i \\lambda_i(\\ce{\\vu}^{\\top}\\vv_i)(\\vv_i^{\\top}\\ce{\\vu}) = \\sum_i \\lambda_i c_i^2', 'Substitute the first row for C and move u inside the sum. Each bracket is cᵢ.'],
            ['\\textstyle\\sum_i \\lambda_i c_i^2 \\le \\sum_i \\ca{\\lambda_1} c_i^2 = \\ca{\\lambda_1}', 'Replace every λᵢ by the largest one, λ₁. That cannot shrink the sum, because each cᵢ² ≥ 0. Then use Σ cᵢ² = 1.'],
            ['\\ce{\\vu} = \\pm\\ca{\\vv_1} \\;\\Rightarrow\\; \\ce{\\vu}^{\\top}C\\ce{\\vu} = \\ca{\\lambda_1}', 'Setting c₁ = ±1 and every other cᵢ = 0 reaches the bound. So v₁ maximizes the variance, and the maximum is λ₁.'],
          ]}
        />
        <p>
          Read the fourth row as a budget: <M>{'\\vu'}</M> has one unit of weight <M>{'c_i^2'}</M> to spread over the eigen-directions, and its variance is the weighted average of the{' '}
          <M>{'\\lambda_i'}</M>. An average never beats its largest entry. For the second component, demand <M>{'\\vu \\perp \\vv_1'}</M>, which forces <M>{'c_1 = 0'}</M>; the same argument then caps
          the variance at <M>{'\\cb{\\lambda_2}'}</M>, reached at <M>{'\\cb{\\vv_2}'}</M>. If <M>{'\\lambda_1 = \\lambda_2'}</M>, every mix of the two ties: that is the Round dataset, where PC1 points
          wherever the noise sends it. In the figure each arrow has length <M>{'\\sqrt{\\lambda_i}'}</M>, the standard deviation along it.
        </p>
      </Section>

      <Section id="recon" no="§4" title="Maximum variance is minimum error">
        <p>
          Summarize <M>{'\\tilde{\\vx}_i'}</M> by its shadow <M>{'t_i\\vu'}</M>. What is lost is the residual <M>{'\\mathbf r_i = \\tilde{\\vx}_i - t_i\\vu'}</M>, the dashed segment. The mean
          reconstruction error is <M>{'E(\\vu) = \\frac1n\\sum_i\\|\\mathbf r_i\\|^2'}</M>.
        </p>
        <Steps
          rows={[
            ['\\ce{\\vu}^{\\top}\\mathbf r_i = \\ce{\\vu}^{\\top}\\tilde{\\vx}_i - t_i\\,\\ce{\\vu}^{\\top}\\ce{\\vu} = t_i - t_i = 0', 'Use the definition of tᵢ and uᵀu = 1. The residual is perpendicular to the line.'],
            ['\\|\\tilde{\\vx}_i\\|^2 = \\|t_i\\ce{\\vu} + \\mathbf r_i\\|^2 = t_i^2 + 2t_i\\,\\ce{\\vu}^{\\top}\\mathbf r_i + \\|\\mathbf r_i\\|^2', 'Split x̃ᵢ into shadow plus residual and expand the square like (a + b)².'],
            ['= t_i^2 + \\|\\mathbf r_i\\|^2', 'The cross term is zero by the first row. Pythagoras: point, shadow and residual form a right triangle.'],
            ['\\tfrac1n\\textstyle\\sum_i\\|\\tilde{\\vx}_i\\|^2 = \\ce{\\vu}^{\\top}C\\ce{\\vu} + E(\\ce{\\vu})', 'Average over all points. The first term on the right is the variance along u (§2); the second is the definition of E(u).'],
            ['\\operatorname{tr} C = \\ce{\\vu}^{\\top}C\\ce{\\vu} + E(\\ce{\\vu})', 'The left side is Σⱼ (1/n) Σᵢ x̃ᵢⱼ², the sum of every feature’s variance: the diagonal of C added up, called its trace, tr C.'],
          ]}
        />
        <p>
          The total <M>{'\\operatorname{tr}C'}</M> depends only on the data, not on <M>{'\\vu'}</M>. Every bit of variance the line gains, the error loses, one for one. So maximizing variance and
          minimizing reconstruction error are the same problem, and <M>{'\\ca{\\vv_1}'}</M> solves both. The total also equals the sum of eigenvalues: take the trace of the first row of §3, and
          use <M>{'\\operatorname{tr}(\\vv\\vv^\\top) = \\sum_j v_j^2 = \\|\\vv\\|^2 = 1'}</M>. The share kept by the first <M>k</M> components is the <Term t="explained">explained variance</Term>:
        </p>
        <MB>{'\\text{explained}(k) = \\frac{\\ca{\\lambda_1} + \\dots + \\lambda_k}{\\lambda_1 + \\dots + \\lambda_d}'}</MB>
        <p>
          In two dimensions, keeping PC1 leaves error <M>{'\\operatorname{tr}C - \\ca{\\lambda_1} = \\cb{\\lambda_2}'}</M>: compare <M>{'E(\\vv_1)'}</M> with <M>{'\\lambda_2'}</M> in the readout.
        </p>
      </Section>

      <Section id="worked" no="§5" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Take <M>{'C = \\begin{pmatrix}2 & 1\\\\ 1 & 2\\end{pmatrix}'}</M>: two features, each with variance 2, rising together.
          </p>
          <ol>
            <li>
              Total variance: <M>{'\\operatorname{tr}C = 2 + 2 = 4'}</M>.
            </li>
            <li>
              Eigenvalues: <M>{'C\\vv = \\lambda\\vv'}</M> has a nonzero solution only when <M>{'\\det(C - \\lambda I) = 0'}</M> (<M>I</M> is the identity). Here <M>{'(2-\\lambda)^2 - 1 = 0'}</M>, so{' '}
              <M>{'2 - \\lambda = \\pm 1'}</M>, giving <M>{'\\ca{\\lambda_1} = 3'}</M> and <M>{'\\cb{\\lambda_2} = 1'}</M>. They sum to 4, the trace.
            </li>
            <li>
              Eigenvectors: <M>{'C(1,1)^\\top = (3,3)^\\top'}</M>, so <M>{'\\ca{\\vv_1} = (1,1)/\\sqrt2'}</M>. <M>{'C(1,-1)^\\top = (1,-1)^\\top'}</M>, so <M>{'\\cb{\\vv_2} = (1,-1)/\\sqrt2'}</M>.
            </li>
            <li>
              Explained variance: <M>{'3/(3+1) = 75\\%'}</M>. The best line leaves error <M>{'\\lambda_2 = 1'}</M>.
            </li>
            <li>
              Compare the <M>{'x_1'}</M>-axis, <M>{'\\vu = (1, 0)'}</M>: <M>{'\\vu^\\top C\\vu = C_{11} = 2'}</M>, so <M>{'E(\\vu) = 4 - 2 = 2'}</M>, twice the optimal error.
            </li>
          </ol>
        </Worked>
        <Deeper title="PCA through the SVD">
          <p>
            Stack the centered points as the rows of an <M>{'n\\times d'}</M> matrix <M>{'\\tilde X'}</M>. Then <M>{'C = \\frac1n\\tilde X^\\top\\tilde X'}</M>, because row <M>i</M> contributes{' '}
            <M>{'\\tilde{\\vx}_i\\tilde{\\vx}_i^\\top'}</M>. The singular value decomposition writes <M>{'\\tilde X = USV^\\top'}</M>: <M>U</M> and <M>V</M> have orthonormal columns and{' '}
            <M>S</M> is diagonal with singular values <M>{'s_1 \\ge s_2 \\ge \\dots \\ge 0'}</M>. Substituting, and using <M>{'U^\\top U = I'}</M>:
          </p>
          <MB>{'C = \\tfrac1n VSU^\\top USV^\\top = V\\Big(\\tfrac{S^2}{n}\\Big)V^\\top'}</MB>
          <p>
            That is the eigen-decomposition: the columns of <M>V</M> are the principal directions and <M>{'\\lambda_i = s_i^2/n'}</M>. The coordinates along the components are{' '}
            <M>{'\\tilde XV = US'}</M>. Libraries often use the SVD (scikit-learn does, except when examples far outnumber features) because forming <M>{'\\tilde X^\\top\\tilde X'}</M> squares the singular values, which loses precision in the small
            components, and because truncated SVD finds the top <M>k</M> without computing all <M>d</M>.
          </p>
        </Deeper>
        <Deeper title="Standardizing features first">
          <p>
            Divide each centered feature by its standard deviation <M>{'\\sigma_j = \\sqrt{C_{jj}}'}</M>. The covariance of the result is the correlation matrix,{' '}
            <M>{'R_{jk} = C_{jk}/(\\sigma_j\\sigma_k)'}</M>, with ones on the diagonal, so no feature dominates because of its units. Standardize when features are measured in different units
            (metres and dollars). Skip it when they share a meaningful scale, such as pixel intensities, where it would blow up the noise in nearly constant pixels.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Dimensionality reduction.</strong> Keep the top <M>k</M> components and feed each example's <M>k</M> coordinates to the next model. The 784 pixels of an MNIST digit shrink to
            50 numbers that keep over 80% of the variance, which speeds up k-nearest neighbours and is the usual first step before t-SNE.
          </p>
          <p>
            <strong>Visualizing embeddings.</strong> Project 768-dimensional text embeddings onto PC1 and PC2 and plot them. It is fast, deterministic and linear, so distances along the axes
            mean something.
          </p>
          <p>
            <strong>Whitening.</strong> Rotate into the principal basis and divide coordinate <M>i</M> by <M>{'\\sqrt{\\lambda_i}'}</M>. The result has covariance <M>I</M>: uncorrelated features
            with unit variance, which makes gradient descent better conditioned.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Compression.</strong> Store the mean, <M>k</M> directions and <M>k</M> coordinates per example instead of all <M>d</M> numbers. “Eigenfaces” rebuild face images as the mean face
            plus a few principal faces.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Forgetting to center.</strong> Without subtracting <M>{'\\boldsymbol\\mu'}</M>, the matrix <M>{'\\frac1n\\sum\\vx_i\\vx_i^\\top'}</M> mixes in the offset. When the mean is far from the origin, the top eigenvector
              points from the origin toward the mean instead of along the spread. scikit-learn centers for you; a hand-written SVD does not.
            </>,
            <>
              <strong>Mixing units without standardizing.</strong> PCA chases variance, and variance depends on units. Salary in dollars (variance around <M>{'10^8'}</M>) next to age in years
              (around 100) gives a PC1 that is simply salary.
            </>,
            <>
              <strong>Expecting PCA to find curved or multiple structures.</strong> PCA is linear: it only finds straight directions through the mean. Try the Cross dataset: every point lies on one of
              two clean lines, yet one straight direction can follow only one of them. PC1 misses a large share of the variance (often around 40%) and says nothing about the second line.
            </>,
            <>
              <strong>Reading meaning into the sign.</strong> If <M>{'\\vv'}</M> is a unit eigenvector, so is <M>{'-\\vv'}</M>, with the same eigenvalue. Two libraries, or two runs, can flip a
              component and every coordinate along it. Align signs before comparing components.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="pca-explained"
          prompt={
            <>
              A dataset has covariance <M>{'C = \\begin{pmatrix}9 & 0\\\\ 0 & 1\\end{pmatrix}'}</M>. What fraction of the variance does PC1 explain? Give a decimal.
            </>
          }
          answer={0.9}
          tol={0.002}
          hint="For a diagonal matrix the eigenvalues are the diagonal entries (C·(1,0) = 9·(1,0)). Divide the largest by their sum."
          solution={
            <>
              <M>{'9/(9+1) = 0.9'}</M>. PC1 is the <M>{'x_1'}</M>-axis.
            </>
          }
        />
        <NumQ
          id="pca-error"
          prompt={
            <>
              For <M>{'C = \\begin{pmatrix}5 & 2\\\\ 2 & 2\\end{pmatrix}'}</M>, what is the mean reconstruction error when you keep only PC1?
            </>
          }
          answer={1}
          tol={0.002}
          hint="The error is tr C − λ₁, which is λ₂. Solve det(C − λI) = (5 − λ)(2 − λ) − 4 = 0."
          solution={
            <>
              <M>{'\\lambda^2 - 7\\lambda + 6 = 0'}</M>, so <M>{'\\lambda = 6'}</M> or <M>1</M>. The error is <M>{'7 - 6 = 1 = \\lambda_2'}</M>.
            </>
          }
        />
        <MCQ
          id="pca-units"
          prompt="Two features: height in millimetres (variance about 10,000) and weight in kilograms (variance about 100), with correlation 0.5. Without standardizing, where does PC1 point?"
          choices={[
            { t: 'Almost exactly along the height axis', ok: true, why: 'PCA maximizes variance, and height’s variance is 100 times larger only because of its units. The covariance is 0.5 · 100 · 10 = 500, which tilts PC1 by just about 3°. After standardizing, PC1 becomes (1, 1)/√2.' },
            { t: 'Along the diagonal (1, 1)/√2, because the features are correlated', why: 'That is the answer after standardizing. Before, the scale difference swamps the correlation.' },
            { t: 'Along the weight axis', why: 'Weight has the smaller variance, so a line along it captures less, not more.' },
          ]}
        />
        <MCQ
          id="pca-round"
          prompt="On a round cloud, λ₁ ≈ λ₂. What does PC1 tell you?"
          choices={[
            { t: 'The single most important direction in the data', why: 'With equal eigenvalues the bound in §3 is a tie: every direction captures about the same variance.' },
            { t: 'Very little: its direction is set by sampling noise', ok: true, why: 'Pick the Round dataset and press New data a few times. PC1 swings around. With only 20 points it often explains 55% to 75% by chance, although the true share is 50%.' },
            { t: 'That the data needs centering again', why: 'Centering moves the mean, not the shape. The eigenvalues stay equal.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        PCA summarizes data with a few directions, without labels. k-means is the other classic unsupervised tool: instead of directions, it summarizes data with a few representative points.
      </Callout>
    </>
  )
}
