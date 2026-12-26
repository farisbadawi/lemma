import { angle, cosine, dot, norm, project } from '../math/linalg'
import { usePersistent } from '../lib/store'
import { Readout, Seg, Toggle, Icon } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { Arrow, Handle, Plot, type Scale } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const PRESETS: Record<string, { u: number[]; v: number[] }> = {
  Aligned: { u: [3, 1.5], v: [2, 1] },
  Perpendicular: { u: [2, 2], v: [-1.5, 1.5] },
  Opposite: { u: [2.5, 1], v: [-2, -0.8] },
  Obtuse: { u: [3, 0.5], v: [-1, 2.5] },
}

function arc(s: Scale, u: number[], v: number[], r: number) {
  const a1 = Math.atan2(u[1], u[0])
  let d = Math.atan2(v[1], v[0]) - a1
  while (d > Math.PI) d -= 2 * Math.PI
  while (d <= -Math.PI) d += 2 * Math.PI
  const p = (a: number) => `${s.x(r * Math.cos(a))} ${s.y(r * Math.sin(a))}`
  const R = s.x(r) - s.x(0)
  return `M${s.x(0)} ${s.y(0)} L${p(a1)} A ${R} ${R} 0 0 ${d > 0 ? 0 : 1} ${p(a1 + d)} Z`
}

export function DotFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('vectors', { u: [3, 1], v: [1, 2], proj: true, unit: false })
  const u = st.unit ? st.u.map((x) => x / (norm(st.u) || 1)) : st.u
  const v = st.unit ? st.v.map((x) => x / (norm(st.v) || 1)) : st.v
  const d = dot(u, v)
  const c = cosine(u, v)
  const th = (angle(u, v) * 180) / Math.PI
  const p = project(u, v)
  const sign = Math.abs(d) < 0.05 ? 'zero' : d > 0 ? 'positive' : 'negative'
  return (
    <Figure
      no={no}
      title="Two vectors, their dot product and projection"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\ca{\\vu}\\cdot\\cb{\\vv} = (\\ca{${fmt(u[0], 1)}})(\\cb{${fmt(v[0], 1)}}) + (\\ca{${fmt(u[1], 1)}})(\\cb{${fmt(v[1], 1)}}) = \\mathbf{${fmt(d)}}`, true) }} />
          <Readout
            rows={[
              [<Key c="ca" name="Length of u">{'\\|\\vu\\|'}</Key>, fmt(norm(u))],
              [<Key c="cb" name="Length of v">{'\\|\\vv\\|'}</Key>, fmt(norm(v))],
              [<>Cosine of the angle <M>{'\\cos\\theta = \\frac{\\vu\\cdot\\vv}{\\|\\vu\\|\\|\\vv\\|}'}</M></>, isNaN(c) ? 'undefined' : fmt(c, 3)],
              [<>Angle between them <M>\theta</M></>, isNaN(th) ? 'undefined' : fmt(th, 1) + '°'],
              [<Key c="cd">{'\\text{proj}_{\\vv}\\vu'}</Key>, `(${fmt(p[0])}, ${fmt(p[1])})`],
            ]}
          />
          <div className="hint">
            The dot product is <b style={{ color: sign === 'negative' ? 'var(--neg)' : sign === 'positive' ? 'var(--pos)' : 'var(--ink)' }}>{sign}</b>
            {sign === 'zero' ? ': the vectors are orthogonal.' : sign === 'positive' ? ': they point into the same half-plane (θ < 90°).' : ': they point apart (θ > 90°).'}
          </div>
        </>
      }
      foot={
        <>
          <Seg value="" label="Presets" options={Object.keys(PRESETS).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, ...PRESETS[k] }))} />
          <Toggle checked={st.proj} onChange={(b) => set((s) => ({ ...s, proj: b }))}>
            Projection
          </Toggle>
          <Toggle checked={st.unit} onChange={(b) => set((s) => ({ ...s, unit: b }))}>
            Normalize to unit length
          </Toggle>
        </>
      }
    >
      <Plot dom={[-4, 4, -4, 4]} equal maxH={460} label="Vectors u and v in the plane" xlabel="x₁" ylabel="x₂">
        {(s) => (
          <>
            {st.unit && <circle cx={s.x(0)} cy={s.y(0)} r={s.x(1) - s.x(0)} fill="none" stroke="var(--ink-4)" strokeDasharray="3 4" />}
            {!isNaN(c) && <path d={arc(s, u, v, 0.55)} fill="color-mix(in oklab, var(--ce) 16%, transparent)" stroke="var(--ce)" strokeWidth={1} />}
            {st.proj && (
              <>
                <line x1={s.x(-v[0] * 8)} y1={s.y(-v[1] * 8)} x2={s.x(v[0] * 8)} y2={s.y(v[1] * 8)} stroke="var(--cb)" strokeOpacity={0.18} strokeWidth={1} />
                <line x1={s.x(u[0])} y1={s.y(u[1])} x2={s.x(p[0])} y2={s.y(p[1])} stroke="var(--ink-3)" strokeDasharray="4 4" />
                <Arrow s={s} from={[0, 0]} to={p} color="var(--cd)" width={4} head={10} />
              </>
            )}
            <Arrow s={s} from={[0, 0]} to={v} color="var(--cb)" />
            <Arrow s={s} from={[0, 0]} to={u} color="var(--ca)" />
            <text x={s.x(u[0]) + 10} y={s.y(u[1]) - 10} style={{ font: 'italic 600 16px var(--serif)', fill: 'var(--ca)' }}>
              u
            </text>
            <text x={s.x(v[0]) + 10} y={s.y(v[1]) - 10} style={{ font: 'italic 600 16px var(--serif)', fill: 'var(--cb)' }}>
              v
            </text>
            <Handle s={s} x={u[0]} y={u[1]} color="var(--ca)" label="Vector u tip" onMove={(x, y) => set((q) => ({ ...q, unit: false, u: [+x.toFixed(2), +y.toFixed(2)] }))} />
            <Handle s={s} x={v[0]} y={v[1]} color="var(--cb)" label="Vector v tip" onMove={(x, y) => set((q) => ({ ...q, unit: false, v: [+x.toFixed(2), +y.toFixed(2)] }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => <DotFigure />

export default function Vectors() {
  return (
    <>
      <Question>How can a computer decide that two things (two documents, two images, two users) are similar, using nothing but arithmetic?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          A <Term t="vector">vector</Term> is an ordered list of numbers. Describe a song by how danceable, loud and acoustic it is, and the song becomes the list <M>{'(0.8, 0.6, 0.1)'}</M>.
          Every list of two numbers can also be drawn as an arrow from the origin, which lets geometry do the reasoning for us.
        </p>
        <p>
          Two questions about arrows turn out to matter constantly in machine learning: <em>how long is it?</em> (its <Term t="norm">norm</Term>) and <em>do two arrows point the same way?</em>{' '}
          A single operation, the <Term t="dot">dot product</Term>, answers the second and also gives the first. Multiply matching components, add the results. If both arrows lean the
          same way, most products are positive and the sum is large. If they lean in different directions, positive and negative products cancel.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            Drag <span className="c-b">v</span> until it is at a right angle to <span className="c-a">u</span>. What will <M>{'\\vu\\cdot\\vv'}</M> be?
          </>
        }
        answer={1}
        why="The dot product scores how much two arrows agree. At a right angle, neither has any part pointing the other's way, so the score is 0."
        options={['Large and positive', 'Exactly zero', 'Negative']}
        reveal="Try the Perpendicular preset, then nudge v either side of it and watch the sign flip."
      />
      <DotFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          Write a vector in <M>{'\\R^n'}</M> (the set of all lists of <M>n</M> real numbers) as <M>{'\\vu = (u_1, u_2, \\dots, u_n)'}</M>. The subscript <M>i</M> in{' '}
          <M>{'u_i'}</M> is an index: it names the <Term t="component">component</Term> in position <M>i</M>.
        </p>
        <MB>{'\\ca{\\vu}\\cdot\\cb{\\vv} \\;=\\; \\sum_{i=1}^{n} \\ca{u_i}\\,\\cb{v_i} \\;=\\; \\ca{u_1}\\cb{v_1} + \\ca{u_2}\\cb{v_2} + \\dots + \\ca{u_n}\\cb{v_n}'}</MB>
        <p>
          The symbol <M>{'\\sum_{i=1}^{n}'}</M> means “add the following term for <M>{'i = 1, 2, \\dots, n'}</M>”. The result is a single number, a <Term t="scalar">scalar</Term>. The length
          (Euclidean norm) is the dot product of a vector with itself, square-rooted, which is just Pythagoras in <M>n</M> dimensions:
        </p>
        <MB>{'\\|\\vu\\| = \\sqrt{\\vu\\cdot\\vu} = \\sqrt{u_1^2 + u_2^2 + \\dots + u_n^2}'}</MB>
        <p>The geometric meaning, derived below, is the one that makes the dot product useful:</p>
        <MB>{'\\ca{\\vu}\\cdot\\cb{\\vv} = \\|\\ca{\\vu}\\|\\,\\|\\cb{\\vv}\\|\\cos\\ce{\\theta}'}</MB>
        <p>
          where <M>{'\\ce{\\theta}'}</M> is the angle between the arrows. Since <M>{'\\cos\\theta'}</M> is positive below 90°, zero at 90° and negative beyond, the sign of the dot product
          tells you which way the vectors lean. Divide out the lengths and you get <Term t="cosine">cosine similarity</Term>, a pure measure of direction between −1 and 1:
        </p>
        <MB>{'\\cos\\theta = \\frac{\\vu\\cdot\\vv}{\\|\\vu\\|\\,\\|\\vv\\|}'}</MB>
        <p>
          Finally, the <Term t="projection">projection</Term> of <M>{'\\vu'}</M> onto <M>{'\\vv'}</M> (green in the figure) is the point on the line through <M>{'\\vv'}</M> closest to the tip of{' '}
          <M>{'\\vu'}</M>:
        </p>
        <MB>{'\\cd{\\text{proj}_{\\vv}\\vu} = \\frac{\\vu\\cdot\\vv}{\\vv\\cdot\\vv}\\,\\vv'}</MB>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Take <M>{'\\vu = (3, 1)'}</M> and <M>{'\\vv = (1, 2)'}</M>, the default position of Figure 1.
          </p>
          <ol>
            <li>
              Dot product: <M>{'3\\cdot 1 + 1\\cdot 2 = 5'}</M>.
            </li>
            <li>
              Lengths: <M>{'\\|\\vu\\| = \\sqrt{9+1} = \\sqrt{10} \\approx 3.162'}</M> and <M>{'\\|\\vv\\| = \\sqrt{1+4} = \\sqrt5 \\approx 2.236'}</M>.
            </li>
            <li>
              Cosine: <M>{'5 / (\\sqrt{10}\\sqrt5) = 5/\\sqrt{50} \\approx 0.707'}</M>, so <M>{'\\theta = 45^\\circ'}</M>.
            </li>
            <li>
              Projection: <M>{'\\frac{5}{5}(1, 2) = (1, 2)'}</M>. The projection lands exactly on the tip of <M>{'\\vv'}</M> here because <M>{'\\vu\\cdot\\vv = \\vv\\cdot\\vv = 5'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>Reset the figure and check each number against the readout.</p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why the geometric formula holds">
        <p>
          The algebraic definition (multiply and add) and the geometric one (lengths times cosine) look unrelated. They are linked by the law of cosines. Consider the triangle with sides{' '}
          <M>{'\\vu'}</M>, <M>{'\\vv'}</M> and <M>{'\\vu - \\vv'}</M>.
        </p>
        <Steps
          rows={[
            ['\\|\\vu-\\vv\\|^2 = \\|\\vu\\|^2 + \\|\\vv\\|^2 - 2\\|\\vu\\|\\|\\vv\\|\\cos\\theta', 'Law of cosines for the triangle with sides u, v and u − v. Geometry only.'],
            ['\\|\\vu-\\vv\\|^2 = (\\vu-\\vv)\\cdot(\\vu-\\vv)', 'The squared length of any vector is its dot product with itself.'],
            ['= \\vu\\cdot\\vu - 2\\,\\vu\\cdot\\vv + \\vv\\cdot\\vv', 'Expand like (a − b)². Valid because the dot product distributes over addition and u·v = v·u.'],
            ['= \\|\\vu\\|^2 - 2\\,\\vu\\cdot\\vv + \\|\\vv\\|^2', 'Rewrite u·u and v·v as squared lengths.'],
            ['\\Rightarrow\\; \\vu\\cdot\\vv = \\|\\vu\\|\\|\\vv\\|\\cos\\theta', 'Set the two expressions for ‖u − v‖² equal. ‖u‖² and ‖v‖² cancel; divide both sides by −2.'],
          ]}
        />
        <Deeper title="Deriving the projection formula">
          <p>
            We want the multiple <M>{'t\\vv'}</M> closest to <M>{'\\vu'}</M>. At the closest point the leftover piece <M>{'\\vu - t\\vv'}</M> must be perpendicular to <M>{'\\vv'}</M>: if it leaned
            along <M>{'\\vv'}</M> at all, sliding <M>t</M> would shorten it. Perpendicular means a zero dot product:
          </p>
          <Steps
            rows={[
              ['(\\vu - t\\vv)\\cdot\\vv = 0', 'The residual is orthogonal to the line (the dashed segment in the figure).'],
              ['\\vu\\cdot\\vv - t\\,(\\vv\\cdot\\vv) = 0', 'Distribute the dot product; t is a scalar so it factors out.'],
              ['t = \\dfrac{\\vu\\cdot\\vv}{\\vv\\cdot\\vv}', 'Solve for t (requires v ≠ 0).'],
            ]}
          />
          <p>
            Notice that <M>{'\\vv\\cdot\\vv'}</M> in the denominator cancels the length of <M>{'\\vv'}</M>: scaling <M>{'\\vv'}</M> up does not move the projection. Only its direction matters.
          </p>
        </Deeper>
        <Deeper title="Other norms: L1, L2 and L∞">
          <p>
            The Euclidean norm is the <M>{'L_2'}</M> norm. Machine learning also uses <M>{'\\|\\vu\\|_1 = \\sum_i |u_i|'}</M> (the “taxicab” distance, which encourages sparse weights in L1
            regularization) and <M>{'\\|\\vu\\|_\\infty = \\max_i |u_i|'}</M> (the size of the largest component, ignoring signs). The distance between two points is the norm of their difference,{' '}
            <M>{'d(\\vu,\\vv) = \\|\\vu - \\vv\\|'}</M>, and the choice of norm changes which points count as “near”, which matters for k-nearest neighbours and k-means.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Every linear model is a dot product.</strong> A linear regression computes <M>{'\\hat y = \\vw\\cdot\\vx + b'}</M>, and each unit in the first layer of a neural network computes the same thing before a nonlinear function is applied: weights times
            features, summed. A large positive weight means that raising this feature, with the others held fixed, raises the prediction a lot.
          </p>
          <p>
            <strong>Similarity search often runs on cosine similarity.</strong> Text and image embeddings are vectors with hundreds of components. Many retrieval systems find the stored vectors with
            the highest cosine similarity to a query vector.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Attention scores are dot products.</strong> In a transformer, how much one token attends to another starts as the dot product of a query vector and a key vector.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Expecting a vector out.</strong> The dot product of two vectors is a single number. Multiplying component by component without summing is a different operation (the
              elementwise or Hadamard product).
            </>,
            <>
              <strong>Reading a big dot product as “very similar”.</strong> Long vectors produce big dot products even at wide angles. Use cosine similarity when only direction should count.
            </>,
            <>
              <strong>Confusing orthogonal with opposite.</strong> Orthogonal vectors have dot product 0 (unrelated directions). Opposite vectors have cosine −1.
            </>,
            <>
              <strong>Dividing by a zero vector.</strong> Cosine similarity and projection onto <M>{'\\vv'}</M> are undefined when a vector is zero. The figure reports “undefined” rather than
              inventing a value.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="dot3"
          prompt={
            <>
              Compute <M>{'(2, -1, 3)\\cdot(4, 0, 1)'}</M>.
            </>
          }
          answer={11}
          tol={0}
          hint="Multiply matching components: 2·4, (−1)·0 and 3·1. Then add the three products."
          solution={<M>{'2\\cdot4 + (-1)\\cdot0 + 3\\cdot1 = 8 + 0 + 3 = 11'}</M>}
        />
        <NumQ
          id="cos"
          prompt={
            <>
              What is the cosine similarity of <M>{'(1, 0)'}</M> and <M>{'(1, 1)'}</M>? Give three decimals.
            </>
          }
          answer={0.7071}
          tol={0.002}
          hint="Dot product first (1), then divide by the product of the two lengths (1 and √2)."
          solution={
            <>
              <M>{'\\frac{1}{1\\cdot\\sqrt2} \\approx 0.707'}</M>, which is <M>{'\\cos 45^\\circ'}</M>.
            </>
          }
        />
        <MCQ
          id="scale"
          prompt={
            <>
              You double the length of <M>{'\\vv'}</M> without changing its direction. What happens to <M>{'\\vu\\cdot\\vv'}</M> and to the cosine similarity?
            </>
          }
          choices={[
            { t: 'Both double', why: 'Cosine similarity divides by ‖v‖, so the doubling cancels out of it.' },
            { t: 'The dot product doubles; the cosine similarity is unchanged', ok: true, why: 'u·v is linear in v, so it doubles. Cosine similarity divides by ‖v‖, which also doubles, so it is unchanged. That is exactly why it is used to compare directions.' },
            { t: 'Neither changes', why: 'The dot product does change: every term u_i v_i doubles.' },
            { t: 'The dot product is unchanged; the cosine similarity doubles', why: 'Cosine similarity is bounded between −1 and 1, so it cannot simply double.' },
          ]}
        />
        <MCQ
          id="linear"
          prompt={
            <>
              A linear model predicts <M>{'\\hat y = \\vw\\cdot\\vx + b'}</M>. An input <M>{'\\vx'}</M> is orthogonal to <M>{'\\vw'}</M>. What is the prediction?
            </>
          }
          choices={[
            { t: <M>{'\\hat y = 0'}</M>, why: 'Only the dot product vanishes. The bias is still added.' },
            { t: <M>{'\\hat y = b'}</M>, ok: true, why: 'Orthogonal means w·x = 0, so only the bias remains. Inputs orthogonal to w all get the same prediction, which is why the set of inputs with a given prediction is a line (or plane) perpendicular to w.' },
            { t: <M>{'\\hat y = \\|\\vw\\|'}</M>, why: 'The norm of w does not appear on its own in the model.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Dot products measure alignment between fixed arrows. The derivatives lesson asks how a function’s output changes as we move its input, which produces a new vector, the gradient, whose dot product
        with a direction gives the rate of change in that direction.
      </Callout>
    </>
  )
}
