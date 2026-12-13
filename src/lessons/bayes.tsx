import { bayesTest } from '../math/prob'
import { usePersistent } from '../lib/store'
import { Icon, Readout, Seg, Slider, Toggle } from '../ui/controls'
import { Callout, Deeper, Figure, InML, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Term, Worked } from '../ui/lesson'
import { M, MB, fmt, tex } from '../ui/Tex'

const FN_FILL = 'color-mix(in oklab, var(--ca) 24%, var(--paper))'
const TN_FILL = 'color-mix(in oklab, var(--cb) 13%, var(--paper))'
const TXT = { font: '500 12.5px var(--mono)', fill: 'var(--ink-2)' }
const PRESETS: Record<string, { prev: number; sens: number; spec: number }> = {
  'Rare disease': { prev: 0.001, sens: 0.99, spec: 0.95 },
  'Common condition': { prev: 0.3, sens: 0.85, spec: 0.9 },
  'Spam filter': { prev: 0.45, sens: 0.97, spec: 0.99 },
}
const pct = (x: number) => `${(x * 100).toFixed(x < 0.1 ? 2 : 1)}%`
const sig = (x: number) => String(+x.toPrecision(3))
const signed = (x: number) => (x >= 0 ? `+ \\cc{${fmt(x)}}` : `- \\cc{${fmt(-x)}}`)

/** Split n whole units among fractions that sum to 1 (largest remainder), so the counts always add up to n. */
function alloc(fr: number[], n: number) {
  const raw = fr.map((f) => f * n)
  const out = raw.map(Math.floor)
  const order = raw.map((r, i) => [r - Math.floor(r), i]).sort((a, b) => b[0] - a[0])
  for (let k = 0, left = n - out.reduce((a, b) => a + b, 0); left > 0; k++, left--) out[order[k % 4][1]]++
  return out
}

export function TestFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('bayes', { prev: 0.01, sens: 0.9, spec: 0.91, nat: false })
  const r = bayesTest(st.prev, st.sens, st.spec)
  const cats = [
    { k: 'TP', n: 'true positive', v: r.tp, fill: 'var(--ca)' },
    { k: 'FP', n: 'false positive', v: r.fp, fill: 'var(--cb)' },
    { k: 'FN', n: 'false negative', v: r.fn, fill: FN_FILL },
    { k: 'TN', n: 'true negative', v: r.tn, fill: TN_FILL },
  ]
  const n10k = alloc(cats.map((c) => c.v), 10000)
  const post = st.nat ? n10k[0] / Math.max(1, n10k[0] + n10k[1]) : r.posterior
  const W = 400, T = 26, H = 250, BY = T + H + 34
  const wD = Math.max(st.prev * W, 5) // a 0.1% column would be half a pixel, so it is widened to stay visible
  const hTP = st.sens * H, hFP = Math.max((1 - st.spec) * H, 1.5)
  const rects = [[0, T, wD, hTP], [wD, T, W - wD, hFP], [0, T + hTP, wD, H - hTP], [wD, T + hFP, W - wD, H - hFP]]
  let idx = 0
  const grid = alloc(cats.map((c) => c.v), 1000).map((cnt) => {
    let d = ''
    for (let j = 0; j < cnt; j++, idx++) d += `M${(idx % 40) * 10} ${T + Math.floor(idx / 40) * 10}h8.6v8.6h-8.6z`
    return d
  })
  const num = st.nat
    ? `&= \\frac{\\ca{${n10k[0]}}}{\\ca{${n10k[0]}}+\\cb{${n10k[1]}}}`
    : `&= \\frac{\\ca{${sig(st.sens)}\\cdot${sig(st.prev)}}}{\\ca{${sig(st.sens)}\\cdot${sig(st.prev)}}+\\cb{${sig(1 - st.spec)}\\cdot${sig(1 - st.prev)}}}\\\\ &= \\frac{\\ca{${sig(r.tp)}}}{\\ca{${sig(r.tp)}}+\\cb{${sig(r.fp)}}}`
  const per100 = Math.round(post * 100)
  return (
    <Figure
      no={no}
      title="A diagnostic test as areas: who tests positive, and who is sick"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}P(D\\mid +) &= \\frac{\\ca{\\text{TP}}}{\\ca{\\text{TP}}+\\cb{\\text{FP}}}\\\\ ${num} = \\cd{${fmt(post, 3)}}\\end{aligned}`, true) }} />
          <Slider label="\text{prevalence } P(D)" value={st.prev} min={0.001} max={0.5} log digits={3} onChange={(prev) => set((s) => ({ ...s, prev }))} />
          <Slider label="\text{sensitivity } P(+\mid D)" value={st.sens} min={0.5} max={0.999} digits={3} color="var(--ca)" onChange={(sens) => set((s) => ({ ...s, sens }))} />
          <Slider label="\text{specificity } P(-\mid \neg D)" value={st.spec} min={0.5} max={0.999} digits={3} color="var(--cb)" onChange={(spec) => set((s) => ({ ...s, spec }))} />
          <Readout
            rows={[
              [<M>{'P(+)\\text{, tested positive}'}</M>, pct(r.pPos)],
              ['Accuracy', pct(r.tp + r.tn)],
              [<M>{'P(D\\mid -)\\text{, missed}'}</M>, pct(r.negPosterior)],
              [<>Likelihood ratio <M>{'\\text{LR} = P(+\\mid D)/P(+\\mid\\neg D)'}</M></>, fmt(st.sens / (1 - st.spec), 1)],
            ]}
          />
          <div className="hint">
            Of every 100 people who test positive, {per100 < 1 ? 'fewer than 1 is' : `about ${per100} ${per100 === 1 ? 'is' : 'are'}`} sick. {st.prev * W < 5 && !st.nat && 'The D column is drawn wider than scale so you can see it.'}
          </div>
        </>
      }
      foot={
        <>
          <Seg value="" label="Presets" options={Object.keys(PRESETS).map((k) => ({ v: k, l: k }))} onChange={(k) => set((s) => ({ ...s, ...PRESETS[k] }))} />
          <Toggle checked={st.nat} onChange={(nat) => set((s) => ({ ...s, nat }))}>
            Natural frequencies (out of 10,000)
          </Toggle>
        </>
      }
    >
      <svg viewBox={`0 0 ${W} ${BY + 24}`} width="100%" role="img" aria-label={`Area diagram: ${pct(post)} of positive results are true positives`} style={{ display: 'block', overflow: 'visible' }}>
        {st.nat ? (
          <>
            <text x={0} y={16} style={TXT}>1,000 squares, 10 people each</text>
            {grid.map((d, i) => <path key={i} d={d} fill={cats[i].fill} />)}
          </>
        ) : (
          <>
            <text x={0} y={16} style={TXT}>D {pct(st.prev)}</text>
            <text x={W} y={16} textAnchor="end" style={TXT}>¬D {pct(1 - st.prev)}</text>
            {rects.map(([x, y, w, h], i) => (
              <g key={i}>
                <rect x={x} y={y} width={w} height={h} fill={cats[i].fill} stroke="var(--sheet)" strokeWidth={0.75} />
                {w >= 76 && h >= 18 && (
                  <text x={x + w / 2} y={y + h / 2 + 4.5} textAnchor="middle" style={{ ...TXT, fill: i < 2 ? 'var(--sheet)' : 'var(--ink)' }}>
                    {cats[i].k} {pct(cats[i].v)}
                  </text>
                )}
              </g>
            ))}
            {rects.slice(0, 2).map(([x, y, w, h], i) => <rect key={i} x={x} y={y} width={w} height={h} fill="none" stroke="var(--ink)" strokeWidth={2} />)}
          </>
        )}
        <text x={0} y={BY - 8} style={TXT}>tested +: {st.nat ? `${(n10k[0] + n10k[1]).toLocaleString()} people` : pct(r.pPos)}, side by side</text>
        <text x={W} y={BY - 8} textAnchor="end" style={{ ...TXT, fill: 'var(--cd)' }}>red share {pct(post)}</text>
        <rect x={0} y={BY} width={post * W} height={22} fill="var(--ca)" />
        <rect x={post * W} y={BY} width={(1 - post) * W} height={22} fill="var(--cb)" />
        <rect x={0} y={BY} width={W} height={22} fill="none" stroke="var(--ink)" strokeWidth={2} />
      </svg>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 14px', fontSize: 12.5, color: 'var(--ink-2)', paddingTop: 8 }}>
        {cats.map((c, i) => (
          <span key={c.k} style={{ whiteSpace: 'nowrap' }}>
            <i className="swatch" style={{ background: c.fill, boxShadow: 'inset 0 0 0 1px var(--rule)' }} />
            <b>{c.k}</b> {c.n}: {st.nat ? n10k[i].toLocaleString() : pct(c.v)}
          </span>
        ))}
      </div>
    </Figure>
  )
}

export function SeqFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('bayes-seq', { prior: 0.01, sens: 0.9, spec: 0.91, res: [1, 1, 1] })
  const lrP = st.sens / (1 - st.spec), lrN = (1 - st.sens) / st.spec
  const ps = [st.prior]
  st.res.forEach((pos) => {
    const b = bayesTest(ps[ps.length - 1], st.sens, st.spec)
    ps.push(pos ? b.posterior : b.negPosterior)
  })
  const lo = ps.map((p) => Math.log(p / (1 - p)))
  const W = 400, T = 20, H = 170, X0 = 34, slot = (W - X0) / 4
  return (
    <Figure
      no={no}
      title="Updating again: yesterday's posterior is today's prior"
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\begin{aligned}\\text{logit}(p_3) &= \\ce{${fmt(lo[0])}} ${lo.slice(1).map((l, i) => signed(l - lo[i])).join(' ')}\\\\ &= \\cd{${fmt(lo[3])}}\\\\ p_3 = \\sigma(\\cd{${fmt(lo[3])}}) &= \\cd{${fmt(ps[3], 3)}}\\end{aligned}`, true) }} />
          <Slider label="\text{prior } P(D)" value={st.prior} min={0.001} max={0.5} log digits={3} color="var(--ce)" onChange={(prior) => set((s) => ({ ...s, prior }))} />
          <Slider label="\text{sensitivity } P(+\mid D)" value={st.sens} min={0.5} max={0.999} digits={3} color="var(--ca)" onChange={(sens) => set((s) => ({ ...s, sens }))} />
          <Slider label="\text{specificity } P(-\mid \neg D)" value={st.spec} min={0.5} max={0.999} digits={3} color="var(--cb)" onChange={(spec) => set((s) => ({ ...s, spec }))} />
          <Readout
            rows={[
              [<>Positive test: ratio and its log <M>{'\\text{LR}_+,\\ \\ln\\text{LR}_+'}</M></>, `${fmt(lrP, 1)}, ${fmt(Math.log(lrP))}`],
              [<>Negative test: ratio and its log <M>{'\\text{LR}_-,\\ \\ln\\text{LR}_-'}</M></>, `${fmt(lrN, 3)}, ${fmt(Math.log(lrN))}`],
            ]}
          />
          <div className="hint">Each result multiplies the odds by its likelihood ratio, so it adds a fixed step to the log-odds. That only holds if the tests err independently once disease status is known.</div>
        </>
      }
      foot={st.res.map((v, i) => (
        <span key={i} style={{ display: 'inline-flex', gap: 6, alignItems: 'center' }}>
          Test {i + 1}
          <Seg value={v} label={`Result of test ${i + 1}`} options={[{ v: 1, l: '+' }, { v: 0, l: '−' }]} onChange={(n) => set((s) => ({ ...s, res: s.res.map((q, j) => (j === i ? n : q)) }))} />
        </span>
      ))}
    >
      <svg viewBox={`0 0 ${W} ${T + H + 58}`} width="100%" role="img" aria-label={`Probability of disease: ${ps.map(pct).join(', ')}`} style={{ display: 'block' }}>
        {[0, 0.5, 1].map((t) => (
          <g key={t}>
            <line x1={X0} x2={W} y1={T + H * (1 - t)} y2={T + H * (1 - t)} stroke="var(--rule)" strokeDasharray={t === 0.5 ? '4 4' : undefined} />
            <text x={X0 - 6} y={T + H * (1 - t) + 4} textAnchor="end" style={TXT}>{t}</text>
          </g>
        ))}
        <text x={0} y={T + H + 34} style={{ ...TXT, fontSize: 10.5 }}>logit</text>
        {ps.map((p, i) => {
          const x = X0 + i * slot
          return (
            <g key={i}>
              <rect x={x + 12} y={T + H * (1 - p)} width={slot - 24} height={Math.max(H * p, 1)} rx={3} fill={i ? 'var(--cd)' : 'var(--ce)'} />
              <text x={x + slot / 2} y={T + H * (1 - p) - 5} textAnchor="middle" style={{ ...TXT, fill: 'var(--ink)' }}>{pct(p)}</text>
              <text x={x + slot / 2} y={T + H + 17} textAnchor="middle" style={TXT}>{i ? `test ${i}: ${st.res[i - 1] ? '+' : '−'}` : 'prior'}</text>
              <text x={x + slot / 2} y={T + H + 34} textAnchor="middle" style={TXT}>{fmt(lo[i]).replace('-', '−')}</text>
              {i > 0 && <text x={x} y={T + H + 52} textAnchor="middle" style={{ ...TXT, fill: 'var(--cc)' }}>{(lo[i] - lo[i - 1] >= 0 ? '+' : '−') + fmt(Math.abs(lo[i] - lo[i - 1]))}</text>}
            </g>
          )
        })}
      </svg>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <TestFigure />
    <SeqFigure />
  </>
)

export default function Bayes() {
  return (
    <>
      <Question>A test catches 90% of people who have a disease and clears 91% of people who don’t. You test positive. How likely is it that you have the disease?</Question>
      <Section id="intuition" no="§1" title="Intuition: base rates">
        <p>
          Most people answer “about 90%”. If 1 in 100 people have the disease, the real answer is about 9%. The gap comes from the <strong>base rate</strong>: how common the condition is before
          any test. Healthy people vastly outnumber sick ones, so a small false-alarm rate applied to the huge healthy group produces more positives than the small sick group can.
        </p>
        <p>
          Picture 10,000 people. 100 are sick and the test catches 90 of them. 9,900 are healthy, and 9% of them, 891 people, still test positive. Of the 981 positives only 90 are sick:{' '}
          <M>{'90/981 \\approx 9.2\\%'}</M>. Bayes’ theorem is this counting argument written as a formula, so it works for any numbers.
        </p>
      </Section>
      <Predict
        prompt="Pick the Rare disease preset: 1 in 1,000 people are sick, the test catches 99% of them, and only 5% of healthy people get a false alarm. What share of positives are really sick?"
        options={['About 95%', 'About 50%', 'Under 5%']}
        reveal="True positives cover 0.099% of the square, false positives 4.995%. So P(D | +) = 0.099 / (0.099 + 4.995) ≈ 1.9%. The red sliver is tiny next to the blue strip."
      />
      <TestFigure no="1" />

      <Section id="language" no="§2" title="The language of probability">
        <p>
          The <strong>sample space</strong> <M>{'\\Omega'}</M> is the set of all possible outcomes; here, every person who could be picked at random. An <strong>event</strong> is a subset of{' '}
          <M>{'\\Omega'}</M>, such as <M>D</M> (“has the disease”) or <M>+</M> (“tests positive”). <M>{'\\neg D'}</M>, read “not D”, is everyone outside <M>D</M>.
        </p>
        <p>
          <M>{'P(A)'}</M> is a number from 0 to 1 giving how much of the total probability lies inside <M>A</M>, with <M>{'P(\\Omega) = 1'}</M> and <M>{'P(\\neg A) = 1 - P(A)'}</M>. In Figure
          9.1 probability is area: the whole rectangle has area 1. The <strong>joint probability</strong> <M>{'P(A, B)'}</M> is the chance that both happen, the area where they overlap. The red
          TP rectangle is <M>{'\\ca{P(D, +)}'}</M>.
        </p>
        <p>
          The <Term t="conditional">conditional probability</Term> of <M>A</M> given <M>B</M> (the bar <M>{'\\mid'}</M> reads “given”) is
        </p>
        <MB>{'P(A\\mid B) = \\frac{P(A, B)}{P(B)}, \\qquad P(B) > 0.'}</MB>
        <p>
          Geometrically: throw away everything outside <M>B</M>, treat <M>B</M> as the whole world, and ask what fraction of it is also <M>A</M>. Dividing by <M>{'P(B)'}</M> rescales{' '}
          <M>B</M> to area 1. In the figure, <M>{'P(D\\mid +)'}</M> is the red share of the two outlined rectangles, which the bar underneath lays side by side.
        </p>
        <p>
          Multiplying both sides by <M>{'P(B)'}</M> gives the <strong>product rule</strong>, <M>{'P(A, B) = P(A\\mid B)\\,P(B)'}</M>. That is how the figure is built: the TP rectangle has width{' '}
          <M>{'P(D)'}</M> (the prevalence) and height <M>{'P(+\\mid D)'}</M> (the <strong>sensitivity</strong>). The FP rectangle has width <M>{'P(\\neg D)'}</M> and height{' '}
          <M>{'P(+\\mid\\neg D)'}</M>, the false-positive rate. That equals 1 minus the <strong>specificity</strong> <M>{'P(-\\mid\\neg D)'}</M>, the share of healthy people the test clears.
        </p>
        <p>
          Because <M>D</M> and <M>{'\\neg D'}</M> split <M>{'\\Omega'}</M> into two pieces that do not overlap, every positive lands in exactly one of them. Adding the two pieces gives the{' '}
          <strong>law of total probability</strong>:
        </p>
        <MB>{'P(+) = \\ca{P(+\\mid D)\\,P(D)} + \\cb{P(+\\mid \\neg D)\\,P(\\neg D)}'}</MB>
      </Section>

      <Section id="bayes" no="§3" title="Bayes’ theorem">
        <p>We want <M>{'P(D\\mid +)'}</M> but the test’s maker reports <M>{'P(+\\mid D)'}</M>. Bayes’ theorem converts one into the other.</p>
        <Steps
          rows={[
            ['P(D, +) = P(D\\mid +)\\,P(+)', 'Product rule: the definition of P(D | +), multiplied through by P(+).'],
            ['P(D, +) = P(+\\mid D)\\,P(D)', 'The same rule with the roles swapped. “D and +” is the same event as “+ and D”: the same red rectangle.'],
            ['P(D\\mid +)\\,P(+) = P(+\\mid D)\\,P(D)', 'Both right-hand sides equal P(D, +), so they equal each other.'],
            ['P(D\\mid +) = \\frac{P(+\\mid D)\\,P(D)}{P(+)}', 'Divide by P(+), which is above zero as long as someone tests positive. This is Bayes’ theorem.'],
            ['= \\frac{\\ca{P(+\\mid D)P(D)}}{\\ca{P(+\\mid D)P(D)} + \\cb{P(+\\mid\\neg D)P(\\neg D)}}', 'Expand P(+) with the law of total probability: positives come from the sick (red) or the healthy (blue).'],
          ]}
        />
        <p>
          Nothing here is special to diseases. For any hypothesis <M>H</M> and evidence <M>E</M>, the four pieces have names:
        </p>
        <MB>{'\\cd{\\underbrace{P(H\\mid E)}_{\\text{posterior}}} = \\frac{\\overbrace{P(E\\mid H)}^{\\text{likelihood}}\\;\\overbrace{P(H)}^{\\text{prior}}}{\\underbrace{P(E)}_{\\text{evidence}}}'}</MB>
        <p>
          The <Term t="prior">prior</Term> is your belief before the evidence. The <Term t="likelihood">likelihood</Term> is how well the hypothesis predicts the evidence. The{' '}
          <Term t="posterior">posterior</Term> is your belief after. The evidence term <M>{'P(E)'}</M> only rescales so the posteriors of all hypotheses add to 1.
        </p>
        <Worked>
          <p style={{ margin: 0 }}>Prevalence 1%, sensitivity 90%, specificity 91% (the default of Figure 9.1).</p>
          <ol>
            <li>True positives: <M>{'\\ca{0.9 \\times 0.01 = 0.009}'}</M>.</li>
            <li>False positives: <M>{'\\cb{(1 - 0.91) \\times 0.99}'}</M> <M>{'= \\cb{0.0891}'}</M>.</li>
            <li>All positives: <M>{'P(+) = 0.009 + 0.0891'}</M> <M>{'= 0.0981'}</M>.</li>
            <li>Posterior: <M>{'P(D\\mid +) = 0.009 / 0.0981'}</M> <M>{'\\approx \\cd{0.092}'}</M>. In counts: 90 sick positives out of 981 positives per 10,000 people.</li>
          </ol>
          <p style={{ margin: 0 }}>A positive result raised the probability tenfold, from 1% to 9.2%, yet most positives are still healthy.</p>
        </Worked>
      </Section>

      <Section id="sequential" no="§4" title="Updating again">
        <p>
          After one positive, this patient’s probability is 0.092. A second test should start from there: the posterior becomes the new prior. With the default numbers, two positives give
          50.3% and three give 91.0%. Flip a result to negative and watch the probability fall.
        </p>
        <SeqFigure no="2" />
        <Deeper title="The odds form, and why updates add up in log-odds">
          <p>
            The <Term t="odds">odds</Term> of an event are <M>{'O = p/(1-p)'}</M>. Write Bayes’ theorem once for <M>D</M> and once for <M>{'\\neg D'}</M>, then divide:
          </p>
          <Steps
            rows={[
              ['\\frac{P(D\\mid +)}{P(\\neg D\\mid +)} = \\frac{P(+\\mid D)\\,P(D)/P(+)}{P(+\\mid \\neg D)\\,P(\\neg D)/P(+)}', 'Bayes’ theorem for each hypothesis, one divided by the other.'],
              ['= \\cc{\\frac{P(+\\mid D)}{P(+\\mid\\neg D)}}\\cdot\\frac{P(D)}{P(\\neg D)}', 'P(+) cancels, so we never need to compute it.'],
              ['O_{\\text{post}} = \\cc{\\text{LR}}\\cdot O_{\\text{prior}}', 'Name the pieces: posterior odds equal the likelihood ratio LR times the prior odds.'],
              ['\\ln O_{\\text{post}} = \\ln O_{\\text{prior}} + \\cc{\\ln\\text{LR}}', 'Take natural logs: the log of a product is the sum of the logs.'],
            ]}
          />
          <p>
            <M>{'\\ln O'}</M> is the <Term t="logit">logit</Term>. Each test that is independent of the others given <M>D</M> adds its own <M>{'\\cc{\\ln\\text{LR}}'}</M>. With LR = 0.9/0.09 = 10,
            each positive adds <M>{'\\ln 10 \\approx 2.30'}</M>. Starting from <M>{'\\ln(1/99) \\approx -4.60'}</M>, three positives reach <M>{'2.31'}</M>, and the sigmoid{' '}
            <M>{'\\sigma(z) = 1/(1+e^{-z})'}</M> turns that back into <M>{'0.910'}</M>. Logistic regression computes <M>{'z = b + \\sum_j w_j x_j'}</M>, the same shape: the bias plays the prior
            log-odds and each feature adds a weight of evidence.
          </p>
        </Deeper>
      </Section>

      <Section id="independence" no="§5" title="Independence and conditional independence">
        <p>
          Events <M>A</M> and <M>B</M> are <strong>independent</strong> when <M>{'P(A, B) = P(A)\\,P(B)'}</M>, which is the same as <M>{'P(A\\mid B) = P(A)'}</M>: learning <M>B</M> tells you
          nothing about <M>A</M>. Two fair dice: the chance both show 6 is <M>{'\\tfrac16\\cdot\\tfrac16 = \\tfrac1{36}'}</M>.
        </p>
        <p>
          <M>A</M> and <M>B</M> are <strong>conditionally independent given</strong> <M>C</M> when <M>{'P(A, B\\mid C) = P(A\\mid C)\\,P(B\\mid C)'}</M>. Two test results are a good example. Once
          you know whether the patient is sick, one result tells you nothing about the other, so <M>{'P(+_1, +_2\\mid D) = 0.9 \\times 0.9 = 0.81'}</M>. But without knowing <M>D</M> they are
          linked: a first positive makes disease likelier, which makes a second positive likelier. With 1% prevalence,
        </p>
        <MB>{'P(+_2\\mid +_1) = \\frac{0.01(0.81) + 0.99(0.0081)}{0.0981} \\approx 0.164 \\;>\\; P(+_2) = 0.0981.'}</MB>
        <p>
          Figure 9.2 multiplies the likelihoods of the three tests, which is exactly the conditional independence assumption. <strong>Naive Bayes</strong> makes the same assumption about
          words: given the class, each word is independent, so <M>{'P(w_1, \\dots, w_n\\mid \\text{spam}) = \\prod_i P(w_i\\mid\\text{spam})'}</M>. It is “naive” because words like “free” and
          “offer” clearly travel together, but it turns an impossible table of word combinations into one count per word.
        </p>
      </Section>

      <Section id="ml" no="§6" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Naive Bayes spam filters.</strong> Score an email by <M>{'\\ln P(\\text{spam}) + \\sum_i \\ln P(w_i\\mid\\text{spam})'}</M> and the same for “not spam”, using word counts from
            labelled mail. Working in logs turns a product of many small numbers into a sum that does not underflow.
          </p>
          <p>
            <strong>MAP estimation.</strong> For model parameters <M>{'\\theta'}</M> and data, <M>{'P(\\theta\\mid\\text{data}) \\propto P(\\text{data}\\mid\\theta)\\,P(\\theta)'}</M>, where{' '}
            <M>{'\\propto'}</M> means “proportional to”: <M>{'P(\\text{data})'}</M> does not depend on <M>{'\\theta'}</M>, so it can be dropped when comparing values of <M>{'\\theta'}</M>.
            Maximum a posteriori (MAP) training maximizes log-likelihood plus log-prior. A Gaussian prior on the weights contributes <M>{'-\\|\\vw\\|^2/2s^2'}</M> (with <M>s</M> the prior’s
            standard deviation), which is L2 regularization.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Class imbalance and precision.</strong> A classifier’s precision, TP/(TP + FP), is exactly <M>{'P(D\\mid +)'}</M>. A fraud model with 99% sensitivity and 99% specificity on
            data where 0.1% of transactions are fraud has 99% accuracy but only about 9% precision: most alerts are false. Report precision and recall, not accuracy.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§7" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Swapping <M>{'P(A\\mid B)'}</M> and <M>{'P(B\\mid A)'}</M>.</strong> “99% of sick people test positive” is <M>{'P(+\\mid D)'}</M>, not <M>{'P(D\\mid +)'}</M>. Courts call this
              the prosecutor’s fallacy.
            </>,
            <>
              <strong>Ignoring the base rate.</strong> The Rare disease test gives a 1.9% posterior at 0.1% prevalence and 95% at 50% prevalence. Without <M>{'P(D)'}</M> there is no answer.
            </>,
            <>
              <strong>Assuming independence.</strong> Rerunning a test on the same sample repeats the same error. Multiplying likelihoods as if the results were independent overstates the
              evidence.
            </>,
            <>
              <strong>Treating a posterior as certainty.</strong> 91% after three positives still means 9 in 100 such patients are healthy, and the number is only as good as the prior and
              likelihoods that went in.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§8" title="Check your understanding">
        <NumQ
          id="cond"
          prompt={<>30% of emails contain the word “free”, and 12% of emails contain “free” and are spam. What is <M>{'P(\\text{spam}\\mid\\text{free})'}</M>?</>}
          answer={0.4}
          tol={0.002}
          hint="A conditional probability is the joint probability divided by the probability of the condition."
          solution={<><M>{'0.12 / 0.30 = 0.4'}</M>. Among emails with “free”, 40% are spam.</>}
        />
        <NumQ
          id="post"
          prompt={<>Prevalence 2%, sensitivity 95%, specificity 90%. What is <M>{'P(D\\mid +)'}</M>, as a decimal?</>}
          answer={0.1624}
          tol={0.005}
          hint="TP = 0.95 × 0.02 and FP = (1 − 0.90) × 0.98. Divide TP by TP + FP."
          solution={<><M>{'0.019 / (0.019 + 0.098) \\approx 0.162'}</M>. Per 10,000 people: 190 sick positives against 980 healthy ones.</>}
        />
        <MCQ
          id="flip"
          prompt="A test has 99% sensitivity. Sam tests positive. What can you say about the chance Sam has the disease?"
          choices={[
            { t: 'It is 99%', why: '99% is P(+ | D), the chance a sick person tests positive. Sam’s chance is P(D | +), which flips the condition.' },
            { t: 'It cannot be found without the prevalence and the false-positive rate', ok: true, why: 'Bayes’ theorem needs P(D) and P(+ | ¬D) as well. With 0.1% prevalence and 5% false positives it is only about 1.9%.' },
            { t: 'It is 1%, since 1% of results are wrong', why: 'Sensitivity says nothing about how often healthy people test positive, and false positives drive the answer.' },
          ]}
        />
        <MCQ
          id="rerun"
          prompt="A lab reruns the same test on the same blood sample and it is positive again. Why might this raise P(D) less than Figure 9.2 shows?"
          choices={[
            { t: 'Bayes’ theorem can only be applied once', why: 'It can be applied as often as new evidence arrives; that is what sequential updating is.' },
            { t: 'Whatever caused a false positive in that sample likely causes it again, so the results are not independent given D', ok: true, why: 'Figure 9.2 multiplies likelihoods, which assumes conditional independence. A repeated error carries little new evidence.' },
            { t: 'The prior should be reset to the prevalence before each test', why: 'That throws away the first result. The issue is the dependence between results, not the order of updating.' },
          ]}
        />
      </Section>
      <Callout label="Up next">
        Bayes’ theorem updates belief about one yes-or-no question. Next, entropy measures how uncertain a whole distribution is, and cross-entropy scores how well predicted probabilities match
        what happened: the loss most classifiers minimize.
      </Callout>
    </>
  )
}
