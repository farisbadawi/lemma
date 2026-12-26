import { useMemo, useRef, useState } from 'react'
import { POPS, binsFor, drawSample, fractionWithin, histogram, meanOf, sdOf, spreadBySim, standardError, toDensity, type PopId, type Population } from '../math/clt'
import { mulberry32, normalPdf } from '../math/prob'
import { usePersistent } from '../lib/store'
import { REDUCED, useGlide } from '../ui/motion'
import { Icon, PlayBar, Readout, Seg, Slider, Toggle, useLoop } from '../ui/controls'
import { Callout, Deeper, Figure, InML, Key, MCQ, Mistakes, NumQ, Predict, Question, Section, Steps, Worked } from '../ui/lesson'
import { Handle, Plot, fnPath, pathOf, type Scale } from '../ui/Plot'
import { M, MB, fmt, tex } from '../ui/Tex'

const POP_OPTS = (Object.keys(POPS) as PopId[]).map((v) => ({ v, l: POPS[v].label }))
const CAP = { fontSize: 12, color: 'var(--ink-3)', margin: '2px 0 4px' }
const MAX_SAMPLES = 20000
const DROP_CSS = '@keyframes clt-drop{from{transform:translateY(calc(-1 * var(--drop)));opacity:.25}80%{opacity:1}to{transform:none;opacity:0}}'
const pct = (x: number) => (isNaN(x) ? 'none yet' : `${(x * 100).toFixed(1)}%`)

/** The population: a filled density curve, or lollipops for a discrete population. */
function PopShape({ s, pop }: { s: Scale; pop: Population }) {
  if (pop.pmf)
    return (
      <>
        {pop.pmf.x.map((x, i) => (
          <g key={x}>
            <line x1={s.x(x)} x2={s.x(x)} y1={s.y(0)} y2={s.y(pop.pmf!.p[i])} stroke="var(--cb)" strokeWidth={2} />
            <circle cx={s.x(x)} cy={s.y(pop.pmf!.p[i])} r={4.5} fill="var(--cb)" />
          </g>
        ))}
      </>
    )
  const [a, b] = pop.dom
  const pts = Array.from({ length: 161 }, (_, i) => a + ((b - a) * i) / 160).map((x) => [x, pop.pdf!(x)])
  return <path d={pathOf(s, [[a, 0], ...pts, [b, 0]])} fill="color-mix(in oklab, var(--cb) 12%, transparent)" stroke="var(--cb)" strokeWidth={1.6} />
}
const popTop = (pop: Population) => 1.25 * (pop.pmf ? Math.max(...pop.pmf.p) : Math.max(...Array.from({ length: 200 }, (_, i) => pop.pdf!(pop.dom[0] + ((pop.dom[1] - pop.dom[0]) * i) / 199))))

export function CLTFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('clt-fig1', { pop: 'exp' as PopId, n: 5, curve: true })
  const [means, setMeans] = useState<number[]>([])
  const [last, setLast] = useState<number[] | null>(null)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(8)
  const rng = useRef(mulberry32(1))
  const pop = POPS[st.pop] ?? POPS.exp
  const n = st.n
  const se = standardError(pop.sd, n)
  const clear = () => {
    setPlaying(false)
    setMeans([])
    setLast(null)
    rng.current = mulberry32(1)
  }
  const draw = (k: number) => {
    if (means.length >= MAX_SAMPLES) return setPlaying(false)
    let smp: number[] = []
    const add: number[] = []
    for (let i = 0; i < k; i++) {
      smp = drawSample(pop, n, rng.current)
      add.push(meanOf(smp))
    }
    setLast(smp)
    setMeans((m) => [...m, ...add])
  }
  useLoop(() => draw(1), playing, speed)

  const bins = useMemo(() => binsFor(pop, n), [pop, n])
  const dens = useMemo(() => toDensity(histogram(means, bins), means.length, bins.bw), [means, bins])
  const lastMean = last ? meanOf(last) : NaN
  const lastBin = last ? Math.floor((lastMean - bins.e0) / bins.bw) : -1
  const [seShown] = useGlide([se], se * 0.2)
  const peak = 1 / (seShown * Math.sqrt(2 * Math.PI))
  const top2 = 1.15 * Math.max(peak, ...dens)
  const top1 = popTop(pop)
  const sdM = sdOf(means)
  const within = fractionWithin(means, pop.mean, se)
  const [lo, hi] = pop.dom
  return (
    <Figure
      no={no}
      title="Draw a sample, record its mean, repeat"
      actions={
        <button className="btn ghost" onClick={() => (reset(), clear())}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.pop} label="Population" options={POP_OPTS} onChange={(p) => (set((s) => ({ ...s, pop: p })), clear())} />
          <Slider label="\text{sample size } n" value={n} min={1} max={100} step={1} digits={0} color="var(--ca)" onChange={(v) => (set((s) => ({ ...s, n: Math.max(1, Math.round(v)) })), clear())} />
          <div className="live" dangerouslySetInnerHTML={{ __html: tex(`\\text{SE} = \\frac{\\cb{\\sigma}}{\\sqrt{\\ca{n}}} = \\frac{\\cb{${fmt(pop.sd, 3)}}}{\\sqrt{\\ca{${n}}}} = \\cd{${fmt(se, 3)}}`, true) }} />
          <Readout
            rows={[
              [<Key c="cb" name="True mean">{'\\mu'}</Key>, fmt(pop.mean, 3)],
              ['Samples drawn', means.length],
              ['Mean of the means', isNaN(meanOf(means)) ? 'none yet' : fmt(meanOf(means), 3)],
              [<Key c="cd">{'\\text{sd of the means}'}</Key>, isNaN(sdM) ? 'none yet' : fmt(sdM, 3)],
              [<M>{'\\text{within } \\mu \\pm 2\\,\\text{SE}'}</M>, pct(within)],
            ]}
          />
          <div className="hint">
            {n === 1
              ? 'With n = 1 each “mean” is a single draw, so the histogram just copies the population.'
              : means.length < 50
                ? 'Press Play, or add 500 samples at once, and watch the green histogram fill in.'
                : `The means spread with sd ${fmt(sdM, 3)}; theory says σ/√n = ${fmt(se, 3)}. The population itself has sd ${fmt(pop.sd, 3)}.`}
          </div>
        </>
      }
      foot={
        <>
          <PlayBar playing={playing} onPlay={setPlaying} onStep={() => draw(1)} stepLabel="One sample" onReset={clear} speed={speed} onSpeed={setSpeed} counter={`${means.length} means`} />
          <button className="btn" disabled={playing} onClick={() => draw(500)}>
            <Icon name="plus" size={13} /> 500 samples
          </button>
          <Toggle checked={st.curve} onChange={(b) => set((s) => ({ ...s, curve: b }))}>
            Normal curve
          </Toggle>
        </>
      }
    >
      <style>{DROP_CSS}</style>
      <div style={CAP}>
        Population ({pop.label.toLowerCase()}) and the latest sample of <span className="c-a">n = {n}</span> draws
      </div>
      <Plot dom={[lo, hi, 0, top1]} aspect={3.4} maxH={170} label="Population distribution with the latest sample" xlabel="x">
        {(s) => (
          <>
            <PopShape s={s} pop={pop} />
            <line x1={s.x(pop.mean)} x2={s.x(pop.mean)} y1={s.y(0)} y2={s.y(top1)} stroke="var(--ink-3)" strokeDasharray="4 4" />
            <text x={s.x(pop.mean) + 5} y={s.y(top1) + 14} style={{ font: 'italic 13px var(--serif)', fill: 'var(--ink-2)' }}>
              μ
            </text>
            {last?.map((x, i) => (
              <circle key={i} cx={s.x(x)} cy={s.y(top1 * (0.06 + 0.3 * ((i * 0.618034) % 1)))} r={3.2} fill="var(--ink-2)" fillOpacity={0.7} />
            ))}
            {last && (
              <>
                <line x1={s.x(lastMean)} x2={s.x(lastMean)} y1={s.y(0)} y2={s.y(top1 * 0.62)} stroke="var(--cd)" strokeWidth={2.5} />
                <text x={s.x(lastMean)} y={s.y(top1 * 0.62) - 5} textAnchor="middle" style={{ font: 'italic 600 13px var(--serif)', fill: 'var(--cd)' }}>
                  x̄ = {fmt(lastMean, 2)}
                </text>
              </>
            )}
          </>
        )}
      </Plot>
      <div style={{ ...CAP, marginTop: 10 }}>
        Histogram of <span className="c-d">sample means</span>, one per sample
      </div>
      <Plot dom={[lo, hi, 0, top2]} aspect={2.6} maxH={240} label="Histogram of sample means" xlabel="sample mean x̄" ylabel="density">
        {(s) => (
          <>
            {dens.map((d, j) =>
              d > 0 ? (
                <rect
                  key={j}
                  x={s.x(bins.e0 + j * bins.bw) + 0.5}
                  y={s.y(d)}
                  width={Math.max(1, s.x(bins.e0 + (j + 1) * bins.bw) - s.x(bins.e0 + j * bins.bw) - 1)}
                  height={s.y(0) - s.y(d)}
                  fill="var(--cd)"
                  fillOpacity={j === lastBin ? 0.95 : 0.5}
                />
              ) : null,
            )}
            {st.curve && (
              <>
                {[-2, 2].map((k) => (
                  <line key={k} x1={s.x(pop.mean + k * se)} x2={s.x(pop.mean + k * se)} y1={s.y(0)} y2={s.y(top2)} stroke="var(--ce)" strokeOpacity={0.5} strokeDasharray="2 4" />
                ))}
                <path d={fnPath(s, (x) => normalPdf(x, pop.mean, seShown), 400)} fill="none" stroke="var(--ce)" strokeWidth={1.8} />
                <text x={s.x(pop.mean + seShown * 0.9) + 6} y={s.y(peak * 0.62)} style={{ font: 'italic 13px var(--serif)', fill: 'var(--ce)' }}>
                  Normal(μ, SE)
                </text>
                <text x={s.x(pop.mean + 2 * se) + 4} y={s.y(top2) + 14} style={{ font: '11px var(--sans)', fill: 'var(--ce)', opacity: 0.8 }}>
                  μ + 2 SE
                </text>
              </>
            )}
            {last && !REDUCED && speed <= 30 && lastBin >= 0 && lastBin < dens.length && (
              <circle
                key={means.length}
                cx={s.x(lastMean)}
                cy={s.y(dens[lastBin])}
                r={4.5}
                fill="var(--cd)"
                style={{ animation: `clt-drop ${Math.round(Math.min(420, 700 / speed))}ms cubic-bezier(.4,0,.9,.6) both`, ['--drop' as string]: `${s.y(dens[lastBin]) - s.pad.t}px` }}
              />
            )}
            <line x1={s.x(pop.mean)} x2={s.x(pop.mean)} y1={s.y(0)} y2={s.y(top2)} stroke="var(--ink-3)" strokeDasharray="4 4" />
          </>
        )}
      </Plot>
    </Figure>
  )
}

const NS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 32, 40, 50, 64, 80, 100]

export function SpreadFigure({ no }: { no?: string }) {
  const [st, set, reset] = usePersistent('clt-fig2', { pop: 'die' as PopId, n: 4, what: 'mean' as 'mean' | 'sum' })
  const pop = POPS[st.pop] ?? POPS.die
  const isMean = st.what === 'mean'
  const theory = (n: number) => (isMean ? pop.sd / Math.sqrt(n) : pop.sd * Math.sqrt(n))
  const sim = useMemo(() => spreadBySim(pop, NS, 1500, mulberry32(21), st.what), [pop, st.what])
  const here = useMemo(() => spreadBySim(pop, [st.n, 4 * st.n], 4000, mulberry32(5), st.what), [pop, st.n, st.what])
  const top = 1.12 * (isMean ? pop.sd : pop.sd * 10)
  const a = theory(st.n)
  const b = theory(4 * st.n)
  const sym = isMean ? '\\frac{\\cb{\\sigma}}{\\sqrt{\\ca{n}}}' : '\\cb{\\sigma}\\sqrt{\\ca{n}}'
  return (
    <Figure
      no={no}
      title={isMean ? 'Four times the data, half the spread' : 'Sums spread out; averages do not'}
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Seg value={st.pop} label="Population" options={POP_OPTS} onChange={(p) => set((s) => ({ ...s, pop: p }))} />
          <Seg value={st.what} label="Track" options={[{ v: 'mean', l: 'Average' }, { v: 'sum', l: 'Sum' }]} onChange={(w) => set((s) => ({ ...s, what: w }))} />
          <Slider label="\text{sample size } n" value={st.n} min={1} max={25} step={1} digits={0} color="var(--ca)" onChange={(v) => set((s) => ({ ...s, n: Math.max(1, Math.round(v)) }))} />
          <div
            className="live"
            dangerouslySetInnerHTML={{
              __html: tex(`\\begin{aligned}\\text{spread}(\\ca{${st.n}}) &= ${sym.replace('\\ca{n}', `\\ca{${st.n}}`)} = ${fmt(a, 3)}\\\\ \\text{spread}(\\ca{${4 * st.n}}) &= ${fmt(b, 3)} = ${isMean ? '\\tfrac12' : '2'}\\times ${fmt(a, 3)}\\end{aligned}`, true),
            }}
          />
          <Readout
            rows={[
              [<>Simulated at <span className="c-a">n = {st.n}</span></>, fmt(here[0], 3)],
              [<>Simulated at <span className="c-a">n = {4 * st.n}</span></>, fmt(here[1], 3)],
              ['Ratio', fmt(here[1] / here[0], 2)],
            ]}
          />
          <div className="hint">
            {isMean
              ? 'Each quadrupling of n halves the spread of the average. Going from n = 1 to 4 helps a lot; going from 25 to 100 buys the same halving at 25 times the cost.'
              : 'A sum of n draws spreads out like σ√n. Dividing by n (to get the average) shrinks that by a factor n, leaving σ/√n.'}
          </div>
        </>
      }
    >
      <Plot dom={[0, 102, 0, top]} aspect={1.7} maxH={380} label="Spread of the sample average or sum against n" xlabel="sample size n" ylabel={isMean ? 'sd of the average' : 'sd of the sum'}>
        {(s) => (
          <>
            <path d={fnPath(s, (n) => (n < 0.6 ? NaN : theory(n)), 300)} fill="none" stroke="var(--ce)" strokeWidth={1.8} />
            <text x={s.x(isMean ? 60 : 70)} y={s.y(theory(isMean ? 60 : 70)) + (isMean ? -10 : 18)} style={{ font: 'italic 14px var(--serif)', fill: 'var(--ce)' }}>
              {isMean ? 'σ/√n (theory)' : 'σ√n (theory)'}
            </text>
            <text x={s.x(isMean ? 66 : 52)} y={s.y(sim[NS.indexOf(isMean ? 64 : 50)]) + (isMean ? 22 : -14)} style={{ font: '12px var(--sans)', fill: 'var(--cd)' }}>
              simulated
            </text>
            {NS.map((n, i) => (
              <circle key={n} cx={s.x(n)} cy={s.y(sim[i])} r={3.5} fill="var(--cd)" />
            ))}
            {[st.n, 4 * st.n].map((n, i) => (
              <g key={i}>
                <line x1={s.x(0)} x2={s.x(n)} y1={s.y(theory(n))} y2={s.y(theory(n))} stroke="var(--ca)" strokeDasharray="4 4" strokeOpacity={0.6} />
                <line x1={s.x(n)} x2={s.x(n)} y1={s.y(0)} y2={s.y(theory(n))} stroke="var(--ca)" strokeDasharray="4 4" strokeOpacity={0.6} />
              </g>
            ))}
            <circle cx={s.x(4 * st.n)} cy={s.y(b)} r={6} fill="var(--sheet)" stroke="var(--ca)" strokeWidth={2} />
            <text x={s.x(4 * st.n) + 10} y={s.y(b) - 10} style={{ font: '12px var(--mono)', fill: 'var(--ca)' }}>
              n = {4 * st.n}: {fmt(b, 2)}
            </text>
            <text x={s.x(st.n) + 12} y={s.y(a) - 10} style={{ font: '12px var(--mono)', fill: 'var(--ca)' }}>
              n = {st.n}: {fmt(a, 2)}
            </text>
            <Handle s={s} x={st.n} y={a} color="var(--ca)" label="Sample size n" onMove={(x) => set((q) => ({ ...q, n: Math.max(1, Math.min(25, Math.round(x))) }))} />
          </>
        )}
      </Plot>
    </Figure>
  )
}

export const Lab = () => (
  <>
    <CLTFigure />
    <SpreadFigure />
  </>
)

export default function CLT() {
  return (
    <>
      <Question>A single measurement can be wildly lopsided and unpredictable. Why does the average of a batch of them almost always follow the same bell-shaped curve?</Question>

      <Section id="intuition" no="§1" title="Intuition">
        <p>
          Think of waiting times for a bus. Most waits are short, a few are very long: a lopsided (skewed) <em>population</em>. One wait tells you little. The average of 30 waits is far
          more predictable.
        </p>
        <p>
          The reason is cancellation. Inside an average, an unusually long wait is usually offset by some short ones. An extreme average needs many extremes at once, which is rare. So
          averages pile up near the true mean, and for large samples the pile takes the same bell shape for almost any population (its spread only has to be finite). That fact is the central limit theorem.
        </p>
      </Section>

      <Predict
        prompt={
          <>
            The population below is lopsided (exponential). Set <span className="c-a">n = 30</span> and draw many samples. What shape will the green histogram of sample means take?
          </>
        }
        answer={1}
        why="Each mean mixes 30 draws, so unusually high and low values mostly cancel. The means bunch up around the true average in a nearly symmetric bell, even though single values are lopsided."
        options={['Lopsided, like the population', 'A narrow, symmetric bell', 'Flat']}
        reveal="Start at n = 1, where each “mean” is a single draw and the histogram copies the population. Then raise n a step at a time and redraw."
      />
      <CLTFigure no="1" />

      <Section id="math" no="§2" title="The mathematics">
        <p>
          The population has a mean <M>{'\\cb{\\mu}'}</M> (its long-run average) and a standard deviation <M>{'\\cb{\\sigma}'}</M> (its typical distance from <M>{'\\mu'}</M>). A sample is{' '}
          <M>{'\\ca{n}'}</M> independent draws <M>{'x_1, \\dots, x_n'}</M>, and its mean is
        </p>
        <MB>{'\\cd{\\bar x} = \\frac{1}{\\ca{n}}\\sum_{i=1}^{\\ca{n}} x_i'}</MB>
        <p>
          Read it as “add up the <M>n</M> draws and divide by <M>n</M>”. The bar over <M>x</M> means “average”. Each new sample gives a different <M>{'\\bar x'}</M>, so{' '}
          <M>{'\\bar x'}</M> is itself random. Its centre and spread are:
        </p>
        <MB>{'\\E[\\cd{\\bar x}] = \\cb{\\mu}, \\qquad \\text{SE} = \\operatorname{sd}(\\cd{\\bar x}) = \\frac{\\cb{\\sigma}}{\\sqrt{\\ca{n}}}'}</MB>
        <p>
          In words: sample means are centred on the true mean, and their spread, called the <strong>standard error</strong> (SE), is the population spread divided by the square root of
          the sample size. <M>{'\\E[\\cdot]'}</M> means “the average over many repeats”.
        </p>
        <p>The central limit theorem adds the shape. For large enough <M>n</M>:</p>
        <MB>{'\\cd{\\bar x} \\;\\approx\\; \\ce{\\mathcal N}\\!\\left(\\cb{\\mu},\\; \\tfrac{\\cb{\\sigma}^2}{\\ca{n}}\\right), \\qquad \\ce{\\mathcal N}(m, s^2):\\; p(x) = \\frac{1}{s\\sqrt{2\\pi}}\\,e^{-\\frac{(x-m)^2}{2s^2}}'}</MB>
        <p>
          Read: “the sample mean is approximately Normal, centred on <M>{'\\mu'}</M>, with variance <M>{'\\sigma^2/n'}</M>”. <M>{'\\mathcal N(m, s^2)'}</M> is the bell curve with centre{' '}
          <M>m</M> and standard deviation <M>s</M> (the violet curve in Figure 1). For any bell curve, about 68% of the area lies within one <M>s</M> of the centre and 95% within two.
        </p>
      </Section>

      <Section id="worked" no="§3" title="Worked example">
        <Worked>
          <p style={{ margin: 0 }}>
            Roll a fair die <M>{'n = 4'}</M> times and average. How spread out are such averages?
          </p>
          <ol>
            <li>
              Mean of one roll: <M>{'\\mu = (1+2+3+4+5+6)/6 = 3.5'}</M>.
            </li>
            <li>
              Variance of one roll: average squared distance from 3.5, <M>{'\\sigma^2 = \\frac{2.5^2 + 1.5^2 + 0.5^2 + 0.5^2 + 1.5^2 + 2.5^2}{6} = \\frac{17.5}{6} \\approx 2.917'}</M>, so{' '}
              <M>{'\\sigma \\approx 1.708'}</M>.
            </li>
            <li>
              Standard error: <M>{'\\text{SE} = 1.708/\\sqrt4 = 0.854'}</M>.
            </li>
            <li>
              About 95% of averages land within <M>{'3.5 \\pm 2(0.854)'}</M>, that is between <M>{'1.79'}</M> and <M>{'5.21'}</M>.
            </li>
          </ol>
          <p style={{ margin: 0 }}>
            In Figure 1, choose Die, set <span className="c-a">n = 4</span> and add 500 samples twice. The live box shows SE = 0.854, the sd of the means lands close to it, and the
            “within μ ± 2 SE” readout sits near 95%.
          </p>
        </Worked>
      </Section>

      <Section id="derivation" no="§4" title="Why the spread shrinks like 1/√n">
        <p>
          Two facts about variance (squared spread) do all the work. Scaling a random quantity by <M>c</M> scales its variance by <M>{'c^2'}</M>. Adding independent quantities adds their
          variances.
        </p>
        <Steps
          rows={[
            ['\\operatorname{Var}(\\bar x) = \\operatorname{Var}\\!\\Big(\\tfrac1n \\textstyle\\sum_i x_i\\Big)', 'Definition of the sample mean.'],
            ['= \\tfrac{1}{n^2}\\operatorname{Var}\\!\\Big(\\textstyle\\sum_i x_i\\Big)', 'Pull out the constant 1/n; variance scales by its square.'],
            ['= \\tfrac{1}{n^2}\\textstyle\\sum_i \\operatorname{Var}(x_i)', 'The draws are independent, so the variance of the sum is the sum of the variances.'],
            ['= \\tfrac{1}{n^2}\\cdot n\\sigma^2 = \\tfrac{\\sigma^2}{n}', 'Each draw has the same variance σ², and there are n of them.'],
            ['\\operatorname{sd}(\\bar x) = \\sqrt{\\sigma^2/n} = \\sigma/\\sqrt n', 'Standard deviation is the square root of variance.'],
          ]}
        />
        <p>
          So the sum of <M>n</M> draws spreads like <M>{'\\sigma\\sqrt n'}</M>, and dividing by <M>n</M> leaves <M>{'\\sigma/\\sqrt n'}</M>. Switch Figure 2 between Sum and Average to see
          both.
        </p>
        <SpreadFigure no="2" />
        <Deeper title="Why a bell, and not some other shape?">
          <p>
            Lopsidedness is measured by skewness, <M>{'\\gamma = \\E[(x-\\mu)^3]/\\sigma^3'}</M>. Repeating the calculation above with cubes instead of squares gives{' '}
            <M>{'\\gamma(\\bar x) = \\gamma/\\sqrt n'}</M>: the exponential population has <M>{'\\gamma = 2'}</M>, so its averages of 100 have skewness 0.2, nearly symmetric. Every
            higher-order quirk of shape fades the same way, faster still.
          </p>
          <p style={{ margin: 0 }}>
            What survives is fixed by the mean and variance alone, and the one shape that is determined by just those two numbers and stays the same shape when you add independent copies is
            the Normal curve. That is why the limit is Gaussian.
          </p>
        </Deeper>
        <Deeper title="When the theorem fails">
          <p style={{ margin: 0 }}>
            It needs a finite <M>{'\\sigma'}</M> and independent draws. Heavy-tailed data (the Cauchy distribution has no finite variance) never settles: one huge draw can dominate any
            average. Positively correlated draws (consecutive days of stock prices, frames of one video) cancel less, so the true SE is larger than <M>{'\\sigma/\\sqrt n'}</M>. And with strong skew,
            “large enough <M>n</M>” can mean hundreds, not 30.
          </p>
        </Deeper>
      </Section>

      <Section id="ml" no="§5" title="Where this appears in ML">
        <InML>
          <p>
            <strong>Mini-batch gradients.</strong> Stochastic gradient descent averages per-example gradients over a batch of size <M>B</M>. The noise in that estimate shrinks like{' '}
            <M>{'1/\\sqrt B'}</M>, so a batch 4 times larger is only half as noisy.
          </p>
          <p>
            <strong>Error bars on test accuracy.</strong> Accuracy on <M>n</M> test examples is an average of 0/1 outcomes, with SE <M>{'\\sqrt{p(1-p)/n}'}</M>. With 400 examples and
            90% accuracy that is 1.5 points, so a 1-point “improvement” may be noise.
          </p>
          <p>
            <strong>Weight initialization.</strong> A neuron sums many weight-times-input terms, so its input is close to Normal with variance proportional to the number of inputs. Xavier
            and He initialization shrink the weights as layers get wider (He uses standard deviation <M>{'\\sqrt{2/\\text{fan-in}}'}</M>) so that this variance stays about the same from layer to layer.
          </p>
          <p style={{ margin: 0 }}>
            <strong>Monte Carlo estimates.</strong> Any expectation estimated by averaging <M>N</M> random samples (a reinforcement learning return, a variational bound) has error
            shrinking like <M>{'1/\\sqrt N'}</M>.
          </p>
        </InML>
      </Section>

      <Section id="mistakes" no="§6" title="Common mistakes">
        <Mistakes
          items={[
            <>
              <strong>Thinking the data become Normal.</strong> The population never changes shape. Only the distribution of the <em>average</em> becomes a bell. Figure 1’s top panel stays
              lopsided at every <M>n</M>.
            </>,
            <>
              <strong>Confusing σ with SE.</strong> <M>{'\\sigma'}</M> describes single draws; <M>{'\\sigma/\\sqrt n'}</M> describes averages. Collecting more data shrinks the SE but not{' '}
              <M>{'\\sigma'}</M>.
            </>,
            <>
              <strong>Expecting precision to grow linearly with data.</strong> Halving the error costs 4 times the data, and a tenfold improvement costs 100 times the data.
            </>,
            <>
              <strong>Treating n = 30 as magic.</strong> For a fair die, averages of 5 already look Normal; for very skewed data, 30 is not enough. Check the shape, do not assume it.
            </>,
          ]}
        />
      </Section>

      <Section id="check" no="§7" title="Check your understanding">
        <NumQ
          id="se"
          prompt={
            <>
              A population has <M>{'\\sigma = 12'}</M>. What is the standard error of the mean of a sample of <M>{'n = 36'}</M>?
            </>
          }
          answer={2}
          tol={0}
          hint="Divide σ by the square root of n."
          solution={<M>{'12/\\sqrt{36} = 12/6 = 2'}</M>}
        />
        <NumQ
          id="acc"
          prompt={
            <>
              A classifier gets 90% accuracy on 400 test examples. What is the standard error of that accuracy, <M>{'\\sqrt{p(1-p)/n}'}</M>? Give it as a decimal.
            </>
          }
          answer={0.015}
          tol={0.0005}
          hint="p(1 − p) = 0.9 × 0.1 = 0.09. Divide by 400, then take the square root."
          solution={
            <>
              <M>{'\\sqrt{0.09/400} = 0.3/20 = 0.015'}</M>, so roughly <M>{'90\\% \\pm 3\\%'}</M> at two standard errors.
            </>
          }
        />
        <MCQ
          id="halve"
          prompt="Your estimate from 100 samples is too noisy. How many samples do you need to halve its standard error?"
          choices={[
            { t: '200', why: 'Doubling n divides the SE by √2 ≈ 1.41, not by 2.' },
            { t: '400', ok: true, why: 'SE = σ/√n. To halve it, √n must double, so n must quadruple: 4 × 100 = 400.' },
            { t: '150', why: 'The SE depends on √n, so modest increases in n buy only modest reductions.' },
            { t: '10 000', why: 'That would cut the SE by a factor of 10, much more than needed.' },
          ]}
        />
        <MCQ
          id="shape"
          prompt="You collect 1000 waiting times (very skewed) and plot a histogram of them. What shape do you expect?"
          choices={[
            { t: 'Bell-shaped, because of the central limit theorem', why: 'The theorem is about averages of many draws. A histogram of individual draws shows the population, skew and all.' },
            { t: 'Skewed, like the population', ok: true, why: 'Individual draws follow the population. Only if you averaged them in groups and plotted those averages would a bell appear.' },
            { t: 'Flat', why: 'Nothing about sampling flattens a distribution. More data just makes the histogram trace the population more accurately.' },
          ]}
        />
      </Section>
      <Callout label="Where this leads">
        Here we knew the population and asked how samples behave. Maximum likelihood turns that around: given the data, which parameter values make it most probable? That question
        is where squared error and cross-entropy losses come from.
      </Callout>
    </>
  )
}
