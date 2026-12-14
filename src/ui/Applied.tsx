import { usePersistent } from '../lib/store'
import { Icon, Readout, Slider } from './controls'
import { Figure, Question, Section, Predict, Steps, Worked, InML, Mistakes, NumQ, MCQ } from './lesson'
// Ask learners to repair a plausible error before leaving the lesson.
const repairs: Record<string, [string, string, string, string]> = {
  testing: [
    '“p = 0.03 means a 3% chance the null is true.” What needs fixing?',
    'Condition on the null and calculate a tail probability.',
    'Change 3% to 97%.',
    'Neither tail gives the probability of a hypothesis. Assume the null and ask how extreme the data are.',
  ],
  bootstrap: [
    '“I shuffled all rows and every mean matched.” How would you fix the experiment?',
    'Draw with replacement.',
    'Shuffle many more times.',
    'Reordering keeps the sum fixed. Replacement lets rows repeat or disappear.',
  ],
  data: [
    '“My category codes are red = 1, blue = 2 and green = 3. Green counts three times as much as red.” How should a linear model treat unordered colors?',
    'Give each color its own indicator.',
    'Divide all codes by three.',
    'Rescaling keeps an artificial ordering. Indicators allow separate effects.',
  ],
  shift: [
    '“The new error is the average of day and night error.” Which correction works when the groups differ in size?',
    'Weight each rate by its share of new images.',
    'Use the smaller of the two rates.',
    'Each image should contribute once. A simple average silently assumes equal group sizes.',
  ],
  fairness: [
    '“Two groups have the same number of false alarms, so their false positive rates match.” What else do we need?',
    'The number of good messages in each group.',
    'The number of spam messages in each group.',
    'False alarms are counted among actual negatives. Their group sizes are the denominators.',
  ],
  explain: [
    '“Shuffling a feature hurts prediction, so changing it will change the outcome.” What is justified?',
    'The model relies on the feature on these examples.',
    'The feature causes the outcome.',
    'A feature can be a proxy for another factor. A shuffle tests model reliance.',
  ],
}
type Instrument = { label: string; start: number; max: number; result: string; calc: (x: number) => number }
type Props = { id: string; figures: Instrument[] }
function Experiment({ id, f, no }: { id: string; f: Instrument; no: number }) {
  const [{ x }, set, reset] = usePersistent(id + '-' + no, { x: f.start })
  const values = Array.from({ length: f.max }, (_, i) => f.calc(i + 1))
  const max = Math.max(...values) || 1
  const W = 520, H = 250, base = 204, top = 34
  const slot = W / f.max
  const bw = Math.max(3, Math.min(34, slot * 0.72))
  const h = (v: number) => Math.max(2, ((base - top) * v) / max)
  const cx = (x - 0.5) * slot
  return (
    <Figure
      no={String(no)}
      title={f.result}
      actions={
        <button className="btn ghost" onClick={reset}>
          <Icon name="reset" size={13} /> Reset
        </button>
      }
      side={
        <>
          <Slider tex={false} label={f.label} value={x} min={1} max={f.max} step={1} digits={0} color="var(--ca)" onChange={(v) => set({ x: v })} />
          <Readout
            rows={[
              [f.result, String(+f.calc(x).toFixed(4))],
              ['Tallest bar on the chart', String(+Math.max(...values).toFixed(3))],
            ]}
          />
          <div className="hint">Drag the slider or click any bar. The vermilion bar is the value you picked.</div>
        </>
      }
    >
      <svg className="bars" viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={f.result + ' for each value of ' + f.label}>
        <line x1={0} x2={W} y1={base + 0.5} y2={base + 0.5} stroke="var(--rule)" />
        {values.map((v, i) => (
          <rect
            key={i}
            x={(i + 0.5) * slot - bw / 2}
            y={base - h(v)}
            width={bw}
            height={h(v)}
            rx={Math.min(4, bw / 3)}
            fill={i + 1 === x ? 'var(--ca)' : 'var(--cb)'}
            opacity={i + 1 === x ? 1 : 0.42}
            onClick={() => set({ x: i + 1 })}
          />
        ))}
        <text className="v" x={Math.max(26, Math.min(W - 26, cx))} y={base - h(values[x - 1]) - 9} textAnchor="middle">
          {+values[x - 1].toFixed(3)}
        </text>
        <text x={slot / 2} y={base + 20} textAnchor="middle">
          1
        </text>
        <text x={W - slot / 2} y={base + 20} textAnchor="middle">
          {f.max}
        </text>
        <text x={W / 2} y={H - 6} textAnchor="middle">
          {f.label}
        </text>
      </svg>
    </Figure>
  )
}
export function Experiments({ id, figures }: Props) {
  return (
    <>
      {figures.map((f, i) => (
        <Experiment key={i} id={id} no={i + 1} f={f} />
      ))}
    </>
  )
}
type Content = [
  string,
  string,
  string,
  string,
  [string, string][],
  string,
  string,
  string,
  string[],
  [string, number, string][],
  [string, string, string, string],
]
export function Applied({
  id,
  figures,
  content: [q, intro, pred, reveal, steps, worked, depth, ml, mistakes, nums, [ask, right, wrong, why]],
}: Props & { content: Content }) {
  const [fix, good, bad, reason] = repairs[id]
  const choices = [
    { t: right, ok: true, why },
    { t: wrong, why },
  ]
  return (
    <>
      <Question>{q}</Question>
      <Section id="idea" no="§1" title="Intuition">
        <p>{intro}</p>
        <Predict prompt={pred} options={['Yes', 'No']} reveal={reveal} />
        <Experiment id={id} no={1} f={figures[0]} />
      </Section>
      <Section id="math" no="§2" title="Where the formula comes from">
        <Steps rows={steps} />
        <Worked>{worked}</Worked>
      </Section>
      <Section id="explore" no="§3" title="Change the assumptions">
        <p>{depth}</p>
        <Experiment id={id} no={2} f={figures[1]} />
      </Section>
      <Section id="ml" no="§4" title="Where this appears in ML">
        <InML>{ml}</InML>
        <Mistakes items={mistakes} />
      </Section>
      <Section id="check" no="§5" title="Check your understanding">
        {nums.map(([prompt, answer, hint], i) => (
          <NumQ key={i} id={'calc' + i} prompt={prompt} answer={answer} tol={0.00001} hint={hint} solution={hint + ' Answer · ' + answer} />
        ))}
        <MCQ id="concept" prompt={ask} choices={id.length % 2 ? choices : choices.reverse()} />
        <MCQ
          id="repair"
          prompt={fix}
          choices={
            id.length % 2
              ? [
                  { t: bad, why: reason },
                  { t: good, ok: true, why: reason },
                ]
              : [
                  { t: good, ok: true, why: reason },
                  { t: bad, why: reason },
                ]
          }
        />
      </Section>
    </>
  )
}
