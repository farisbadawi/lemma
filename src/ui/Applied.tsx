import { usePersistent } from '../lib/store'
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
  const max = Math.max(...values)
  return (
    <Figure
      no={String(no)}
      title={f.result}
      side={
        <>
          <label>
            {f.label} · {x}
            <input style={{ width: '100%' }} type="range" min={1} max={f.max} value={x} onChange={(e) => set({ x: +e.target.value })} />
          </label>
          <div className="live" aria-live="polite">
            {f.result} = {+f.calc(x).toFixed(4)}
          </div>
          <button className="btn ghost" onClick={reset}>
            Reset
          </button>
        </>
      }
    >
      <div style={{ width: '100%', padding: 16 }}>
        <small>
          {f.result} · 0 to {+max.toFixed(3)}
        </small>
        <svg viewBox="0 0 500 180" width="100%" role="img" aria-label={f.result + ' by ' + f.label}>
          {values.map((v, i) => (
            <rect
              key={i}
              x={(i * 500) / f.max}
              y={180 - (178 * v) / max}
              height={(178 * v) / max}
              width={480 / f.max}
              fill={i + 1 === x ? 'var(--ca)' : 'var(--cb)'}
              opacity={i + 1 === x ? 1 : 0.45}
            />
          ))}
        </svg>
        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
          <span>1</span>
          {f.label}
          <span>{f.max}</span>
        </div>
      </div>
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
