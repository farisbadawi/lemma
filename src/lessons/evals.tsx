import { useState } from 'react'
import { usePersistent } from '../lib/store'
import { margin, takeTest, upsets } from '../math/computer'
import { mulberry32 } from '../math/prob'
import { Readout, Slider } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { guide } from '../ui/guide'

function BoardFig() {
  const [st, set] = usePersistent('evals-fig1', { a: 82, b: 80, n: 100 })
  const [seed, setSeed] = useState(2)
  const put = (x: Partial<typeof st>) => set((s) => ({ ...s, ...x }))
  const r = mulberry32(seed * 101)
  const got = [takeTest(st.a / 100, st.n, r), takeTest(st.b / 100, st.n, r)]
  const m = got.map((g) => margin(g, st.n))
  const flip = upsets(st.a / 100, st.b / 100, st.n)
  const x = (v: number) => 110 + 500 * ((v - 0.5) / 0.5)
  const cut = (v: number) => Math.max(0.5, Math.min(1, v))
  return (
    <Figure no="1" title="Two models take the same test"
      side={<><Slider tex={false} label="True ability of model A (%)" color="var(--cb)" value={st.a} min={60} max={95} step={1} digits={0} onChange={(a) => put({ a })} /><Slider tex={false} label="True ability of model B (%)" color="var(--ca)" value={st.b} min={60} max={95} step={1} digits={0} onChange={(b) => put({ b })} /><Slider tex={false} label="Questions in the test" log value={st.n} min={20} max={5000} digits={0} onChange={(n) => put({ n: Math.round(n) })} /><Readout rows={[['Scores this time', got.map((g) => (100 * g).toFixed(1) + '%').join(' and ')], ['Margin of error', `± ${(100 * m[0]).toFixed(1)} points`], ['B scores as well as A or better', `${Math.round(100 * flip)}% of the time`]]} /></>}
      foot={<button className="btn primary" onClick={() => setSeed(seed + 1)}>Run the test again</button>}>
      <svg viewBox="0 0 640 190" width="100%" role="img" aria-label={`Model A scored ${(100 * got[0]).toFixed(1)} percent and model B ${(100 * got[1]).toFixed(1)} percent`}>
        {[0.5, 0.6, 0.7, 0.8, 0.9, 1].map((v) => <g key={v}><path d={`M${x(v)} 14 V150`} stroke="var(--grid)" /><text x={x(v)} y="172" textAnchor="middle" fontSize="13" fill="var(--ink-3)">{Math.round(v * 100)}%</text></g>)}
        {got.map((g, i) => { const c = i ? 'var(--ca)' : 'var(--cb)'; const y = 52 + i * 60; return <g key={i}><text x="0" y={y + 5} fontSize="15" fill="var(--ink)">Model {'AB'[i]}</text><path d={`M${x(cut(g - m[i]))} ${y} H${x(cut(g + m[i]))} M${x(cut(g - m[i]))} ${y - 9} v18 M${x(cut(g + m[i]))} ${y - 9} v18`} stroke={c} strokeWidth="2.5" fill="none" /><circle cx={x(cut(g))} cy={y} r="8" fill={c} /></g> })}
      </svg>
      <p className="hint">The dot is the score. The bar is how far luck alone could move it.</p>
    </Figure>
  )
}
export const Lab = BoardFig
export default function Evals() {
  return guide({
    q: <p>“Our model scores 82%, beating the previous best at 80%.” Should you be impressed?</p>,
    idea: <><p>A <Term t="benchmark">benchmark</Term> is a fixed set of questions that lets people compare models. It is an exam, and exams have luck in them. With other questions of the same difficulty, the scores would come out slightly differently.</p><p>So a score is an estimate. How much you can trust it depends on how many questions there were, whether the model had seen them before, and whether the exam looks anything like your work.</p></>,
    predict: { prompt: <p>Model A is truly a little better: 82% against 80%. They sit a test of 100 questions. How often does the weaker model do as well or better?</p>, options: ['Almost never', 'About 1 time in 10', 'More than 1 time in 3'], answer: 2, why: 'With 100 questions, luck moves each score by several points. A true gap of 2 points is smaller than that.', reveal: 'Run the test again a few times and watch the dots swap. Then use 5,000 questions.' },
    fig: <BoardFig />,
    how: ['The margin of error', <><p>For a score <em>p</em> on <em>n</em> questions, luck alone moves it by about this much either way, 19 times out of 20. That is the <Term t="errorbar">margin of error</Term>.</p><MB>{'\\text{margin} \\approx 1.96 \\sqrt{\\frac{\\cb{p}\\,(1 - \\cb{p})}{\\ca{n}}}'}</MB><p>Since n sits under a square root, halving the margin takes four times as many questions.</p></>],
    worked: <><p>A score of 80% on 100 questions:</p><MB>{'1.96 \\times \\sqrt{\\frac{0.8 \\times 0.2}{100}} = 0.078'}</MB><p>The fair way to say it is “80%, give or take 8 points”. On 1,000 questions it would be give or take 2.5.</p></>,
    aiTitle: 'Four questions to ask of any claim',
    ai: <><p><strong>How many questions?</strong> If the gap is smaller than the margin, it may be nothing.</p><p><strong>Could the model have seen them?</strong> Popular tests are on the web, and so in the training text. That is <Term t="contamination">contamination</Term>, and it measures memory.</p><p><strong>Who ran it, and how?</strong> Were the prompts, tools and number of tries the same for every model?</p><p><strong>Does it look like your work?</strong> The best test is your own. Collect 20 real tasks with answers you trust, hide the model names, and compare.</p></>,
    mistakes: ['Ranking models by the first decimal place.', 'Reading “passed the bar exam” as “can practise law”. Exams test people who already have many other skills.', 'Looking at the average only. A model can be 95% right and fail badly on the 5% that matters to you.', 'Trusting your own impression after three tries. That is a test with 3 questions.'],
    mcq: { prompt: <p>A model scores 91% on a famous test from 2021, and 62% on new questions of the same kind. What is the best explanation?</p>, choices: [{ t: 'It had seen many of the old questions in training', ok: true, why: 'The old test was on the web for years. The new score is the honest one.' }, { t: 'The new questions must have been marked wrongly', why: 'Possible in theory, but a gap of 29 points has a more common cause.' }, { t: 'The model got worse in the time between the two', why: 'Its numbers are fixed after training. It is the same model.' }, { t: 'A gap of this size is usually just random luck', why: 'With a few hundred questions luck moves a score by a few points, not 29.' }] },
    num: { prompt: <p>What is the margin of error, in percentage points, for a score of 50% on 400 questions?</p>, answer: 4.9, tol: 0.01, unit: 'points', hint: '0.5 × 0.5 / 400 = 0.000625. Take the square root, then multiply by 1.96.', solution: '1.96 × 0.025 = 0.049, which is 4.9 points.' },
    game: 'decode-launch',
    leads: <p>You can now judge how good a model is. Whether it is safe to trust with your data and your accounts is a separate matter.</p>,
  })
}
