import { usePersistent } from '../lib/store'
import { trainRun } from '../math/computer'
import { Readout, Slider } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Cells, big, guide } from '../ui/guide'

const START = { p: 70, t: 1.4, chips: 1000 }
function PlanFig() {
  const [st, set] = usePersistent('datacentre-fig1', START)
  const r = trainRun(st.p * 1e9, st.t * 1e12, st.chips)
  const put = (x: Partial<typeof st>) => set((s) => ({ ...s, ...x }))
  const days = Math.min(364, Math.ceil(r.days))
  return (
    <Figure no="1" title="Plan a training run" actions={<button className="btn ghost" onClick={() => set(START)}>Chinchilla’s numbers</button>}
      side={<><Slider tex={false} label="Parameters (billions)" log value={st.p} min={1} max={2000} digits={0} onChange={(p) => put({ p })} /><Slider tex={false} label="Training text (trillion tokens)" log value={st.t} min={0.1} max={30} digits={1} onChange={(t) => put({ t })} /><Slider tex={false} label="Number of chips" log value={st.chips} min={8} max={100000} digits={0} onChange={(chips) => put({ chips: Math.round(chips) })} />
        <Readout rows={[['Sums to do', big(r.ops)], ['Time', r.days > 730 ? `${big(r.days / 365)} years` : `${+r.days.toPrecision(3)} days`], ['Electricity for the chips', `${big(r.mwh)} MWh`], ['Tokens for each parameter', big((st.t * 1000) / st.p)]]} /></>}>
      <Cells n={364} cols={28} label={`${r.days.toFixed(0)} days of a year`} of={(i) => (i < days ? (r.days > 364 ? 'no' : 'ok') : '')} />
      <p className="hint">One square is one day, and the whole block is a year. {r.days > 364 && <b className="c-a">This run takes longer than a year.</b>}</p>
    </Figure>
  )
}
export const Lab = PlanFig
export default function Datacentre() {
  return guide({
    q: <p>What does it take to train a large model, in chips, weeks and electricity?</p>,
    idea: <><p>Training shows the model a mountain of text and nudges every parameter after each piece. The total work is easy to estimate: it grows with the size of the model and with the amount of text.</p><p>No single chip could finish in a lifetime. So thousands of them share the work in a <Term t="datacentre">data centre</Term>, wired together so closely that they act as one machine. That is a <Term t="cluster">cluster</Term>.</p></>,
    predict: { prompt: <p>You double the size of the model and also double the text it reads. The chips stay the same. How much longer does training take?</p>, options: ['Twice as long', 'Three times as long', 'Four times as long'], answer: 2, why: 'The work is parameters times tokens. Doubling both multiplies it by 2 × 2 = 4.', reveal: 'Start from Chinchilla’s numbers, then set 140 billion parameters and 2.8 trillion tokens.' },
    fig: <PlanFig />,
    how: ['One multiplication tells you the bill', <><p>For each token, each parameter is used in about 6 sums: 2 while predicting, and 4 while working out how to improve.</p><MB>{'\\text{sums} \\approx 6 \\times \\ca{\\text{parameters}} \\times \\cb{\\text{tokens}}'}</MB><p>Divide by what the chips manage in a second. An H100 can do about 10¹⁵ sums each second at 16 bits. In practice a good part of that is lost to waiting for data, so the figure assumes 40%.</p></>],
    worked: <><p>Chinchilla has 70 billion parameters and was trained on 1.4 trillion tokens. On 1,000 H100 chips:</p><MB>{'6 \\times (7 \\times 10^{10}) \\times (1.4 \\times 10^{12}) = 5.88 \\times 10^{23}'}</MB><MB>{'\\frac{5.88 \\times 10^{23}}{1000 \\times 0.4 \\times 10^{15}} = 1.47 \\times 10^{6} \\text{ s} \\approx 17 \\text{ days}'}</MB><p>Each chip can draw 700 watts, so that is about 286 MWh for the chips alone. It would run a 2 kilowatt kettle non-stop for 16 years. Cooling and networking come on top.</p></>,
    ai: <><p><strong>Size and data go together.</strong> The Chinchilla study found that for a fixed budget, both should grow in step, with roughly 20 tokens for each parameter. Many companies now use far more, because a smaller model trained for longer is cheaper to run afterwards.</p><p><strong>Published energy figures vary widely.</strong> One careful estimate puts GPT-3 at 1,287 MWh. Newer chips do more for each unit of energy, while newer models are larger. Look for what was counted before you compare two numbers.</p></>,
    aiTitle: 'What the numbers have taught',
    mistakes: ['Mixing up training with use. Training happens once. Answering questions goes on every day, and over time can use more energy than the training did.', 'Confusing kilowatts with kilowatt-hours. The first is a rate, like speed. The second is an amount, like distance.', 'Believing that twice the chips always means half the time. They must keep exchanging results, and that takes longer as the cluster grows.', 'Taking a chip’s peak speed at face value. Real runs reach only part of it.'],
    mcq: { prompt: <p>Two models used the same amount of training work. Model A has 4 times the parameters of model B. What must be true?</p>, choices: [{ t: 'B read about 4 times as much text as A', ok: true, why: 'Work is parameters times tokens. To keep it equal, one goes up as the other goes down.' }, { t: 'A read about 4 times as much text as B', why: 'Then A would have used 16 times the work of B.' }, { t: 'Both of them read the same amount of text', why: 'Then A would have used 4 times the work of B.' }, { t: 'A must have been trained on a faster chip', why: 'Chip speed changes the time taken, not the amount of work.' }] },
    num: { prompt: <p>A run needs 17 days on 1,000 chips. If the work could be shared perfectly, how many days would 4,000 chips take?</p>, answer: 4.25, tol: 0.01, unit: 'days', hint: 'Four times the chips, a quarter of the time.', solution: '17 / 4 = 4.25 days. Real clusters lose some of that to communication.' },
    game: 'guess-scale',
    leads: <p>That is the hardware, from one switch to a building. Software decides what it all does.</p>,
  })
}
