import { Link } from 'react-router-dom'
import { usePersistent } from '../lib/store'
import { modelGB, reply } from '../math/computer'
import { Readout, Slider } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Flow, HBars, guide, span } from '../ui/guide'

const STEPS = [
  { t: 'Send', to: 'internet', d: 'Your words are packed as JSON, encrypted, cut into packets and passed along to a data centre.' },
  { t: 'Tokens', to: 'tokens', d: 'A tokenizer cuts the hidden instructions, the whole chat and your new message into tokens. Each token becomes a number, and then a vector.' },
  { t: 'Read', to: 'gpu', d: 'The GPUs run every prompt token through every layer at once. This is the prefill. It is limited by arithmetic.' },
  { t: 'Choose', to: 'chatbot', d: 'The last layer gives a probability for each possible next token. One is drawn. What training made likely is what you tend to get.' },
  { t: 'Repeat', to: 'vram', d: 'The new token goes back in, and every weight is read again to get the next one. This is limited by memory speed.' },
  { t: 'Stream', to: 'aistack', d: 'Each token is turned back into text and sent as soon as it is ready. That is why the reply grows on your screen.' },
]
function JourneyFig() {
  const [st, set] = usePersistent('journey-fig1', { at: 0, prompt: 1000, answer: 300, billions: 70, chips: 2, km: 5600 })
  const put = (x: Partial<typeof st>) => set((s) => ({ ...s, ...x }))
  const r = reply(st)
  const need = Math.ceil(modelGB(st.billions, 8) / 80)
  const s = STEPS[st.at]
  return (
    <Figure no="1" title="One message, timed"
      side={<><Slider tex={false} label="Tokens in the prompt" log value={st.prompt} min={10} max={200000} digits={0} onChange={(v) => put({ prompt: Math.round(v) })} /><Slider tex={false} label="Tokens in the answer" log value={st.answer} min={1} max={5000} digits={0} onChange={(v) => put({ answer: Math.round(v) })} /><Slider tex={false} label="Model size (billion parameters)" log value={st.billions} min={1} max={1000} digits={0} onChange={(v) => put({ billions: Math.round(v) })} /><Slider tex={false} label="H100 chips sharing the work" value={st.chips} min={1} max={16} step={1} digits={0} onChange={(chips) => put({ chips })} /><Slider tex={false} label="Distance to the server (km)" value={st.km} min={10} max={20000} step={10} digits={0} onChange={(km) => put({ km })} /></>}
      foot={<Readout rows={[['Wait for the first word', span(r.first)], ['Whole reply', span(r.total)], ['Writing speed', `${(1000 / r.each).toFixed(0)} tokens a second`]]} />}>
      <Flow label="Steps of a reply" steps={STEPS.map((x) => ({ t: x.t }))} at={st.at} onPick={(at) => put({ at })} />
      <p className="hint">{s.d} <Link to={`/learn/${s.to}`}>See that lesson</Link></p>
      <HBars label="Where the time goes" max={r.total} rows={[{ l: 'Network', v: r.net, t: span(r.net), c: 'var(--cb)' }, { l: 'Reading the prompt', v: r.read, t: span(r.read), c: 'var(--cc)' }, { l: 'Writing the answer', v: r.write, t: span(r.write), c: 'var(--cd)' }]} />
      {st.chips < need && <p className="hint"><b className="c-a">This model does not fit.</b> At 8 bits it needs {need} chips of 80 GB for its weights alone.</p>}
    </Figure>
  )
}
export const Lab = JourneyFig
export default function Journey() {
  return guide({
    q: <p>You type a question and press send. Can you now explain everything that happens before the answer appears?</p>,
    idea: <><p>Everything in this subject meets here. A message crosses the internet, is cut into tokens, and is turned into numbers. Thousands of small workers multiply those numbers with billions of weights. One token comes out. Then it all happens again.</p><p>None of the steps is magic, and you have met each of them. What is left is to see how they fit together, and which one keeps you waiting.</p></>,
    predict: { prompt: <p>A long answer takes several seconds. Which part takes most of that time?</p>, options: ['Sending it across the ocean', 'Reading your question', 'Writing the answer'], answer: 2, why: 'Your prompt is read in one go. The answer is written one token at a time, and each token means reading every weight in the model again.', reveal: 'Compare the three bars. Then give it a very long prompt and a one-token answer.' },
    fig: <JourneyFig />,
    how: ['Two phases, two limits', <><p><strong>Reading.</strong> All prompt tokens go through at once, so arithmetic is the limit. Each token needs about two sums for every parameter. This phase is called <Term t="prefill">prefill</Term>.</p><MB>{'\\text{reading} \\approx \\frac{2 \\times \\text{parameters} \\times \\cb{\\text{prompt tokens}}}{\\text{sums per second}}'}</MB><p><strong>Writing.</strong> Tokens come one by one, and each one reads the whole model from memory. So memory speed is the limit.</p><MB>{'\\text{writing} \\approx \\ca{\\text{answer tokens}} \\times \\frac{\\text{model size}}{\\text{memory speed}}'}</MB></>],
    worked: <><p>A 70 billion model at 8 bits is 70 GB. Two H100 chips read 6,700 GB each second.</p><MB>{'\\frac{70}{6700} \\approx 0.0104 \\text{ s per token}, \\qquad 300 \\times 0.0104 \\approx 3.1 \\text{ s}'}</MB><p>This is a best case for one chat, with no queue. Real services group many chats together. Each person’s reply gets a little slower, and the total <Term t="throughput">throughput</Term> goes up a great deal.</p></>,
    aiTitle: 'What you can now explain',
    ai: <><p><strong>Why the first word takes a moment and the rest flows.</strong> Reading comes first, then <Term t="streaming">streaming</Term>.</p><p><strong>Why asking for a shorter answer is the easiest way to save time and money.</strong> Writing is the slow part.</p><p><strong>Why a smaller model feels quicker.</strong> There is less to read from memory for each token.</p><p><strong>Why it can be wrong at full speed.</strong> At no point in this chain does anything look up whether the sentence is true.</p></>,
    mistakes: ['Thinking that the model plans the whole answer and then types it. It produces one token at a time. It can prepare for what comes later, but nothing is written in advance.', 'Blaming your internet for slow replies. The network is usually the smallest bar.', 'Believing the model remembers you between messages. The app sends the conversation again each time.'],
    mcq: { prompt: <p>You paste a 100-page document and ask for a one-word answer. Which part takes longest?</p>, choices: [{ t: 'Reading the prompt, which is limited by arithmetic', ok: true, why: 'There are tens of thousands of tokens to read and only one or two to write.' }, { t: 'Writing the answer, which is limited by memory', why: 'That is true for long answers. Here there is almost nothing to write.' }, { t: 'The network, which has to carry a large document', why: 'A hundred pages of text is only a few hundred kilobytes.' }, { t: 'The tokenizer, which has to cut up all the words', why: 'Cutting text into tokens is quick, even for a whole book.' }] },
    num: { prompt: <p>A model of 35 GB runs on a chip that reads 3,500 GB each second. What is the most tokens it can write in a second for one chat?</p>, answer: 100, tol: 0.001, unit: 'tokens a second', hint: 'How many times can it read the whole model in a second?', solution: '3,500 / 35 = 100.' },
    game: 'name-jargon',
    leads: <p>You can follow a message from your keyboard to a transistor and back. To see what happens inside the layers, go on to vectors, attention and the transformer block.</p>,
  })
}
