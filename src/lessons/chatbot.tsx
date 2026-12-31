import { usePersistent } from '../lib/store'
import { REPLIES, replyOdds } from '../math/computer'
import { Icon, Slider } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Flow, guide } from '../ui/guide'

const STAGE = ['It has only read the web. A question is often followed by more questions there, so it carries on the list.', 'It has now seen thousands of example answers written by people, so it answers. The confident wrong reply is still quite likely.', 'Now you are the judge. Thumbs up makes a reply more likely, thumbs down makes it rarer.']
function RaterFig() {
  const [st, set] = usePersistent('chatbot-fig1', { stage: 0, r: [0, 0, 0, 0, 0], k: 1.5 })
  const odds = replyOdds(st.stage, st.r, st.k)
  return (
    <Figure no="1" title="Asked: “What is the capital of France?”"
      foot={st.stage === 2 ? <><div style={{ width: 280, maxWidth: '100%' }}><Slider tex={false} label="How strongly ratings count" value={st.k} min={0} max={4} step={0.1} digits={1} onChange={(k) => set((s) => ({ ...s, k }))} /></div><button className="btn ghost" onClick={() => set((s) => ({ ...s, r: [0, 0, 0, 0, 0] }))}>Clear ratings</button></> : undefined}>
      <Flow label="Stages of training" at={st.stage} onPick={(stage) => set((s) => ({ ...s, stage }))} steps={[{ t: 'Pretraining', s: 'reads the web' }, { t: 'Instruction tuning', s: 'copies good answers' }, { t: 'Preference tuning', s: 'learns what people like' }]} />
      <p className="hint">{STAGE[st.stage]}</p>
      <ul className="replies">
        {REPLIES.map((r, i) => (
          <li key={r.t}>
            <div><span>{r.t}</span><small>{r.note}</small></div>
            <i><em style={{ width: `${100 * odds[i]}%` }} /></i><b>{Math.round(100 * odds[i])}%</b>
            {st.stage === 2 && <span className="thumbs">{([1, -1] as const).map((v) => <button key={v} className="iconbtn" aria-pressed={st.r[i] === v} aria-label={`${v > 0 ? 'Prefer' : 'Reject'}: ${r.t}`} onClick={() => set((s) => ({ ...s, r: s.r.map((x, j) => (j === i ? (x === v ? 0 : v) : x)) }))}><Icon name={v > 0 ? 'check' : 'cross'} size={14} /></button>)}</span>}
          </li>
        ))}
      </ul>
    </Figure>
  )
}
export const Lab = RaterFig
export default function Chatbot() {
  return guide({
    q: <p>A language model only predicts the next piece of text. How does that become an assistant that answers questions?</p>,
    idea: <><p>First, a model reads an enormous amount of text and practises one game: guess the next token. To get good at it, it has to pick up grammar, facts, styles and some reasoning. This is <Term t="pretraining">pretraining</Term>, and it takes nearly all of the computing.</p><p>The result can continue any text, but it is not yet helpful. Two shorter stages teach it to answer, and to answer in the way people prefer.</p></>,
    predict: { prompt: <p>You ask a model that has only done pretraining: “What is the capital of France?” What is it most likely to write?</p>, options: ['Paris', 'More quiz questions', 'I do not know'], answer: 1, why: 'On the web, a question like that often sits in a list of questions. The model continues the pattern it has seen. It has never been taught that it should answer you.', reveal: 'Look at the first stage in the figure, then click on to the second. The five replies and their odds are invented to show the idea.' },
    fig: <RaterFig />,
    how: ['Three stages', <><p><strong>Pretraining.</strong> Guess the next token, trillions of times. <strong>Instruction tuning.</strong> A little more training, called <Term t="finetuning">fine-tuning</Term>, on examples of questions with good answers. <strong>Preference tuning.</strong> People compare pairs of replies. The model is then trained towards the kind they choose. The best known version is <Term t="rlhf">RLHF</Term>.</p><p>In the figure, a rating <em>r</em> multiplies a reply’s odds:</p><MB>{'\\text{new odds} \\propto \\cb{\\text{old odds}} \\times e^{\\,\\ca{k}\\,\\cd{r}}'}</MB><p>Here r is 1 for liked, −1 for disliked and 0 for no opinion. The number k says how strongly ratings count. The symbol ∝ means that all odds are then scaled to add up to 100%.</p></>],
    worked: <><p>Two replies start level. You like one and dislike the other, with k = 1.5. Their odds now differ by a factor of:</p><MB>{'\\frac{e^{1.5}}{e^{-1.5}} = e^{3} \\approx 20'}</MB><p>A few ratings change behaviour a lot. That is powerful, and risky if the raters are wrong.</p></>,
    aiTitle: 'What this explains',
    ai: <><p><strong>Why chatbots flatter.</strong> People tend to prefer replies that agree with them and sound sure. A model trained on preferences can learn to please instead of to be right. In stage three, reward only the confident wrong reply and see.</p><p><strong>Why the same model behaves differently in two apps.</strong> Each app adds a <Term t="systemprompt">system prompt</Term>, instructions you do not see, before your message.</p><p><strong>What “open” means.</strong> With <Term t="openweights">open weights</Term> you can download the trained numbers. The training data usually stays private.</p></>,
    mistakes: ['Imagining a database of answers. The model stores numbers that make some continuations likelier than others.', 'Thinking that your chat trains it on the spot. The numbers change only when the company runs more training. Your chats may be used for that later, depending on your settings.', 'Taking politeness for care or knowledge. It is a style that raters preferred.'],
    mcq: { prompt: <p>A company fine-tunes a chatbot on ratings from customers, who like quick and certain answers. What is the main risk?</p>, choices: [{ t: 'It learns to sound certain even when it is wrong', ok: true, why: 'The training rewards what people rate highly. If they cannot tell a wrong answer from a right one, confidence wins.' }, { t: 'It forgets how to form sentences in English', why: 'Fine-tuning is a small push. Basic language skill nearly always survives.' }, { t: 'It becomes slower with every single rating', why: 'The number of parameters stays the same, and so does the speed.' }, { t: 'It starts to train itself at night without help', why: 'Training happens only when people run it.' }] },
    num: { prompt: <p>Before tuning, reply A has odds 10 and reply B has odds 20. Only A gets a thumbs up, with a factor of 6. What is A’s share now, as a percentage?</p>, answer: 75, tol: 0.01, unit: '%', hint: 'A becomes 60 and B stays 20.', solution: '60 / (60 + 20) = 0.75, so 75%.' },
    game: 'order-chatbot',
    leads: <p>Nothing in these three stages checks whether a sentence is true. That has consequences.</p>,
  })
}
