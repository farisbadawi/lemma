import { usePersistent } from '../lib/store'
import { ASPECTS, WANT, allReplies, fits } from '../math/computer'
import { Readout, Toggle } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Cells, guide } from '../ui/guide'

const ALL = allReplies()
const GOAL = ALL.findIndex((r) => r.every((v, i) => v === WANT[i]))
function PromptFig() {
  const [st, set] = usePersistent('prompting-fig1', { told: [false, false, false, false] })
  const left = ALL.filter((r) => fits(r, st.told)).length
  return (
    <Figure no="1" title="96 possible replies, one that you want"
      side={<><div className="toggles">{ASPECTS.map((a, i) => <Toggle key={a.k} checked={st.told[i]} onChange={(v) => set((s) => ({ told: s.told.map((x, k) => (k === i ? v : x)) }))}>Say the {a.k.toLowerCase()}</Toggle>)}</div><Readout rows={[['Replies that still fit', left], ['Chance of the one you want', left === 1 ? 'certain' : `1 in ${left}`]]} /></>}>
      <blockquote className="promptbox">Tell people about our new water bottle.{ASPECTS.map((a, i) => st.told[i] && <mark key={a.k}> {a.say}</mark>)}</blockquote>
      <Cells n={96} cols={16} label={`${left} of 96 replies still fit`} of={(i) => (i === GOAL ? 'ok now' : fits(ALL[i], st.told) ? 'ord' : 'dim')} />
      <p className="hint">Each square is one kind of reply: 4 readers × 4 lengths × 3 shapes × 2 tones. <span className="c-d">Green</span> is the one in your head. Any <span className="c-c">gold</span> one would be a fair answer to what you typed.</p>
    </Figure>
  )
}
export const Lab = PromptFig
export default function Prompting() {
  return guide({
    q: <p>Two people ask the same AI for the same thing. One gets something useful and the other gets mush. What did the first one do?</p>,
    idea: <><p>Picture a capable new colleague who knows a lot about the world and nothing about you. If you say “write something about our bottle”, they must guess who it is for, how long it should be and what it should sound like.</p><p>A <Term t="prompt">prompt</Term> is everything you give the model to work from. Each detail you add rules out replies that you did not want. There are no magic words. Being specific is the skill.</p></>,
    predict: { prompt: <p>You can add one detail to the prompt below. Which one rules out the most wrong replies?</p>, options: ['The tone (2 choices)', 'The shape (3 choices)', 'The length (4 choices)'], answer: 2, why: 'Fixing something with 4 options leaves a quarter of the replies. Fixing something with 2 options leaves half.', reveal: 'Turn each detail on alone and compare how many squares stay lit.' },
    fig: <PromptFig />,
    how: ['Details multiply', <><p>Without details, every combination is possible, so the choices multiply:</p><MB>{'4 \\times 4 \\times 3 \\times 2 = \\ca{96}'}</MB><p>Each detail you fix divides that number. Say the reader and the length, and 96 becomes 6. Real replies vary in far more than four ways, so the first few details do a great deal.</p></>],
    worked: <><p><strong>Before:</strong> “Write something about our opening hours.”</p><p><strong>After:</strong> “Two sentences for a sign on the shop door. From 3 March we open 9 to 6, Monday to Saturday. Friendly, no exclamation marks. Here is our last sign, match its style: …”</p><p>The second one gives the place, the length, the facts, the tone and an example.</p></>,
    more: ['Moves that work', <><p><strong>Give the material.</strong> Paste the facts, the draft or the numbers. The model cannot see your files or your head.</p><p><strong>Show an example.</strong> One or two samples of what you want often work better than a long description. This is called <Term t="fewshot">few-shot</Term> prompting.</p><p><strong>Ask for steps on hard problems.</strong> Working through the steps before the answer helps with maths and logic. This is <Term t="cot">chain of thought</Term>, and reasoning models now do it by themselves.</p><p><strong>Say what to do when stuck.</strong> “If the notes do not say, ask me” stops a lot of guessing.</p><p><strong>Then talk back.</strong> Treat the first reply as a draft. “Shorter, and drop the second point” is a fine prompt.</p></>],
    aiTitle: 'A prompt you can reuse',
    ai: <><p><strong>Goal.</strong> What you want made, and what it is for.</p><p><strong>Reader.</strong> Who will see it and what they already know.</p><p><strong>Facts.</strong> Everything it must use, pasted in.</p><p><strong>Form.</strong> Length, format and tone, with an example if you have one.</p><p><strong>Limits.</strong> What to leave out, and what to do when unsure.</p></>,
    mistakes: ['Hunting for secret phrases. “You are a genius” adds no information about what you want.', 'Listing only what you do not want. Say what you do want.', 'Asking for ten things in one message. Split the job, and check each part.', 'Starting over each time. Correct the draft you have, unless the chat has gone badly off track.'],
    mcq: { prompt: <p>Which addition would improve “Summarize this report” the most?</p>, choices: [{ t: '“For my boss, in three bullets, on costs only”', ok: true, why: 'It fixes the reader, the length, the shape and the focus in nine words.' }, { t: '“Please do a really excellent and careful job”', why: 'It does not say what excellent means to you.' }, { t: '“You are the best analyst in the whole world”', why: 'It may change the tone. It says nothing about which summary you need.' }, { t: '“Think hard and make sure there are no errors”', why: 'It might help a little with accuracy, but the length, reader and focus are still guesses.' }] },
    num: { prompt: <p>You fix the reader (4 choices) and the tone (2 choices). How many of the 96 replies still fit?</p>, answer: 12, tol: 0, hint: 'Divide 96 by 4, then by 2.', solution: '96 / 8 = 12.' },
    game: 'fix-prompt',
    leads: <p>“Paste the facts” works for a page. For a thousand pages you need a way to find the right one first.</p>,
  })
}
