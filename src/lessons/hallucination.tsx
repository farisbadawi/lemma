import { usePersistent } from '../lib/store'
import { exam } from '../math/computer'
import { Readout, Slider } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Cells, guide } from '../ui/guide'

function ExamFig() {
  const [st, set] = usePersistent('hallucination-fig1', { fine: 0 })
  const e = exam(st.fine)
  const right = e.filter((x) => x.said && x.right).length
  const wrong = e.filter((x) => x.said && !x.right).length
  return (
    <Figure no="1" title="One hundred questions, one careful scorer"
      side={<><Slider tex={false} label="Points lost for a wrong answer" value={st.fine} min={0} max={5} step={0.1} digits={1} onChange={(fine) => set({ fine })} hint="A right answer earns 1 point. “I do not know” earns 0." /><Readout rows={[['Answers when at least', `${Math.round((100 * st.fine) / (1 + st.fine))}% sure`], ['Right', right], ['Wrong but confident', wrong], ['“I do not know”', 100 - right - wrong], ['Of the answers given, right', `${Math.round((100 * right) / Math.max(1, right + wrong))}%`]]} /></>}>
      <Cells n={100} cols={20} label={`${right} right, ${wrong} wrong, ${100 - right - wrong} not answered`} of={(i) => (!e[i].said ? 'dim' : e[i].right ? 'ok' : 'no')} />
      <p className="hint">The model is least sure at the top left and most sure at the bottom right. <span className="c-d">Green</span> is right, <span className="c-a">red</span> is wrong, and dark squares are left unanswered. It plays to win as many points as it can.</p>
    </Figure>
  )
}
export const Lab = ExamFig
export default function Hallucination() {
  return guide({
    q: <p>Why does a chatbot invent a book that does not exist, with an author, a year and a page number?</p>,
    idea: <><p>A model writes what is likely to come next. When it has seen a fact many times, the likely text and the true text are the same. When it has not, something still has to come next. So it writes text with the right shape and the wrong content.</p><p>This is called a <Term t="hallucination">hallucination</Term>. The model is not lying, because it is not checking. Nothing in the process of writing compares the sentence with the world.</p></>,
    predict: { prompt: <p>A test gives 1 point for a right answer and 0 for both a wrong answer and “I do not know”. You are 10% sure. What should you do to score well?</p>, options: ['Say that you do not know', 'Guess', 'It makes no difference'], answer: 1, why: 'A guess earns 0.1 points on average and admitting it earns 0. Under this scoring, bluffing always pays. Researchers argue that this is one reason models bluff.', reveal: 'Start with no penalty and count the red squares. Then make wrong answers cost points.' },
    fig: <ExamFig />,
    how: ['When is a guess worth it?', <><p>Say the chance of being right is <em>p</em>, and a wrong answer costs <em>w</em> points. On average a guess earns:</p><MB>{'\\cd{p} - \\ca{w}\\,(1 - \\cd{p})'}</MB><p>Read it as: the chance of being right, minus the cost times the chance of being wrong. It is worth guessing only when that is above 0, which means:</p><MB>{'\\cd{p} > \\frac{\\ca{w}}{1 + \\ca{w}}'}</MB></>],
    worked: <><p>If a wrong answer costs 3 points:</p><MB>{'\\frac{3}{1 + 3} = 0.75'}</MB><p>Answer only when you are more than 75% sure. With no penalty the limit is 0, so you would always guess.</p></>,
    more: ['Where it happens most', <><p><strong>Rare facts.</strong> Small towns, minor papers, exact dates, quotes and page numbers. <strong>Recent events.</strong> A model has a <Term t="cutoff">knowledge cutoff</Term> and has read nothing after it. <strong>Leading questions.</strong> Ask why something happened and it may explain it, even if it never did.</p><p>Giving the model a search tool or your own document is called <Term t="grounding">grounding</Term>. It helps a lot. The model can still misread a source, or cite one that does not say what it claims.</p></>],
    aiTitle: 'What to do about it',
    ai: <><p><strong>Check in proportion to the stakes.</strong> A birthday poem needs no check. A dose, a law, a figure in a report or a quote needs a source you have opened yourself.</p><p><strong>Make checking easy.</strong> Ask for links and exact quotes, then search for the quote in the source. Ask what it is unsure about. Tell it that “I do not know” is a good answer.</p><p><strong>Ask again in a new chat.</strong> If the details change between answers, they were probably guesses. If they stay the same, that still proves nothing.</p></>,
    mistakes: ['Reading confidence as evidence. The tone is the same for true and false sentences.', 'Asking “are you sure?” and trusting the reply. It may change a right answer or defend a wrong one.', 'Believing that a list of references proves research. Open them.', 'Deciding that AI is therefore useless. It is a fast, well-read helper whose facts need checking.'],
    mcq: { prompt: <p>Which request is most likely to produce an invented detail?</p>, choices: [{ t: 'The page number of a quote in a little-known book', ok: true, why: 'It is rare, exact, and has a familiar shape that is easy to fill in.' }, { t: 'A summary of the article that you have just pasted', why: 'The text is right there to copy from. Mistakes are possible, but much less likely.' }, { t: 'An explanation of why the sky looks blue', why: 'This has been explained thousands of times in its training text.' }, { t: 'Ten possible names for a friendly orange cat', why: 'There is no fact to get wrong.' }] },
    num: { prompt: <p>A wrong answer costs 1 point and a right one earns 1. How sure must you be, in percent, before guessing is worth it?</p>, answer: 50, tol: 0.001, unit: '%', hint: 'w / (1 + w) with w = 1.', solution: '1 / 2 = 50%.' },
    game: 'truth-halluc',
    leads: <p>A model fills gaps with guesses. One cure is to leave fewer gaps, and that is what a good prompt does.</p>,
  })
}
