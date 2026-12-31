import { useState } from 'react'
import { usePersistent } from '../lib/store'
import { MAIL, learnRule, says, slips } from '../math/computer'
import { PlayBar, Readout, Seg, Slider, useLoop } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Plot } from '../ui/Plot'
import { guide } from '../ui/guide'

function RuleFig() {
  const [st, set] = usePersistent('whatisai-fig1', { who: 'you' as 'you' | 'machine', cut: 7 })
  const [k, setK] = useState(0)
  const [play, setPlay] = useState(false)
  const w = learnRule(k)
  const rule = st.who === 'you' ? (m: { links: number; caps: number }) => m.links > st.cut : (m: { links: number; caps: number }) => says(w, m)
  const wrong = slips(rule)
  useLoop(() => setK((v) => { if (v >= 39) setPlay(false); return Math.min(40, v + 1) }), play && st.who === 'machine', 10)
  const y = (x: number) => 5 - (w.a * (x - 5) + w.c) / w.b
  return (
    <Figure no="1" title="Two ways to get a spam rule"
      side={<><Seg label="Who finds the rule?" value={st.who} options={[{ v: 'you', l: 'You' }, { v: 'machine', l: 'The machine' }]} onChange={(who) => set((s) => ({ ...s, who }))} />
        {st.who === 'you' ? <Slider tex={false} label="Call it spam above this many links" value={st.cut} min={0} max={10} step={0.1} digits={1} onChange={(cut) => set((s) => ({ ...s, cut }))} /> : <p className="hint">It starts with a random line. After each round it shifts the line a little towards fewer mistakes.</p>}
        <Readout rows={[['Emails sorted wrongly', `${wrong} of ${MAIL.length}`], ...(st.who === 'machine' ? [['Rounds of practice', k] as [string, number]] : [])]} /></>}
      foot={st.who === 'machine' ? <PlayBar playing={play} onPlay={() => (k >= 40 && setK(0), setPlay(!play))} onStep={() => setK(Math.min(40, k + 1))} onReset={() => (setK(0), setPlay(false))} counter={`round ${k}`} /> : <span><span className="c-a">Red</span> is spam and <span className="c-b">blue</span> is normal mail. A ring marks a mistake.</span>}>
      <Plot dom={[0, 10, 0, 10]} aspect={0.72} xlabel="links in the email" ylabel="words in capitals" label="Emails by number of links and capital words">
        {(s) => (
          <>
            {st.who === 'you' ? <path d={`M${s.x(st.cut)} ${s.y(0)} V${s.y(10)}`} stroke="var(--ink)" strokeWidth="2.5" /> : <path d={`M${s.x(0)} ${s.y(y(0))} L${s.x(10)} ${s.y(y(10))}`} stroke="var(--cd)" strokeWidth="2.5" />}
            {MAIL.map((m, i) => <g key={i}>{rule(m) !== m.spam && <circle cx={s.x(m.links)} cy={s.y(m.caps)} r="10" fill="none" stroke="var(--cc)" strokeWidth="2" />}<circle cx={s.x(m.links)} cy={s.y(m.caps)} r="5" fill={m.spam ? 'var(--ca)' : 'var(--cb)'} /></g>)}
          </>
        )}
      </Plot>
    </Figure>
  )
}
export const Lab = RuleFig
export default function WhatIsAi() {
  return guide({
    q: <p>AI, machine learning, deep learning, generative AI. Are these four things or one?</p>,
    idea: <><p>They sit inside each other like boxes. <Term t="ai">AI</Term> is the widest: any program doing something we would call clever in a person. A chess program with rules written by hand counts.</p><p><Term t="mlterm">Machine learning</Term> is the part of AI where nobody writes the rule. You show examples and the program finds one. <Term t="deeplearning">Deep learning</Term> does that with networks of many layers. <Term t="genai">Generative AI</Term> is the name for models that make new things, and today’s are nearly all deep learning.</p></>,
    predict: { prompt: <p>You try to spot spam by counting links and choosing a cut-off. Emails also differ in how many words are in capitals. How well can your best cut-off do?</p>, options: ['It can get every email right', 'It will still miss many', 'It is no better than a coin toss'], answer: 1, why: 'Your rule looks at links only. Some normal emails have many links and some spam has few, so no single cut-off separates them.', reveal: 'Find your best cut-off, then switch to “The machine” and press play. It can use both measurements at once.' },
    fig: <RuleFig />,
    how: ['Learning means adjusting numbers', <><p>The machine’s rule is a formula with a few adjustable numbers, called parameters. The formula with its numbers is the <Term t="model">model</Term>.</p><MB>{'\\text{score} = \\ca{a} \\times \\text{links} + \\ca{b} \\times \\text{capitals} + \\ca{c}'}</MB><p>If the score is above 0, call it spam. Training starts with poor values for a, b and c, counts how wrong they are, and nudges each one in the direction that helps. This rule has 3 parameters. A large language model has billions, and the idea is the same.</p></>],
    worked: <><p>Your best cut-off on links alone still gets 14 of the 44 emails wrong. The learned line gets all 44 right after about 20 rounds.</p><MB>{'\\frac{14}{44} \\approx 32\\% \\text{ wrong} \\quad \\to \\quad 0\\%'}</MB><p>These emails were made up to be separable. Real ones never are, and the test that counts is on emails the machine has not seen.</p></>,
    aiTitle: 'How to use these words',
    ai: <><p><strong>Ask what it learned from.</strong> A model copies the patterns in its examples, including the unfair ones. If past hiring was biased, a model trained on it will be too.</p><p><strong>Ask what it outputs.</strong> A spam filter outputs a label. A forecast outputs a number. A chatbot outputs text. The word “AI” on the box does not tell you which.</p><p><strong>Everything in use today is narrow in some way.</strong> <Term t="agi">AGI</Term>, a system as able as a person at most tasks, is a goal and a debate. It has no agreed test.</p></>,
    mistakes: ['Using AI and chatbot as the same word. Fraud checks, photo search and route planning are AI too.', 'Thinking that the machine learns by itself. People choose the data, the goal and the kind of formula.', 'Assuming it keeps learning while you use it. For most products, the numbers are fixed after training.'],
    mcq: { prompt: <p>A thermostat turns on the heating below 19 degrees. A new one watches when you are home for a month and then sets its own schedule. What is the difference?</p>, choices: [{ t: 'The second found its rule from examples', ok: true, why: 'That is machine learning. The first follows a rule that a person wrote.' }, { t: 'The second must contain a neural network', why: 'It might, but a much simpler method could learn a schedule.' }, { t: 'The first one is not a computer program', why: 'It may well be. A program can follow a rule written by hand.' }, { t: 'The second one understands what you want', why: 'It fits a pattern to your past behaviour. That is not the same as understanding.' }] },
    num: { prompt: <p>With a = 1, b = 0.5 and c = −8, what score does an email with 6 links and 8 capital words get?</p>, answer: 2, tol: 0.001, hint: '1 × 6 + 0.5 × 8 − 8.', solution: '6 + 4 − 8 = 2. It is above 0, so it is called spam.' },
    game: 'groups-ai',
    leads: <p>Chatbots learn from text. Before a model can learn from text, the text has to be cut into pieces.</p>,
  })
}
