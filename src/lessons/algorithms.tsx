import { useState } from 'react'
import { usePersistent } from '../lib/store'
import { halving, worstHalving } from '../math/computer'
import { Readout, Slider } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Cells, HBars, big, guide, span } from '../ui/guide'

function SearchFig() {
  const [goal, setGoal] = useState(44)
  const [k, setK] = useState(0)
  const looks = halving(64, goal)
  const now = k ? looks[Math.min(k, looks.length) - 1] : { lo: 0, hi: 63, mid: -1 }
  const found = now.mid === goal
  const [lo, hi] = found ? [goal, goal] : now.mid < 0 ? [0, 63] : now.mid < goal ? [now.mid + 1, now.hi] : [now.lo, now.mid - 1]
  return (
    <Figure no="1" title="Find one number among 64 in order"
      side={<><Slider tex={false} label="Hidden number" value={goal + 1} min={1} max={64} step={1} digits={0} onChange={(v) => (setGoal(v - 1), setK(0))} /><Readout rows={[['Looks so far, halving', Math.min(k, looks.length)], ['Numbers still possible', hi - lo + 1], ['Looks when reading in order', goal + 1]]} /></>}
      foot={<><button className="btn primary" disabled={found} onClick={() => setK(k + 1)}>{found ? 'Found it' : 'Look in the middle'}</button><button className="btn ghost" onClick={() => setK(0)}>Start again</button></>}>
      <Cells n={64} cols={16} text={(i) => i + 1} label={`${hi - lo + 1} numbers still possible`} of={(i) => (found && i === goal ? 'ok now' : i === now.mid ? 'no now' : i >= lo && i <= hi ? 'ord' : 'dim')} />
      <p className="hint">{found ? `Found in ${looks.length} looks.` : k ? `It is ${now.mid < goal ? 'higher' : 'lower'} than ${now.mid + 1}, so everything on the other side is ruled out.` : 'The numbers are in order. Each look tells you which half to keep.'}</p>
    </Figure>
  )
}
function GrowthFig() {
  const [st, set] = usePersistent('algorithms-fig2', { n: 1e6 })
  const rows: [string, number, string][] = [['Halving', worstHalving(st.n), 'var(--cd)'], ['Read each one', st.n, 'var(--cb)'], ['Compare every pair', (st.n * (st.n - 1)) / 2, 'var(--ca)']]
  return (
    <Figure no="2" title="How the work grows" side={<Slider tex={false} label="Size of the list" log value={st.n} min={10} max={1e9} digits={0} onChange={(n) => set({ n: Math.round(n) })} />}>
      <HBars label="Time at one billion steps each second" log={[1, 1e18]} rows={rows.map(([l, v, c]) => ({ l, v, c, t: `${big(v)} steps` }))} />
      <p className="hint">At a billion steps each second: {rows.map(([l, v]) => `${l.toLowerCase()} ${span(v / 1e6)}`).join(', ')}.</p>
    </Figure>
  )
}
export const Lab = () => <><SearchFig /><GrowthFig /></>
export default function Algorithms() {
  return guide({
    q: <p>Two programs do the same job on the same computer. One takes a second, the other takes a year. How is that possible?</p>,
    idea: <><p>An <Term t="algorithm">algorithm</Term> is an exact method, like a recipe. Different methods can reach the same answer with very different amounts of work.</p><p>To find a word in a paper dictionary, you could read from page one. Or you could open it in the middle, see which half your word is in, and repeat. The second method throws away half the book with each look.</p></>,
    predict: { prompt: <p>With halving, 64 numbers need at most 7 looks. How many would a list of one billion need?</p>, options: ['About 30', 'About 1,000', 'About 100 million'], answer: 0, why: 'Each look halves what is left. A billion can be halved only about 30 times before one item remains.', reveal: 'Hide a number and count the looks. Then drag the list size in the second figure up to a billion.' },
    fig: <SearchFig />,
    how: ['Count steps, not seconds', <><p>Seconds depend on the machine. Steps depend on the method. So people describe a method by how its steps grow with the size of the list, <em>n</em>. This is called <Term t="bigo">big O</Term>.</p><MB>{'\\cd{\\log_2 n} \\quad < \\quad \\cb{n} \\quad < \\quad \\ca{n^2}'}</MB><p>The first is the number of times you can halve <em>n</em>. The second reads every item. The third compares every item with every other.</p><GrowthFig /></>],
    worked: <><p>A phone book has a million names.</p><MB>{'2^{20} = 1{,}048{,}576 \\quad\\Rightarrow\\quad \\text{at most 20 looks}'}</MB><p>Reading from the top would take 500,000 looks on average. Halving is about 25,000 times less work.</p></>,
    ai: <><p><strong>Attention compares every token with every other.</strong> That is n × n work. Doubling the length of the text makes that part of the work four times larger. It is one reason long contexts cost more.</p><p><strong>Searching documents uses clever shortcuts.</strong> Comparing a question with a billion stored pages one by one would be slow, so vector databases look only in promising areas.</p></>,
    mistakes: ['Forgetting that halving needs the list to be sorted. On a shuffled list, looking in the middle tells you nothing.', 'Always reaching for the clever method. For ten items, reading them all is simpler and just as fast.', 'Buying a faster computer to rescue a method that grows with n². At ten times the data it is slow again.'],
    mcq: { prompt: <p>A method compares every photo with every other to find duplicates. 1,000 photos take 1 second. About how long do 10,000 take?</p>, choices: [{ t: 'About 100 seconds', ok: true, why: 'Ten times the photos gives about 10 × 10 = 100 times the pairs.' }, { t: 'About 10 seconds', why: 'That would be right if each photo were looked at once. Here it is compared with all the others.' }, { t: 'About 4 seconds', why: 'That is how halving would grow. Comparing pairs grows much faster.' }, { t: 'About 1,000 seconds', why: 'That would be cubic growth. Pairs grow with the square.' }] },
    num: { prompt: <p>How many different pairs are there among 200 items?</p>, answer: 19900, tol: 0, hint: 'Each of the 200 pairs with 199 others, but that counts every pair twice.', solution: '200 × 199 / 2 = 19,900.' },
    game: 'guess-steps',
    leads: <p>So far everything has happened on one machine. A chatbot usually lives on someone else’s.</p>,
  })
}
