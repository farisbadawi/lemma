import { usePersistent } from '../lib/store'
import { DOCS, search } from '../math/computer'
import { Readout, Seg, Slider } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { guide } from '../ui/guide'

const ASK = ['How long can I borrow a book?', 'What is the fine for an overdue novel?', 'Are you open at the weekend?', 'Where can I park?']
function SearchFig() {
  const [st, set] = usePersistent('rag-fig1', { q: ASK[1], mean: 0, k: 1 })
  const put = (x: Partial<typeof st>) => set((s) => ({ ...s, ...x }))
  const hits = search(st.q, !!st.mean)
  const sent = hits.slice(0, st.k).filter((h) => h.score > 0)
  return (
    <Figure no="1" title="A library’s help pages"
      side={<><label className="srcline"><span>Your question</span><input value={st.q} maxLength={80} onChange={(e) => put({ q: e.target.value })} /></label><Seg label="Match by" value={st.mean} options={[{ v: 0, l: 'Same words' }, { v: 1, l: 'Meaning' }]} onChange={(mean) => put({ mean })} /><Slider tex={false} label="Pages to pass on" value={st.k} min={1} max={4} step={1} digits={0} onChange={(k) => put({ k })} /><Readout rows={[['Pages the model gets', sent.length], ['Best match score', hits[0].score.toFixed(2)]]} /></>}
      foot={<div className="chips">{ASK.map((q) => <button key={q} className="btn ghost" onClick={() => put({ q })}>{q}</button>)}</div>}>
      <ul className="pages">{hits.map((h, i) => <li key={h.i} className={i < st.k && h.score > 0 ? 'on' : ''}><b>{DOCS[h.i].t}</b><span>{DOCS[h.i].d}</span><i><em style={{ width: `${100 * h.score}%` }} /></i><small>{h.score.toFixed(2)}</small></li>)}</ul>
      <p className="hint">{sent.length ? 'The lit pages are pasted into the prompt, above your question. The model answers from them.' : <><b className="c-a">Nothing was found.</b> A good system now says so. A careless one lets the model guess.</>}</p>
    </Figure>
  )
}
export const Lab = SearchFig
export default function Rag() {
  return guide({
    q: <p>A chatbot has never seen your company’s handbook. How can it answer questions about it, and point to the page?</p>,
    idea: <><p>Retraining a model every time a page changes would be slow and costly. There is a simpler way. Search the pages first, paste the best ones into the prompt, and ask the model to answer from them.</p><p>It is an open-book exam. The model does not need to remember the page. It only needs to read it. The technique is called <Term t="rag">RAG</Term>, for retrieval-augmented generation.</p></>,
    predict: { prompt: <p>You ask: “What is the fine for an overdue novel?” The page says: “A book returned late costs twenty cents for each day.” Will a search for the same words find it?</p>, options: ['Yes', 'No, they share no important word'], answer: 1, why: 'Fine, overdue and novel do not appear on the page. It says costs, late and book. The meaning matches and the words do not.', reveal: 'Compare “Same words” with “Meaning” for this question.' },
    fig: <SearchFig />,
    how: ['Searching by meaning', <><p>An <Term t="embedterm">embedding</Term> turns a piece of text into a list of numbers, so that texts with similar meanings get similar lists. To search, turn the question into a list too, and find the pages whose lists point in nearly the same direction.</p><MB>{'\\text{match} = \\frac{\\ca{q} \\cdot \\cb{d}}{\\|\\ca{q}\\|\\,\\|\\cb{d}\\|}'}</MB><p>This is cosine similarity: q is the question, d is the page, and the result is near 1 when they agree. The figure uses a small hand-made table of words with the same meaning. Real systems use a trained network and keep the lists in a <Term t="vectordb">vector database</Term>.</p></>],
    worked: <><p>Question (2, 1), page (4, 2). One is exactly twice the other, so they point the same way:</p><MB>{'\\frac{2 \\times 4 + 1 \\times 2}{\\sqrt{5} \\times \\sqrt{20}} = \\frac{10}{10} = 1'}</MB></>,
    aiTitle: 'Using it well',
    ai: <><p><strong>Most products that “chat with your documents” work this way.</strong> When one fails, ask first which pages were found. If the right page was not among them, a better model will not help.</p><p><strong>Ask for the source.</strong> A good system shows the passage next to the answer, so that you can check it in seconds.</p><p><strong>Keep the pages clean.</strong> If an old policy is still in the pile, it can be found and quoted with complete confidence.</p></>,
    mistakes: ['Passing on as many pages as will fit. Extra pages cost money and can bury the useful one.', 'Blaming the model for a search problem. Look at what it was given.', 'Thinking RAG ends hallucination. It lowers the risk. The model can still misread the page or add to it.', 'Forgetting permissions. If the search can see private files, so can anyone who asks the right question.'],
    mcq: { prompt: <p>A help bot gives last year’s price. The new price list was uploaded yesterday, and the old one is still there. What fixes it?</p>, choices: [{ t: 'Remove the old list and update the search index', ok: true, why: 'The bot answers from what the search finds. With the old page gone it cannot be found.' }, { t: 'Switch to a larger model with more parameters', why: 'It would read the same old page and give the same old price.' }, { t: 'Tell the bot in capital letters to be accurate', why: 'It was accurate about the page it was given.' }, { t: 'Lower the temperature so that it stops guessing', why: 'It was not guessing. It was reading the wrong page.' }] },
    num: { prompt: <p>What is the cosine similarity of (3, 4) and (4, 3)?</p>, answer: 0.96, tol: 0.005, hint: 'The dot product is 24. Both lengths are 5.', solution: '24 / (5 × 5) = 0.96.' },
    game: 'fix-rag',
    leads: <p>Search is one tool a model can use. Give it several, and let it decide what to do next, and you have an agent.</p>,
  })
}
