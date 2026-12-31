import { useMemo } from 'react'
import { usePersistent } from '../lib/store'
import { CORPUS, learnMerges, tokenize } from '../math/computer'
import { Readout, Slider } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { big, guide } from '../ui/guide'

const ALL = learnMerges(CORPUS, 72)
function TokenFig() {
  const [st, set] = usePersistent('tokens-fig1', { text: 'the unhappy reader is thinking about the words', n: 0 })
  const toks = useMemo(() => tokenize(st.text, ALL.slice(0, st.n)), [st.text, st.n])
  const last = ALL[st.n - 1]
  return (
    <Figure no="1" title="A tokenizer that learns"
      side={<><label className="srcline"><span>Your text</span><textarea value={st.text} maxLength={160} rows={3} onChange={(e) => set((s) => ({ ...s, text: e.target.value }))} /></label><Slider tex={false} label="Pairs it has learned to glue" value={st.n} min={0} max={72} step={1} digits={0} onChange={(n) => set((s) => ({ ...s, n }))} /><Readout rows={[['Letters and spaces', [...st.text].length], ['Tokens', toks.length], ['Newest piece', last ? `“${(last[0] + last[1]).replace(/ /g, '␣')}”` : 'none yet']]} /></>}
      foot={<span>It learned from a paragraph of about 100 words. Real tokenizers learn from a huge amount of text and often keep 100,000 pieces or more. The mark ␣ is a space.</span>}>
      <div className="toks" role="img" aria-label={`${toks.length} tokens`}>{toks.map((t, i) => <span key={i} style={{ ['--c' as string]: `var(--c${'abcde'[i % 5]})` }}>{t.replace(/ /g, '␣')}</span>)}</div>
    </Figure>
  )
}
function WindowFig() {
  const [st, set] = usePersistent('tokens-fig2', { turns: 20, per: 250, win: 8000, price: 3 })
  const put = (x: Partial<typeof st>) => set((s) => ({ ...s, ...x }))
  const total = st.turns * st.per
  const read = (st.per * st.turns * (st.turns + 1)) / 2
  const kept = Math.min(st.turns, Math.floor(st.win / st.per))
  return (
    <Figure no="2" title="A chat filling its window" side={<><Slider tex={false} label="Messages so far" value={st.turns} min={1} max={120} step={1} digits={0} onChange={(turns) => put({ turns })} /><Slider tex={false} label="Tokens in each message" value={st.per} min={50} max={1000} step={50} digits={0} onChange={(per) => put({ per })} /><Slider tex={false} label="Context window (tokens)" log value={st.win} min={2000} max={200000} digits={0} onChange={(win) => put({ win: Math.round(win / 1000) * 1000 })} /><Slider tex={false} label="Dollars per million tokens read" value={st.price} min={0.1} max={15} step={0.1} digits={1} onChange={(price) => put({ price })} /></>}
      foot={<Readout rows={[['Whole conversation', `${total.toLocaleString('en')} tokens`], ['Read in total, if every message reads all before it', `${big(read)} tokens, $${((read * st.price) / 1e6).toFixed(read * st.price < 1e5 ? 3 : 2)}`]]} />}>
      <div className="cells chat" style={{ ['--n' as string]: 20 }} role="img" aria-label={`${kept} of ${st.turns} messages fit`}>{Array.from({ length: st.turns }, (_, i) => <i key={i} className={i >= st.turns - kept ? 'ok' : 'no'} />)}</div>
      <p className="hint">{kept < st.turns ? <><b className="c-a">The first {st.turns - kept} messages no longer fit.</b> The app must drop or summarize them, so the model cannot see them.</> : <><b className="c-d">Everything fits.</b> The model can see the whole chat.</>}</p>
    </Figure>
  )
}
export const Lab = () => <><TokenFig /><WindowFig /></>
export default function Tokens() {
  return guide({
    q: <p>People count AI in tokens: price per token, tokens per second, a window of 200,000 tokens. What is a token?</p>,
    idea: <><p>A <Term t="llm">language model</Term> does not read letters or whole words. It reads <Term t="token">tokens</Term>, which are common pieces of text. A frequent word is one token. A rare word is split into several.</p><p>Letters would be too small, since every sentence would become hundreds of steps. Whole words would be too many, and a new name or a typing mistake would have no entry. Pieces are the compromise.</p></>,
    predict: { prompt: <p>The tokenizer below looks for the pair of neighbours that appears most often and glues it together. What will it glue first in English text?</p>, options: ['t and h', 'q and u', 'z and e'], answer: 0, why: 'In “the”, “that”, “other” and “then”, t is followed by h again and again. Frequency is all it looks at.', reveal: 'Move the slider from 0 to 3 and watch “the” become a single piece.' },
    fig: <TokenFig />,
    how: ['Glue the most common pair, repeat', <><p>This method is called <Term t="bpe">byte pair encoding</Term>. Start with single letters. Count every pair of neighbours. Join the most common pair into a new piece. Repeat thousands of times.</p><p>It knows nothing about grammar. Even so, pieces such as “ing” and “un” appear, because they are common.</p><p>For English, a useful rule of thumb is 4 tokens for every 3 words.</p><MB>{'\\text{tokens} \\approx \\frac{4}{3} \\times \\ca{\\text{words}}'}</MB><p>Other languages and computer code often need more tokens for the same meaning.</p></>],
    worked: <><p>A 3,000 word report is about 4,000 tokens. At $3 for a million tokens, reading it costs:</p><MB>{'\\frac{4000}{1{,}000{,}000} \\times 3 = 0.012 \\text{ dollars}'}</MB><p>That is a little over one cent.</p></>,
    more: ['The window', <><p>The <Term t="context">context window</Term> is the most a model can take in at once. Your messages, its replies, your files and hidden instructions all share it. The model has no other memory of the chat. Each time you press send, the whole conversation is given to it again.</p><WindowFig /><p>A large window does not mean perfect attention. One study found that models used facts at the beginning or end of a long text better than facts in the middle.</p></>],
    aiTitle: 'What this explains',
    ai: <><p><strong>Why models can stumble over spelling.</strong> Ask how many times r appears in “strawberry” and the model sees a few pieces, not ten letters.</p><p><strong>Why a long chat goes strange.</strong> Early details may have been dropped or summarized. Start a new chat and paste in what matters.</p><p><strong>Why output costs more.</strong> Reading can be done for many tokens at once, while writing goes one token at a time.</p></>,
    mistakes: ['Counting words when the limit is in tokens. Leave a third extra.', 'Believing that the model remembers last week’s chat. It does only if the app saved notes and put them back into the window.', 'Pasting in everything because it fits. Irrelevant text costs money and hides the part that matters.'],
    mcq: { prompt: <p>Ninety messages into a chat, the assistant forgets a rule from your first message. What is the most likely reason?</p>, choices: [{ t: 'The first message no longer fits in the window', ok: true, why: 'What is outside the window does not exist for the model. Repeat the rule, or start fresh with it at the top.' }, { t: 'The model has got tired after so many replies', why: 'It runs from the same fixed numbers every time.' }, { t: 'The model learned new habits during the chat', why: 'Its parameters do not change while you chat.' }, { t: 'Rules can only be given in capital letters', why: 'Capitals make no such difference, and they take more tokens.' }] },
    num: { prompt: <p>About how many tokens is a 1,500 word essay in English?</p>, answer: 2000, tol: 0.03, unit: 'tokens', hint: 'Multiply by 4, then divide by 3.', solution: '1,500 × 4 / 3 = 2,000.' },
    game: 'guess-tokens',
    leads: <p>Now the model can read. Next comes the training that turns a reader into an assistant.</p>,
  })
}
