import { usePersistent } from '../lib/store'
import { maxTokens, modelGB } from '../math/computer'
import { Readout, Seg, Slider } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Cells, guide } from '../ui/guide'

const CHIP = { laptop: { n: 'A laptop', gb: 16, bw: 100 }, card: { n: 'A gaming card', gb: 24, bw: 1000 }, h100: { n: 'An H100', gb: 80, bw: 3350 } }
function FitFig() {
  const [st, set] = usePersistent('vram-fig1', { b: 13, bits: 16, chip: 'card' as keyof typeof CHIP })
  const c = CHIP[st.chip]
  const gb = modelGB(st.b, st.bits)
  const fits = gb <= c.gb
  const cells = c.gb
  return (
    <Figure no="1" title="Will this model run here?"
      side={<><Slider tex={false} label="Parameters (billions)" log value={st.b} min={1} max={500} digits={st.b < 10 ? 1 : 0} onChange={(b) => set((s) => ({ ...s, b }))} /><Seg label="Bits for each parameter" value={st.bits} options={[16, 8, 4].map((v) => ({ v, l: String(v) }))} onChange={(bits) => set((s) => ({ ...s, bits }))} /><Seg label="Chip" value={st.chip} options={[{ v: 'laptop', l: 'Laptop' }, { v: 'card', l: 'Gaming card' }, { v: 'h100', l: 'H100' }]} onChange={(chip) => set((s) => ({ ...s, chip }))} />
        <Readout rows={[['Model size', `${+gb.toPrecision(3)} GB`], ['Memory on the chip', `${c.gb} GB`], ['Memory speed', `${c.bw.toLocaleString('en')} GB/s`], ['Fastest writing, one chat', fits ? `${Math.floor(maxTokens(gb, c.bw))} tokens/s` : 'does not fit']]} /></>}>
      <Cells n={cells} cols={st.chip === 'h100' ? 16 : 8} label={fits ? `Fits: ${gb.toFixed(1)} of ${c.gb} gigabytes used` : `Does not fit: needs ${gb.toFixed(1)} gigabytes`} of={(i) => (i < gb ? (fits ? 'ok' : 'no') : '')} />
      <p className="hint">{fits ? <><b className="c-d">It fits.</b> {(c.gb - gb).toFixed(1)} GB are left for the conversation and the system.</> : <><b className="c-a">It does not fit.</b> It is {(gb - c.gb).toFixed(1)} GB too big. Try fewer bits, a smaller model or a larger chip.</>} Each square is 1 GB.</p>
    </Figure>
  )
}
export const Lab = FitFig
export default function Vram() {
  return guide({
    q: <p>Someone says a model has 70 billion parameters. Can your computer run it, and how fast?</p>,
    idea: <><p>A trained model is a file full of numbers. To run it, all of them must sit in memory right beside the chip that does the sums. On a graphics card that memory is called <Term t="vram">VRAM</Term>.</p><p>So the first question about any model is not how clever it is. It is whether it fits. The second is how fast the chip can read it, because writing one token means reading almost every number once.</p></>,
    predict: { prompt: <p>A 13 billion parameter model is stored with 16 bits each. Does it fit on a card with 24 GB?</p>, options: ['Yes, easily', 'No, it just misses', 'No, it needs over 100 GB'], answer: 1, why: '16 bits is 2 bytes, so it needs 26 GB. It misses by 2 GB.', reveal: 'Now switch from 16 bits to 8. The same model needs half the space and fits.' },
    fig: <FitFig />,
    how: ['Two short sums', <><p>Size first. There are 8 bits in a byte, so divide the bits by 8 to get bytes, then multiply by the number of parameters.</p><MB>{'\\text{size in GB} = \\ca{\\text{billions of parameters}} \\times \\frac{\\cb{\\text{bits}}}{8}'}</MB><p>Then speed. If the chip reads the whole model once for each token, the most tokens per second is how many times it can read the model in a second.</p><MB>{'\\text{tokens per second} \\le \\frac{\\text{memory speed}}{\\text{model size}}'}</MB><p>This is a ceiling for a single chat. Real speeds are lower. Companies serve many chats together, so that one read of the model serves them all.</p></>],
    worked: <><p>A 7 billion parameter model at 16 bits, on an H100 that reads 3,350 GB each second:</p><MB>{'7 \\times \\frac{16}{8} = 14 \\text{ GB}, \\qquad \\frac{3350}{14} \\approx 239 \\text{ tokens per second}'}</MB></>,
    more: ['Shrinking a model', <><p><Term t="quantization">Quantization</Term> stores each number with fewer bits, like rounding 3.14159 to 3.1. Going from 16 bits to 8 halves the memory, and studies find very little loss in quality. At 4 bits the model is a quarter of the size, and quality often drops a little.</p><p>A smaller model is also faster, since there is less to read. Leave some memory free as well. The model keeps notes on the conversation, the <Term t="kvcache">KV cache</Term>, and they grow with every token.</p></>],
    aiTitle: 'What you can do with this',
    ai: <><p><strong>Judge any model in ten seconds.</strong> Halve the parameters in billions, and that is its size in GB at 4 bits. A 70 billion model needs about 35 GB.</p><p><strong>Choose hardware by memory first.</strong> A card with fast arithmetic and too little memory cannot run the model at full speed at all.</p></>,
    mistakes: ['Confusing the computer’s RAM with the card’s own memory. A PC with 64 GB of RAM can still run out on a card with 8 GB.', 'Treating bits as bytes. 7 billion parameters at 16 bits is 14 GB, not 112 GB.', 'Filling memory to the last gigabyte. The conversation needs room too.', 'Expecting a chip with twice the arithmetic to write twice as fast. If memory is the bottleneck, nothing changes.'],
    mcq: { prompt: <p>A model fits on your card but writes slowly. The arithmetic units are mostly idle. What would help most?</p>, choices: [{ t: 'Storing the weights with fewer bits', ok: true, why: 'Idle units are waiting for data. A smaller model means less to read for every token.' }, { t: 'A chip with twice as many workers', why: 'The workers you have are already waiting. More of them would wait too.' }, { t: 'A larger hard disk for the model file', why: 'The disk is only used while loading. After that everything is in memory.' }, { t: 'A faster connection to the internet', why: 'The model runs on your own machine. The internet is not involved.' }] },
    num: { prompt: <p>How many gigabytes does a 70 billion parameter model take at 4 bits each?</p>, answer: 35, tol: 0.001, unit: 'GB', hint: '4 bits is half a byte.', solution: '70 × 4 / 8 = 35 GB.' },
    game: 'guess-memory',
    leads: <p>Running a finished model takes one chip, or a few. Making one takes a building.</p>,
  })
}
