import { usePersistent } from '../lib/store'
import { roundTrip } from '../math/computer'
import { Readout, Slider } from '../ui/controls'
import { Figure, Term } from '../ui/lesson'
import { MB } from '../ui/Tex'
import { Flow, HBars, guide, span } from '../ui/guide'

function TripFig() {
  const [st, set] = usePersistent('internet-fig1', { km: 5600, kb: 200, mbit: 50, work: 300, at: 0 })
  const put = (x: Partial<typeof st>) => set((s) => ({ ...s, ...x }))
  const trip = roundTrip(st.km)
  const send = (st.kb * 8) / st.mbit
  const all = trip + send + st.work
  const steps = [
    { t: 'Your device', d: 'Your app packs the message into a request. The text itself is a small part. The rest says who you are and what you want.' }, { t: 'Router', d: 'The box at home passes your packets to your internet provider. It reads only the address on the outside.' },
    { t: 'Many hops', d: 'A dozen or so machines pass the packets along. The contents are encrypted, so they can deliver them without reading them.' }, { t: 'Server', d: 'It checks your key, does the work, and sends a reply with a status number. 200 means fine, 404 means not found, 429 means slow down.' }]
  return (
    <Figure no="1" title="One request, there and back"
      side={<><Slider tex={false} label="Distance to the server (km)" value={st.km} min={10} max={20000} step={10} digits={0} onChange={(km) => put({ km })} /><Slider tex={false} label="Size of the message (KB)" log value={st.kb} min={1} max={20000} digits={0} onChange={(kb) => put({ kb })} hint="A page of text is about 3 KB. A photo is about 3,000 KB." /><Slider tex={false} label="Connection (megabits per second)" log value={st.mbit} min={1} max={1000} digits={0} onChange={(mbit) => put({ mbit })} /><Slider tex={false} label="Work on the server (ms)" value={st.work} min={0} max={3000} step={10} digits={0} onChange={(work) => put({ work })} /><Readout rows={[['Total wait', span(all)]]} /></>}>
      <Flow label="The way to the server" steps={steps.map((s) => ({ t: s.t }))} at={st.at} onPick={(at) => put({ at })} />
      <p className="hint">{steps[st.at].d}</p>
      <HBars label="Parts of the wait" max={all} rows={[{ l: 'Distance, both ways', v: trip, t: span(trip), c: 'var(--cb)' }, { l: 'Pushing the bytes', v: send, t: span(send), c: 'var(--cc)' }, { l: 'Work on the server', v: st.work, t: span(st.work), c: 'var(--cd)' }]} />
    </Figure>
  )
}
export const Lab = TripFig
export default function Internet() {
  return guide({
    q: <p>You press send, and a second later an answer appears from a building you have never seen. What happened in between?</p>,
    idea: <><p>The internet is a postal service for bytes. Your message is cut into small <Term t="packet">packets</Term>, each with an address on it. Machines along the way pass them on until they reach a <Term t="server">server</Term>, a computer that waits for requests and answers them.</p><p>“The <Term t="cloud">cloud</Term>” is a friendly name for those servers. Your files and chats are on real machines, in real buildings, owned by someone.</p></>,
    predict: { prompt: <p>You move from a 50 megabit connection to a 1,000 megabit one. A short text message goes to a server 5,600 km away. How much faster does the reply start?</p>, options: ['About 20 times', 'About twice', 'Hardly at all'], answer: 2, why: 'A short message takes almost no time to push through either line. Most of the wait is distance and work on the server, and those do not change.', reveal: 'Set the message to 3 KB and move the connection slider. Then try a photo of 3,000 KB.' },
    fig: <TripFig />,
    how: ['Three parts to every wait', <><MB>{'\\text{wait} = \\cb{\\frac{2 \\times \\text{distance}}{200{,}000 \\text{ km/s}}} + \\cc{\\frac{\\text{size}}{\\text{bandwidth}}} + \\cd{\\text{work}}'}</MB><p>Signals in glass fibre travel at about two thirds of the speed of light, which is 200,000 kilometres each second. No upgrade can beat that. It is why companies put servers in many countries.</p></>],
    worked: <><p>London to New York is about 5,600 km.</p><MB>{'\\frac{2 \\times 5600}{200{,}000} = 0.056 \\text{ s} = 56 \\text{ ms}'}</MB><p>Real trips take a little longer, since cables do not run in straight lines and each hop adds a small delay.</p></>,
    more: ['How programs ask for things', <><p>An <Term t="api">API</Term> is a menu for programs. It lists what you may ask for, how to ask, and what comes back. A request to an AI service is a short piece of labelled text, usually in a format called <Term t="json">JSON</Term>:</p><pre className="code">{'{\n  "model": "some-model",\n  "messages": [{ "role": "user", "content": "Why is the sky blue?" }]\n}'}</pre><p>A secret key goes along with it to say who is paying. Anyone who has your key can spend your money, so never paste one into a chat, an email or public code.</p></>],
    ai: <><p><strong>Most AI apps are thin.</strong> The app on your phone sends text to an API and shows what comes back. The model runs elsewhere, which is why it stops working when you go offline.</p><p><strong>What you type leaves your device.</strong> Encryption protects it on the way. The company at the other end can still read it, so its rules on storage matter.</p></>,
    mistakes: ['Expecting faster internet to make a chatbot think faster. Most of the wait is the model writing.', 'Reading the padlock in the browser as “this site is honest”. It only means that nobody on the way can read the traffic.', 'Mixing up megabits and megabytes. A 100 megabit line moves about 12.5 megabytes each second.'],
    mcq: { prompt: <p>A video call to a friend on the other side of the world has a clear picture and an annoying delay. What is the cause?</p>, choices: [{ t: 'The distance, which gives a high latency', ok: true, why: 'The picture is clear, so enough data gets through. It just takes a while to arrive.' }, { t: 'A low bandwidth, which cannot carry video', why: 'Then the picture would be blurred or would freeze.' }, { t: 'The processor, which is too slow for video', why: 'A slow device would stutter. It would not add a steady delay.' }, { t: 'The encryption, which must be undone first', why: 'That takes far less than a thousandth of a second.' }] },
    num: { prompt: <p>What is the shortest possible round trip, in milliseconds, to a server 3,000 km away through fibre?</p>, answer: 30, tol: 0.001, unit: 'ms', hint: 'There and back is 6,000 km, at 200 km for each millisecond.', solution: '6,000 / 200 = 30 ms.' },
    game: 'order-web',
    leads: <p>The message has reached the server. Now follow one line of Python down to the chip.</p>,
  })
}
