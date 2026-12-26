// The three live models and how their weights load. Shared by the home page and the Live AI page.
import { open, type DigitFile, type DigitNet } from '../math/digits'
import { decode, type LM, type LMInfo } from '../math/tinylm'

export const MACHINES = [
  { id: 'words', title: 'Finish my sentence', line: 'Type a few words. A small transformer predicts the next one, and shows you which words it looked at.', lessons: ['attention', 'transformer', 'lm'] },
  { id: 'digits', title: 'Read my handwriting', line: 'Draw a digit. Watch it pass through two layers of filters and come out as ten probabilities.', lessons: ['conv', 'cnn', 'logistic-regression'] },
  { id: 'teach', title: 'Teach a network', line: 'Place your own points in two colours, press Train, and watch each neuron find its job.', lessons: ['backprop', 'activations', 'gradient-descent'] },
]
const asset = (f: string) => import.meta.env.BASE_URL + 'models/' + f

let lmLoad: Promise<LM> | null = null
export const loadLM = () =>
  (lmLoad ??= Promise.all([fetch(asset('lm.json')).then((r) => r.json() as Promise<LMInfo>), fetch(asset('lm.bin')).then((r) => r.arrayBuffer())]).then(([i, b]) => decode(i, b)).catch((e) => ((lmLoad = null), Promise.reject(e))))

let digitLoad: Promise<DigitNet> | null = null
export const loadDigits = () => (digitLoad ??= fetch(asset('digits.json')).then((r) => r.json() as Promise<DigitFile>).then(open).catch((e) => ((digitLoad = null), Promise.reject(e))))
export const PAD = 112
