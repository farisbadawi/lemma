// The browser versions of the two trained networks must give the numbers PyTorch gave.
// @ts-expect-error this browser project has no Node types
import { readFileSync } from 'node:fs'
import { expect, test } from 'vitest'
import { centre, open, read } from './digits'
import { append, decode, encode, forward, nextWord, words } from './tinylm'

const file = (f: string) => readFileSync(new URL('../../public/models/' + f, import.meta.url))

test('language model scores and attention match PyTorch', () => {
  const lm = decode(JSON.parse(file('lm.json').toString()), new Uint8Array(file('lm.bin')).buffer)
  const ids = [0, ...encode(lm, 'The little dog was sad because')]
  expect(ids).toEqual([0, 3, 38, 62, 9, 73, 169])
  const { scores, attention } = forward(lm, ids)
  const top = [...scores].map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, 5)
  expect(top.map((t) => t[1])).toEqual([11, 12, 18, 3, 30])
  ;[12.0445, 9.7291, 8.8362, 8.3583, 7.7126].forEach((v, i) => expect(top[i][0]).toBeCloseTo(v, 2))
  ;[0.0667, 0.0281, 0.0083, 0.3454, 0.3803, 0.0535, 0.1177].forEach((v, i) => expect(attention[2][1][6][i]).toBeCloseTo(v, 3))
  const p = nextWord(scores, 0.7)
  expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6)
  expect(p[1]).toBe(0)
})

test('digit reader matches PyTorch and reads all ten examples', () => {
  const net = open(JSON.parse(file('digits.json').toString()))
  const s = read(net, net.examples[0]).scores
  ;[14.8065, -20.706, -2.0152, -10.8072, -0.7305, -5.4861, 1.3167, -12.9531, 0.8433, -1.0802].forEach((v, i) => expect(s[i]).toBeCloseTo(v, 2))
  net.examples.forEach((x, k) => expect(read(net, x).p.indexOf(Math.max(...read(net, x).p))).toBe(k))
  net.examples.forEach((x, k) => expect(read(net, centre(x, 28)!).p.indexOf(Math.max(...read(net, centre(x, 28)!).p))).toBe(k))
  expect(centre(new Float32Array(784), 28)).toBeNull()
})

test('words are added the way they are written', () => {
  expect(words('Tom said, "Hi, I am Tom." He ran!').reduce(append, '')).toBe('Tom said, "Hi, I am Tom." He ran!')
})
