import { expect, it } from 'vitest'
import { isAnswer, isClose } from './grade'

it('accepts sensible rounding and rejects near misses on small answers', () => {
  expect(isClose(0.0115, 0.01153, 0.0006)).toBe(true)
  expect(isClose(0, 0.0115, 0.02)).toBe(false)
  expect(isClose(0.0144, 0.0115, 0.02)).toBe(false)
  expect(isClose(0.33, 1 / 3)).toBe(true)
  expect(isClose(101, 100)).toBe(true)
  expect(isClose(102, 100)).toBe(false)
  expect(isClose(0, 0)).toBe(true)
  expect(isClose(-3, 3)).toBe(false)
})

it('grades practice answers to about 3 decimals at every size', () => {
  expect(isAnswer(0.33, 1 / 3)).toBe(true)
  expect(isAnswer(0.043, 0.0432)).toBe(true)
  expect(isAnswer(0.003, 0.0032)).toBe(true)
  expect(isAnswer(0, 0.0032)).toBe(false)
  expect(isAnswer(0.04, 0.0432)).toBe(false)
  expect(isAnswer(1235, 1234.6)).toBe(true)
  expect(isAnswer(5, 4)).toBe(false)
})
