import { chromium } from 'playwright'
import assert from 'node:assert/strict'
import { readdirSync } from 'node:fs'
const b = await chromium.launch({ channel: 'chrome' })
try {
  const p = await b.newPage({ viewport: { width: 390, height: 844 } })
  const url = 'http://localhost:' + (process.env.PORT || 5199) + '/#'
  p.setDefaultTimeout(7000)
  const errors = []
  p.on('pageerror', (e) => errors.push(e.message))
  if (!process.argv.includes('--review-only')) {
    const queue = readdirSync('src/lessons').filter((f) => f.endsWith('.tsx')).map((f) => f.slice(0, -4))
    await Promise.all(
      Array.from({ length: 6 }, async () => {
        const q = await b.newPage({ viewport: { width: 390, height: 844 } })
        q.setDefaultTimeout(9000)
        q.on('pageerror', (e) => errors.push(e.message))
        for (let id; (id = queue.shift()); ) {
          await q.goto(url + '/learn/' + id)
          const area = q.locator('#guided-practice')
          await area.locator('summary').click()
          await area.getByText('Show all steps').click()
          assert.equal(await area.locator('.katex-error').count(), 0, id)
          assert.equal(await area.locator('input').count(), 2, id)
          const before = await area.locator('.prompt').allTextContents()
          await area.getByText('New numbers').click()
          assert.notDeepEqual(await area.locator('.prompt').allTextContents(), before, id)
        }
      }),
    )
  }
  await p.goto(url + '/learn/vectors')
  await p.getByLabel('Build the idea').fill('9999')
  await p.locator('#guided-practice').getByRole('button', { name: 'Check', exact: true }).first().click()
  await p.getByText('Not yet.').waitFor()
  assert.equal(await p.evaluate(() => JSON.parse(localStorage['lemma:progress:v1']).reviews.vectors), undefined)
  await p.getByText('Try a fresh problem').click()
  for (let i = 0; i < 3; i++) {
    const q = await p.locator('form h3').innerText()
    const [x, y, z] = q.match(/\d+/g).map(Number)
    const answer = [z - y * Number(q.match(/\d+/g).at(-1)), (x + y) / 2, (y - x) ** 2 / 2][i]
    await p.getByLabel('Practice answer').fill(String(answer))
    await p.locator('form button').click()
    await p.locator('form').getByText('Correct', { exact: false }).waitFor()
    await p.getByText('New attempt').click()
  }
  await p.goto(url + '/study')
  await p.getByRole('group', { name: 'What to practise' }).getByRole('button', { name: 'Linear algebra' }).click()
  await p.getByText(/1 of 6 lessons/).waitFor()
  await p.getByText(/Start \d+ questions/).click()
  await p.getByLabel('Practice answer').waitFor()
  assert.deepEqual(errors, [])
  console.log('All guided lessons, derivations, review stages and mixed practice passed.')
} finally {
  await b.close()
}
