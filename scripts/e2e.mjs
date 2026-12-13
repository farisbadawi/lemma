// End-to-end checks of key learning flows. Run with the dev server up: npm run dev, then npm run e2e.
import { chromium } from 'playwright'
import { readdirSync } from 'node:fs'
const IDS = readdirSync(new URL('../src/lessons', import.meta.url)).filter((f) => f.endsWith('.meta.ts')).map((f) => f.replace('.meta.ts', ''))
const base = `http://localhost:${process.env.PORT || 5199}/#`
const b = await chromium.launch({ channel: process.env.CHANNEL || 'chrome' })
const p = await b.newPage({ viewport: { width: 1280, height: 900 } })
const errors = []
p.on('pageerror', (e) => errors.push(e.message))
let failed = 0
const ok = (cond, msg) => {
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${msg}`)
  if (!cond) failed++
}
const text = async (sel) => (await p.locator(sel).first().textContent())?.trim() ?? ''

// 1. Completing a lesson requires answering every check correctly.
await p.goto(base + '/learn/vectors')
await p.evaluate(() => localStorage.clear())
await p.reload()
await p.waitForTimeout(800)
const num = p.locator('.check:has(.eyebrow:text("Calculate"))')
await num.nth(0).locator('input').fill('10')
await num.nth(0).locator('button:has-text("Check")').click()
ok(await num.nth(0).locator('.feedback.no').isVisible(), 'wrong numeric answer gives a hint')
await num.nth(0).locator('input').fill('11')
await num.nth(0).locator('button:has-text("Check")').click()
ok(await num.nth(0).locator('.feedback.ok').isVisible(), 'correct numeric answer is accepted')
await num.nth(1).locator('input').fill('0.707')
await num.nth(1).locator('button:has-text("Check")').click()
ok(!(await text('.toc-col')).includes('Complete'), 'lesson not complete after 2 of 4 checks')
await p.locator('.choice:has-text("Both double")').click()
ok(await p.locator('.feedback.no').first().isVisible(), 'wrong choice explains why')
await p.locator('.choice:has-text("cosine similarity is unchanged")').click()
await p.locator('.choice').filter({ hasText: /^B/ }).nth(1).click()
await p.waitForTimeout(200)
ok((await text('.toc-col')).includes('Complete'), 'lesson marked complete after all checks')

// 2. Progress and bookmarks persist across reloads.
await p.locator('button[aria-label="Bookmark this lesson"]').click()
await p.goto(base + '/')
await p.reload()
await p.waitForTimeout(600)
ok((await text('.stats')).includes('/' + IDS.length), 'home stats count all lessons after reload')
ok((await p.content()).includes('Bookmarked'), 'bookmark listed on home')

// 3. Search navigates to lessons.
await p.keyboard.press('Meta+k')
await p.keyboard.type('softmax')
await p.keyboard.press('Enter')
await p.waitForTimeout(500)
ok(p.url().includes('logistic-regression'), 'search for "softmax" opens logistic regression')

// 4. Gradient descent: stepping is exact and reset restores state.
await p.goto(base + '/learn/gradient-descent')
await p.waitForTimeout(800)
const fig = p.locator('.figure').first()
await fig.locator('button:has-text("Converge")').click()
for (let i = 0; i < 3; i++) await fig.locator('button:has-text("Step")').click()
await p.waitForTimeout(700) // readout numbers roll to their new value
ok((await fig.locator('.readout').first().textContent()).includes('1.2800'), 'three GD steps from 2.5 with η=0.1 give 1.28 (= 2.5·0.8³)')
await fig.locator('button[aria-label="Reset"]').click()
ok((await fig.locator('.counter').textContent()).includes('step 0'), 'reset returns to step 0')
await fig.locator('button:has-text("Diverge")').click()
await fig.locator('button:has-text("Play")').click()
await p.waitForTimeout(5000)
ok(await fig.locator('.badge.warn:has-text("Diverged")').isVisible(), 'η = 1.05 visibly diverges')

// 5. Every lesson and lab renders without runtime errors.
for (const id of IDS) {
  await p.goto(base + '/learn/' + id)
  await p.waitForTimeout(500)
  await p.locator('.check').first().waitFor({ timeout: 5000 }).catch(() => {})
  const figs = await p.locator('.figure').count()
  const checks = await p.locator('.check').count()
  const texErr = await p.locator('.katex-error').count()
  ok(figs > 0 && checks >= 3 && texErr === 0, `lesson ${id}: ${figs} figures, ${checks} checks, ${texErr} TeX errors`)
  await p.goto(base + '/lab/' + id)
  ok(await p.locator('.figure').first().waitFor({ timeout: 4000 }).then(() => true, () => false), `lab ${id} renders`)
}
ok(errors.length === 0, 'no runtime errors' + (errors.length ? ': ' + errors.join(' | ') : ''))
await b.close()
console.log(failed ? `\n${failed} FAILED` : '\nAll checks passed')
process.exit(failed ? 1 : 0)
