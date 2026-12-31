// End-to-end checks of key learning flows. Run with the dev server up: npm run dev, then npm run e2e.
import { chromium } from 'playwright'
import { readFileSync, readdirSync } from 'node:fs'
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
ok(!(await text('.toc-col')).includes('Finished'), 'lesson not finished after 2 of 4 checks')
await p.locator('.choice:has-text("Both double")').click()
ok(await p.locator('.feedback.no').first().isVisible(), 'wrong choice explains why')
await p.locator('.choice:has-text("cosine similarity is unchanged")').click()
for (const c of await p.locator('.check:has(.choice)').last().locator('.choice').all()) if (await c.isEnabled()) await c.click() // answers are shuffled, so try each until one is right
await p.waitForTimeout(200)
ok((await text('.toc-col')).includes('Finished'), 'lesson marked finished after all questions')

// 2. Progress and bookmarks persist across reloads.
await p.locator('button[aria-label="Bookmark this lesson"]').click()
await p.goto(base + '/')
await p.reload()
await p.waitForTimeout(600)
ok(/1 of \d+ lessons/.test(await text('.now')), 'home shows progress on the path after reload')
ok(await p.evaluate(() => JSON.parse(localStorage['lemma:progress:v1']).bookmarks.includes('vectors')), 'bookmark survives a reload')

ok(await p.locator('.hero-land canvas').isVisible(), 'the landscape draws on the home page')
await p.goto(base + '/study')
await p.locator('.road tbody tr').first().waitFor()
ok((await p.locator('.road tbody tr').count()) >= 6, 'Practise shows every step of the path')
ok((await text('.todo h2')).startsWith('Review'), 'a finished lesson is the next review')
ok(await p.locator('.road a[aria-label="Its questions: done"]').first().isVisible(), 'the finished lesson is ticked')
await p.goto(base + '/learn/vectors?do=derive')
ok(await p.locator('#mastery .nextline').waitFor({ timeout: 9000 }).then(() => true, () => false), 'a link from Practise opens the right task')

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
ok(await fig.locator('.badge.warn:has-text("Diverged")').waitFor({ timeout: 15000 }).then(() => true, () => false), 'η = 1.05 visibly diverges')

// 5. Levels, mastery tasks and the final test.
const fresh = async (path, store) => {
  const page = await (await b.newContext({ viewport: { width: 1280, height: 900 } })).newPage()
  page.on('pageerror', (e) => errors.push(path + ': ' + e.message))
  if (store) await page.addInitScript((v) => localStorage.setItem('lemma:progress:v1', v), JSON.stringify(store))
  await page.goto(base + path)
  return page
}
const extras = JSON.parse(readFileSync(new URL('../src/content/extras.json', import.meta.url)))
const mastered = (page) => page.evaluate(() => JSON.parse(localStorage['lemma:progress:v1']).mastery)
const flows = [
  async () => {
    const page = await fresh('/learn/gradient-descent')
    await page.locator('.lvl button', { hasText: 'Intuition' }).click()
    await page.waitForTimeout(400)
    const easy = await page.locator('.check:has(.eyebrow:text("Calculate"))').count()
    await page.locator('.lvl button', { hasText: 'Rigorous' }).click()
    await page.waitForTimeout(400)
    ok(easy === 0 && (await page.locator('.lesson details.deeper[open]').count()) > 0, 'levels: Intuition hides calculations, Rigorous opens the proofs')
  },
  async () => {
    const page = await fresh('/learn/mdp')
    await page.locator('.taskhead', { hasText: /mistake/i }).click()
    await page.locator('.argument .line').nth(extras.mdp.mistake.wrong).click()
    await page.locator('.taskbody .fixed').waitFor()
    ok(!!(await mastered(page)).mdp?.mistake, 'finding the wrong line counts towards mastery')
  },
  async () => {
    const page = await fresh('/learn/gradient-descent')
    await page.locator('.taskhead').nth(3).click()
    await page.getByRole('button', { name: 'See a solution' }).click()
    await page.locator('.editor textarea').fill(await page.locator('.solution').innerText())
    await page.getByRole('button', { name: 'Run and check' }).click()
    await page.locator('.results .feedback.ok').waitFor({ timeout: 60000 })
    ok(!!(await mastered(page))['gradient-descent']?.code, 'Python runs in the page and a correct solution passes')
  },
  async () => {
    const page = await fresh('/test/quick')
    await page.getByRole('button', { name: 'Begin' }).click()
    for (let k = 0; k < 12; k++) {
      await page.locator('.quiz-q').waitFor()
      if (await page.locator('.quiz input').count()) await page.getByRole('button', { name: 'I don’t know' }).click()
      else await page.locator('.argument .line').first().click()
      await page.getByRole('button', { name: /Next question|See your result/ }).click()
    }
    ok(/^\d+ of 12/.test(await page.locator('main.test').innerText()), 'final test runs to a score')
  },
  async () => {
    const page = await fresh('/live/words')
    await page.waitForFunction(() => document.querySelector('.btn.primary')?.disabled === false)
    const before = (await page.locator('.say textarea').inputValue()).length
    await page.getByRole('button', { name: 'One word' }).click()
    await page.waitForTimeout(300)
    ok((await page.locator('.say textarea').inputValue()).length > before, 'the language model writes the next word')
  },
  async () => {
    const page = await fresh('/learn/activations')
    await page.setViewportSize({ width: 390, height: 844 })
    await page.waitForTimeout(1500)
    const seen = new Set()
    for (let k = 0; k < 4; k++) {
      await page.evaluate(() => dispatchEvent(new Event('resize')))
      await page.waitForTimeout(350)
      seen.add(await page.evaluate(() => [...document.querySelectorAll('.fig-stage svg text')].map((t) => t.style.translate).join()))
    }
    ok(seen.size === 1 && /px/.test([...seen][0]), 'labels moved apart stay where they were put')
  },
  async () => {
    const page = await fresh('/learn/eigen')
    await page.locator('#plain').waitFor()
    const dock = page.locator('.symdock')
    ok(!(await dock.evaluate((d) => d.classList.contains('on'))), 'symbols button waits while the list itself is on screen')
    await page.evaluate(() => scrollTo(0, 2600))
    await page.locator('.symdock.on .btn').click()
    ok((await page.locator('.sympanel dt').count()) > 4, 'symbols panel lists every symbol')
    await page.keyboard.press('Escape')
    ok((await page.locator('.sympanel').count()) === 0, 'Escape closes the symbols panel')
  },
]
await Promise.all(flows.map((f) => f().catch((e) => ok(false, e.message.split('\n')[0]))))

// 5b. One quiz of every kind can be won, and the win is kept. The answers come from the quiz data itself.
{
  const page = await fresh('/quizzes')
  const { kinds, total, picks } = await page.evaluate(async () => {
    const { GAMES, KINDS } = await import('/src/content/games.ts')
    const { GLOSSARY } = await import('/src/content/glossary.ts')
    const picks = Object.keys(KINDS).map((k) => GAMES.find((g) => g.kind === k))
    return { kinds: Object.keys(KINDS).length, total: GAMES.length, picks: picks.map((g) => (g.kind === 'match' ? { ...g, defs: Object.fromEntries(GLOSSARY.map((x) => [x.term, x.def])) } : g)) }
  })
  await page.locator('.plate a').first().waitFor()
  ok((await page.locator('.plate a').count()) === total, `quizzes page lists all ${total} quizzes`)
  const box = page.locator('.quizbox')
  const press = (name) => box.getByRole('button', { name, exact: true }).click()
  const play = {
    async name(g) { await press('Start the clock'); for (const it of g.items) await box.locator('input').fill(it[1]) },
    async match(g) { for (const t of await box.locator('.g-match > div:first-child b').allTextContents()) { await press(t); await press(g.defs[t]) } },
    async groups(g) { for (const [, words] of g.groups) { for (const w of words) await press(w); await press('Check group') } },
    async order(g) { for (const it of g.items) await box.locator('.g-pool').getByRole('button', { name: it[0], exact: true }).click(); await press('Check the order') },
    async truth(g) { for (let i = 0; i < g.items.length; i++) { const said = await box.locator('.g-claim').textContent(); await box.locator('.g-two .btn').nth(g.items.find((x) => x[0] === said)[1] ? 0 : 1).click(); await press(i + 1 === g.items.length ? 'See your score' : 'Next') } },
    async guess(g) { for (const [i, [, a, , min, max]] of g.items.entries()) { await box.locator('input[type=range]').fill(String(Math.round((1000 * Math.log(a / min)) / Math.log(max / min)))); await press('That is my guess'); await press(i + 1 === g.items.length ? 'See your score' : 'Next') } },
    async decode(g) { for (const it of g.items) await press(it[0]) },
    async fix(g) { for (const [i, s] of g.steps.entries()) { await press(s.options.find((o) => o[1])[0]); await press(i + 1 === g.steps.length ? 'Close the case' : 'Next') } },
    async gates() {
      const goals = [['AND', 'AND', 'AND'], ['NOR', 'NOR', 'AND'], ['OR', 'OR', 'AND'], ['OR', 'NAND', 'AND'], ['AND', 'NOR', 'OR']]
      for (const [n, want] of goals.entries()) {
        for (let i = 0; i < 3; i++) for (let t = 0; t < 4 && (await box.locator('svg [role=button] text').nth(i).textContent()) !== want[i]; t++) await box.locator('svg [role=button]').nth(i).click()
        await press(n + 1 === goals.length ? 'Finish' : 'Next table')
      }
    },
    async bits() { await press('Start the clock'); for (let k = 0; k < 6; k++) { const n = +(await box.locator('.g-goal b').textContent()); for (let i = 0; i < 8; i++) if ((n >> (7 - i)) & 1) await box.locator('.switches button').nth(i).click() } },
  }
  for (const g of picks) {
    await page.goto(base + '/quizzes/' + g.id)
    await box.waitFor()
    page.setDefaultTimeout(4000)
    const won = await play[g.kind](g).then(() => box.locator('.g-end b').textContent(), (e) => e.message.split('\n')[0])
    ok(won === 'Perfect.', `quiz “${g.title}” (${g.kind}) can be won: ${won}`)
  }
  await page.goto(base + '/quizzes')
  ok((await page.locator('.home-head p').textContent()).includes(`won ${kinds} of ${total}`), 'quiz wins are counted')
}

// 6. Every lesson and lab renders without runtime errors. Six pages share the work.
const only = process.argv.find((a) => a.startsWith('--only='))?.slice(7).split(',')
const queue = process.argv.includes('--quick') ? [] : (only ?? [...IDS]) // --quick skips the sweep, --only=svd,pca limits it
await Promise.all(
  Array.from({ length: 6 }, async () => {
    const page = await fresh('/')
    for (let id; (id = queue.shift()); ) {
      await page.goto(base + '/learn/' + id)
      await page.locator('#mastery .taskhead').first().waitFor({ timeout: 9000 }).catch(() => {})
      const figs = await page.locator('.figure').count()
      const checks = await page.locator('.check').count()
      const sources = await page.locator('.sources a').count()
      const texErr = await page.locator('.katex-error').count()
      const wide = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)
      ok(figs > 0 && checks >= 3 && sources > 0 && texErr === 0 && wide <= 0, `lesson ${id}: ${figs} figures, ${checks} checks, ${sources} sources, ${texErr} TeX errors`)
      // Every prediction, whatever you pick, shows the right option and a reason. Checked again at phone width.
      const asked = await page.locator('.predict').count()
      await page.evaluate(() => document.querySelectorAll('.predict').forEach((p) => p.querySelector('.opts .btn').click()))
      await page.waitForTimeout(60)
      const told = await page.evaluate(() => [...document.querySelectorAll('.predict')].filter((p) => p.querySelectorAll('.opts .right').length === 1 && p.querySelector('.feedback')?.innerText.length > 40).length)
      ok(asked > 0 && told === asked, `lesson ${id}: ${told} of ${asked} predictions answered and explained`)
      const plain = () =>
        page.evaluate(() => {
          const spill = [...document.querySelectorAll('.plain p, .plain .mb, .plain dt, .plain dd, .predict p')].filter((e) => e.clientWidth && e.scrollWidth > e.clientWidth + 2).map((e) => e.innerText.slice(0, 40))
          return { rows: document.querySelectorAll('.plain .symbols > div').length, spill, wide: document.documentElement.scrollWidth - innerWidth }
        })
      const was = page.viewportSize()
      const big = await plain()
      await page.setViewportSize({ width: 390, height: 844 })
      await page.waitForTimeout(80)
      const small = await plain()
      await page.setViewportSize(was)
      ok(big.rows > 4 && !big.spill.length && !small.spill.length && small.wide <= 0, `lesson ${id}: plain words fit on both sizes ${[...big.spill, ...small.spill].slice(0, 3).join(' / ')}`)
      await page.goto(base + '/lab/' + id)
      ok(await page.locator('.figure').first().waitFor({ timeout: 5000 }).then(() => true, () => false), `lab ${id} renders`)
    }
  }),
)
ok(errors.length === 0, 'no runtime errors' + (errors.length ? ': ' + errors.join(' | ') : ''))
await b.close()
console.log(failed ? `\n${failed} FAILED` : '\nAll checks passed')
process.exit(failed ? 1 : 0)
