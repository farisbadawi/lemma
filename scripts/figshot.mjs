// Usage: node scripts/figshot.mjs <lesson-id> <outDir>
// Saves one PNG per figure of a lesson and reports page errors, KaTeX errors, check count,
// the lab page, and sideways overflow at phone width. Needs the dev server on port 5199.
import { chromium } from 'playwright'
import { mkdirSync } from 'fs'
const [id, out = '.'] = process.argv.slice(2)
mkdirSync(out, { recursive: true })
const url = `http://localhost:${process.env.PORT || 5199}/#`
const b = await chromium.launch({ channel: 'chrome' })
const errs = []
const p = await b.newPage({ viewport: { width: 1240, height: 1900 }, deviceScaleFactor: 1 })
p.on('pageerror', (e) => errs.push(e.message))
p.on('console', (m) => m.type() === 'error' && errs.push(m.text()))
await p.goto(`${url}/learn/${id}`)
await p.waitForSelector('.lesson figure.figure', { timeout: 10000 }).catch(() => {})
await p.waitForTimeout(800)
const n = await p.locator('.lesson figure.figure').count()
for (let i = 0; i < n; i++) {
  const f = p.locator('.lesson figure.figure').nth(i)
  await f.scrollIntoViewIfNeeded()
  await p.waitForTimeout(1100)
  await f.screenshot({ path: `${out}/${id}-fig${i + 1}.png` })
}
const katex = await p.locator('.katex-error').count()
const checks = await p.locator('.lesson .check:not(.practice)').count()
await p.goto(`${url}/lab/${id}`)
await p.waitForTimeout(1200)
const lab = await p.locator('figure.figure').count()
const m = await b.newPage({ viewport: { width: 390, height: 844 } })
await m.goto(`${url}/learn/${id}`)
await m.waitForTimeout(1500)
const over = await m.evaluate(() => document.documentElement.scrollWidth)
console.log(JSON.stringify({ figures: n, checks, katexErrors: katex, labFigures: lab, phoneScrollWidth: over, phoneOverflow: over > 390, pageErrors: errs }, null, 1))
await b.close()
