// Usage: node scripts/shot.mjs <hash-route> <out.png> [width] [height] [theme] [fullPage] [scrollToSelector]
import { chromium } from 'playwright'
const [route = '/', out = 'shot.png', w = '1440', h = '900', theme = 'light', full = '0', sel = ''] = process.argv.slice(2)
const b = await chromium.launch({ channel: 'chrome' })
const p = await b.newPage({ viewport: { width: +w, height: +h }, deviceScaleFactor: 2 })
const errs = []
p.on('pageerror', (e) => errs.push(e.message))
p.on('console', (m) => m.type() === 'error' && errs.push(m.text()))
await p.addInitScript((t) => localStorage.setItem('lemma:theme', JSON.stringify(t)), theme)
await p.goto(`http://localhost:${process.env.PORT || 5199}/#${route}`)
await p.waitForTimeout(900)
if (sel) { await p.locator(sel).first().scrollIntoViewIfNeeded(); await p.evaluate((s) => document.querySelector(s)?.scrollIntoView({ block: 'start' }), sel); await p.evaluate(() => window.scrollBy(0, -70)); await p.waitForTimeout(400) }
await p.screenshot({ path: out, fullPage: full === '1' })
console.log(errs.length ? 'ERRORS:\n' + errs.join('\n') : 'no console errors')
await b.close()
