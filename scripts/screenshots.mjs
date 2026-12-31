// Captures the README screenshots into docs/. Run with the dev server up: npm run dev, then npm run shots.
import { chromium } from 'playwright'
const base = `http://localhost:${process.env.PORT || 5199}/#`
const b = await chromium.launch({ channel: process.env.CHANNEL || 'chrome', args: process.platform === 'darwin' ? ['--use-angle=metal'] : [] }) // the landscape needs the GPU
async function shot(name, route, { w = 1440, h = 900, theme = 'light', sel, act, mobile, wait = 2600, scale = 2 } = {}) {
  const p = await b.newPage({ viewport: { width: w, height: sel && !mobile ? Math.max(h, 1700) : h }, deviceScaleFactor: scale, isMobile: !!mobile })
  await p.addInitScript((t) => localStorage.setItem('lemma:theme', JSON.stringify(t)), theme)
  await p.goto(base + route)
  await p.waitForTimeout(wait)
  if (sel) {
    await p.evaluate((s) => document.querySelector(s)?.scrollIntoView({ block: 'start' }), sel)
    await p.evaluate(() => window.scrollBy(0, -72))
  }
  if (act) await act(p)
  await p.waitForTimeout(500)
  const el = sel && !mobile ? p.locator(sel).first() : null
  await (el ? el.screenshot({ path: `docs/${name}.png` }) : p.screenshot({ path: `docs/${name}.png` }))
  await p.close()
  console.log('docs/' + name + '.png')
}
const play = (ms) => async (p) => { await p.locator('.figure button:has-text("Play")').first().click(); await p.waitForTimeout(ms); await p.locator('.figure button:has-text("Pause")').first().click() }
const only = process.argv[2] // for example: npm run shots home
const jobs = [
  () => shot('home', '/', { wait: 9000, scale: 1 }),
  () => shot('lesson', '/learn/vectors'),
  () => shot('fig-vectors', '/learn/vectors', { sel: '.figure' }),
  () => shot('fig-gd', '/lab/gradient-descent', { sel: '.figure', act: async (p) => { await p.locator('label:has-text("Race all four")').click(); await play(4000)(p) } }),
  () => shot('fig-backprop', '/lab/backprop', { sel: '.figure', act: play(5000) }),
  () => shot('fig-logistic', '/lab/logistic-regression', { sel: '.figure', act: play(2500) }),
  () => shot('fig-pca', '/lab/pca', { sel: '.figure' }),
  () => shot('fig-attention', '/lab/attention', { sel: '.figure' }),
  () => shot('map', '/map', { theme: 'dark' }),
  () => shot('quizzes', '/quizzes'),
  () => shot('lesson-dark', '/learn/derivatives', { theme: 'dark', sel: '#gradient' }),
  () => shot('mobile', '/learn/logistic-regression', { w: 390, h: 844, mobile: true, sel: '.figure' }),
]
await Promise.all(Array.from({ length: 4 }, async () => { for (let j; (j = jobs.shift()); ) if (!only || String(j).includes(`'${only}'`)) await j() }))
await b.close()
