import { chromium } from 'playwright'
import { readdirSync } from 'fs'
const ids = readdirSync('src/lessons').filter((f) => f.endsWith('.meta.ts')).map((f) => f.replace('.meta.ts', ''))
const b = await chromium.launch({ channel: 'chrome' })
const p = await b.newPage({ viewport: { width: 1240, height: 1000 } })
let n = 0
for (const id of ids) {
  await p.goto(`http://localhost:5199/#/learn/${id}`)
  await p.waitForSelector('.lesson figure.figure', { timeout: 8000 }).catch(() => {})
  await p.waitForTimeout(350)
  const r = await p.evaluate(() => {
    const out = []
    document.querySelectorAll('.lesson figure.figure').forEach((fig, fi) => {
      const bare = []
      fig.querySelectorAll('table.readout tr > td:first-child').forEach((td) => {
        const c = td.cloneNode(true)
        const texs = [...c.querySelectorAll('annotation')].map((a) => a.textContent)
        c.querySelectorAll('.katex').forEach((k) => k.remove())
        const plain = c.textContent.trim()
        if (!plain && !texs.length) return // corner cell of a small table
        if (/[A-Za-z]{3,}/.test(plain)) return
        if (texs.some((t) => /\\text\w*\{[^}]*[A-Za-z]{3,}/.test(t))) return
        bare.push(texs.join(' ') || plain)
      })
      if (bare.length) out.push(`#${fi + 1} ` + bare.join(' | '))
    })
    return out
  })
  if (r.length) { n += r.reduce((a, x) => a + x.split(' | ').length, 0); console.log(id + ': ' + r.join('  ')) }
}
console.log('bare readout labels:', n)
await b.close()
