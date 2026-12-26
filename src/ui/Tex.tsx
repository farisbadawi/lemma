import katex from 'katex'
import { memo } from 'react'
import { slot } from './mathslot'

/**
 * Colour macros keep equations and diagrams in one visual language:
 * \ca{…} red (what you control), \cb{…} blue (data), \cc{…} gold (gradients), \cd{…} green (results), \ce{…} violet.
 */
const macros: Record<string, string> = {
  '\\ca': '\\htmlClass{ca}{#1}',
  '\\cb': '\\htmlClass{cb}{#1}',
  '\\cc': '\\htmlClass{cc}{#1}',
  '\\cd': '\\htmlClass{cd}{#1}',
  '\\ce': '\\htmlClass{ce}{#1}',
  '\\R': '\\mathbb{R}',
  '\\vx': '\\mathbf{x}',
  '\\vw': '\\mathbf{w}',
  '\\vu': '\\mathbf{u}',
  '\\vv': '\\mathbf{v}',
  '\\E': '\\mathbb{E}',
}

const cache = new Map<string, string>()
export function tex(src: string, display = false) {
  const k = (display ? 'D' : 'I') + src
  let html = cache.get(k)
  if (!html) {
    html = katex.renderToString(src, { displayMode: display, throwOnError: false, macros: { ...macros }, trust: (c) => c.command === '\\htmlClass', strict: false })
    if (cache.size > 4000) cache.clear()
    cache.set(k, html)
  }
  return html
}

/** Inline math. */
export const M = memo(function M({ children }: { children: string }) {
  return <span dangerouslySetInnerHTML={{ __html: tex(children) }} />
})

slot.M = M

/** Plain text with inline maths between dollar signs. */
export const Rich = memo(function Rich({ children }: { children: string }) {
  return <>{children.split(/\$([^$]+)\$/).map((part, i) => (i % 2 ? <M key={i}>{part}</M> : part))}</>
})

/** Display (block) math. */
export const MB = memo(function MB({ children }: { children: string }) {
  return <div className="mb" dangerouslySetInnerHTML={{ __html: tex(children, true) }} />
})

/** Format a number for both prose and TeX. */
/** Rounding noise to 0. Use where the exact answer can be 0; never where a tiny value is real, such as a fading gradient. */
export const clean = (x: number) => (Math.abs(x) < 1e-10 ? 0 : x)

export const fmt = (x: number, d = 2) => {
  if (!isFinite(x)) return isNaN(x) ? 'undefined' : x > 0 ? '\\infty' : '-\\infty'
  const s = Math.abs(x) >= 1e4 || (Math.abs(x) < 1e-3 && x !== 0) ? x.toExponential(1) : x.toFixed(d)
  return s === '-0.00' || s === '-0.0' || s === '-0.000' ? s.slice(1) : s
}
export const fmtPlain = (x: number, d = 2) => fmt(x, d).replace('\\infty', '∞').replace('-', '−')
