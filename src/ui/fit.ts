// Keeps equations and diagram labels readable at any width and in any state.
// Equations shrink just enough to fit their box. Diagrams whose smallest label would drop below a readable size keep
// their width and scroll sideways inside their own frame. Labels that collide or poke out of the picture are nudged.
import { useEffect } from 'react'

const MIN_SCALE = 0.58
const MIN_TEXT = 9.5

/** All sizes are read together and all changes made together. Mixing them would lay the whole page out again for every equation. */
function fitMath(els: Iterable<HTMLElement>) {
  const list = [...els].map((el) => ({ el, box: el.clientWidth, parts: [el, ...el.querySelectorAll<HTMLElement>('.katex-display')] })).filter((q) => q.box)
  for (const { el, box } of list)
    if (+(el.dataset.box ?? 0) !== box) {
      if (el.style.fontSize) el.style.fontSize = ''
      el.dataset.box = String(box)
      el.dataset.k = '1'
    }
  const tight = list.flatMap(({ el, parts }) => {
    const over = Math.max(...parts.map((p) => (p.clientWidth ? p.scrollWidth / p.clientWidth : 1)))
    const was = +(el.dataset.k ?? 1)
    if (over <= 1.004 || was <= MIN_SCALE) return []
    const k = Math.max(MIN_SCALE, was / over - 0.005) // only ever shrinks, so text never jitters while dragging
    return [{ el, k, px: (parseFloat(getComputedStyle(el).fontSize) / (el.style.fontSize ? was : 1)) * k }]
  })
  for (const { el, k, px } of tight) {
    el.style.fontSize = `${px}px`
    el.dataset.k = String(k)
  }
  const cut = list.flatMap(({ parts }) => parts.map((p) => [p, p.scrollWidth > p.clientWidth + 3] as const))
  cut.forEach(([p, yes]) => p.classList.contains('scrolls') !== yes && p.classList.toggle('scrolls', yes))
}

function fitDiagram(svg: SVGSVGElement) {
  const v = svg.viewBox.baseVal
  const host = svg.parentElement
  if (!v?.width || !host || svg.classList.contains('plot') || svg.closest('.katex, button, a, .thumb')) return
  svg.style.minWidth = ''
  const shown = svg.getBoundingClientRect().width
  if (!shown) return
  const sizes = [...svg.querySelectorAll('text')].filter((t) => t.textContent?.trim()).map((t) => parseFloat(getComputedStyle(t).fontSize))
  if (!sizes.length) return
  const need = (v.width * MIN_TEXT) / Math.min(...sizes)
  if (need > shown * 1.03) {
    svg.style.minWidth = `${Math.round(Math.min(need, shown * 2.6))}px`
    host.classList.add('swipe')
  } else host.classList.remove('swipe')
}

type Box = { l: number; r: number; t: number; b: number }
// Free labels on a plot also keep a small gap. Diagrams often set numbers close together on purpose.
const hits = (a: Box, b: Box, gap: boolean) => Math.min(a.r, b.r) - Math.max(a.l, b.l) > (gap ? -5 : 2) && Math.min(a.b, b.b) - Math.max(a.t, b.t) > (gap ? 0.5 : 3)
// Shortest moves first: up, down, then sideways, then diagonals.
const MOVES = [0, 7, 10, 13, 16, 20, 25, 31, 38].flatMap((d) => (d ? [[0, -d], [0, d], [-d * 1.6, 0], [d * 1.6, 0], [-d * 1.4, -d], [d * 1.4, -d], [-d * 1.4, d], [d * 1.4, d]] : [[0, 0]]))

/** Moves free labels apart. Axis labels and ticks stay where they are; long labels yield to short ones. */
function declutter(svg: SVGSVGElement) {
  const texts = [...svg.querySelectorAll<SVGTextElement>('text')]
  if (texts.length < 1 || texts.length > 90) return
  const m = svg.getScreenCTM()
  if (!m || !m.a) return
  const S = svg.getBoundingClientRect()
  const gap = svg.classList.contains('plot')
  for (const el of texts) {
    // A caption wider than the whole picture has nowhere to go, so it gets smaller.
    if (el.dataset.small) {
      el.style.fontSize = ''
      delete el.dataset.small
    }
    const w = el.getBoundingClientRect().width
    if (w > S.width - 4 && !el.closest('.tick')) {
      el.style.fontSize = `${((parseFloat(getComputedStyle(el).fontSize) * (S.width - 6)) / w).toFixed(2)}px`
      el.dataset.small = '1'
    }
  }
  const items = texts.flatMap((el) => {
    if (!el.textContent?.trim() || +getComputedStyle(el).opacity < 0.2) return []
    const r = el.getBoundingClientRect()
    if (!r.width) return []
    const [dx, dy = 0] = (el.style.translate || '0').split(' ').map((v) => (parseFloat(v) || 0) * m.a) // browsers shorten "16px 0px" to "16px"
    const box = { l: r.left - dx, r: r.right - dx, t: r.top - dy, b: r.bottom - dy } // where it sits without our nudge
    if (box.r < S.left || box.l > S.right || box.b < S.top || box.t > S.bottom) return [] // hidden on purpose
    const c = el.getScreenCTM()
    return [{ el, box, fixed: el.matches('.axislabel, .tick, .tick *') || !!el.closest('.handle, [role=button]') || !c || Math.abs(c.b) > 0.01, long: r.width }]
  })
  const placed: Box[] = []
  const at = (b: Box, dx: number, dy: number) => ({ l: b.l + dx, r: b.r + dx, t: b.t + dy, b: b.b + dy })
  for (const it of items.sort((a, b) => +b.fixed - +a.fixed || a.long - b.long)) {
    let [dx, dy] = [0, 0]
    if (!it.fixed) {
      // First back inside the picture, then to the nearest free spot.
      const ix = it.box.r > S.right ? S.right - it.box.r - 2 : it.box.l < S.left ? S.left - it.box.l + 2 : 0
      const iy = it.box.b > S.bottom + 1 ? S.bottom - it.box.b : it.box.t < S.top - 1 ? S.top - it.box.t : 0
      const spot = MOVES.find(([x, y]) => {
        const q = at(it.box, ix + x, iy + y)
        return q.l >= S.left - 1 && q.r <= S.right + 1 && q.t >= S.top - 1 && q.b <= S.bottom + 1 && !placed.some((o) => hits(q, o, gap))
      })
      ;[dx, dy] = spot ? [ix + spot[0], iy + spot[1]] : [ix, iy]
      const want = dx || dy ? `${(dx / m.a).toFixed(1)}px ${(dy / m.a).toFixed(1)}px` : ''
      if (it.el.style.translate !== want) it.el.style.translate = want
    }
    placed.push(at(it.box, dx, dy))
  }
}

export function useFit() {
  useEffect(() => {
    let timer = 0
    let dirty = new Set<Element>()
    const SEL = '.live, .lesson .mb, .deriv-step .eq, .figure .katex-display'
    const outer = (e: HTMLElement) => e.parentElement?.closest<HTMLElement>('.live, .mb') ?? e
    const settle = () => {
      const svgs = new Set<SVGSVGElement>()
      for (const n of dirty) {
        if (!n.isConnected) continue
        const own = n.closest('svg')
        if (own?.closest('.fig-stage, .fig-side')) svgs.add(own)
        n.querySelectorAll<SVGSVGElement>('.fig-stage svg, .fig-side svg').forEach((s) => svgs.add(s))
      }
      dirty = new Set()
      if (innerWidth < 1000) svgs.forEach(fitDiagram)
      svgs.forEach((s) => {
        if (s.closest('.katex, button')) return
        declutter(s)
        for (const el of [s, ...s.querySelectorAll('text')])
          if (!watched.has(el)) {
            watched.add(el)
            sizes.observe(el)
          }
      })
    }
    // A maths font can arrive after the last pass and change a label's width, so watch the labels themselves.
    const watched = new WeakSet<Element>()
    const sizes = new ResizeObserver((es) => {
      for (const { target } of es)
        if (target.isConnected) dirty.add(target)
        else {
          sizes.unobserve(target)
          watched.delete(target)
        }
      clearTimeout(timer)
      timer = window.setTimeout(settle, 140)
    })
    const seen = (nodes: Iterable<Element>) => {
      const maths = new Set<HTMLElement>()
      for (const n of nodes) {
        if (!n.isConnected || n.closest('.topbar')) continue
        dirty.add(n)
        if (n.closest('svg')) continue
        const up = n.closest<HTMLElement>(SEL)
        if (up) maths.add(outer(up))
        n.querySelectorAll<HTMLElement>(SEL).forEach((e) => maths.add(outer(e)))
      }
      fitMath(maths) // before the next paint, so a new equation never flashes at the wrong size
      clearTimeout(timer)
      timer = window.setTimeout(settle, 140)
    }
    const mo = new MutationObserver((ms) => seen(new Set(ms.map((m) => (m.target instanceof Element ? m.target : m.target.parentElement)!).filter(Boolean))))
    mo.observe(document.body, { childList: true, characterData: true, subtree: true, attributes: true, attributeFilter: ['x', 'y', 'cx', 'viewBox', 'open'] })
    const all = () => seen([document.body])
    all()
    window.addEventListener('resize', all)
    document.fonts?.ready.then(all)
    document.fonts?.addEventListener('loadingdone', all) // maths fonts arrive one by one, and each changes widths
    return () => {
      mo.disconnect()
      sizes.disconnect()
      window.removeEventListener('resize', all)
      document.fonts?.removeEventListener('loadingdone', all)
      clearTimeout(timer)
    }
  }, [])
}
