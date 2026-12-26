// "In plain words": what opens every lesson, plus the same symbol list one click away while you read.
import { useEffect, useRef, useState } from 'react'
import { PLAIN, type Plain } from '../content/plain'
import { M, MB, Rich } from './Tex'

const Symbols = ({ p }: { p: Plain }) => (
  <dl className="symbols">
    {p.key.map(([t, aloud, means]) => (
      <div key={t}>
        <dt>
          <M>{t}</M>
        </dt>
        <dd className="aloud">{aloud}</dd>
        <dd>
          <Rich>{means}</Rich>
        </dd>
      </div>
    ))}
    {p.words.map(([w, means]) => (
      <div key={w} className="word">
        <dt>{w}</dt>
        <dd>
          <Rich>{means}</Rich>
        </dd>
      </div>
    ))}
  </dl>
)

export function PlainWords({ id }: { id: string }) {
  const p = PLAIN[id]
  if (!p) return null
  return (
    <section id="plain" data-toc="In plain words" className="plain">
      <h2>In plain words</h2>
      {p.say.map((s) => (
        <p key={s}>
          <Rich>{s}</Rich>
        </p>
      ))}
      <div className="plain-row">
        <h3>With small numbers</h3>
        <p>
          <Rich>{p.eg}</Rich>
        </p>
      </div>
      <div className="plain-row">
        <h3>The main equation</h3>
        <div>
          <MB>{p.eq[0]}</MB>
          <p className="read">
            <span>Read it as</span> <Rich>{p.eq[1]}</Rich>.
          </p>
        </div>
      </div>
      <div className="plain-row">
        <h3>Symbols and words</h3>
        <Symbols p={p} />
      </div>
    </section>
  )
}

/** Once the opening has scrolled away, a button keeps the symbol list within reach. */
export function SymbolsButton({ id }: { id: string }) {
  const p = PLAIN[id]
  const [past, setPast] = useState(false)
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const el = document.getElementById('plain')
    if (!el) return
    const io = new IntersectionObserver(([e]) => setPast(!e.isIntersecting && e.boundingClientRect.top < 0), { rootMargin: '-120px 0px 0px' })
    io.observe(el)
    return () => io.disconnect()
  }, [id, p])
  useEffect(() => {
    if (!open) return
    const key = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false)
    const out = (e: PointerEvent) => !box.current?.contains(e.target as Node) && setOpen(false)
    window.addEventListener('keydown', key)
    window.addEventListener('pointerdown', out)
    return () => (window.removeEventListener('keydown', key), window.removeEventListener('pointerdown', out))
  }, [open])
  if (!p) return null
  return (
    <div className={'symdock' + (past ? ' on' : '')} ref={box} inert={!past}>
      {open && past && (
        <div className="sympanel" role="dialog" aria-label="Symbols in this lesson">
          <Symbols p={p} />
        </div>
      )}
      <button className="btn" aria-expanded={open && past} onClick={() => setOpen(!open)}>
        {open && past ? 'Close' : 'What do the symbols mean?'}
      </button>
    </div>
  )
}
