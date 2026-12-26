// "Make it yours": path, level, lesson order, figure style, text size, motion and daily goal in one panel.
import { useEffect, useRef } from 'react'
import { Link } from 'react-router-dom'
import { LEVELS } from '../content/levels'
import { usePlan } from '../lib/plan'
import { progress, useProgress } from '../lib/store'
import { Icon, Seg } from './controls'
import { setCalm } from './motion'

/** Applies the reading preferences to the page. */
export function usePrefs() {
  const { figures, text, calm } = useProgress((p) => p.prefs)
  setCalm(calm)
  useEffect(() => {
    const d = document.documentElement.dataset
    d.figures = figures
    d.text = String(text)
    d.calm = calm ? '1' : ''
  }, [figures, text, calm])
}

function Row({ name, hint, children }: { name: string; hint: string; children: React.ReactNode }) {
  return (
    <div className="setrow">
      <div>
        <b>{name}</b>
        <span>{hint}</span>
      </div>
      {children}
    </div>
  )
}

export function Settings({ onClose }: { onClose: () => void }) {
  const { p, title, left } = usePlan()
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const before = document.activeElement as HTMLElement | null
    box.current?.querySelector<HTMLElement>('button, a')?.focus()
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
      if (e.key !== 'Tab' || !box.current) return
      const f = [...box.current.querySelectorAll<HTMLElement>('button, a, input')].filter((x) => x.offsetParent)
      if (e.shiftKey && document.activeElement === f[0]) (e.preventDefault(), f[f.length - 1].focus())
      else if (!e.shiftKey && document.activeElement === f[f.length - 1]) (e.preventDefault(), f[0].focus())
    }
    window.addEventListener('keydown', key)
    return () => (window.removeEventListener('keydown', key), before?.focus())
  }, [onClose])
  return (
    <div className="scrim side" onPointerDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="drawer" role="dialog" aria-modal="true" aria-label="Settings" ref={box}>
        <header>
          <h2>Settings</h2>
          <button className="iconbtn" onClick={onClose} aria-label="Close">
            <Icon name="cross" />
          </button>
        </header>
        <Row name="Path" hint={`${title}. ${left.length} lessons left.`}>
          <Link viewTransition className="btn" to="/start" onClick={onClose}>
            Change path
          </Link>
        </Row>
        <div className="setrow tall">
          <div>
            <b>Depth</b>
            <span>How much of the maths every lesson shows. You can change it at any time without losing progress.</span>
          </div>
          <LevelPicker />
        </div>
        <Row name="Lessons open with" hint="Words explains first, then you try it. The figure lets you experiment before anything is explained.">
          <Seg bare label="Lesson order" value={p.prefs.first} options={[{ v: 'read', l: 'Words' }, { v: 'try', l: 'The figure' }]} onChange={(first) => progress.prefer({ first })} />
        </Row>
        <Row name="Figures" hint="The background behind each interactive figure.">
          <Seg bare label="Figure style" value={p.prefs.figures} options={[{ v: 'dark', l: 'Dark' }, { v: 'light', l: 'Light' }]} onChange={(figures) => progress.prefer({ figures })} />
        </Row>
        <Row name="Text size" hint="Lesson text and equations.">
          <Seg bare label="Text size" value={p.prefs.text} options={[{ v: 0, l: 'Small' }, { v: 1, l: 'Medium' }, { v: 2, l: 'Large' }]} onChange={(text) => progress.prefer({ text })} />
        </Row>
        <Row name="Motion" hint="Calm turns off page transitions, confetti and lines that draw themselves.">
          <Seg bare label="Motion" value={p.prefs.calm ? 1 : 0} options={[{ v: 0, l: 'Full' }, { v: 1, l: 'Calm' }]} onChange={(c) => progress.prefer({ calm: !!c })} />
        </Row>
        <Row name="Daily goal" hint="How many questions fill the ring at the top of the page each day.">
          <Seg bare label="Daily goal" value={p.goal} options={[3, 5, 10, 20].map((v) => ({ v, l: String(v) }))} onChange={(goal) => progress.update({ goal })} />
        </Row>
      </div>
    </div>
  )
}

export function LevelPicker() {
  const level = useProgress((p) => p.level)
  return (
    <div className="levels" role="radiogroup" aria-label="Level">
      {LEVELS.map((l) => (
        <button key={l.id} role="radio" aria-checked={level === l.id} onClick={() => progress.update({ level: l.id })}>
          <b>{l.name}</b>
          <span>{l.line}</span>
          <small>{l.detail}</small>
        </button>
      ))}
    </div>
  )
}
