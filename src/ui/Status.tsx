import { useProgress } from '../lib/store'
import { byId } from '../content/curriculum'

export type St = 'done' | 'known' | 'started' | 'ready' | 'planned'

export function useStatus(id: string): St {
  return useProgress((p) => (p.done[id] ? 'done' : p.known[id] ? 'known' : (p.passed[id]?.length ?? 0) > 0 || p.last === id ? 'started' : byId[id]?.ready ? 'ready' : 'planned'))
}

/** Status glyph: filled tick = complete, plain tick = already known, half disc = started, ring = available, dashed ring = planned. */
export function Glyph({ s }: { s: St }) {
  const label = { done: 'Complete', known: 'Skipped, already known', started: 'In progress', ready: 'Not started', planned: 'Planned' }[s]
  return (
    <svg className="glyph" viewBox="0 0 14 14" role="img" aria-label={label}>
      {s === 'done' && (
        <>
          <circle cx="7" cy="7" r="6.5" fill="var(--cd)" />
          <path d="M4 7.2l2 2 4-4.4" stroke="var(--paper)" strokeWidth="1.6" fill="none" strokeLinecap="round" strokeLinejoin="round" />
        </>
      )}
      {s === 'known' && <path d="M4 7.2l2 2 4-4.4" stroke="var(--ink-3)" strokeWidth="1.5" fill="none" strokeLinecap="round" strokeLinejoin="round" />}
      {s === 'started' && (
        <>
          <circle cx="7" cy="7" r="5.8" fill="none" stroke="var(--ca)" strokeWidth="1.4" />
          <path d="M7 1.2a5.8 5.8 0 0 1 0 11.6z" fill="var(--ca)" />
        </>
      )}
      {s === 'ready' && <circle cx="7" cy="7" r="5.8" fill="none" stroke="var(--ink-2)" strokeWidth="1.4" />}
      {s === 'planned' && <circle cx="7" cy="7" r="5.8" fill="none" stroke="var(--ink-4)" strokeWidth="1.2" strokeDasharray="2 2.2" />}
    </svg>
  )
}

export function StatusGlyph({ id }: { id: string }) {
  return <Glyph s={useStatus(id)} />
}
