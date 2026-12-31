import { useEffect, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { GLOSSARY } from '../content/glossary'
import { byId } from '../content/curriculum'
import { tex } from '../ui/Tex'

export default function Glossary() {
  const [q, setQ] = useState('')
  const loc = useLocation()
  const target = loc.hash.slice(1)
  useEffect(() => {
    if (target) document.getElementById('g-' + target)?.scrollIntoView({ block: 'center' })
  }, [target])
  const items = [...GLOSSARY].sort((a, b) => a.term.localeCompare(b.term)).filter((g) => (g.term + ' ' + g.def).toLowerCase().includes(q.toLowerCase()))
  return (
    <main className="page">
      <div className="section-head" style={{ marginTop: 56, flexWrap: 'wrap' }}>
        <h2 style={{ fontSize: 40 }}>Glossary</h2>
        <p>{GLOSSARY.length} terms from maths, computers and AI, each linked to the lesson that explains it. To practise them, play <Link viewTransition to="/quizzes">Match up</Link>.</p>
      </div>
      <input className="filter" placeholder="Filter terms" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Filter glossary" style={{ marginBottom: 28 }} />
      {items.length === 0 && <div className="empty-state">Nothing matches “{q}”.</div>}
      <dl className="gloss">
        {items.map((g) => (
          <div className="entry" key={g.id} id={'g-' + g.id} style={target === g.id ? { background: 'color-mix(in oklab, var(--ca) 7%, transparent)', margin: '0 -12px', padding: '16px 12px', borderRadius: 8 } : undefined}>
            <dt>
              {g.term}
              {g.tex && <span dangerouslySetInnerHTML={{ __html: tex(g.tex) }} />}
            </dt>
            <dd>
              {g.def} {g.lesson && <Link viewTransition to={`/learn/${g.lesson}`}>Learn it in {byId[g.lesson].title} →</Link>}
            </dd>
          </div>
        ))}
      </dl>
    </main>
  )
}
