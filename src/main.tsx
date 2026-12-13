import { Component, StrictMode, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { HashRouter } from 'react-router-dom'
import App from './App'
import './styles.css'

// After a new deploy, a tab that was already open still points at the previous build's lesson files,
// which no longer exist. Reload once to pick up the new build instead of showing a blank page.
const STALE = /dynamically imported module|Importing a module script failed|Failed to fetch|error loading dynamically|Unable to preload/i
function reloadOnce() {
  if (sessionStorage.getItem('lemma:reloaded')) return false
  sessionStorage.setItem('lemma:reloaded', '1')
  location.reload()
  return true
}
window.addEventListener('vite:preloadError', (e) => {
  e.preventDefault()
  reloadOnce()
})
setTimeout(() => sessionStorage.removeItem('lemma:reloaded'), 8000)

class Boundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null }
  static getDerivedStateFromError(error: Error) {
    return { error }
  }
  componentDidCatch(error: Error) {
    if (STALE.test(String(error?.message))) reloadOnce()
  }
  componentDidMount() {
    window.addEventListener('hashchange', () => this.state.error && this.setState({ error: null }))
  }
  render() {
    if (!this.state.error) return this.props.children
    return (
      <main className="page" style={{ display: 'grid', placeItems: 'center', minHeight: '70dvh', textAlign: 'center' }}>
        <div>
          <h1 style={{ font: '600 40px/1.1 var(--sans)', letterSpacing: '-0.04em', margin: '0 0 10px' }}>This page needs a refresh</h1>
          <p style={{ color: 'var(--ink-2)', margin: '0 0 22px', fontSize: 17 }}>Lemma was updated while this tab was open. Your progress is saved.</p>
          <button className="btn primary lg" onClick={() => location.reload()}>
            Reload
          </button>
        </div>
      </main>
    )
  }
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Boundary>
      <HashRouter>
        <App />
      </HashRouter>
    </Boundary>
  </StrictMode>,
)
