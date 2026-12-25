// Runs real Python (Pyodide + NumPy) in a worker, so an endless loop can be stopped and the page never freezes.
// Nothing is downloaded until the learner presses Run for the first time.
import { useEffect, useRef, useState } from 'react'
import { CODE, HARNESS } from '../content/code'
import { usePersistent } from '../lib/store'
import { Icon } from './controls'

const CDN = 'https://cdn.jsdelivr.net/pyodide/v0.29.3/full/'
const WORKER = `
importScripts('${CDN}pyodide.js')
const ready = loadPyodide({ indexURL: '${CDN}' }).then(async (py) => { await py.loadPackage('numpy', { messageCallback() {} }); return py })
ready.then(() => postMessage({ ready: true }), (e) => postMessage({ failed: String(e) }))
onmessage = async ({ data }) => {
  const py = await ready
  let out = ''
  const add = (s) => { if (out.length < 4000) out += s + '\\n' }
  py.setStdout({ batched: add }); py.setStderr({ batched: add })
  const ns = py.globals.get('dict')()
  try {
    await py.runPythonAsync(data.code, { globals: ns })
    const printed = out
    await py.runPythonAsync(data.harness, { globals: ns })
    let crash = ''
    try { await py.runPythonAsync(data.tests, { globals: ns }) } catch (e) { crash = String(e.message) }
    postMessage({ out: printed, results: JSON.parse(await py.runPythonAsync('json.dumps(_results)', { globals: ns })), crash })
  } catch (e) { postMessage({ out, results: [], crash: String(e.message) }) }
  ns.destroy()
}`

type Reply = { ready?: boolean; failed?: string; out: string; results: [string, boolean, string, string][]; crash: string }
let worker: Worker | null = null
let warm = false
const start = () => (worker ??= new Worker(URL.createObjectURL(new Blob([WORKER], { type: 'text/javascript' }))))
const stop = () => {
  worker?.terminate()
  worker = null
  warm = false
}

function run(code: string, tests: string, onReady: () => void): Promise<Reply> {
  const w = start()
  return new Promise((resolve, reject) => {
    let timer = 0
    const arm = () => (timer = window.setTimeout(() => (stop(), reject(Error('Stopped after 10 seconds. Look for a loop that never ends.'))), 10000))
    if (warm) arm()
    w.onmessage = ({ data }: { data: Reply }) => {
      if (data.failed) return stop(), reject(Error('Python could not be loaded. Check your connection and try again.'))
      if (data.ready) return (warm = true), onReady(), void arm()
      clearTimeout(timer)
      resolve(data)
    }
    w.onerror = () => (stop(), reject(Error('Python could not be loaded. Check your connection and try again.')))
    w.postMessage({ code, tests, harness: HARNESS })
  })
}

/** The last line of a Python traceback, plus the learner's own line number. */
function plain(err: string) {
  const lines = err.trim().split('\n')
  const at = [...err.matchAll(/File "<exec>", line (\d+)/g)].pop()
  return (at ? `Line ${at[1]}. ` : '') + lines[lines.length - 1]
}

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;')
const RULES = /(#[^\n]*)|('[^'\n]*'|"[^"\n]*")|\b(def|return|for|in|if|else|import|as|from|while|and|or|not|lambda|True|False|None|print)\b|\b(\d+\.?\d*(?:e-?\d+)?)/g
const paint = (s: string) =>
  esc(s).replace(RULES, (m, comment, str, word, num) => `<i class="${comment ? 'co' : str ? 'st' : word ? 'kw' : num ? 'nu' : ''}">${m}</i>`)

function Editor({ value, onChange, onRun }: { value: string; onChange: (s: string) => void; onRun: () => void }) {
  const caret = useRef<number | null>(null)
  const area = useRef<HTMLTextAreaElement>(null)
  useEffect(() => {
    if (caret.current !== null) area.current?.setSelectionRange(caret.current, caret.current)
    caret.current = null
  })
  const insert = (el: HTMLTextAreaElement, text: string) => {
    caret.current = el.selectionStart + text.length
    onChange(value.slice(0, el.selectionStart) + text + value.slice(el.selectionEnd))
  }
  return (
    <div className="editor">
      <pre aria-hidden="true" dangerouslySetInnerHTML={{ __html: paint(value) + '\n' }} />
      <textarea
        ref={area}
        value={value}
        spellCheck={false}
        autoCapitalize="off"
        autoComplete="off"
        aria-label="Python code. Press Escape, then Tab, to leave the editor."
        rows={value.split('\n').length + 1}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          const el = e.currentTarget
          if (e.key === 'Escape') el.dataset.leave = '1'
          else if (e.key === 'Tab' && !e.shiftKey && !el.dataset.leave) (e.preventDefault(), insert(el, '    '))
          else if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) (e.preventDefault(), onRun())
          else if (e.key === 'Enter') {
            const line = value.slice(value.lastIndexOf('\n', el.selectionStart - 1) + 1, el.selectionStart)
            e.preventDefault()
            insert(el, '\n' + line.match(/^ */)![0] + (/:\s*$/.test(line) ? '    ' : ''))
          }
        }}
        onBlur={(e) => delete e.currentTarget.dataset.leave}
      />
    </div>
  )
}

/** NumPy prints 4.0 as "4.", which reads like the end of a sentence. */
const tidy = (v: string) => v.replace(/(\d)\.(?!\d)/g, '$1')

export function CodeLab({ id, onPass }: { id: string; onPass: () => void }) {
  const task = CODE[id]
  const [st, set] = usePersistent('code-' + id, { code: task.starter })
  const [state, setState] = useState<'idle' | 'loading' | 'running'>('idle')
  const [res, setRes] = useState<Reply | null>(null)
  const [error, setError] = useState('')
  const [shown, setShown] = useState(false)
  const passed = !!res && !res.crash && res.results.length > 0 && res.results.every((r) => r[1])
  const go = async () => {
    if (state !== 'idle') return
    setState(warm ? 'running' : 'loading')
    setError('')
    try {
      const r = await run(st.code, task.tests, () => setState('running'))
      setRes(r)
      if (!r.crash && r.results.length && r.results.every((x) => x[1])) onPass()
    } catch (e) {
      setRes(null)
      setError((e as Error).message)
    }
    setState('idle')
  }
  return (
    <div className="codelab">
      <p>{task.ask}</p>
      <Editor value={st.code} onChange={(code) => set({ code })} onRun={go} />
      <div className="studyrow">
        <button className="btn primary" onClick={go} disabled={state !== 'idle'}>
          <Icon name="play" size={13} /> {state === 'loading' ? 'Loading Python…' : state === 'running' ? 'Running…' : 'Run and check'}
        </button>
        <button className="btn ghost" onClick={() => (set({ code: task.starter }), setRes(null), setError(''))}>
          <Icon name="reset" size={13} /> Start over
        </button>
        <button className="btn ghost" onClick={() => setShown(!shown)} aria-expanded={shown}>
          {shown ? 'Hide a solution' : 'See a solution'}
        </button>
      </div>
      {state === 'loading' && <p className="fineprint">The first run downloads Python and NumPy into this tab. It takes a few seconds, once.</p>}
      {error && <div className="feedback no" role="alert">{error}</div>}
      {res && (
        <div className="results" role="status">
          {res.out.trim() && <pre className="printed">{res.out.trimEnd()}</pre>}
          {res.crash && <div className="feedback no"><b>Python stopped. </b>{plain(res.crash)}</div>}
          <ul className="tests">
            {res.results.map(([name, ok, got, want]) => (
              <li key={name} className={ok ? 'ok' : 'no'}>
                <Icon name={ok ? 'check' : 'cross'} size={14} />
                <span>
                  {name}
                  {!ok && <small>Got {tidy(got)}, expected {tidy(want)}</small>}
                </span>
              </li>
            ))}
          </ul>
          {passed && <div className="feedback ok"><b>All tests pass. </b>{task.note}</div>}
        </div>
      )}
      {shown && <pre className="printed solution" dangerouslySetInnerHTML={{ __html: paint(task.solution) }} />}
    </div>
  )
}
