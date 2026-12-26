import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import type { Plugin } from 'vite'

/**
 * Pages and lessons are separate files. Without help the browser would fetch the main script, run it, and only then learn
 * which page to fetch. This writes a small list into index.html so the page in the address bar starts downloading at once.
 */
const headStart = (): Plugin => ({
  name: 'head-start',
  apply: 'build',
  transformIndexHtml: {
    order: 'post',
    handler(_, { bundle }) {
      const chunks = Object.values(bundle ?? {}).filter((c) => c.type === 'chunk')
      const main = chunks.find((c) => c.isEntry)
      if (!main) return
      const byFile = new Map(chunks.map((c) => [c.fileName, c]))
      const need = (file: string, seen = new Set<string>()) => {
        if (file === main.fileName || main.imports.includes(file) || seen.has(file)) return seen
        seen.add(file)
        byFile.get(file)?.imports.forEach((f) => need(f, seen))
        return seen
      }
      const files: string[] = []
      const at = (list: Iterable<string>) => [...list].map((f) => (files.includes(f) ? files.indexOf(f) : files.push(f) - 1))
      const from = (end: string) => chunks.find((c) => c.moduleIds.some((m) => m.endsWith(end)) && c.isDynamicEntry)
      const page: Record<string, number[]> = {}
      const names = { '': 'Home', learn: 'LessonPage', study: 'Study', start: 'Start', live: 'Live', play: 'Play', map: 'Map', lab: 'Lab', glossary: 'Glossary', test: 'Test' }
      for (const [k, n] of Object.entries(names)) {
        const c = from(`/src/pages/${n}.tsx`)
        if (c) page[k] = at(need(c.fileName))
      }
      const plain = from('/src/content/plain.json')
      if (plain) page.learn?.push(...at([plain.fileName]))
      const lesson: Record<string, number[]> = {}
      for (const c of chunks) {
        const id = c.facadeModuleId?.match(/\/src\/lessons\/([\w-]+)\.tsx$/)?.[1]
        if (id) lesson[id] = at(need(c.fileName)).filter((i) => !page.learn?.includes(i))
      }
      const font = Object.keys(bundle ?? {}).find((f) => /geist-latin-wght-normal.*\.woff2$/.test(f))
      return [
        ...(font ? [{ tag: 'link', attrs: { rel: 'preload', as: 'font', type: 'font/woff2', crossorigin: '', href: './' + font }, injectTo: 'head' as const }] : []),
        {
          tag: 'script',
          injectTo: 'head' as const,
          children: `(function(f,p,l){var h=location.hash.split('?')[0].split('/');(p[h[1]||'']||[]).concat(h[1]=='learn'||h[1]=='lab'?l[h[2]]||[]:[]).forEach(function(i){var e=document.createElement('link');e.rel='modulepreload';e.href='./'+f[i];document.head.appendChild(e)})})(${JSON.stringify(files)},${JSON.stringify(page)},${JSON.stringify(lesson)})`,
        },
      ]
    },
  },
})

export default defineConfig({
  base: './',
  plugins: [react(), headStart()],
  test: { environment: 'node', include: ['src/**/*.test.ts'] },
})
