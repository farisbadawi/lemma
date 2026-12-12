import type { ComponentType } from 'react'

/** Per-lesson metadata, in src/lessons/<id>.meta.ts. `thumb` is optional SVG path data in a 120×64 box. */
export type LessonMeta = { minutes: number; keywords: string; lab: { title: string; desc: string }; thumb?: string }
type Mod = { default: ComponentType; Lab: ComponentType }

// Lessons self-register: dropping <id>.tsx and <id>.meta.ts into this folder makes the topic `ready`.
const mods = import.meta.glob<Mod>('./*.tsx')
const metas = import.meta.glob<{ default: LessonMeta }>('./*.meta.ts', { eager: true })
const idOf = (p: string) => p.replace(/^\.\//, '').replace(/(\.meta)?\.tsx?$/, '')

/** Code-split loaders; each module exports the lesson (default) and its main instrument (`Lab`). */
export const LESSONS: Record<string, () => Promise<Mod>> = Object.fromEntries(Object.entries(mods).map(([p, f]) => [idOf(p), f]))
export const META: Record<string, LessonMeta> = Object.fromEntries(Object.entries(metas).map(([p, m]) => [idOf(p), m.default]))
