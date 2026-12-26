import type { ComponentType } from 'react'

/** Filled by Tex.tsx when it loads. Shared controls draw maths labels through this, so a page without maths never downloads the maths renderer. */
export const slot: { M: ComponentType<{ children: string }> | null } = { M: null }
