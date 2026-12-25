/**
 * Learner progress: which lessons the learner has marked complete.
 *
 * This is the explicit, opt-in tracking mechanism allowed by PRD §9.4.
 * Lessons are marked only by the learner (the checkbox at the end of each
 * lesson); nothing is inferred and no percentages are shown. Theory and
 * implementation lessons are separate pages, so they are tracked
 * independently. Data stays in this browser's localStorage.
 */

import { trackables } from '../curriculum.ts'

const STORAGE_KEY = 'deriva:completed-lessons:v1'
export const PROGRESS_EVENT = 'deriva:progress-changed'
const trackablePaths = new Set(trackables().map((item) => item.link))

export function loadCompleted(): Set<string> {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    const parsed: unknown = raw ? JSON.parse(raw) : []
    return new Set(Array.isArray(parsed) ? parsed.filter((p): p is string => typeof p === 'string') : [])
  } catch {
    // Storage can be unavailable (private windows, blocked site data).
    return new Set()
  }
}

/** Returns false if the browser refused to store the choice (blocked site data). */
export function setCompleted(path: string, completed: boolean): boolean {
  const current = loadCompleted()
  if (completed) current.add(path)
  else current.delete(path)
  return saveCompleted(current)
}

export function saveCompleted(paths: Set<string>): boolean {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify([...paths].sort()))
  } catch {
    // Keep working for this page view even if the choice cannot be saved.
    return false
  }
  window.dispatchEvent(new CustomEvent(PROGRESS_EVENT))
  return true
}

/** Maps VitePress routes to the base-free paths stored in the curriculum. */
export function normalisePath(path: string, base = '/'): string {
  const prefix = base.replace(/\/$/, '')
  if (prefix && path === prefix) return '/'
  if (prefix && path.startsWith(`${prefix}/`)) path = path.slice(prefix.length)
  return path.replace(/\.html$/, '').replace(/\/index$/, '/')
}

/** A backup must contain only canonical paths for lessons that can be marked complete. */
export function parseProgressImport(raw: string): Set<string> | null {
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return null
  }
  if (!Array.isArray(parsed) || !parsed.every((path) => typeof path === 'string' && trackablePaths.has(path))) return null
  return new Set(parsed)
}

/**
 * Marks completed lessons in the sidebar by (re)writing one <style> element.
 * Using CSS selectors on data-lesson means the marks survive VitePress
 * re-rendering the sidebar, with no DOM observers.
 */
export function renderSidebarProgress(): void {
  const id = 'deriva-progress-style'
  let style = document.getElementById(id)
  if (!style) {
    style = document.createElement('style')
    style.id = id
    document.head.appendChild(style)
  }
  const selectors = [...loadCompleted()]
    .map((path) => `.dv-item[data-lesson="${CSS.escape(path)}"]`)
    .join(',\n')
  style.textContent = selectors
    ? `${selectors} { color: var(--deriva-completed); }\n` +
      selectors.replace(/,\n/g, '::before,\n') +
      `::before { content: '✓'; width: auto; height: auto; border: none; background: none; color: var(--deriva-completed); font-weight: 700; }`
    : ''
}
