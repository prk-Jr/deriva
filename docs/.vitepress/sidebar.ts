/**
 * Builds the VitePress sidebar from the information architecture in
 * curriculum.ts.
 *
 * Every page shares one sidebar, so the whole journey is always visible.
 * Expanded by default: Learning Journey, the current part and the Visual
 * Laboratory. Everything else is listed but collapsed.
 *
 * Status markers are CSS classes on a <span> inside each item's text
 * (VitePress renders sidebar text as HTML):
 *
 *   dv-available  the page exists and is a link
 *   dv-upcoming   planned; rendered as plain, non-clickable text
 *   completed     added in the browser for items the learner has marked
 *                 complete (see theme/progress.ts), matched by data-lesson
 */
import type { DefaultTheme } from 'vitepress'
import {
  CURRENT_PART,
  engineeringWorkshop,
  learningJourney,
  parts,
  referenceLibrary,
  researchJournal,
  visualLab,
  type Item,
  type Section,
} from './curriculum'

type SidebarItem = DefaultTheme.SidebarItem

function escapeHtml(text: string): string {
  return text.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
}

function item(entry: Item, number?: number): SidebarItem {
  const label = escapeHtml(number === undefined ? entry.title : `${number}. ${entry.title}`)
  if (entry.link) {
    return {
      text: `<span class="dv-item dv-available" data-lesson="${entry.link}">${label}</span>`,
      link: entry.link,
    }
  }
  return { text: `<span class="dv-item dv-upcoming" title="Upcoming: not written yet">${label}</span>` }
}

function section(entry: Section, collapsed: boolean): SidebarItem {
  return { text: entry.title, collapsed, items: entry.items.map((i) => item(i)) }
}

export function buildSidebar(): SidebarItem[] {
  const partGroups: SidebarItem[] = parts.map((part) => {
    const current = part.id === CURRENT_PART
    const groups: SidebarItem[] = part.groups.map((group) => ({
      text: `<span class="dv-track">${escapeHtml(group.title)}</span>`,
      // Inside the current part every group is open; in other parts each
      // group can be opened on its own.
      collapsed: !current,
      items: group.items.map((entry, i) => item(entry, group.numbered ? i + 1 : undefined)),
    }))
    if (part.checkpoint) groups.push(item(part.checkpoint))
    return {
      text: `Part ${part.id} · ${escapeHtml(part.title)}`,
      collapsed: !current,
      items: groups,
    }
  })

  return [
    section(learningJourney, false),
    ...partGroups,
    section(visualLab, false),
    section(engineeringWorkshop, true),
    section(referenceLibrary, true),
    section(researchJournal, true),
  ]
}
