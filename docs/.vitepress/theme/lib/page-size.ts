/**
 * How long a lesson is, measured rather than guessed: words of prose, and the
 * lines and files a learner types (code blocks titled with a file path).
 * Computed at build time from the page's Markdown (see config.ts).
 */

export interface PageSize {
  /** Words outside code blocks, frontmatter and display maths. */
  readonly words: number
  /** Lines in code blocks titled with a file path (not "Output of: ..."). */
  readonly codeLines: number
  /** Number of such blocks. */
  readonly codeFiles: number
}

const FENCE = /^(`{3,}|~{3,})(.*)$/
const FILE_TITLE = /^\S*\s*\[([^\]]+)\]\s*$/
const WORD = /[\p{L}\p{N}][\p{L}\p{N}'’-]*/gu

export function pageSize(markdown: string): PageSize {
  // Front matter, display maths and the text inside figures' SVG drawings are not prose.
  const text = markdown
    .replace(/^---\n[\s\S]*?\n---\n/, '')
    .replace(/\$\$[\s\S]*?\$\$/g, ' ')
    .replace(/<svg[\s\S]*?<\/svg>/g, ' ')
  let words = 0
  let codeLines = 0
  let codeFiles = 0
  let fence: string | null = null
  let counting = false
  for (const line of text.split('\n')) {
    const open = FENCE.exec(line.trim())
    if (fence === null) {
      if (open) {
        fence = open[1]
        const title = FILE_TITLE.exec(open[2].trim())?.[1]
        counting = title !== undefined && !title.startsWith('Output of')
        if (counting) codeFiles += 1
        continue
      }
      // A container marker ("::: details Answer") shows only its title.
      const visible = line.trim().startsWith(':::') ? line.trim().replace(/^:+\s*\S*/, '') : line
      words += (visible.replace(/<[^>]+>/g, ' ').match(WORD) ?? []).length
    } else if (open && open[1][0] === fence[0] && open[1].length >= fence.length && open[2].trim() === '') {
      fence = null
      counting = false
    } else if (counting) {
      codeLines += 1
    }
  }
  return { words, codeLines, codeFiles }
}

/** "About 4,300 words · 436 lines of code in 10 files". */
export function describeSize(size: PageSize): string {
  const rounded = size.words < 1000 ? Math.round(size.words / 10) * 10 : Math.round(size.words / 100) * 100
  const parts = [`About ${rounded.toLocaleString('en-US')} words`]
  if (size.codeFiles > 0) {
    const files = size.codeFiles === 1 ? '1 file' : `${size.codeFiles} files`
    parts.push(`${size.codeLines.toLocaleString('en-US')} lines of code in ${files}`)
  }
  return parts.join(' · ')
}
