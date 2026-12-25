/**
 * Reads the complete files that the implementation lessons print.
 *
 * Shared by verify-lesson-code.mjs (which builds and runs them) and
 * reference-engine.mjs (which writes or checks the reference engine).
 *
 * A file block is a fenced code block titled with a path, for example
 * ```rust [crates/deriva-core/src/lib.rs]. A block titled
 * "Output of: <command>" records the output of a command instead;
 * "Output of (macOS): <command>" records output that depends on the
 * platform (for example last digits from the system maths library).
 */
import { existsSync, readdirSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

export const docsRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')
export const ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII']
/** Platforms a recorded output can be tied to, mapped to `process.platform`. */
const PLATFORMS = { macOS: 'darwin', Linux: 'linux', Windows: 'win32' }

/**
 * Parses a recorded-output block title. Returns null for any other title.
 * `platform` is null when the output must match everywhere.
 */
export function outputBlock(title) {
  const match = /^Output of(?: \(([A-Za-z]+)\))?: (.+)$/.exec(title)
  if (!match) return null
  const [, platformName, command] = match
  if (platformName && !(platformName in PLATFORMS)) {
    throw new Error(`unknown platform "${platformName}" in block title: ${title}`)
  }
  return { command: command.trim(), platform: platformName ? PLATFORMS[platformName] : null, platformName: platformName ?? null }
}

const OPEN = /^```([\w-]*)\s+\[([^\]]+)\]\s*$/

/** Implementation lesson directories in course order, with their part. */
function lessonDirs() {
  const dirs = [{ part: 'I', dir: join(docsRoot, 'course', 'implementation') }]
  for (let n = 2; n <= 8; n += 1) {
    const base = join(docsRoot, 'course', `part-${n}`)
    dirs.push({ part: ROMAN[n - 1], dir: join(base, 'implementation') })
    if (n === 8) dirs.push({ part: 'VIII', dir: join(base, 'implementation-experiments') })
  }
  return dirs
}

/**
 * Implementation lessons in course order: Part I, then Part II, and so on,
 * ordered by file name within a part. `partsFilter` is a list such as
 * ['I', 'II'], or null for every part.
 */
export function lessonsInOrder(partsFilter) {
  return lessonDirs()
    .filter(({ part, dir }) => existsSync(dir) && (!partsFilter || partsFilter.includes(part)))
    .flatMap(({ part, dir }) =>
      readdirSync(dir)
        .filter((f) => f.endsWith('.md'))
        .sort()
        .map((f) => ({ part, path: join(dir, f) })),
    )
}

/** Returns the titled code blocks in a Markdown document. */
export function titledBlocks(markdown) {
  const lines = markdown.split('\n')
  const blocks = []
  for (let i = 0; i < lines.length; i += 1) {
    const open = OPEN.exec(lines[i])
    if (!open) continue
    const body = []
    i += 1
    while (i < lines.length && lines[i] !== '```') {
      body.push(lines[i])
      i += 1
    }
    blocks.push({ title: open[2].trim(), body: body.join('\n') + '\n' })
  }
  return blocks
}

/** True for a file path that stays inside the project (no absolute paths or `..`). */
export function isSafeProjectPath(file) {
  return !file.startsWith('/') && !file.split('/').includes('..')
}
