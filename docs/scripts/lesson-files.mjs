/**
 * Reads the complete files that the implementation lessons print.
 *
 * Shared by verify-lesson-code.mjs (which builds and runs them) and
 * product.mjs (which writes or checks the product in deriva/).
 *
 * A file block is a fenced code block titled with a path, for example
 * ```rust [crates/deriva-core/src/lib.rs]. A block titled
 * "Output of: <command>" records the output of a command instead;
 * "Output of (macOS): <command>" records output that depends on the
 * platform (for example last digits from the system maths library).
 *
 * Milestones let a lesson stop part-way so the learner can run something
 * before the whole lesson is pasted. A block titled
 * "<path> (milestone N)" is an intermediate version of a file, and
 * "Output of (milestone N): <command>" (or "(milestone N, macOS)") records
 * what the learner sees at milestone N. Every milestone has at least one
 * such output block, and every milestone file is replaced later in the same
 * lesson by an untagged block for the same path, so the lesson's final files
 * (all that deriva/, checkpoints and later lessons see) are the
 * untagged blocks alone. See lessonPlan().
 */
import { existsSync, readdirSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

export const docsRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')
export const ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII']
/** Platforms a recorded output can be tied to, mapped to `process.platform`. */
const PLATFORMS = { macOS: 'darwin', Linux: 'linux', Windows: 'win32' }

const MILESTONE = /^milestone ([1-9]\d*)$/

/** Reads one "milestone N" qualifier; throws on near misses such as "Milestone 1". */
function milestoneQualifier(qualifier, title) {
  const match = MILESTONE.exec(qualifier)
  if (match) return Number(match[1])
  if (/milestone|\d/i.test(qualifier)) {
    throw new Error(`malformed milestone "${qualifier}" in block title (write "milestone N"): ${title}`)
  }
  return null
}

/**
 * Parses a recorded-output block title. Returns null for any other title.
 * `platform` is null when the output must match everywhere; `milestone` is
 * null for the lesson's final outputs.
 */
export function outputBlock(title) {
  const match = /^Output of(?: \(([^()]+)\))?: (.+)$/.exec(title)
  if (!match) return null
  const [, qualifiers, command] = match
  let platformName = null
  let milestone = null
  for (const qualifier of qualifiers ? qualifiers.split(',').map((q) => q.trim()) : []) {
    const number = milestoneQualifier(qualifier, title)
    if (number !== null && milestone === null) milestone = number
    else if (qualifier in PLATFORMS && platformName === null) platformName = qualifier
    else if (number !== null || qualifier in PLATFORMS) throw new Error(`repeated qualifier in block title: ${title}`)
    else throw new Error(`unknown platform "${qualifier}" in block title: ${title}`)
  }
  return { command: command.trim(), platform: platformName ? PLATFORMS[platformName] : null, platformName, milestone }
}

/**
 * Parses a file block title: a project path, optionally followed by
 * " (milestone N)". Any other parenthesised suffix is an error, so a typo
 * cannot silently become part of a file name.
 */
export function fileBlock(title) {
  const match = /^(.*\S) \(([^()]*)\)$/.exec(title)
  if (!match) return { path: title, milestone: null }
  const milestone = milestoneQualifier(match[2], title)
  if (milestone === null) throw new Error(`unexpected "(${match[2]})" after a file path (write "(milestone N)"): ${title}`)
  return { path: match[1], milestone }
}

const OPEN = /^```([\w-]*)\s+\[([^\]]+)\]\s*$/

/** Implementation lesson directories in course order, with their part. */
function lessonDirs() {
  const dirs = [{ part: 'I', dir: join(docsRoot, 'course', 'implementation') }]
  for (let n = 2; n <= ROMAN.length; n += 1) {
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

/**
 * Splits one implementation lesson into the order a learner follows it.
 *
 * Returns `{ milestones, files, outputs }`:
 * - `milestones[i]` is milestone i + 1: `writes`, the file blocks (tagged or
 *   not) from the previous milestone up to the last block tagged with this
 *   milestone, in document order, and `outputs`, its recorded outputs. The
 *   project at milestone N is therefore everything the learner has pasted so
 *   far, exactly in page order.
 * - `files` maps each path to its final content: the last untagged block.
 * - `outputs` are the untagged recorded outputs, checked against `files`.
 *
 * Throws when milestones are not numbered 1, 2, … in page order, when a
 * milestone has no recorded output, or when a milestone file is not followed
 * by an untagged block for the same path (the learner would end the lesson
 * with the intermediate version).
 */
export function lessonPlan(markdown) {
  const blocks = titledBlocks(markdown).map((block) => {
    const output = outputBlock(block.title)
    if (output) return { kind: 'output', ...output, expected: block.body }
    const { path, milestone } = fileBlock(block.title)
    if (!isSafeProjectPath(path)) throw new Error(`unsafe file path ${path}`)
    return { kind: 'file', path, milestone, body: block.body }
  })

  const files = new Map()
  const outputs = []
  const lastIndex = new Map()
  let highest = 0
  blocks.forEach((block, index) => {
    if (block.milestone === null) {
      if (block.kind === 'file') files.set(block.path, block.body)
      else outputs.push(block)
      return
    }
    if (block.milestone < highest) throw new Error(`milestone ${block.milestone} appears after milestone ${highest}`)
    if (block.milestone > highest + 1) throw new Error(`milestone ${block.milestone} appears before milestone ${highest + 1}`)
    highest = block.milestone
    lastIndex.set(block.milestone, index)
  })

  const milestones = []
  let start = 0
  for (let number = 1; number <= highest; number += 1) {
    const end = lastIndex.get(number)
    const span = blocks.slice(start, end + 1)
    const tagged = span.filter((block) => block.milestone === number)
    if (!tagged.some((block) => block.kind === 'output')) {
      throw new Error(`milestone ${number} has no "Output of (milestone ${number}): <command>" block`)
    }
    for (const block of tagged.filter((b) => b.kind === 'file')) {
      const replaced = blocks.slice(end + 1).some((b) => b.kind === 'file' && b.milestone === null && b.path === block.path)
      if (!replaced) {
        throw new Error(`${block.path} (milestone ${number}) is not followed by a final block for the same path`)
      }
    }
    milestones.push({
      number,
      writes: span.filter((block) => block.kind === 'file').map(({ path, body }) => ({ path, body })),
      outputs: tagged.filter((block) => block.kind === 'output'),
    })
    start = end + 1
  }
  return { milestones, files, outputs }
}

/** The final files of a lesson or page: the last untagged block per path. */
export function finalFiles(markdown) {
  return lessonPlan(markdown).files
}

/**
 * Makes `cargo test` output comparable: drops the timings (at the end of each
 * "test result:" line, and the "all doctests ran in …" line) and sorts each
 * run of "test … ok" lines, which libtest prints in completion order. Used only for milestone outputs of commands
 * that start with `cargo test`.
 */
export function normaliseTestOutput(text) {
  const lines = text
    .split('\n')
    .map((line) => line.replace(/; finished in \d+(?:\.\d+)?s$/, ''))
    .map((line) => (line.startsWith('all doctests ran in ') ? 'all doctests ran in (time)' : line))
  const result = []
  let run = []
  const flush = () => {
    result.push(...run.sort())
    run = []
  }
  for (const line of lines) {
    if (/^test .+ \.\.\. \S+$/.test(line)) run.push(line)
    else {
      flush()
      result.push(line)
    }
  }
  flush()
  return result.join('\n')
}
