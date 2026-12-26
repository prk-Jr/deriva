#!/usr/bin/env node
/**
 * Generates the reference engine from the implementation lessons.
 *
 * The lessons are the single source of truth. Every complete file they print
 * is applied in course order (later lessons replace earlier versions of a
 * file), exactly as verify-lesson-code.mjs does, and the final state is the
 * reference engine in `reference-engine/` at the repository root. Milestone
 * versions of files ("<path> (milestone N)") are intermediate steps inside a
 * lesson and never reach it.
 *
 * Usage (from docs/):
 *   npm run reference:check     fail if reference-engine/ differs from the lessons
 *   npm run reference:write     regenerate reference-engine/ after changing lesson code
 *   npm run reference:snapshot -- --through III --out ../../my-snapshot
 *                               write the project as it stands after Part III
 *                               into an empty or new directory (equivalently
 *                               --parts I,II,III; parts are cumulative)
 *
 * `check` and `snapshot` need only Node. Build and test the result with
 * `scripts/check.sh` inside it (needs cargo). Files in reference-engine/ that
 * the lessons do not print are kept: README.md, Cargo.lock and target/.
 */
import { chmodSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { dirname, join, relative, resolve } from 'node:path'
import { ROMAN, docsRoot, finalFiles, lessonsInOrder } from './lesson-files.mjs'

// REFERENCE_ENGINE_DIR lets the tests point check/write at a scratch copy.
const REFERENCE = resolve(process.env.REFERENCE_ENGINE_DIR ?? join(docsRoot, '..', 'reference-engine'))
/** Paths in reference-engine/ that are not generated from the lessons. */
const KEPT = new Set(['README.md', 'Cargo.lock'])
const SKIPPED_DIRS = new Set(['target'])
/** Files an operating system creates by itself (Finder, Explorer); never content. */
const OS_FILES = new Set(['.DS_Store', 'Thumbs.db'])

/** The project after the given parts: a map from relative path to content. */
function extract(partsFilter) {
  const files = new Map()
  for (const { path } of lessonsInOrder(partsFilter)) {
    let lessonFiles
    try {
      lessonFiles = finalFiles(readFileSync(path, 'utf8'))
    } catch (error) {
      throw new Error(`${path}: ${error instanceof Error ? error.message : String(error)}`)
    }
    for (const [file, content] of lessonFiles) files.set(file, content)
  }
  return files
}

/** Every file under `root`, as relative paths, skipping target/ directories. */
function listFiles(root, dir = root) {
  if (!existsSync(dir)) return []
  return readdirSync(dir).flatMap((name) => {
    const full = join(dir, name)
    if (statSync(full).isDirectory()) return SKIPPED_DIRS.has(name) ? [] : listFiles(root, full)
    if (OS_FILES.has(name)) return []
    return [relative(root, full).split('\\').join('/')]
  })
}

function writeAll(root, files) {
  for (const [file, content] of files) {
    const target = join(root, file)
    mkdirSync(dirname(target), { recursive: true })
    writeFileSync(target, content)
    if (file.endsWith('.sh')) chmodSync(target, 0o755)
  }
}

/** Removes empty directories left behind after deleting stale files. */
function pruneEmptyDirs(dir) {
  for (const name of readdirSync(dir)) {
    const full = join(dir, name)
    if (statSync(full).isDirectory() && !SKIPPED_DIRS.has(name)) {
      pruneEmptyDirs(full)
      if (readdirSync(full).length === 0) rmSync(full, { recursive: true })
    }
  }
}

function differences(root, files) {
  const present = listFiles(root).filter((f) => !KEPT.has(f))
  const missing = [...files.keys()].filter((f) => !existsSync(join(root, f))).sort()
  const extra = present.filter((f) => !files.has(f)).sort()
  const changed = [...files.keys()]
    .filter((f) => existsSync(join(root, f)) && readFileSync(join(root, f), 'utf8') !== files.get(f))
    .sort()
  return { missing, extra, changed }
}

function parseParts(value) {
  const parts = value.split(',').map((p) => p.trim().toUpperCase())
  const unknown = parts.filter((p) => !ROMAN.includes(p))
  if (unknown.length) throw new Error(`unknown part(s): ${unknown.join(', ')}; use ${ROMAN.join(',')}`)
  return parts
}

/** Parts I through `last`, for --through. */
function partsThrough(last) {
  const [part] = parseParts(last)
  return ROMAN.slice(0, ROMAN.indexOf(part) + 1)
}

/**
 * Later lessons build on earlier ones, so a snapshot of Part III alone would
 * lack the workspace manifest and could not build. Require I, II, … without gaps.
 */
function requireCumulative(parts) {
  const expected = ROMAN.slice(0, parts.length)
  if (parts.join(',') !== expected.join(',')) {
    const last = parts[parts.length - 1]
    throw new Error(
      `snapshots are cumulative: list parts from I without gaps (--parts ${ROMAN.slice(0, ROMAN.indexOf(last) + 1).join(',')}), or use --through ${last}`,
    )
  }
}

function main() {
  const [mode, ...rest] = process.argv.slice(2)
  let partsFilter = null
  let out = null
  for (let i = 0; i < rest.length; i += 1) {
    if (rest[i] === '--parts') partsFilter = parseParts(rest[++i] ?? '')
    else if (rest[i] === '--through') partsFilter = partsThrough(rest[++i] ?? '')
    else if (rest[i] === '--out') out = resolve(rest[++i] ?? '')
    else throw new Error(`unexpected argument: ${rest[i]}`)
  }

  if (mode === 'check') {
    const files = extract(null)
    const { missing, extra, changed } = differences(REFERENCE, files)
    const total = missing.length + extra.length + changed.length
    for (const f of missing) console.error(`missing:  reference-engine/${f}`)
    for (const f of extra) console.error(`extra:    reference-engine/${f}`)
    for (const f of changed) console.error(`differs:  reference-engine/${f}`)
    if (total > 0) {
      console.error(`\nreference-engine/ is out of date with the lessons (${total} file(s)). Run: npm run reference:write`)
      process.exit(1)
    }
    console.log(`reference-engine/ matches the lessons (${files.size} files).`)
  } else if (mode === 'write') {
    const files = extract(null)
    mkdirSync(REFERENCE, { recursive: true })
    const { missing, extra, changed } = differences(REFERENCE, files)
    for (const f of extra) rmSync(join(REFERENCE, f))
    writeAll(REFERENCE, files)
    pruneEmptyDirs(REFERENCE)
    console.log(`Wrote ${files.size} files to reference-engine/ (removed ${extra.length} stale).`)
    const manifests = [...missing, ...changed, ...extra].filter((f) => f.endsWith('Cargo.toml'))
    if (manifests.length > 0) {
      console.log(
        `Cargo manifests changed (${manifests.join(', ')}). Refresh the lock file: cd reference-engine && cargo update --workspace, then commit Cargo.lock.`,
      )
    }
  } else if (mode === 'snapshot') {
    if (!partsFilter || !out) throw new Error('snapshot needs --through (or --parts) and --out')
    requireCumulative(partsFilter)
    if (existsSync(out) && readdirSync(out).length > 0) throw new Error(`${out} is not empty; choose a new directory`)
    const files = extract(partsFilter)
    writeAll(out, files)
    console.log(`Wrote ${files.size} files (parts ${partsFilter.join(', ')}) to ${out}`)
  } else {
    console.error('Usage: reference-engine.mjs check | write | snapshot --through III --out DIR')
    process.exit(2)
  }
}

try {
  main()
} catch (error) {
  console.error(`reference-engine: ${error instanceof Error ? error.message : String(error)}`)
  process.exit(2)
}
