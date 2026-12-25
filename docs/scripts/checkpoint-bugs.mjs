#!/usr/bin/env node
/**
 * Verifies the debugging exercises in the checkpoints.
 *
 * Each checkpoint asks the learner to make one documented change to the
 * lesson code, predict which tests fail, and compare. The answers quote those
 * tests. checkpoint-bugs.json lists every change (exact text to find and its
 * replacement) and the exact set of tests it makes fail. This script extracts
 * the lessons into a temporary project, checks the unmodified code passes,
 * applies each change in turn, runs the tests with --no-fail-fast and compares
 * the failing set with the expected one.
 *
 * Usage (from docs/):
 *   npm run checkpoints:check     fail on any difference
 *   npm run checkpoints:record    write the observed sets back into the JSON
 *                                 (then make the checkpoint text agree)
 *
 * Environment: VERIFY_TARGET_DIR reuses a Cargo target directory.
 * Requires cargo. Nothing is written inside the repository except by --record.
 */
import { spawnSync } from 'node:child_process'
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, relative, resolve } from 'node:path'
import { docsRoot, isSafeProjectPath, lessonsInOrder, titledBlocks } from './lesson-files.mjs'

const SPEC = join(docsRoot, 'scripts', 'checkpoint-bugs.json')
const record = process.argv.includes('--record')
const spec = JSON.parse(readFileSync(SPEC, 'utf8'))
const env = { ...process.env }
if (process.env.VERIFY_TARGET_DIR) env.CARGO_TARGET_DIR = resolve(process.env.VERIFY_TARGET_DIR)

/** Lessons up to and including a part, or a single lesson file (docs-relative). */
function lessonsFor(group) {
  const all = lessonsInOrder(null)
  const index = group.throughLesson
    ? all.findIndex(({ path }) => relative(docsRoot, path) === group.throughLesson)
    : all.findLastIndex(({ part }) => part === group.throughPart)
  if (index < 0) throw new Error(`${group.name}: no lesson matches ${group.throughLesson ?? group.throughPart}`)
  return all.slice(0, index + 1)
}

/** Writes the project as it stands after those lessons (later blocks replace earlier ones). */
function writeProject(lessons, project) {
  const files = new Map()
  for (const { path } of lessons) {
    for (const block of titledBlocks(readFileSync(path, 'utf8'))) {
      if (block.title.startsWith('Output of')) continue
      if (!isSafeProjectPath(block.title)) throw new Error(`${path}: unsafe file path ${block.title}`)
      files.set(block.title, block.body)
    }
  }
  for (const [file, content] of files) {
    const target = join(project, file)
    mkdirSync(dirname(target), { recursive: true })
    writeFileSync(target, content)
    if (file.endsWith('.sh')) chmodSync(target, 0o755)
  }
}

/** Runs the tests; returns the failing test names, or throws on a build error. */
function failingTests(project, group) {
  const run = spawnSync('cargo', ['test', ...group.cargoArgs, '--no-fail-fast'], {
    cwd: project,
    encoding: 'utf8',
    env,
    maxBuffer: 64 * 1024 * 1024,
  })
  const out = run.stdout + run.stderr
  if (/^error(\[E\d+\])?:/m.test(out) && !/test result/.test(out)) {
    throw new Error(`build failed:\n${out.slice(out.search(/^error/m), out.search(/^error/m) + 1500)}`)
  }
  const names = [...out.matchAll(/^test (.+?) \.\.\. FAILED$/gm)].map((m) => m[1])
  // A documentation test is reported as "path - item (line N)".
  const kept = group.docTests ? names : names.filter((name) => !/ - .*\(line \d+\)$/.test(name))
  return [...new Set(kept)].sort()
}

let mismatches = 0
for (const group of spec.groups) {
  const project = mkdtempSync(join(tmpdir(), 'deriva-checkpoint-'))
  try {
    writeProject(lessonsFor(group), project)
    const baseline = failingTests(project, group)
    if (baseline.length > 0) throw new Error(`${group.name}: the unmodified lesson code fails ${baseline.join(', ')}`)
    console.log(`\n### ${group.name} (${group.page})`)
    for (const [key, bug] of Object.entries(group.bugs)) {
      const path = join(project, bug.file)
      const original = readFileSync(path, 'utf8')
      const count = original.split(bug.find).length - 1
      if (count !== 1) throw new Error(`${group.name} bug ${key}: expected the text once in ${bug.file}, found ${count}`)
      writeFileSync(path, original.replace(bug.find, bug.replace))
      try {
        const actual = failingTests(project, group)
        if (record) {
          bug.fails = actual
          console.log(`bug ${key}: ${actual.length} failing (recorded)`)
        } else {
          const expected = [...bug.fails].sort()
          const missing = expected.filter((name) => !actual.includes(name))
          const extra = actual.filter((name) => !expected.includes(name))
          if (missing.length || extra.length) {
            mismatches += 1
            console.error(`bug ${key}: expected ${expected.length} failing, got ${actual.length}`)
            for (const name of extra) console.error(`  now also fails: ${name}`)
            for (const name of missing) console.error(`  no longer fails: ${name}`)
          } else {
            console.log(`bug ${key}: ${actual.length} failing, as documented`)
          }
        }
      } finally {
        writeFileSync(path, original)
      }
    }
  } finally {
    rmSync(project, { recursive: true, force: true })
  }
}

if (record) {
  writeFileSync(SPEC, JSON.stringify(spec, null, 2) + '\n')
  console.log(`\nRecorded failing sets in ${relative(process.cwd(), SPEC)}. Make the checkpoint text agree.`)
} else if (mismatches > 0) {
  console.error(`\n${mismatches} checkpoint bug(s) no longer fail the documented tests. Update the checkpoint and run npm run checkpoints:record.`)
  process.exit(1)
} else {
  console.log('\nEvery checkpoint bug fails exactly the documented tests.')
}
