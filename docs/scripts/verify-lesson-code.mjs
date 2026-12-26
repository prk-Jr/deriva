#!/usr/bin/env node
/**
 * Verifies that the code in the implementation lessons works exactly as shown.
 *
 * Lessons contain complete files for the learner to paste, and later lessons
 * build on earlier ones. This script follows the learner:
 *
 *   1. It takes every implementation lesson in course order: Part I
 *      (docs/course/implementation/), then Part II (docs/course/part-2/
 *      implementation/), and so on, ordered by file name within a part.
 *   2. For each lesson it writes the lesson's files into one temporary
 *      project, on top of the files from all earlier lessons. A file block is
 *      a fenced code block titled with a path, for example
 *      ```rust [crates/deriva-core/src/lib.rs]. Within a lesson, when a path
 *      repeats, the last block wins.
 *   3. After each lesson it runs `scripts/check.sh` from the project (once a
 *      lesson has created it), otherwise cargo fmt, clippy and test.
 *   4. It runs the command named in every block titled
 *      "Output of: <command>" and compares standard output byte for byte.
 *      A block titled "Output of (macOS): <command>" is compared only on that
 *      platform; elsewhere the command must still succeed, and the skip is
 *      reported.
 *
 * Milestones (see lessonPlan in lesson-files.mjs): before step 2, for each
 * milestone N of a lesson, the script writes every file block of the page up
 * to the last block tagged N, in page order (including blocks titled
 * "<path> (milestone N)"), runs the same checks, and compares the blocks
 * titled "Output of (milestone N): <command>". For a `cargo test` command,
 * the order of "test … ok" lines and the timing are ignored. Steps 2 to 4
 * then run exactly as above on the final, untagged blocks.
 *
 * Usage (from docs/):
 *   npm run verify:code                     every part, cumulatively
 *   npm run verify:code -- --parts I,III    only these parts (in order)
 *   npm run verify:code -- path/to/lesson.md  only the given lesson files
 *
 * Environment:
 *   VERIFY_TARGET_DIR   reuse a Cargo target directory between runs (faster)
 *   VERIFY_KEEP=1       print the temporary project path and keep it
 *
 * Requires Rust (cargo) on PATH. Nothing is written inside the repository.
 */
import { spawnSync } from 'node:child_process'
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, join, resolve } from 'node:path'
import { lessonPlan, lessonsInOrder, normaliseTestOutput } from './lesson-files.mjs'

const args = process.argv.slice(2)
let partsFilter = null
const explicit = []
for (let i = 0; i < args.length; i += 1) {
  if (args[i] === '--parts') partsFilter = args[++i].split(',').map((p) => p.trim().toUpperCase())
  else explicit.push(resolve(args[i]))
}
const lessons = explicit.length ? explicit.map((path) => ({ part: '?', path })) : lessonsInOrder(partsFilter)

const env = { ...process.env }
if (process.env.VERIFY_TARGET_DIR) env.CARGO_TARGET_DIR = resolve(process.env.VERIFY_TARGET_DIR)

function run(command, cwd) {
  process.stdout.write(`\n==> ${command}\n`)
  return spawnSync('sh', ['-c', command], { cwd, encoding: 'utf8', env, maxBuffer: 64 * 1024 * 1024 })
}

let failures = 0
/** Platform-specific outputs that ran but were not compared on this platform. */
const skipped = []
let milestonesChecked = 0
let outputsMatched = 0
let milestoneOutputsMatched = 0
function fail(message) {
  failures += 1
  console.error(`FAIL: ${message}`)
}

const project = mkdtempSync(join(tmpdir(), 'deriva-lesson-'))
console.log(`Project: ${project}`)

function writeFiles(entries) {
  for (const [file, content] of entries) {
    const target = join(project, file)
    mkdirSync(dirname(target), { recursive: true })
    writeFileSync(target, content)
    if (file.endsWith('.sh')) chmodSync(target, 0o755)
  }
}

/** Runs the project's checks, then compares each recorded output. Returns the number matched. */
function checkProject(label, outputs, { normaliseTests = false } = {}) {
  if (!existsSync(join(project, 'Cargo.toml'))) {
    console.log('No Cargo.toml yet; skipping checks.')
    return 0
  }
  const checks = existsSync(join(project, 'scripts', 'check.sh'))
    ? ['scripts/check.sh']
    : [
        'cargo fmt --all -- --check',
        'cargo clippy --workspace --all-targets --all-features -- -D warnings',
        'cargo test --workspace',
      ]
  for (const command of checks) {
    const result = run(command, project)
    if (result.status !== 0) {
      process.stdout.write(result.stdout.slice(-4000))
      process.stderr.write(result.stderr.slice(-4000))
      fail(`${label}: ${command} exited with ${result.status}`)
    } else {
      console.log('ok')
    }
  }

  let matched = 0
  for (const { command, expected, platform, platformName } of outputs) {
    const result = run(command, project)
    const comparable = (text) => (normaliseTests && /^cargo test\b/.test(command) ? normaliseTestOutput(text) : text)
    if (result.status !== 0) {
      process.stderr.write(result.stderr.slice(-4000))
      fail(`${label}: ${command} exited with ${result.status}`)
    } else if (platform && platform !== process.platform) {
      // Recorded on another platform (for example last digits from its maths
      // library): the command ran successfully, but its exact output is checked there.
      skipped.push(`${label}: ${command} (recorded on ${platformName})`)
      console.log(`Ran successfully; exact output is compared only on ${platformName}.`)
    } else if (comparable(result.stdout) !== comparable(expected)) {
      fail(`${label}: output of "${command}" differs from the lesson`)
      console.error('--- lesson\n' + expected + '--- actual\n' + result.stdout)
    } else {
      matched += 1
      console.log(`Output matches the lesson (${expected.split('\n').length - 1} lines).`)
    }
  }
  return matched
}

for (const { part, path } of lessons) {
  const name = basename(path)
  console.log(`\n### Part ${part} · ${name}`)
  let plan
  try {
    plan = lessonPlan(readFileSync(path, 'utf8'))
  } catch (error) {
    fail(`${name}: ${error instanceof Error ? error.message : String(error)}`)
    continue
  }
  const { milestones, files, outputs } = plan
  if (files.size === 0 && outputs.length === 0) {
    console.log('No file or output blocks; skipping.')
    continue
  }

  for (const { number, writes, outputs: milestoneOutputs } of milestones) {
    console.log(`\n#### Milestone ${number}`)
    writeFiles(writes.map(({ path: file, body }) => [file, body]))
    console.log(`Wrote ${writes.length} block(s): ${writes.map((w) => w.path).join(', ') || '(none)'}`)
    milestoneOutputsMatched += checkProject(`${name} milestone ${number}`, milestoneOutputs, { normaliseTests: true })
    milestonesChecked += 1
  }

  if (milestones.length > 0) console.log('\n#### Final files')
  writeFiles(files)
  console.log(`Wrote ${files.size} file(s): ${[...files.keys()].sort().join(', ')}`)
  outputsMatched += checkProject(name, outputs)
}

if (!process.env.VERIFY_KEEP) rmSync(project, { recursive: true, force: true })
if (failures > 0) {
  console.error(`\n${failures} check(s) failed.`)
  process.exit(1)
}
if (skipped.length > 0) {
  console.log(`\nNot compared on ${process.platform} (${skipped.length}):\n  ${skipped.join('\n  ')}`)
}
console.log(
  `\nAll lesson code verified (${lessons.length} lesson file(s); ${outputsMatched} final output(s) matched; ` +
    `${milestonesChecked} milestone(s) checked, ${milestoneOutputsMatched} milestone output(s) matched).`,
)
