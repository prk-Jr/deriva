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
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const docsRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII']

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

function lessonsInOrder(partsFilter) {
  return lessonDirs()
    .filter(({ part, dir }) => existsSync(dir) && (!partsFilter || partsFilter.includes(part)))
    .flatMap(({ part, dir }) =>
      readdirSync(dir)
        .filter((f) => f.endsWith('.md'))
        .sort()
        .map((f) => ({ part, path: join(dir, f) })),
    )
}

const args = process.argv.slice(2)
let partsFilter = null
const explicit = []
for (let i = 0; i < args.length; i += 1) {
  if (args[i] === '--parts') partsFilter = args[++i].split(',').map((p) => p.trim().toUpperCase())
  else explicit.push(resolve(args[i]))
}
const lessons = explicit.length ? explicit.map((path) => ({ part: '?', path })) : lessonsInOrder(partsFilter)

const OPEN = /^```([\w-]*)\s+\[([^\]]+)\]\s*$/
const OUTPUT_PREFIX = 'Output of:'

/** Returns the titled code blocks in a Markdown document. */
function titledBlocks(markdown) {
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

const env = { ...process.env }
if (process.env.VERIFY_TARGET_DIR) env.CARGO_TARGET_DIR = resolve(process.env.VERIFY_TARGET_DIR)

function run(command, cwd) {
  process.stdout.write(`\n==> ${command}\n`)
  return spawnSync('sh', ['-c', command], { cwd, encoding: 'utf8', env, maxBuffer: 64 * 1024 * 1024 })
}

let failures = 0
function fail(message) {
  failures += 1
  console.error(`FAIL: ${message}`)
}

const project = mkdtempSync(join(tmpdir(), 'deriva-lesson-'))
console.log(`Project: ${project}`)

for (const { part, path } of lessons) {
  console.log(`\n### Part ${part} · ${basename(path)}`)
  const files = new Map()
  const outputs = []
  for (const block of titledBlocks(readFileSync(path, 'utf8'))) {
    if (block.title.startsWith(OUTPUT_PREFIX)) {
      outputs.push({ command: block.title.slice(OUTPUT_PREFIX.length).trim(), expected: block.body })
    } else {
      files.set(block.title, block.body)
    }
  }
  if (files.size === 0 && outputs.length === 0) {
    console.log('No file or output blocks; skipping.')
    continue
  }

  for (const [file, content] of files) {
    if (file.startsWith('/') || file.split('/').includes('..')) {
      fail(`${basename(path)}: refusing to write outside the project: ${file}`)
      continue
    }
    const target = join(project, file)
    mkdirSync(dirname(target), { recursive: true })
    writeFileSync(target, content)
    if (file.endsWith('.sh')) chmodSync(target, 0o755)
  }
  console.log(`Wrote ${files.size} file(s): ${[...files.keys()].sort().join(', ')}`)

  if (!existsSync(join(project, 'Cargo.toml'))) {
    console.log('No Cargo.toml yet; skipping checks.')
    continue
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
      fail(`${basename(path)}: ${command} exited with ${result.status}`)
    } else {
      console.log('ok')
    }
  }

  for (const { command, expected } of outputs) {
    const result = run(command, project)
    if (result.status !== 0) {
      process.stderr.write(result.stderr.slice(-4000))
      fail(`${basename(path)}: ${command} exited with ${result.status}`)
    } else if (result.stdout !== expected) {
      fail(`${basename(path)}: output of "${command}" differs from the lesson`)
      console.error('--- lesson\n' + expected + '--- actual\n' + result.stdout)
    } else {
      console.log(`Output matches the lesson (${expected.split('\n').length - 1} lines).`)
    }
  }
}

if (!process.env.VERIFY_KEEP) rmSync(project, { recursive: true, force: true })
if (failures > 0) {
  console.error(`\n${failures} check(s) failed.`)
  process.exit(1)
}
console.log(`\nAll lesson code verified (${lessons.length} lesson file(s)).`)
