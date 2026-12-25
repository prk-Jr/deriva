#!/usr/bin/env node
/**
 * Verifies the code on the practice pages (checkpoints, experiments).
 *
 * Some practice pages give complete files, such as a checkpoint's reference
 * solution with its tests, and record their output. They build on the
 * engine as it stands after their part, so each page is checked in its own
 * temporary project: every implementation lesson up to and including that
 * part, plus the page's files. The project's checks run (scripts/check.sh:
 * rustfmt, clippy, tests), then every "Output of:" block is compared, with
 * the same platform rule as verify:code. Practice files never reach later
 * lessons or reference-engine/.
 *
 * Usage (from docs/): npm run verify:practice
 * Environment: VERIFY_TARGET_DIR reuses a Cargo target directory.
 */
import { spawnSync } from 'node:child_process'
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, relative, resolve } from 'node:path'
import { ROMAN, docsRoot, isSafeProjectPath, lessonsInOrder, outputBlock, titledBlocks } from './lesson-files.mjs'

const env = { ...process.env }
if (process.env.VERIFY_TARGET_DIR) env.CARGO_TARGET_DIR = resolve(process.env.VERIFY_TARGET_DIR)

/** Practice pages in course order, with their part. */
function practicePages() {
  const dirs = [{ part: 'I', dir: join(docsRoot, 'course', 'practice') }]
  for (let n = 2; n <= 8; n += 1) dirs.push({ part: ROMAN[n - 1], dir: join(docsRoot, 'course', `part-${n}`, 'practice') })
  return dirs
    .filter(({ dir }) => existsSync(dir))
    .flatMap(({ part, dir }) =>
      readdirSync(dir)
        .filter((f) => f.endsWith('.md'))
        .sort()
        .map((f) => ({ part, path: join(dir, f) })),
    )
}

/** Splits a page's titled blocks into files and recorded outputs. */
function blocksOf(path) {
  const files = new Map()
  const outputs = []
  for (const block of titledBlocks(readFileSync(path, 'utf8'))) {
    const output = outputBlock(block.title)
    if (output) outputs.push({ ...output, expected: block.body })
    else {
      if (!isSafeProjectPath(block.title)) throw new Error(`${path}: unsafe file path ${block.title}`)
      files.set(block.title, block.body)
    }
  }
  return { files, outputs }
}

function writeFiles(project, files) {
  for (const [file, content] of files) {
    const target = join(project, file)
    mkdirSync(dirname(target), { recursive: true })
    writeFileSync(target, content)
    if (file.endsWith('.sh')) chmodSync(target, 0o755)
  }
}

function run(command, cwd) {
  process.stdout.write(`\n==> ${command}\n`)
  return spawnSync('sh', ['-c', command], { cwd, encoding: 'utf8', env, maxBuffer: 64 * 1024 * 1024 })
}

let failures = 0
let checked = 0
const skipped = []
const fail = (message) => {
  failures += 1
  console.error(`FAIL: ${message}`)
}

for (const page of practicePages()) {
  const { files, outputs } = blocksOf(page.path)
  if (files.size === 0 && outputs.length === 0) continue
  checked += 1
  const name = relative(join(docsRoot, 'course'), page.path)
  console.log(`\n### Part ${page.part} · ${name}`)
  const project = mkdtempSync(join(tmpdir(), 'deriva-practice-'))
  try {
    const through = ROMAN.slice(0, ROMAN.indexOf(page.part) + 1)
    const lessonFiles = new Map()
    for (const { path } of lessonsInOrder(through)) {
      for (const [file, content] of blocksOf(path).files) lessonFiles.set(file, content)
    }
    writeFiles(project, lessonFiles)
    writeFiles(project, files)
    console.log(`Lessons through Part ${page.part}, plus ${files.size} file(s): ${[...files.keys()].join(', ')}`)

    const check = run('scripts/check.sh', project)
    if (check.status !== 0) {
      process.stdout.write(check.stdout.slice(-4000))
      process.stderr.write(check.stderr.slice(-4000))
      fail(`${name}: scripts/check.sh exited with ${check.status}`)
      continue
    }
    console.log('ok')
    for (const { command, expected, platform, platformName } of outputs) {
      const result = run(command, project)
      if (result.status !== 0) {
        process.stderr.write(result.stderr.slice(-4000))
        fail(`${name}: ${command} exited with ${result.status}`)
      } else if (platform && platform !== process.platform) {
        skipped.push(`${name}: ${command} (recorded on ${platformName})`)
        console.log(`Ran successfully; exact output is compared only on ${platformName}.`)
      } else if (result.stdout !== expected) {
        fail(`${name}: output of "${command}" differs from the page`)
        console.error('--- page\n' + expected + '--- actual\n' + result.stdout)
      } else {
        console.log(`Output matches the page (${expected.split('\n').length - 1} lines).`)
      }
    }
  } finally {
    rmSync(project, { recursive: true, force: true })
  }
}

if (skipped.length > 0) console.log(`\nNot compared on ${process.platform} (${skipped.length}):\n  ${skipped.join('\n  ')}`)
if (failures > 0) {
  console.error(`\n${failures} practice check(s) failed.`)
  process.exit(1)
}
console.log(`\nAll practice code verified (${checked} page(s) with code).`)
