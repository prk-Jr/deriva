import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'

const checker = fileURLToPath(new URL('../../../scripts/check-links.mjs', import.meta.url))

function checkBuild(base: string, home: string) {
  const dist = mkdtempSync(join(tmpdir(), 'deriva-links-'))
  try {
    mkdirSync(join(dist, 'course'))
    writeFileSync(join(dist, 'index.html'), home)
    writeFileSync(join(dist, 'course', 'lesson.html'), '<h2 id="step">Step</h2>')
    writeFileSync(join(dist, 'logo.svg'), '<svg/>')
    const result = spawnSync(process.execPath, [checker, '--dist', dist], {
      encoding: 'utf8',
      env: { ...process.env, DOCS_BASE: base },
    })
    return { status: result.status, output: result.stdout + result.stderr }
  } finally {
    rmSync(dist, { recursive: true, force: true })
  }
}

test('checks documents, anchors and assets below the configured base', () => {
  for (const base of ['/', '/deriva/']) {
    const result = checkBuild(base, `
      <a href="${base}">Home</a>
      <a href="${base}course/lesson#step">Lesson</a>
      <link rel="icon" href="${base}logo.svg">
      <img src="${base}logo.svg">
    `)
    assert.equal(result.status, 0, result.output)
  }
})

test('rejects document and image URLs outside a project site base', () => {
  const result = checkBuild('/deriva/', `
    <a href="/course/lesson">Escapes base</a>
    <img src="/logo.svg">
  `)
  assert.equal(result.status, 1, result.output)
  assert.match(result.output, /outside base.*\/course\/lesson/)
  assert.match(result.output, /outside base.*\/logo\.svg/)
})

test('reports missing anchors and static assets under a project site base', () => {
  const result = checkBuild('/deriva/', `
    <a href="/deriva/course/lesson#missing">Missing heading</a>
    <link rel="icon" href="/deriva/missing.svg">
  `)
  assert.equal(result.status, 1, result.output)
  assert.match(result.output, /missing anchor.*#missing/)
  assert.match(result.output, /missing file.*missing\.svg/)
})
