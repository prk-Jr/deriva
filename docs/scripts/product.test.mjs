/**
 * Tests for product.mjs, run with `npm test` (Node's test runner).
 *
 * Each test runs the real script as a child process. `check` and `write` are
 * pointed at a scratch copy of deriva/ through PRODUCT_DIR,
 * so the repository is never modified.
 */
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { cpSync, existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { after, describe, it } from 'node:test'
import { fileURLToPath } from 'node:url'
import { ROMAN } from './lesson-files.mjs'

const scripts = dirname(fileURLToPath(import.meta.url))
const script = join(scripts, 'product.mjs')
const committed = resolve(scripts, '..', '..', 'deriva')
const scratch = mkdtempSync(join(tmpdir(), 'deriva-product-test-'))
after(() => rmSync(scratch, { recursive: true, force: true }))

function run(args, env = {}) {
  const result = spawnSync(process.execPath, [script, ...args], { encoding: 'utf8', env: { ...process.env, ...env } })
  return { status: result.status, out: result.stdout + result.stderr }
}

/** A scratch copy of the committed folder, without build output. */
function copyOfProduct(name) {
  const dir = join(scratch, name)
  cpSync(committed, dir, { recursive: true, filter: (src) => !src.split(/[\\/]/).includes('target') })
  return dir
}

const countFiles = (dir) =>
  readdirSync(dir, { recursive: true, withFileTypes: true }).filter((entry) => entry.isFile()).length

describe('check', () => {
  it('passes on the committed product', () => {
    const { status, out } = run(['check'])
    assert.equal(status, 0, out)
    assert.match(out, /matches the lessons/)
  })

  it('names changed, extra and missing files and fails', () => {
    const dir = copyOfProduct('drift')
    writeFileSync(join(dir, 'crates/deriva-core/src/lib.rs'), '// drift\n', { flag: 'a' })
    writeFileSync(join(dir, 'crates/stray.rs'), 'fn stray() {}\n')
    rmSync(join(dir, 'rust-toolchain.toml'))
    const { status, out } = run(['check'], { PRODUCT_DIR: dir })
    assert.equal(status, 1, out)
    assert.match(out, /differs: +deriva\/crates\/deriva-core\/src\/lib\.rs/)
    assert.match(out, /extra: +deriva\/crates\/stray\.rs/)
    assert.match(out, /missing: +deriva\/rust-toolchain\.toml/)
  })

  it('ignores files the operating system creates', () => {
    const dir = copyOfProduct('os-files')
    writeFileSync(join(dir, '.DS_Store'), '')
    writeFileSync(join(dir, 'crates/Thumbs.db'), '')
    const { status, out } = run(['check'], { PRODUCT_DIR: dir })
    assert.equal(status, 0, out)
  })
})

describe('write', () => {
  it('repairs drift, keeps README.md and Cargo.lock, and then checks clean', () => {
    const dir = copyOfProduct('repair')
    writeFileSync(join(dir, 'crates/deriva-core/src/lib.rs'), '// drift\n', { flag: 'a' })
    writeFileSync(join(dir, 'crates/stray.rs'), 'fn stray() {}\n')
    const readme = readFileSync(join(dir, 'README.md'), 'utf8')
    const { status, out } = run(['write'], { PRODUCT_DIR: dir })
    assert.equal(status, 0, out)
    assert.match(out, /removed 1 stale/)
    assert.equal(existsSync(join(dir, 'crates/stray.rs')), false)
    assert.equal(readFileSync(join(dir, 'README.md'), 'utf8'), readme)
    assert.ok(existsSync(join(dir, 'Cargo.lock')))
    assert.equal(run(['check'], { PRODUCT_DIR: dir }).status, 0)
  })

  it('reminds to refresh Cargo.lock only when a manifest changed', () => {
    const dir = copyOfProduct('manifest')
    assert.doesNotMatch(run(['write'], { PRODUCT_DIR: dir }).out, /Refresh the lock file/)
    writeFileSync(join(dir, 'crates/deriva-core/Cargo.toml'), '# drift\n', { flag: 'a' })
    assert.match(run(['write'], { PRODUCT_DIR: dir }).out, /Refresh the lock file/)
  })
})

describe('snapshot', () => {
  it('writes a buildable project after Part III with --through', () => {
    const out = join(scratch, 'through-iii')
    const { status, out: log } = run(['snapshot', '--through', 'III', '--out', out])
    assert.equal(status, 0, log)
    for (const file of ['Cargo.toml', 'scripts/check.sh', 'crates/deriva-tensor/src/lib.rs']) {
      assert.ok(existsSync(join(out, file)), file)
    }
    assert.equal(existsSync(join(out, 'crates/deriva-nn')), false, 'Part IV crate must not appear')
  })

  it('gives the same files for --parts I,II,III as for --through III', () => {
    const out = join(scratch, 'parts-i-iii')
    assert.equal(run(['snapshot', '--parts', 'I,II,III', '--out', out]).status, 0)
    assert.equal(countFiles(out), countFiles(join(scratch, 'through-iii')))
  })

  it('equals the product after every part', () => {
    const out = join(scratch, 'through-last')
    assert.equal(run(['snapshot', '--through', ROMAN[ROMAN.length - 1], '--out', out]).status, 0)
    assert.equal(run(['check'], { PRODUCT_DIR: out }).status, 0)
  })

  for (const parts of ['III', 'I,III', 'II,III']) {
    it(`rejects non-cumulative --parts ${parts} and writes nothing`, () => {
      const out = join(scratch, `rejected-${parts.replace(/,/g, '-')}`)
      const { status, out: log } = run(['snapshot', '--parts', parts, '--out', out])
      assert.equal(status, 2, log)
      assert.match(log, /snapshots are cumulative.*--through III/)
      assert.equal(existsSync(out), false)
    })
  }

  it('refuses a non-empty output directory and unknown parts', () => {
    const out = join(scratch, 'through-iii')
    assert.match(run(['snapshot', '--through', 'I', '--out', out]).out, /is not empty/)
    assert.match(run(['snapshot', '--through', 'XIII', '--out', join(scratch, 'thirteen')]).out, /unknown part\(s\): XIII/)
  })
})
