/** Tests for the lesson-file parsing shared by verify:code and reference-engine.mjs. */
import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { outputBlock, titledBlocks } from './lesson-files.mjs'

describe('outputBlock', () => {
  it('reads an output that must match on every platform', () => {
    assert.deepEqual(outputBlock('Output of: cargo run --quiet --example demo'), {
      command: 'cargo run --quiet --example demo',
      platform: null,
      platformName: null,
    })
  })

  it('reads an output recorded on one platform', () => {
    assert.deepEqual(outputBlock('Output of (macOS): cargo run --quiet --example demo'), {
      command: 'cargo run --quiet --example demo',
      platform: 'darwin',
      platformName: 'macOS',
    })
  })

  it('returns null for file paths and other titles', () => {
    for (const title of ['crates/deriva-core/src/lib.rs', 'Cargo.toml', 'Output of', 'Output of:']) {
      assert.equal(outputBlock(title), null, title)
    }
  })

  it('rejects an unknown platform instead of treating the block as a file', () => {
    assert.throws(() => outputBlock('Output of (Amiga): cargo run'), /unknown platform "Amiga"/)
  })
})

describe('titledBlocks', () => {
  it('keeps the title and body of each titled block', () => {
    const md = 'text\n```text [Output of (macOS): run]\nline 1\n```\n```rust [src/lib.rs]\nfn f() {}\n```\n'
    assert.deepEqual(titledBlocks(md), [
      { title: 'Output of (macOS): run', body: 'line 1\n' },
      { title: 'src/lib.rs', body: 'fn f() {}\n' },
    ])
  })
})
