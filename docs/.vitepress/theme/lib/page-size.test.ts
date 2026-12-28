import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { describeSize, pageSize } from './page-size.ts'

describe('pageSize', () => {
  it('counts prose words and the lines of titled file blocks', () => {
    const md = [
      '---',
      'track: implementation',
      'lesson: not counted',
      '---',
      '# Two words',
      '',
      'Five more words are here.',
      '',
      '```rust [src/lib.rs]',
      'fn a() {}',
      'fn b() {}',
      '```',
      '',
      '```text [Output of: cargo run]',
      'not code to type',
      '```',
      '',
      '```bash',
      'cargo test',
      '```',
    ].join('\n')
    assert.deepEqual(pageSize(md), { words: 7, codeLines: 2, codeFiles: 1 })
  })

  it('skips display maths, container markers and HTML tags but keeps container titles', () => {
    const md = 'One $$x^2 + y^2$$ two\n::: details Answer\nthree <span class="x">four</span>\n:::'
    assert.equal(pageSize(md).words, 5)
  })

  it('does not count the text inside a figure\'s SVG drawing', () => {
    const md = 'Three prose words.\n\n<figure>\n<svg viewBox="0 0 10 10"><title>Many title words here</title><text>label one two</text></svg>\n<figcaption>Caption counts.</figcaption>\n</figure>\n'
    assert.equal(pageSize(md).words, 5)
  })

  it('handles longer fences and code containing a shorter fence', () => {
    const md = '````md [README.md]\n```rust\nfn x() {}\n```\n````\nafter'
    assert.deepEqual(pageSize(md), { words: 1, codeLines: 3, codeFiles: 1 })
  })
})

describe('describeSize', () => {
  it('rounds words and mentions code only when there is some', () => {
    assert.equal(describeSize({ words: 4287, codeLines: 0, codeFiles: 0 }), 'About 4,300 words')
    assert.equal(describeSize({ words: 437, codeLines: 12, codeFiles: 1 }), 'About 440 words · 12 lines of code in 1 file')
    assert.equal(describeSize({ words: 9020, codeLines: 1297, codeFiles: 10 }), 'About 9,000 words · 1,297 lines of code in 10 files')
  })
})
