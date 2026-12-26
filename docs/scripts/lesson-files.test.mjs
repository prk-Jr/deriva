/** Tests for the lesson-file parsing shared by verify:code and reference-engine.mjs. */
import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { fileBlock, finalFiles, lessonPlan, normaliseTestOutput, outputBlock, titledBlocks } from './lesson-files.mjs'

describe('outputBlock', () => {
  it('reads an output that must match on every platform', () => {
    assert.deepEqual(outputBlock('Output of: cargo run --quiet --example demo'), {
      command: 'cargo run --quiet --example demo',
      platform: null,
      platformName: null,
      milestone: null,
    })
  })

  it('reads an output recorded on one platform', () => {
    assert.deepEqual(outputBlock('Output of (macOS): cargo run --quiet --example demo'), {
      command: 'cargo run --quiet --example demo',
      platform: 'darwin',
      platformName: 'macOS',
      milestone: null,
    })
  })

  it('reads a milestone output, with or without a platform', () => {
    assert.deepEqual(outputBlock('Output of (milestone 2): cargo run --example demo'), {
      command: 'cargo run --example demo',
      platform: null,
      platformName: null,
      milestone: 2,
    })
    for (const title of ['Output of (milestone 1, macOS): run', 'Output of (macOS, milestone 1): run']) {
      assert.deepEqual(outputBlock(title), { command: 'run', platform: 'darwin', platformName: 'macOS', milestone: 1 }, title)
    }
  })

  it('rejects malformed or repeated milestone qualifiers', () => {
    for (const title of ['Output of (Milestone 1): run', 'Output of (milstone 1): run', 'Output of (milestone 0): run', 'Output of (milestone one): run']) {
      assert.throws(() => outputBlock(title), /malformed milestone|unknown platform/, title)
    }
    assert.throws(() => outputBlock('Output of (milestone 1, milestone 2): run'), /repeated qualifier/)
    assert.throws(() => outputBlock('Output of (macOS, Linux): run'), /repeated qualifier/)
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

describe('fileBlock', () => {
  it('reads a plain path and a milestone version', () => {
    assert.deepEqual(fileBlock('crates/x/src/lib.rs'), { path: 'crates/x/src/lib.rs', milestone: null })
    assert.deepEqual(fileBlock('crates/x/src/lib.rs (milestone 3)'), { path: 'crates/x/src/lib.rs', milestone: 3 })
  })

  it('refuses any other suffix instead of making it part of the file name', () => {
    for (const title of ['src/lib.rs (Milestone 1)', 'src/lib.rs (milstone 1)', 'src/lib.rs (draft)', 'src/lib.rs (milestone)']) {
      assert.throws(() => fileBlock(title), /milestone/, title)
    }
  })
})

/** A Markdown page from [title, body] pairs. */
const page = (...blocks) => blocks.map(([title, body]) => `\`\`\`text [${title}]\n${body}\n\`\`\`\n`).join('prose\n')

describe('lessonPlan', () => {
  it('without milestones, keeps the last block per path and every output', () => {
    const plan = lessonPlan(page(['a.rs', 'a1'], ['Output of: run', 'out'], ['a.rs', 'a2']))
    assert.deepEqual(plan.milestones, [])
    assert.deepEqual([...plan.files], [['a.rs', 'a2\n']])
    assert.deepEqual(plan.outputs.map((o) => [o.command, o.expected]), [['run', 'out\n']])
  })

  it('replays the page in order up to each milestone and keeps milestone versions out of the final files', () => {
    const plan = lessonPlan(
      page(
        ['Cargo.toml', 'manifest'],
        ['lib.rs (milestone 1)', 'lib v1'],
        ['Output of (milestone 1): cargo run', 'one'],
        ['b.rs', 'b'],
        ['lib.rs (milestone 2)', 'lib v2'],
        ['Output of (milestone 2): cargo test', 'two'],
        ['lib.rs', 'lib final'],
        ['Output of: cargo run', 'final'],
      ),
    )
    assert.deepEqual(
      plan.milestones.map((m) => ({ number: m.number, writes: m.writes.map((w) => `${w.path}=${w.body.trim()}`), outputs: m.outputs.map((o) => o.expected.trim()) })),
      [
        { number: 1, writes: ['Cargo.toml=manifest', 'lib.rs=lib v1'], outputs: ['one'] },
        { number: 2, writes: ['b.rs=b', 'lib.rs=lib v2'], outputs: ['two'] },
      ],
    )
    assert.deepEqual([...plan.files], [['Cargo.toml', 'manifest\n'], ['b.rs', 'b\n'], ['lib.rs', 'lib final\n']])
    assert.deepEqual(plan.outputs.map((o) => o.expected), ['final\n'])
  })

  it('allows a milestone that only runs a command on the files so far', () => {
    const plan = lessonPlan(page(['a.rs', 'a'], ['Output of (milestone 1): run', 'x'], ['b.rs', 'b']))
    assert.deepEqual(plan.milestones[0].writes, [{ path: 'a.rs', body: 'a\n' }])
  })

  it('rejects a milestone file that is never replaced by a final version', () => {
    assert.throws(
      () => lessonPlan(page(['a.rs (milestone 1)', 'v1'], ['Output of (milestone 1): run', 'x'])),
      /a\.rs \(milestone 1\) is not followed by a final block/,
    )
    assert.throws(
      () => lessonPlan(page(['a.rs', 'final'], ['a.rs (milestone 1)', 'v1'], ['Output of (milestone 1): run', 'x'])),
      /not followed by a final block/,
    )
  })

  it('rejects a milestone without a recorded output', () => {
    assert.throws(() => lessonPlan(page(['a.rs (milestone 1)', 'v1'], ['a.rs', 'final'])), /milestone 1 has no "Output of \(milestone 1\)/)
  })

  it('rejects milestones out of order or with gaps', () => {
    assert.throws(() => lessonPlan(page(['Output of (milestone 2): run', 'x'])), /milestone 2 appears before milestone 1/)
    assert.throws(
      () => lessonPlan(page(['Output of (milestone 1): run', 'x'], ['Output of (milestone 2): run', 'y'], ['Output of (milestone 1): run', 'z'])),
      /milestone 1 appears after milestone 2/,
    )
  })

  it('rejects paths outside the project', () => {
    assert.throws(() => lessonPlan(page(['../escape.rs', 'x'])), /unsafe file path/)
  })

  it('finalFiles returns the untagged files only', () => {
    const md = page(['a.rs (milestone 1)', 'v1'], ['Output of (milestone 1): run', 'x'], ['a.rs', 'final'])
    assert.deepEqual([...finalFiles(md)], [['a.rs', 'final\n']])
  })
})

describe('normaliseTestOutput', () => {
  it('sorts test lines within each group and drops the timing', () => {
    const actual = '\nrunning 2 tests\ntest b ... ok\ntest a ... ok\n\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.13s\n\nall doctests ran in 0.78s; merged doctests compilation took 0.42s\n'
    const recorded = '\nrunning 2 tests\ntest a ... ok\ntest b ... ok\n\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n\nall doctests ran in 0.70s; merged doctests compilation took 0.33s\n'
    assert.equal(normaliseTestOutput(actual), normaliseTestOutput(recorded))
  })

  it('still tells different results apart', () => {
    const passed = 'test a ... ok\ntest result: ok. 1 passed; finished in 0.00s\n'
    assert.notEqual(normaliseTestOutput(passed), normaliseTestOutput(passed.replace('test a', 'test c')))
    assert.notEqual(normaliseTestOutput(passed), normaliseTestOutput(passed.replace('1 passed', '2 passed')))
  })
})
