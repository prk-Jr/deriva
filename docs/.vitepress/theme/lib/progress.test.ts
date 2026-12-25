import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { trackables } from '../../curriculum.ts'
import * as progress from '../progress.ts'

describe('setCompleted', () => {
  it('reports whether the browser stored the choice', () => {
    const store = new Map<string, string>()
    const storage = {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => void store.set(key, value),
    }
    const global = globalThis as { window?: unknown }
    global.window = { localStorage: storage, dispatchEvent: () => true }
    try {
      assert.equal(progress.setCompleted('/course/theory/01-functions', true), true)
      assert.ok(progress.loadCompleted().has('/course/theory/01-functions'))
      storage.setItem = () => {
        throw new Error('storage blocked')
      }
      assert.equal(progress.setCompleted('/course/theory/02-derivatives', true), false)
    } finally {
      delete global.window
    }
  })
})

describe('normalisePath', () => {
  it('preserves canonical paths and removes HTML or index suffixes at the site root', () => {
    assert.equal(progress.normalisePath('/course/theory/01-functions'), '/course/theory/01-functions')
    assert.equal(progress.normalisePath('/course/theory/01-functions.html', '/'), '/course/theory/01-functions')
    assert.equal(progress.normalisePath('/course/index'), '/course/')
    assert.equal(progress.normalisePath('/course/index.html', '/'), '/course/')
  })

  it('removes the project base before normalising HTML and index routes', () => {
    assert.equal(progress.normalisePath('/deriva/course/theory/01-functions', '/deriva/'), '/course/theory/01-functions')
    assert.equal(progress.normalisePath('/deriva/course/theory/01-functions.html', '/deriva/'), '/course/theory/01-functions')
    assert.equal(progress.normalisePath('/deriva/course/index.html', '/deriva/'), '/course/')
    assert.equal(progress.normalisePath('/deriva/', '/deriva/'), '/')
    assert.equal(progress.normalisePath('/deriva', '/deriva/'), '/')
  })

  it('leaves paths outside the base and already canonical keys intact', () => {
    assert.equal(progress.normalisePath('/derivative/course/index.html', '/deriva/'), '/derivative/course/')
    assert.equal(progress.normalisePath('/course/theory/01-functions', '/deriva/'), '/course/theory/01-functions')
  })
})

describe('parseProgressImport', () => {
  const [first, second] = trackables().map((item) => item.link)

  it('accepts a completion list, coalescing duplicate lesson paths', () => {
    assert.deepEqual(progress.parseProgressImport(JSON.stringify([first, second, first])), new Set([first, second]))
    assert.deepEqual(progress.parseProgressImport('[]'), new Set())
  })

  it('rejects the entire import if JSON, types, or any curriculum path is invalid', () => {
    for (const raw of ['invalid JSON', 'null', '{}', JSON.stringify(first),
      JSON.stringify([first, 5]), JSON.stringify([first, '/course/progress']),
      JSON.stringify([`${first}.html`]), JSON.stringify([`/deriva${first}`])]) {
      assert.equal(progress.parseProgressImport(raw), null, raw)
    }
  })
})
