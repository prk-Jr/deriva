#!/usr/bin/env node
/**
 * Checks every external link in the course's Markdown, including #anchors.
 *
 * External pages move without notice, so this runs weekly in CI and on
 * demand, never as a pull-request gate. Each distinct URL is fetched once
 * (following redirects). A link fails if the final response is not 2xx, or
 * if it has a #fragment that names no `id` or `name` in the returned HTML,
 * or if a `.pdf` link now returns an HTML page (a moved document usually
 * redirects to a landing page). PDF `#page=` fragments are not checked.
 *
 * Some publishers refuse automated clients (HTTP 403 or 429), and a server
 * can be down or slow (5xx, timeouts, network errors). Those are reported as
 * "not checked" and do not fail the run, so the check stays quiet unless a
 * link is definitely wrong.
 *
 * Usage (from docs/): npm run check:external
 */
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { dirname, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const docs = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const TIMEOUT_MS = 20_000
const CONCURRENCY = 6
// A generic client name: the request carries nothing about whoever runs it.
const HEADERS = { 'user-agent': 'deriva-course-link-check', accept: 'text/html,*/*;q=0.8' }

function markdownFiles(dir) {
  return readdirSync(dir).flatMap((name) => {
    if (name === 'node_modules' || name.startsWith('.')) return []
    const path = join(dir, name)
    if (statSync(path).isDirectory()) return markdownFiles(path)
    return name.endsWith('.md') ? [path] : []
  })
}

/** Map of URL to the files that use it. */
function collect() {
  const links = new Map()
  const pattern = /\]\((https?:\/\/[^)\s]+)\)|href="(https?:\/\/[^"]+)"/g
  for (const file of markdownFiles(docs)) {
    for (const match of readFileSync(file, 'utf8').matchAll(pattern)) {
      const url = match[1] ?? match[2]
      const where = relative(docs, file)
      links.set(url, [...new Set([...(links.get(url) ?? []), where])])
    }
  }
  return links
}

/** Whether an HTML document has an element with this id or name. */
function hasAnchor(html, fragment) {
  const id = decodeURIComponent(fragment).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  return new RegExp(`\\s(?:id|name)\\s*=\\s*["']?${id}["'\\s>]`).test(html)
}

async function check(url) {
  const [address, fragment] = url.split('#')
  try {
    const response = await fetch(address, { headers: HEADERS, redirect: 'follow', signal: AbortSignal.timeout(TIMEOUT_MS) })
    if (response.status === 403 || response.status === 429 || response.status >= 500) {
      return { status: 'unchecked', detail: `HTTP ${response.status}` }
    }
    if (!response.ok) return { status: 'broken', detail: `HTTP ${response.status}` }
    const type = response.headers.get('content-type') ?? ''
    if (/\.pdf$/i.test(new URL(address).pathname) && type.includes('html')) {
      return { status: 'broken', detail: `a PDF link now returns an HTML page (${response.url})` }
    }
    if (!fragment || fragment.startsWith('page=') || !type.includes('html')) return { status: 'ok' }
    return hasAnchor(await response.text(), fragment)
      ? { status: 'ok' }
      : { status: 'broken', detail: `no element with id "${decodeURIComponent(fragment)}"` }
  } catch (error) {
    const detail = error.name === 'TimeoutError' ? 'timed out' : `${error.message}${error.cause ? ` (${error.cause.code ?? error.cause.message})` : ''}`
    return { status: 'unchecked', detail }
  }
}

const links = collect()
const urls = [...links.keys()].sort()
const results = new Map()
let next = 0
await Promise.all(
  Array.from({ length: CONCURRENCY }, async () => {
    while (next < urls.length) {
      const url = urls[next++]
      results.set(url, await check(url))
    }
  }),
)

const report = (status, title) => {
  const found = urls.filter((url) => results.get(url).status === status)
  if (found.length === 0) return 0
  console.log(`\n${title} (${found.length}):`)
  for (const url of found) console.log(`  ${url}\n    ${results.get(url).detail}; used in ${links.get(url).join(', ')}`)
  return found.length
}
const unchecked = report('unchecked', 'Not checked: refused, down or unreachable (does not fail the run)')
const broken = report('broken', 'Broken')
console.log(`\nChecked ${urls.length} external URLs: ${urls.length - broken - unchecked} ok, ${broken} broken, ${unchecked} not checked.`)
process.exitCode = broken > 0 ? 1 : 0
