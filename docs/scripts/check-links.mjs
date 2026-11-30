#!/usr/bin/env node
/**
 * Checks every internal link in the built site, including #anchors.
 *
 * VitePress fails the build on links to missing pages, but not on links to
 * headings that do not exist (for example after a heading is renamed). This
 * script reads the HTML in .vitepress/dist, collects every element id on
 * every page, and reports each internal link whose page or anchor is missing.
 *
 * Usage (from docs/, after `npm run build`): npm run check:links
 * Use the same DOCS_BASE for the build and the link check.
 */
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { dirname, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

// --dist <dir> checks a site built elsewhere (for example with `vitepress build --outDir`).
const distArg = process.argv.indexOf('--dist')
const dist =
  distArg > 0
    ? resolve(process.argv[distArg + 1])
    : resolve(dirname(fileURLToPath(import.meta.url)), '..', '.vitepress', 'dist')
const base = (process.env.DOCS_BASE || '/').replace(/([^/])$/, '$1/')

function htmlFiles(dir) {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name)
    if (statSync(path).isDirectory()) return htmlFiles(path)
    return name.endsWith('.html') ? [path] : []
  })
}

/** Maps a built file to the route VitePress serves it at (cleanUrls). */
function routeOf(file) {
  let route = '/' + relative(dist, file).replace(/\\/g, '/').replace(/\.html$/, '')
  if (route.endsWith('/index')) route = route.slice(0, -'index'.length)
  return route
}

const decode = (s) =>
  s.replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&lt;/g, '<').replace(/&gt;/g, '>')

let files
try {
  files = htmlFiles(dist)
} catch {
  console.error(`No built site at ${dist}. Run \`npm run build\` first.`)
  process.exit(1)
}

const pages = new Map()
for (const file of files) {
  const html = readFileSync(file, 'utf8')
  const ids = new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((m) => decode(m[1])))
  pages.set(routeOf(file), { html, ids })
}

function resolvePage(path) {
  path = path.replace(/\.html$/, '').replace(/\/index$/, '/')
  if (pages.has(path)) return path
  const trimmed = path.replace(/\/$/, '')
  if (pages.has(trimmed)) return trimmed
  if (pages.has(trimmed + '/')) return trimmed + '/'
  return null
}

let checked = 0
const problems = []
for (const [route, { html }] of pages) {
  for (const [, attribute, value] of html.matchAll(/\s(href|src)="(\/(?!\/)[^"]*)"/g)) {
    const href = decode(value)
    checked += 1
    const { pathname, hash } = new URL(href, 'https://example.invalid')
    if (!pathname.startsWith(base)) {
      problems.push(`outside base   ${route} -> ${href}`)
      continue
    }
    const path = '/' + decodeURIComponent(pathname.slice(base.length))
    const target = attribute === 'href' ? resolvePage(path) : null
    if (!target) {
      const file = join(dist, path)
      if (!existsSync(file) || !statSync(file).isFile()) {
        const kind = attribute === 'src' || /\.[^/.]+$/.test(path) ? 'file' : 'page'
        problems.push(`missing ${kind}   ${route} -> ${href}`)
      }
    } else if (hash && !pages.get(target).ids.has(decodeURIComponent(hash.slice(1)))) {
      problems.push(`missing anchor ${route} -> ${href}`)
    }
  }
}

for (const p of problems) console.error(p)
console.log(`Checked ${checked} internal links across ${pages.size} pages: ${problems.length} problem(s).`)
process.exit(problems.length ? 1 : 0)
