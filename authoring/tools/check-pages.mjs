#!/usr/bin/env node
/**
 * Loads each route in headless Chrome at phone width (375 px) and prints one
 * line per page: HTTP status, horizontal overflow in px, the first console
 * error or warning, any unrendered maths or ::: containers left in the text,
 * and whether the "Mark complete" checkbox is present.
 *
 * Usage: node check-pages.mjs http://localhost:4393 /course/ /glossary/ ...
 *
 * Needs Google Chrome and `playwright-core`. ES modules ignore NODE_PATH, so
 * install playwright-core in a temporary directory (not in docs/) and copy
 * this file into it:
 *   mkdir -p $TMPDIR/pw && cd $TMPDIR/pw && npm init -y && npm i playwright-core@1.64.1
 *   cp authoring/tools/check-pages.mjs $TMPDIR/pw/
 *   CHECK_PAGES=$TMPDIR/pw/check-pages.mjs authoring/tools/sitecheck.sh ...
 */
import { chromium } from 'playwright-core'

const [, , base, ...routes] = process.argv
const browser = await chromium.launch({ channel: 'chrome' })
for (const route of routes) {
  const page = await browser.newPage({ viewport: { width: 375, height: 800 } })
  const errors = []
  page.on('console', (m) => ['error', 'warning'].includes(m.type()) && errors.push(m.text()))
  page.on('pageerror', (e) => errors.push(String(e)))
  const response = await page.goto(base + route, { waitUntil: 'networkidle' })
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)
  const raw = await page.evaluate(() => {
    const doc = document.querySelector('.vp-doc')
    if (!doc) return ['no .vp-doc']
    const copy = doc.cloneNode(true)
    copy.querySelectorAll('pre,code,mjx-container').forEach((x) => x.remove())
    return (copy.textContent.match(/\$[^$\n]{1,40}\$|:::|\\frac|\\mathbf/g) || []).slice(0, 3)
  })
  const checkbox = await page.locator('.lesson-complete').count()
  console.log(response.status(), route, 'overflow', overflow, 'errors', errors.length ? errors[0] : 0,
    'raw', raw.length ? raw : 0, 'checkbox', checkbox)
  await page.close()
}
await browser.close()
