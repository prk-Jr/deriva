/**
 * Every page of the built site loads with HTTP 200, logs no console problems,
 * renders its maths and fits a 375 px screen. The smoke tests check a few
 * pages in both themes; this file covers all of them once, in the light theme.
 */
import { readdirSync, statSync } from 'node:fs'
import { join, relative, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { expect, horizontalOverflow, open, test } from './fixtures'

const dist = fileURLToPath(new URL('../../.vitepress/dist/', import.meta.url))

/** Site routes of every built HTML page, except the 404 page. */
function routes(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name)
    if (statSync(path).isDirectory()) return name === 'assets' ? [] : routes(path)
    if (!name.endsWith('.html') || path === join(dist, '404.html')) return []
    const route = '/' + relative(dist, path).split(sep).join('/')
    return [route.replace(/index\.html$/, '').replace(/\.html$/, '')]
  })
}

const ROUTES = routes(dist).sort()

test('the build has the expected number of pages', () => {
  expect(ROUTES.length).toBeGreaterThan(150)
})

for (const route of ROUTES) {
  test(`every page: ${route}`, async ({ page, consoleProblems }, testInfo) => {
    test.skip(testInfo.project.name !== 'phone-light', 'one theme is enough for the full sweep')
    void consoleProblems
    await open(page, route)
    await expect(page.locator('h1').first()).toBeVisible()
    expect(await horizontalOverflow(page), 'horizontal overflow in CSS pixels').toBe(0)
    expect(await page.locator('#VPContent').innerText()).not.toMatch(/\$\$|\\frac\{|\\begin\{/)
  })
}
