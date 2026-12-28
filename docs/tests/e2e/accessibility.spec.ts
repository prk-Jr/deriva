/**
 * Accessibility checks: axe-core (WCAG 2.2 AA rules) on key pages and every
 * instrument, plus keyboard and failure behaviour that axe cannot see.
 *
 * VitePress's own sidebar and search button are excluded: their remaining
 * issues (nested interactive sidebar headers, the search button's label) are
 * upstream and not under the course's control.
 */
import AxeBuilder from '@axe-core/playwright'
import type { Page } from '@playwright/test'
import { expect, open, test } from './fixtures'

const PAGES = [
  '/',
  '/course/',
  '/course/theory/01-functions',
  '/course/theory/03-the-chain-rule',
  '/course/implementation/01-numerical-derivatives',
  '/course/part-2/theory/07-backpropagation',
  '/course/part-3/theory/10-tensor-differentiation',
  '/course/part-7/implementation/06-integrated-training-engine',
  '/course/progress',
  '/glossary/',
]

const INSTRUMENTS = [
  'function-explorer',
  'derivative-explorer',
  'gradient-explorer',
  'computational-graph-inspector',
  'backpropagation-animator',
  'tensor-explorer',
  'neural-network-playground',
  'cpu-gpu-execution-inspector',
  'convolution-explorer',
  'attention-explorer',
]

async function violations(page: Page): Promise<string[]> {
  const results = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa'])
    .exclude('.VPSidebar')
    .exclude('.DocSearch')
    .analyze()
  return results.violations.map(
    (v) => `${v.id} (${v.nodes.length}): ${v.nodes.slice(0, 3).map((n) => n.target.join(' ')).join(' | ')}`,
  )
}

for (const route of [...PAGES, ...INSTRUMENTS.map((name) => `/visual-lab/${name}`)]) {
  test(`axe finds no WCAG AA violations on ${route}`, async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, route)
    expect(await violations(page)).toEqual([])
  })
}

test('every slider in the instruments has an accessible name', async ({ page, consoleProblems }) => {
  void consoleProblems
  for (const name of INSTRUMENTS) {
    await open(page, `/visual-lab/${name}`)
    for (const slider of await page.getByRole('slider').all()) {
      const label = await slider.evaluate((el) => {
        const own = el.getAttribute('aria-label')
        if (own) return own
        const labelled = (el as HTMLInputElement).labels?.[0]
        return labelled ? labelled.textContent?.trim() ?? '' : ''
      })
      // A label whose first labelable element is an <output> names the output, not the slider.
      expect(label, `${name}: slider without a name`).not.toMatch(/^\d*$/)
    }
  }
  await open(page, '/visual-lab/neural-network-playground')
  await expect(page.getByRole('slider', { name: 'Hidden units' })).toBeVisible()
  await open(page, '/visual-lab/cpu-gpu-execution-inspector')
  await expect(page.getByRole('slider', { name: 'Elements' })).toBeVisible()
})

test('the Derivative Explorer shows where keyboard focus is', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/derivative-explorer')
  await page.getByLabel('Step h slider').focus()
  await page.keyboard.press('ArrowLeft')
  const outline = await page.getByLabel('Step h slider').evaluate((el) => getComputedStyle(el).outlineStyle)
  expect(outline).not.toBe('none')
})

test('stepping to the end keeps keyboard focus on the button', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/backpropagation-animator')
  const next = page.getByRole('button', { name: 'Next' })
  await next.focus()
  for (let i = 0; i < 40; i += 1) await page.keyboard.press('Enter')
  await expect(next).toHaveAttribute('aria-disabled', 'true')
  await expect(next).toBeFocused()
})

test('Mark complete says so when the browser blocks storage', async ({ page, consoleProblems }) => {
  void consoleProblems
  await page.addInitScript(() => {
    // Block only the course's progress key; VitePress's own settings still save.
    const original = Storage.prototype.setItem
    Storage.prototype.setItem = function (key: string, value: string) {
      if (key === 'deriva:completed-lessons:v1') throw new DOMException('blocked', 'SecurityError')
      original.call(this, key, value)
    }
  })
  await open(page, '/course/theory/01-functions')
  const box = page.getByRole('checkbox', { name: /Mark complete/ })
  await box.click()
  await expect(box).not.toBeChecked()
  await expect(page.getByRole('status').filter({ hasText: 'blocking' })).toContainText('cannot be saved')
})

test('a tensor grid is one tab stop, and arrow keys move between elements', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/tensor-explorer')
  const grid = page.getByRole('group', { name: /^View elements/ })
  const cells = grid.getByRole('button')
  expect(await cells.count()).toBeGreaterThan(1)
  expect(await grid.locator('button[tabindex="0"]').count()).toBe(1)
  await cells.first().focus()
  await page.keyboard.press('ArrowRight')
  await expect(cells.nth(1)).toBeFocused()
  await expect(cells.nth(1)).toHaveAttribute('tabindex', '0')
  await page.keyboard.press('End')
  await expect(cells.last()).toBeFocused()
  await page.keyboard.press('Home')
  await expect(cells.first()).toBeFocused()
})

test('the Derivative Explorer announces what the plot shows after a change', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/derivative-explorer')
  const box = page.getByLabel('Step h', { exact: true })
  await box.fill('0.5')
  await box.press('Enter')
  const summary = page.locator('.dx-sr')
  await expect(summary).toHaveAttribute('aria-live', 'polite')
  await expect(summary).toContainText('forward estimate 2.5 with h = 0.5')
  await expect(summary).toContainText('exact derivative 2')
})
