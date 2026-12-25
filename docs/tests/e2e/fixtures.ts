import { test as base, expect, type Page } from '@playwright/test'

/**
 * A `page` that records console errors, console warnings and uncaught
 * exceptions; every test fails if any were recorded.
 */
export const test = base.extend<{ consoleProblems: string[] }>({
  consoleProblems: async ({ page }, use) => {
    const problems: string[] = []
    page.on('console', (message) => {
      if (message.type() === 'error' || message.type() === 'warning') problems.push(`${message.type()}: ${message.text()}`)
    })
    page.on('pageerror', (error) => problems.push(`pageerror: ${error.message}`))
    await use(problems)
    expect(problems, 'console errors, warnings or uncaught exceptions').toEqual([])
  },
})

export { expect }

/** Opens a route relative to the site base and waits for hydration. */
export async function open(page: Page, route: string): Promise<void> {
  const response = await page.goto(route.replace(/^\//, ''), { waitUntil: 'networkidle' })
  expect(response?.status(), `HTTP status of ${route}`).toBe(200)
}

/** Width of horizontal page overflow in CSS pixels (0 means none). */
export function horizontalOverflow(page: Page): Promise<number> {
  return page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
}

/** Types a value into a NumberControl's box and presses Enter. */
export async function typeValue(page: Page, label: string, text: string): Promise<void> {
  const box = page.getByLabel(label, { exact: true })
  await box.fill(text)
  await box.press('Enter')
}
