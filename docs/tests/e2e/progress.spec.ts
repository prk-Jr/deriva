/**
 * "Mark complete" stores progress in this browser only (decision 0013): it
 * survives a reload and appears on the Learning Progress page.
 */
import { expect, open, test } from './fixtures'

const LESSON = '/course/theory/01-functions'
const KEY = 'deriva:completed-lessons:v1'

test('marking a lesson complete persists across reloads', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, LESSON)
  const checkbox = page.getByRole('checkbox', { name: /Mark complete/ })
  await expect(checkbox).toBeEnabled()
  await expect(checkbox).not.toBeChecked()
  await checkbox.check()

  const stored = await page.evaluate((key) => localStorage.getItem(key), KEY)
  expect(stored).toContain(LESSON)

  await page.reload({ waitUntil: 'networkidle' })
  await expect(page.getByRole('checkbox', { name: /Mark complete/ })).toBeChecked()

  await checkbox.uncheck()
  await page.reload({ waitUntil: 'networkidle' })
  await expect(page.getByRole('checkbox', { name: /Mark complete/ })).not.toBeChecked()
})
