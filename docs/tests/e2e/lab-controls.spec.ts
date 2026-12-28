/**
 * The Visual Lab number controls: a slider paired with a text box. Typed
 * values are kept exactly, invalid input is rejected with a message, log
 * sliders stop at round values, and re-confirming unedited text changes
 * nothing.
 */
import { expect, open, test, typeValue } from './fixtures'

test.describe('Derivative Explorer', () => {
  test.beforeEach(async ({ page }) => {
    await open(page, '/visual-lab/derivative-explorer')
  })

  test('starts at h = 0.3 and accepts exact typed steps', async ({ page, consoleProblems }) => {
    void consoleProblems
    const h = page.getByLabel('Step h', { exact: true })
    await expect(h).toHaveValue('0.3')
    for (const value of ['0.05', '1e-8', '3.14159']) {
      await typeValue(page, 'Step h', value)
      await expect(h).toHaveValue(value)
      await expect(h).toHaveAttribute('aria-invalid', 'false')
    }
    // The table now uses h = 3.14159: forward secant slope of x² at x = 1 is 2 + h.
    await expect(page.locator('table').first()).toContainText('5.14159')
  })

  for (const [input, message] of [
    ['0', 'greater than 0'],
    ['-1', 'greater than 0'],
    ['', 'Enter a number'],
    ['1e-', 'Enter a number'],
    ['2000', 'at most 1000'],
  ]) {
    test(`rejects h = "${input}" with a message`, async ({ page, consoleProblems }) => {
      void consoleProblems
      await typeValue(page, 'Step h', input)
      const h = page.getByLabel('Step h', { exact: true })
      await expect(h).toHaveAttribute('aria-invalid', 'true')
      await expect(page.getByRole('alert')).toContainText(message)
      // Escape restores the last accepted value.
      await h.press('Escape')
      await expect(h).toHaveValue('0.3')
      await expect(page.getByRole('alert')).toHaveCount(0)
    })
  }

  test('log slider stops at round values', async ({ page, consoleProblems }) => {
    void consoleProblems
    const slider = page.getByLabel('Step h slider')
    await slider.focus()
    await page.keyboard.press('End')
    await expect(page.getByLabel('Step h', { exact: true })).toHaveValue('1')
    await page.keyboard.press('ArrowLeft')
    await expect(page.getByLabel('Step h', { exact: true })).toHaveValue('0.9')
    await page.keyboard.press('Home')
    await expect(page.getByLabel('Step h', { exact: true })).toHaveValue('1e-12')
  })

  test('dragging x back to the middle lands on exactly 0', async ({ page, consoleProblems }) => {
    void consoleProblems
    const slider = page.getByLabel('Point x slider')
    await slider.focus()
    await page.keyboard.press('Home')
    for (let i = 0; i < 300; i += 1) await page.keyboard.press('ArrowRight')
    await expect(page.getByLabel('Point x', { exact: true })).toHaveValue('0')
  })

  test('typed x beyond the slider widens the plot without drawing errors', async ({ page, consoleProblems }) => {
    void consoleProblems
    await typeValue(page, 'Point x', '7')
    await expect(page.getByLabel('Point x', { exact: true })).toHaveValue('7')
    await expect(page.locator('svg path[d*="NaN"]')).toHaveCount(0)
    await typeValue(page, 'Point x', '500')
    await expect(page.getByRole('alert')).toContainText('at most 100')
  })

  test('Enter and blur on unedited text keep a long typed value', async ({ page, consoleProblems }) => {
    void consoleProblems
    const h = page.getByLabel('Step h', { exact: true })
    await typeValue(page, 'Step h', '0.12345')
    await h.press('Enter')
    await page.locator('h1').first().click()
    await expect(h).toHaveValue('0.12345')
  })
})

test('Gradient Explorer keeps a dragged point when its box is confirmed', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/gradient-explorer')
  const point = page.locator('svg circle[tabindex="0"]').first()
  await point.scrollIntoViewIfNeeded()
  const box = await point.boundingBox()
  if (!box) throw new Error('draggable point has no bounding box')
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
  await page.mouse.down()
  await page.mouse.move(box.x + 47, box.y + 31, { steps: 5 })
  await page.mouse.up()
  const startX = page.getByLabel('Start x', { exact: true })
  const dragged = await startX.inputValue()
  expect(dragged).not.toBe('-2.5')
  await startX.press('Enter')
  await page.locator('h1').first().click()
  await expect(startX).toHaveValue(dragged)
  // Typed coordinates are kept exactly, not rounded like drags.
  await typeValue(page, 'Start x', '1.23456')
  await expect(startX).toHaveValue('1.23456')
  await typeValue(page, 'Start x', '99')
  await expect(page.getByRole('alert')).toContainText('at most 3')
})

test('Neural Network Playground does not restart training on unedited Enter or blur', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/neural-network-playground')
  const rate = page.getByLabel('Learning rate', { exact: true })
  await expect(rate).toHaveValue('0.5')
  await typeValue(page, 'Learning rate', '0.12345')
  await page.getByRole('button', { name: '100 steps' }).click()
  const status = page.locator('p').filter({ hasText: /Step \d+: loss/ })
  await expect(status).toContainText('Step 100:')
  await rate.press('Enter')
  await page.locator('h1').first().click()
  await expect(status).toContainText('Step 100:')
  // Changing the rate does restart training.
  await typeValue(page, 'Learning rate', '0.2')
  await expect(status).toContainText('Step 0:')
})

test.describe('Convolution Explorer', () => {
  test('grids are one tab stop; arrows select outputs; pixels toggle on Enter only', async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, '/visual-lab/convolution-explorer')
    const map = page.getByRole('group', { name: /^Feature map/ })
    const input = page.getByRole('group', { name: /^Input pixel/ })
    expect(await map.locator('button[tabindex="0"]').count()).toBe(1)
    expect(await input.locator('button[tabindex="0"]').count()).toBe(1)
    // The lesson's edge: output (0, 2) is 3, and Next steps along the row.
    await map.getByRole('button', { name: 'Feature map row 0, column 1: 0' }).focus()
    await page.keyboard.press('ArrowRight')
    await expect(map.getByRole('button', { name: 'Feature map row 0, column 2: 3' })).toBeFocused()
    await expect(page.locator('.lab-panel').first()).toContainText('sum = 3')
    await page.getByRole('button', { name: 'Next' }).click()
    await expect(map.getByRole('button', { name: /row 0, column 3: 3/ })).toHaveAttribute('aria-current', 'true')
    // Focusing a pixel changes nothing; Enter switches it and the sum follows.
    const pixel = input.getByRole('button', { name: 'Input pixel row 0, column 5: 1' })
    await pixel.focus()
    await expect(pixel).toHaveAttribute('aria-pressed', 'true')
    await page.keyboard.press('Enter')
    await expect(input.getByRole('button', { name: 'Input pixel row 0, column 5: 0' })).toHaveAttribute('aria-pressed', 'false')
    await expect(page.locator('.lab-panel').first()).toContainText('sum = 2')
    await expect(page.getByRole('combobox', { name: /^Image/ })).toHaveValue('Edited by hand')
  })

  test('a typed weight is used; invalid or huge weights are rejected', async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, '/visual-lab/convolution-explorer')
    await page.getByRole('button', { name: 'Feature map row 0, column 2: 3' }).click()
    const box = page.getByLabel('Filter weight row 0, column 2')
    await box.fill('2')
    await box.press('Enter')
    await expect(page.locator('.lab-panel').first()).toContainText('sum = 4')
    await box.fill('two')
    await box.press('Enter')
    await expect(page.getByRole('alert')).toContainText('enter a number')
    await expect(box).toHaveAttribute('aria-invalid', 'true')
    // 1e308 would overflow a sum to Infinity: it is refused and the old weight stays.
    await box.fill('1e308')
    await box.press('Enter')
    await expect(page.getByRole('alert')).toContainText('between -1e6 and 1e6')
    await expect(page.locator('.lab-panel').first()).toContainText('sum = 4')
    // The map's values stay finite (the error message itself mentions Infinity).
    await expect(page.getByRole('group', { name: /^Feature map/ })).not.toContainText('Infinity')
  })
})
