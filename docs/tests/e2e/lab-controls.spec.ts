/**
 * The Visual Lab number controls: a slider paired with a text box. Typed
 * values are kept exactly, invalid input is rejected with a message, log
 * sliders stop at round values, and re-confirming unedited text changes
 * nothing.
 */
import type { Page } from '@playwright/test'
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

  test('a typed x far outside the domain of √x keeps the curve in view without errors', async ({ page, consoleProblems }) => {
    void consoleProblems
    await page.locator('figure select').first().selectOption('sqrt')
    for (const x of ['-50', '-100']) {
      await typeValue(page, 'Point x', x)
      await expect(page.getByLabel('Point x', { exact: true })).toHaveValue(x)
      await expect(page.locator('figure svg [d*="NaN"], figure svg [y1="NaN"], figure svg [x1="NaN"], figure svg [cy="NaN"]')).toHaveCount(0)
      await expect(page.locator('figure svg path.dx-curve')).not.toHaveCount(0)
    }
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
    await expect(page.getByRole('group', { name: /^Feature map/ })).not.toContainText(/Infinity|∞/)
  })
})

test('Gradient Explorer pins a diverged point to the plot edge and says it left the plot', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/gradient-explorer')
  const figure = page.locator('figure.lab').first()
  await typeValue(page, 'Learning rate η', '0.4')
  const step = figure.getByRole('button', { name: 'Step', exact: true })
  await step.focus()
  for (let i = 0; i < 40; i += 1) await page.keyboard.press('Enter')
  await expect(figure.getByTestId('left-plot')).toBeVisible()
  await expect(figure.getByTestId('left-plot')).toContainText('left the plot')
  await expect(figure.locator('p[aria-live]')).toContainText('left the plot')
  // The marker stays inside the plot area, so it is visible and focusable.
  const point = figure.locator('circle[role="button"]')
  await expect(point).toHaveAttribute('aria-label', /outside the plot/)
  const [cx, cy] = await point.evaluate((c) => [Number(c.getAttribute('cx')), Number(c.getAttribute('cy'))])
  expect(cx).toBeGreaterThanOrEqual(44)
  expect(cx).toBeLessThanOrEqual(600 - 12)
  expect(cy).toBeGreaterThanOrEqual(12)
  expect(cy).toBeLessThanOrEqual(430 - 32)
  // Step stops applying but keeps keyboard focus.
  await expect(step).toHaveAttribute('aria-disabled', 'true')
  await expect(step).toBeFocused()
  // Reset brings the point back inside the plot.
  await figure.getByRole('button', { name: 'Reset' }).click()
  await expect(figure.getByTestId('left-plot')).toHaveCount(0)
})

test.describe('tensor grids select on click or keyboard, never on hover', () => {
  test('the view grid', async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, '/visual-lab/tensor-explorer')
    const figure = page.locator('figure.lab').first()
    const grid = figure.getByRole('group', { name: /^View elements/ })
    const element = figure.locator('table').first().locator('tr').last()
    await grid.getByRole('button', { name: 'index [2, 1], memory 9' }).click()
    await expect(element).toContainText('element [2, 1]')
    await grid.getByRole('button', { name: 'index [0, 3], memory 3' }).hover()
    await grid.getByRole('button', { name: 'index [1, 2], memory 6' }).hover()
    await expect(element).toContainText('element [2, 1]')
    // Keyboard moves the selection.
    await grid.getByRole('button', { name: 'index [2, 1], memory 9' }).focus()
    await page.keyboard.press('ArrowRight')
    await expect(element).toContainText('element [2, 2]')
  })

  test('the broadcasting result grid', async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, '/visual-lab/tensor-explorer')
    const figure = page.locator('figure.lab').first()
    const result = figure.getByRole('group', { name: /^Result/ })
    const reads = figure.locator('p').filter({ hasText: /Result element \[/ })
    await result.getByRole('button', { name: 'index [2, 3], memory 11' }).click()
    await expect(reads).toContainText('[2, 3]')
    await result.getByRole('button', { name: 'index [0, 0], memory 0' }).hover()
    await expect(reads).toContainText('[2, 3]')
  })

  test('the slice dimension is labelled as a dimension of the base tensor', async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, '/visual-lab/tensor-explorer')
    const figure = page.locator('figure.lab').first()
    await expect(figure.getByRole('combobox', { name: 'Slice dimension of the base tensor' })).toBeVisible()
    await figure.getByRole('button', { name: 'Transpose last two dimensions' }).click()
    await expect(figure.getByTestId('slice-order')).toContainText('applied to the base tensor first')
  })
})

test.describe('Play keeps keyboard focus when it reaches the end', () => {
  const playButton = (page: import('@playwright/test').Page) => page.locator('figure.lab').first().getByRole('button', { name: /^(Play|Pause)$/ })
  async function playToEnd(page: import('@playwright/test').Page): Promise<void> {
    const play = playButton(page)
    await play.focus()
    await page.keyboard.press('Enter')
    await expect(play).toHaveText('Pause')
    await expect(play).toHaveAttribute('aria-disabled', 'true', { timeout: 20_000 })
    await expect(play).toHaveText('Play')
    await expect(play).toBeFocused()
    // A further press does nothing.
    await page.keyboard.press('Enter')
    await expect(play).toHaveText('Play')
  }
  async function pressNext(page: import('@playwright/test').Page, times: number): Promise<void> {
    const next = page.locator('figure.lab').first().getByRole('button', { name: 'Next' })
    await next.focus()
    for (let i = 0; i < times; i += 1) await page.keyboard.press('Enter')
  }

  test('CPU/GPU Execution Inspector', async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, '/visual-lab/cpu-gpu-execution-inspector')
    await pressNext(page, 3)
    await playToEnd(page)
  })

  test('Backpropagation Animator', async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, '/visual-lab/backpropagation-animator')
    await expect(page.locator('figure.lab svg').first()).toBeVisible()
    await pressNext(page, 4)
    await playToEnd(page)
  })

  test('Convolution Explorer', async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, '/visual-lab/convolution-explorer')
    await pressNext(page, 33)
    await playToEnd(page)
  })

  test('Gradient Explorer', async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, '/visual-lab/gradient-explorer')
    await typeValue(page, 'Learning rate η', '0.4')
    await playToEnd(page)
  })

  test('Neural Network Playground', async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, '/visual-lab/neural-network-playground')
    const hundred = page.getByRole('button', { name: '100 steps' })
    for (let i = 0; i < 29; i += 1) await hundred.click()
    await expect(page.locator('p').filter({ hasText: /Step \d+: loss/ })).toContainText('Step 2900:')
    await playToEnd(page)
  })
})

test('Backpropagation Animator hides playback for a snapshot with no backward steps', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/backpropagation-animator')
  const figure = page.locator('figure.lab').first()
  await expect(figure.getByRole('group', { name: 'Playback' })).toBeVisible()
  const snapshot = {
    format: 'deriva-graph-snapshot', version: 1, graph_id: 'd = (a * b) + a', stage: 'forward',
    nodes: [
      { id: 'a', op: 'input', label: 'a', inputs: [], value: 2, grad: null },
      { id: 'b', op: 'input', label: 'b', inputs: [], value: 3, grad: null },
      { id: 'n0', op: 'mul', label: '×', inputs: ['a', 'b'], value: 6, grad: null },
      { id: 'd', op: 'add', label: '+', inputs: ['n0', 'a'], value: 8, grad: null },
    ],
    steps: [], metadata: { source: 'test' },
  }
  await figure.locator('input[type=file]').setInputFiles({ name: 'forward.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(snapshot)) })
  await expect(figure).toContainText('This snapshot has no backward steps')
  await expect(figure.getByRole('group', { name: 'Playback' })).toHaveCount(0)
  await expect(figure).not.toContainText('Step 0 of 0')
  await expect(figure).not.toContainText('Press Next')
})

test('Convolution Explorer fits large values into their cells and keeps the full value', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/convolution-explorer')
  const figure = page.locator('figure.lab').first()
  for (let i = 0; i < 9; i += 1) {
    const box = figure.locator('.cx-weight').nth(i)
    await box.fill('1e6')
    await box.press('Enter')
  }
  await figure.getByRole('combobox', { name: /^Padding/ }).selectOption('2')
  const map = figure.getByRole('group', { name: /^Feature map/ })
  await expect(map.getByRole('button', { name: /: 9000000$/ }).first()).toHaveText('9e6')
  await expect(map.getByRole('button', { name: /: 9000000$/ }).first()).toHaveAttribute('title', '9000000')
  const clipped = (): Promise<(string | null)[]> =>
    figure.locator('.vg-cell').evaluateAll((cells) => cells.filter((c) => c.scrollWidth > c.clientWidth + 1).map((c) => c.textContent))
  expect(await clipped()).toEqual([])
  // Small negative values have no short form; they shrink instead of clipping, and never read as 0.
  for (const weight of ['-0.04', '-0.004']) {
    for (let i = 0; i < 9; i += 1) {
      const box = figure.locator('.cx-weight').nth(i)
      await box.fill(weight)
      await box.press('Enter')
    }
    await expect(map.getByRole('button', { name: /: -0\./ }).first()).toBeVisible()
    const falseZeros = await map.getByRole('button').evaluateAll((cells) =>
      cells.filter((c) => Number(c.getAttribute('aria-label')?.split(': ').pop()) !== 0 && c.textContent?.trim() === '0').length)
    expect(falseZeros).toBe(0)
    expect(await clipped()).toEqual([])
  }
})

test.describe('Attention Explorer matrix boxes', () => {
  test.beforeEach(async ({ page }) => {
    await open(page, '/visual-lab/attention-explorer')
  })
  const box = (page: Page, name: string, row: number, column: number) =>
    page.getByRole('textbox', { name: new RegExp(`^${name} row ${row} .*column ${column}$`) })

  // selectOption changes the example without moving focus, so the edited box is
  // still focused (and uncommitted) when its row or column disappears.
  for (const [row, column] of [[3, 3], [3, 0], [0, 3]]) {
    test(`switching to a smaller example while Q[${row}][${column}] is being edited logs no error`, async ({ page, consoleProblems }) => {
      void consoleProblems
      const example = page.getByRole('combobox', { name: 'Example' })
      await example.selectOption({ index: 1 })
      const edited = box(page, 'Q', row, column)
      await edited.fill('7')
      await expect(edited).toBeFocused()
      await example.selectOption({ index: 0 })
      await expect(page.getByRole('textbox', { name: /^Q row/ })).toHaveCount(6)
      await expect(box(page, 'Q', 0, 0)).toHaveValue('1')
      await page.locator('body').click({ position: { x: 1, y: 1 } })
      await expect(page.getByRole('alert')).toHaveCount(0)
    })
  }

  test('an invalid box keeps its text when another box is committed', async ({ page, consoleProblems }) => {
    void consoleProblems
    const bad = box(page, 'Q', 0, 0)
    await bad.fill('abc')
    await bad.press('Enter')
    await expect(bad).toHaveAttribute('aria-invalid', 'true')
    const good = box(page, 'Q', 1, 1)
    await good.fill('2')
    await good.press('Enter')
    await expect(good).toHaveValue('2')
    await expect(bad).toHaveValue('abc')
    await expect(bad).toHaveAttribute('aria-invalid', 'true')
    await expect(page.getByRole('alert')).toContainText('Enter a number in every box of Q')
    // Escape restores the last accepted value of that box only.
    await bad.press('Escape')
    await expect(bad).toHaveValue('1')
    await expect(good).toHaveValue('2')
    await expect(page.getByRole('alert')).toHaveCount(0)
  })

  test('Reset example clears an invalid box', async ({ page, consoleProblems }) => {
    void consoleProblems
    const bad = box(page, 'K', 2, 1)
    await bad.fill('1e-')
    await bad.press('Enter')
    await expect(bad).toHaveAttribute('aria-invalid', 'true')
    await page.getByRole('button', { name: 'Reset example' }).click()
    await expect(bad).toHaveValue('1')
    await expect(bad).toHaveAttribute('aria-invalid', 'false')
    await expect(page.getByRole('alert')).toHaveCount(0)
  })
})

test('Backpropagation Animator says when a contribution comes from the same node used twice', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/backpropagation-animator')
  const figure = page.locator('figure.lab').first()
  const snapshot = {
    format: 'deriva-graph-snapshot', version: 1, graph_id: 'y = x * x', stage: 'backward',
    nodes: [
      { id: 'x', op: 'input', label: 'x', inputs: [], value: 3, grad: 6 },
      { id: 'y', op: 'mul', label: '×', inputs: ['x', 'x'], value: 9, grad: 1 },
    ],
    steps: [
      { kind: 'seed', node: 'y', grad_after: 1, note: 'dy/dy = 1' },
      { kind: 'propagate', node: 'y', target: 'x', local_derivative: 3, contribution: 3, grad_after: 3 },
      { kind: 'propagate', node: 'y', target: 'x', local_derivative: 3, contribution: 3, grad_after: 6 },
    ],
    metadata: { source: 'test' },
  }
  await figure.locator('input[type=file]').setInputFiles({ name: 'square.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(snapshot)) })
  await expect(figure).toContainText('Step 0 of 3')
  const next = figure.getByRole('button', { name: 'Next' })
  for (let i = 0; i < 3; i += 1) await next.click()
  await expect(figure).toContainText('Step 3 of 3')
  await expect(figure).toContainText('the other operand of y')
  await expect(figure).not.toContainText('another path')
})

test('Backpropagation Animator still says "another path" for two different nodes', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/backpropagation-animator')
  const figure = page.locator('figure.lab').first()
  // In the first example, d = (a × b) + a, a receives from d and then from n0.
  const next = figure.getByRole('button', { name: 'Next' })
  for (let i = 0; i < 4; i += 1) await next.click()
  await expect(figure).toContainText('Step 4 of 5')
  await expect(figure).toContainText('from another path')
})

test('Tensor Explorer mentions stride 0 only when a dimension is stretched', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/tensor-explorer')
  const figure = page.locator('figure.lab').first()
  const sentence = 'A stretched dimension has stride 0'
  await expect(figure).toContainText(sentence)
  for (const [a, b] of [['6,6,6', '6,6,6'], ['3', '1,3']]) {
    await figure.getByLabel('Shape of A').fill(a)
    await figure.getByLabel('Shape of B').fill(b)
    await expect(figure.locator('p').filter({ hasText: /Result element \[/ })).toBeVisible()
    await expect(figure).not.toContainText(sentence)
  }
  await figure.getByLabel('Shape of A').fill('3')
  await figure.getByLabel('Shape of B').fill('2,3')
  await expect(figure).toContainText(sentence)
})

test('Neural Network Playground draws weights in colours distinct from the classes, with AA contrast', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/neural-network-playground')
  const figure = page.locator('figure.lab').first()
  await expect(figure.locator('line.nn-pos').first()).toBeAttached()
  await expect(figure.locator('line.nn-neg').first()).toBeAttached()
  await expect(figure).toContainText('positive weight (blue, solid)')
  await expect(figure).toContainText('negative weight (magenta, dashed)')
  const colours = await figure.evaluate((root) => {
    const style = (sel: string, prop: string) => getComputedStyle(root.querySelector(sel)!).getPropertyValue(prop)
    return {
      pos: style('line.nn-pos', 'stroke'), neg: style('line.nn-neg', 'stroke'),
      posOpacity: style('line.nn-pos', 'opacity'), negOpacity: style('line.nn-neg', 'opacity'),
      class1: style('.nn-one', 'fill'), class0: style('.nn-zero', 'fill'),
      surface: style('.lab-bg', 'fill'), legendBg: getComputedStyle(root).backgroundColor,
    }
  })
  const rgb = (c: string) => (c.match(/\d+(\.\d+)?/g) ?? []).slice(0, 3).map(Number)
  const luminance = (c: string) => {
    const [r, g, b] = rgb(c).map((v) => v / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b
  }
  const contrast = (a: string, b: string) => {
    const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x)
    return (hi + 0.05) / (lo + 0.05)
  }
  expect(new Set([colours.pos, colours.neg, colours.class1, colours.class0]).size).toBe(4)
  expect(colours.posOpacity).toBe('1')
  expect(colours.negOpacity).toBe('1')
  for (const weight of [colours.pos, colours.neg]) {
    expect(contrast(weight, colours.surface)).toBeGreaterThanOrEqual(4.5)
    expect(contrast(weight, colours.legendBg)).toBeGreaterThanOrEqual(4.5)
  }
})

test('CPU/GPU Execution Inspector legend lists every cell state and explains the row bars', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/visual-lab/cpu-gpu-execution-inspector')
  const figure = page.locator('figure.lab').first()
  const key = figure.locator('.ex-key li')
  await expect(key).toHaveCount(5)
  for (const state of ['active', 'ready', 'done', 'idle', 'empty']) {
    await expect(key.filter({ hasText: new RegExp(`^\\S*${state}:`) })).toHaveCount(1)
    await expect(figure.locator(`.ex-key .ex-s-${state}`)).toHaveCount(1)
  }
  await expect(figure).toContainText('grey for memory, teal for a thread.')
  await figure.getByRole('combobox', { name: 'Device' }).selectOption('gpu')
  await figure.getByRole('button', { name: 'Next' }).click()
  await expect(figure).toContainText('grey for host (CPU) memory, violet for device (GPU) memory, teal for a block of threads.')
  await figure.getByRole('combobox', { name: 'Operation' }).selectOption('reduction')
  await expect(figure).toContainText("violet for device (GPU) memory, teal for a block's shared memory.")
})

test('the CPU-only inspector in Part V does not mention device memory', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/course/part-5/theory/01-how-a-cpu-works')
  const figure = page.locator('figure.lab').filter({ hasText: 'This is a model, not a measurement' }).first()
  await expect(figure).toContainText('grey for memory, teal for a thread.')
  await expect(figure).not.toContainText('device (GPU) memory')
})
