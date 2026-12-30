/**
 * Instruments embedded in the lessons that teach them render, work, and
 * reveal nothing the lesson has not reached yet.
 */
import { expect, horizontalOverflow, open, test } from './fixtures'

const EMBEDS: [route: string, figureText: RegExp][] = [
  ['/course/theory/05-gradients', /learning rate/i],
  ['/course/part-3/theory/03-memory-layout-and-strides', /Shape, strides and memory/],
  ['/course/part-3/theory/05-broadcasting', /Broadcasting/],
  ['/course/part-4/theory/01-what-is-a-neuron', /hidden units/i],
  ['/course/part-5/theory/01-how-a-cpu-works', /elements/i],
  ['/course/part-6/theory/03-threads-and-thread-blocks', /Device/],
  ['/course/part-9/theory/02-convolution', /Feature map/],
  ['/course/part-10/theory/04-softmax-stability-and-masking', /Attention, step by step/],
]

for (const [route, text] of EMBEDS) {
  test(`${route} embeds its instrument`, async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, route)
    const figure = page.locator('.vp-doc figure.lab').filter({ hasText: text }).first()
    await expect(figure).toBeVisible()
    await expect(figure.locator('select, input, button').first()).toBeEnabled()
    expect(await horizontalOverflow(page)).toBe(0)
  })
}

test('the strides lesson shows views but not broadcasting yet', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/course/part-3/theory/03-memory-layout-and-strides')
  const figure = page.locator('.vp-doc figure.lab').first()
  await expect(figure).toContainText('Shape, strides and memory')
  await expect(figure).not.toContainText('Broadcasting')
})

test('Part V offers CPU threads only; Part VI adds GPU blocks', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/course/part-5/theory/01-how-a-cpu-works')
  const partV = page.locator('.vp-doc figure.lab').first()
  await expect(partV.getByText('Device', { exact: true })).toHaveCount(0)
  await expect(partV).not.toContainText('GPU blocks')
  await open(page, '/course/part-6/theory/03-threads-and-thread-blocks')
  const partVI = page.locator('.vp-doc figure.lab').first()
  await expect(partVI.getByRole('combobox').first()).toContainText('GPU blocks')
})

test('the convolution lesson leaves the selection matrix and pooling for later', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/course/part-9/theory/02-convolution')
  const figure = page.locator('.vp-doc figure.lab').first()
  await expect(figure).toContainText('Feature map')
  await expect(figure).not.toContainText('selection-matrix')
  await expect(figure).not.toContainText('Average pooling')
})

test('the masking lesson shows attention without the sampling temperature', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/course/part-10/theory/04-softmax-stability-and-masking')
  const figure = page.locator('.vp-doc figure.lab').filter({ hasText: /Attention, step by step/ }).first()
  await figure.getByRole('button', { name: 'Show all steps' }).click()
  await expect(figure).toContainText('Attention weights A')
  await expect(figure).not.toContainText('Temperature')
})

test('the computational graphs lesson offers stage A only; the lab page offers all three', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/course/part-2/theory/03-computational-graphs')
  const lesson = page.locator('.vp-doc figure.lab').first()
  const stages = lesson.getByRole('group', { name: 'Stage' }).getByRole('button')
  await expect(stages).toHaveText(['A: Forward values'])
  await expect(lesson).not.toContainText('Gradient fields')
  await open(page, '/visual-lab/computational-graph-inspector')
  await expect(page.locator('.vp-doc figure.lab').first().getByRole('group', { name: 'Stage' }).getByRole('button'))
    .toHaveText(['A: Forward values', 'B: Gradient fields', 'C: Seed the output'])
})

test('the neuron lesson shows the untrained network without training or loss', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/course/part-4/theory/01-what-is-a-neuron')
  const lesson = page.locator('.vp-doc figure.lab').filter({ hasText: /hidden units/i }).first()
  await expect(lesson).toContainText('untrained')
  await expect(lesson.getByRole('button', { name: /^(Play|Step|100 steps)$/ })).toHaveCount(0)
  await expect(lesson.getByLabel('Learning rate', { exact: true })).toHaveCount(0)
  await expect(lesson).not.toContainText('Loss')
  await expect(lesson).not.toContainText('cross-entropy')
  await open(page, '/visual-lab/neural-network-playground')
  const full = page.locator('.vp-doc figure.lab').first()
  await expect(full.getByRole('button', { name: 'Play' })).toBeVisible()
  await expect(full).toContainText('Loss')
})
