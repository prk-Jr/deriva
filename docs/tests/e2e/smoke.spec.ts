/**
 * Every page in this list loads, renders its maths and instruments, logs no
 * console problems and fits a 375 px screen without horizontal scrolling.
 */
import { expect, horizontalOverflow, open, test } from './fixtures'

const PAGES = [
  '/',
  '/course/',
  '/course/progress',
  '/course/theory/02-derivatives',
  '/course/implementation/01-numerical-derivatives',
  '/course/part-3/theory/03-memory-layout-and-strides',
  '/course/part-6/theory/07-parallel-reductions',
  '/glossary/',
  '/visual-lab/',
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

for (const route of PAGES) {
  test(`page ${route} loads cleanly`, async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, route)
    await expect(page.locator('h1').first()).toBeVisible()
    expect(await horizontalOverflow(page)).toBe(0)
    // Unrendered TeX would leave raw delimiters in the text.
    expect(await page.locator('#VPContent').innerText()).not.toMatch(/\$\$|\\frac\{/)
  })
}

for (const name of INSTRUMENTS) {
  test(`instrument ${name} renders`, async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, `/visual-lab/${name}`)
    const figure = page.locator('.vp-doc figure').first()
    await expect(figure).toBeVisible()
    // Controls are hydrated and the instrument drew something substantial
    // (SVG for plots and graphs, HTML grids for the tensor and execution views).
    await expect(figure.locator('select, input').first()).toBeVisible()
    expect((await figure.boundingBox())?.height ?? 0).toBeGreaterThan(200)
    expect(await horizontalOverflow(page)).toBe(0)
  })
}

const DIAGRAMS: [route: string, name: string][] = [
  ['/course/part-3/theory/07-reductions', 'axis-reduction'],
  ['/course/part-3/theory/08-matrix-multiplication', 'matrix-product'],
  ['/course/part-3/theory/10-tensor-differentiation', 'worked-example-graph'],
]

for (const [route, name] of DIAGRAMS) {
  test(`diagram ${name} renders with an accessible name`, async ({ page, consoleProblems }) => {
    void consoleProblems
    await open(page, route)
    const diagram = page.locator(`svg[data-tensor-diagram="${name}"]`)
    await expect(diagram).toBeVisible()
    await expect(diagram).toHaveAttribute('role', 'img')
    expect(await diagram.locator('title').textContent()).toBeTruthy()
    expect((await diagram.boundingBox())?.height ?? 0).toBeGreaterThan(150)
    expect(await horizontalOverflow(page)).toBe(0)
  })
}

test('lessons show their measured size', async ({ page, consoleProblems }) => {
  void consoleProblems
  await open(page, '/course/implementation/01-numerical-derivatives')
  const details = page.getByRole('complementary', { name: 'Lesson details' })
  await expect(details).toContainText(/About [\d,]+ words · [\d,]+ lines of code in \d+ files/)
  await open(page, '/course/theory/01-functions')
  const theory = page.getByRole('complementary', { name: 'Lesson details' })
  await expect(theory).toContainText(/About [\d,]+ words/)
  // Theory lessons have no files to type.
  await expect(theory).not.toContainText('lines of code')
})

test('reading a lesson does not download the linked pages', async ({ page, consoleProblems }) => {
  void consoleProblems
  const chunks: string[] = []
  page.on('request', (request) => {
    const url = request.url()
    if (/\/assets\/.*\.md\.[\w-]+\.js$/.test(url)) chunks.push(url.replace(/.*\/assets\//, ''))
  })
  await open(page, '/course/theory/03-the-chain-rule')
  await page.mouse.wheel(0, 20000)
  await page.waitForTimeout(1000)
  // Only the lesson's own page chunk, not the lessons it links to.
  expect(chunks.filter((c) => !c.startsWith('course_theory_03-the-chain-rule'))).toEqual([])
})

test('an old single-page glossary link still reaches its term', async ({ page, consoleProblems }) => {
  void consoleProblems
  await page.goto('glossary/#absorption', { waitUntil: 'networkidle' })
  await expect(page).toHaveURL(/\/glossary\/a-c#absorption$/)
  await expect(page.locator('#absorption')).toBeVisible()
})
