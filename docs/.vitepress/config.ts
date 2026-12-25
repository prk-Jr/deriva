import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { defineConfig } from 'vitepress'

import { buildSidebar } from './sidebar'
import { pageSize } from './theme/lib/page-size.ts'

const base = (process.env.DOCS_BASE || '/').replace(/([^/])$/, '$1/')

export default defineConfig({
  base,
  // Playwright writes Markdown failure reports here; they are not pages.
  srcExclude: ['test-results/**', 'playwright-report/**', 'tests/**'],
  title: 'Deriva',
  description:
    'Understand, visualize, implement and experiment: a deep-learning engine built from first principles in Rust.',
  lang: 'en-US',
  cleanUrls: true,
  lastUpdated: false,
  // Fail the build on links to pages that do not exist.
  ignoreDeadLinks: false,

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: `${base}logo.svg` }],
    ['meta', { name: 'theme-color', content: '#1f6f78' }],
  ],

  // Don't download every linked page's chunk while reading: on a phone one
  // lesson prefetched about 0.5 MB of neighbouring pages (their MathJax SVG).
  // Clicking a link now loads that page on demand.
  router: { prefetchLinks: false },

  markdown: {
    math: true,
    lineNumbers: false,
    // Higher-contrast code colours than the defaults: every token meets
    // WCAG AA (4.5:1) against the code background in both modes.
    theme: { light: 'github-light-high-contrast', dark: 'github-dark-default' },
  },

  // Lessons show their measured size (words, lines of code to type).
  transformPageData(pageData, { siteConfig }) {
    if (!pageData.frontmatter.track) return
    const source = readFileSync(resolve(siteConfig.srcDir, pageData.relativePath), 'utf8')
    pageData.frontmatter.size = pageSize(source)
  },

  themeConfig: {
    // The default theme's VPImage applies withBase to this path.
    logo: { src: '/logo.svg', alt: '' },
    nav: [
      {
        text: 'Learning Journey',
        activeMatch: '^/course/(how-to-use|roadmap|progress)?$',
        items: [
          { text: 'Start Here', link: '/course/' },
          { text: 'How to Use This Course', link: '/course/how-to-use' },
          { text: 'Complete Roadmap', link: '/course/roadmap' },
          { text: 'Learning Progress', link: '/course/progress' },
        ],
      },
      { text: 'Theory', link: '/course/theory/01-functions', activeMatch: '/course/theory/' },
      {
        text: 'Implementation',
        link: '/course/implementation/01-numerical-derivatives',
        activeMatch: '/course/implementation/',
      },
      { text: 'Practice', link: '/course/practice/foundations-exercises', activeMatch: '/course/practice/' },
      { text: 'Visual Lab', link: '/visual-lab/', activeMatch: '/visual-lab/' },
      { text: 'Workshop', link: '/architecture/', activeMatch: '/(workshop|architecture)/' },
      {
        text: 'Reference',
        activeMatch: '/(glossary|reference|research-notes)/',
        items: [
          {
            text: 'Reference Library',
            items: [
              { text: 'Glossary', link: '/glossary/' },
              { text: 'Mathematical Notation', link: '/reference/notation' },
              { text: 'Rust Concepts', link: '/reference/rust-concepts' },
              { text: 'Algorithms & Data Structures', link: '/reference/algorithms' },
              { text: 'Technology Decisions', link: '/reference/technology-decisions' },
              { text: 'Bibliography', link: '/reference/bibliography' },
            ],
          },
          {
            text: 'Research Journal',
            items: [
              { text: 'Research Questions', link: '/research-notes/questions' },
              { text: 'Experiments', link: '/research-notes/' },
              { text: 'Observations & Findings', link: '/research-notes/findings' },
              { text: 'Future Investigations', link: '/research-notes/future' },
            ],
          },
        ],
      },
    ],

    // One sidebar for every page: the complete curriculum, generated from
    // curriculum.ts so it always matches the Complete Roadmap page.
    sidebar: buildSidebar(),

    outline: { level: [2, 3], label: 'On this page' },
    docFooter: { prev: 'Previous', next: 'Next' },
    search: { provider: 'local' },
    footer: {
      message: 'Deriva · All eight parts available',
      copyright: 'Educational and research project',
    },
  },
})
