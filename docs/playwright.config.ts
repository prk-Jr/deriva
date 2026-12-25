/**
 * Browser (end-to-end) tests for the built course site.
 *
 * They run against the static build, served by `vitepress preview`, at phone
 * width in light and dark mode. Build first, with the same DOCS_BASE:
 *
 *     npm run build && npm run test:e2e
 *     DOCS_BASE=/deriva/ npm run build && DOCS_BASE=/deriva/ npm run test:e2e
 */
import { defineConfig, devices } from '@playwright/test'

// E2E_PORT lets several checkouts run the suite at once without sharing a server.
const PORT = Number(process.env.E2E_PORT ?? 4173)
const base = process.env.DOCS_BASE ?? '/'
const CI = !!process.env.CI

export default defineConfig({
  testDir: './tests/e2e',
  fullyParallel: true,
  forbidOnly: CI,
  // One retry in CI absorbs a slow first navigation; the trace of a retried
  // test is kept, so a flaky test stays visible in the report.
  retries: CI ? 1 : 0,
  reporter: CI ? [['github'], ['list']] : 'list',
  use: {
    baseURL: `http://localhost:${PORT}${base}`,
    trace: 'on-first-retry',
  },
  projects: [
    { name: 'phone-light', use: { ...devices['Desktop Chrome'], viewport: { width: 375, height: 900 }, colorScheme: 'light' } },
    { name: 'phone-dark', use: { ...devices['Desktop Chrome'], viewport: { width: 375, height: 900 }, colorScheme: 'dark' } },
  ],
  webServer: {
    command: `npx vitepress preview --port ${PORT}`,
    url: `http://localhost:${PORT}${base}`,
    reuseExistingServer: !CI,
    timeout: 60_000,
  },
})
