import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  testIgnore: '**/unit/**',
  timeout: 20000,
  fullyParallel: false,
  use: { baseURL: 'http://127.0.0.1:15173', headless: true, screenshot: 'only-on-failure' },
  webServer: [
    { command: 'node tests/fixture-server.mjs', port: 18002, reuseExistingServer: false },
    { command: 'npm run dev -- --port 15173', url: 'http://127.0.0.1:15173',
      env: { MICARRAYX_API_TARGET: 'http://127.0.0.1:18002' }, reuseExistingServer: false },
  ],
});
