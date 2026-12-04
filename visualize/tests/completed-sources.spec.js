import { test, expect } from '@playwright/test';

async function connect(page, prefix) {
  await page.goto('/');
  await page.getByLabel('配信サーバー').fill(`http://127.0.0.1:18002/${prefix}`);
  await page.getByRole('button', { name: '再接続', exact: true }).click();
  await expect(page.getByTestId('enhanced-source')).toHaveCount(2);
}

const completed = page => page.getByTestId('retired-transcript');

async function expectStatistics(page) {
  await expect(page.getByText('検知完了した音源', { exact: true })).toBeVisible();
  await expect(completed(page)).toHaveCount(1);
  await expect(completed(page)).toContainText('音源 0');
  await expect(completed(page).getByTestId('completed-power')).toHaveText('57.0 dB');
  await expect(completed(page).getByTestId('completed-start')).toContainText('175.0°');
  await expect(completed(page).getByTestId('completed-end')).toContainText('-175.0°');
  await expect(completed(page).getByTestId('completed-mean')).toContainText('180.0°');
  await expect(completed(page)).toContainText('検出 20 窓');
}

test('shows complete statistics even when transcription was never enabled', async ({ page }) => {
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await connect(page, 'completed-without-asr');
  await expectStatistics(page);
  await expect(completed(page)).toContainText('書き起こしなし');
  await expect(page.getByText('終了した音源の書き起こし', { exact: true })).toHaveCount(0);
  await expect(page.getByTestId('enhanced-source')).toHaveCount(1);
  expect(errors).toEqual([]);
});

test('keeps source statistics while late final text replaces the partial transcript', async ({ page }) => {
  await connect(page, 'completed-late');
  await page.getByRole('checkbox', { name: '音源ID 0 のテキスト化' }).check();
  await expectStatistics(page);
  await expect(completed(page).locator('.transcript-partial')).not.toHaveCount(0);
  await expect(completed(page).locator('.transcript-final').first()).toContainText('Apples and oranges.');
  await expect(completed(page).getByTestId('completed-power')).toHaveText('57.0 dB');
  await expect(completed(page).locator('.transcript-partial')).toHaveCount(0);
});

test('restores server statistics after reconnect without restarting the aggregation', async ({ page }) => {
  await connect(page, 'completed-reconnect');
  await expectStatistics(page);
  await page.getByRole('button', { name: '再接続', exact: true }).click();
  await expectStatistics(page);
});

test('recovers a missing history event through the frame revision', async ({ page }) => {
  await connect(page, 'completed-resync');
  const requests = [];
  page.on('request', request => { if (request.url().endsWith('/api/source-history')) requests.push(request.url()); });
  await expectStatistics(page);
  expect(requests.length).toBeGreaterThan(0);
});

test('continues completing source summaries while the visualization is paused', async ({ page }) => {
  await connect(page, 'completed-paused');
  await page.getByRole('button', { name: '表示を一時停止' }).click();
  await expectStatistics(page);
  await expect(completed(page)).toContainText('書き起こしなし');
});

test('fits directions, power and transcript on mobile', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await connect(page, 'completed-mobile');
  await expectStatistics(page);
  await completed(page).scrollIntoViewIfNeeded();
  await completed(page).screenshot({ path: test.info().outputPath('completed-mobile.png') });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});
