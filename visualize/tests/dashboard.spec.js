import { test, expect } from '@playwright/test';

test('receives spectra, shows a source, pauses and clears history', async ({ page }) => {
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/');
  await expect(page.getByRole('status')).toHaveText('受信中');
  await expect(page.getByTestId('azimuth')).toHaveText('90.0°');
  await expect(page.locator('tbody')).toContainText('62.0 dB');
  await expect(page.getByText('CH 08', { exact: true })).toBeVisible();
  await expect(page.getByTestId('enhanced-source')).toHaveCount(1);
  await expect(page.getByTestId('enhanced-rms')).toHaveText('-22.2');
  await page.getByRole('button', { name: '表示を一時停止' }).click();
  const clock = await page.locator('.capture-clock strong').innerText();
  const sampleEnd = await page.locator('.enhanced-waveform canvas').getAttribute('data-sample-end');
  await page.waitForTimeout(400);
  expect(await page.locator('.capture-clock strong').innerText()).toBe(clock);
  await expect(page.locator('.enhanced-waveform canvas')).toHaveAttribute('data-sample-end', sampleEnd);
  await page.getByRole('button', { name: '履歴をクリア' }).click();
  await expect(page.getByText('0 / 180 窓', { exact: true })).toBeVisible();
  await expect(page.locator('.enhanced-waveform canvas')).toHaveAttribute('data-packets', '0');
  await page.getByRole('button', { name: '表示を再開' }).click();
  await expect(page.locator('.capture-clock strong')).not.toHaveText(clock);
  await expect(page.locator('.enhanced-waveform canvas')).not.toHaveAttribute('data-sample-end', sampleEnd);
  await page.getByRole('button', { name: '再接続', exact: true }).click();
  await expect(page.getByTestId('azimuth')).toHaveText('90.0°');
  expect(errors).toEqual([]);
});

test('mobile dashboard fits the viewport and renders the live spectrum', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  await expect(page.getByTestId('azimuth')).toHaveText('90.0°');
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await expect(page.getByRole('img', { name: '方向別MUSICスペクトル' })).toBeVisible();
  await expect(page.getByRole('heading', { name: '方位スペクトルの履歴' })).toBeVisible();
  await expect(page.getByTestId('enhanced-source')).toHaveCount(1);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test('reports audio device errors to the viewer', async ({ page }) => {
  await page.route('**/api/events', (route) => route.fulfill({
    contentType: 'text/event-stream',
    body: 'event: status\ndata: {"state":"error","error":"ALSA input device unavailable"}\n\n',
  }));
  await page.goto('/');
  await expect(page.getByRole('alert')).toContainText('ALSA input device unavailable');
});

test('displays both source directions, spectrum peaks and table rows', async ({ page }) => {
  await page.goto('/');
  await page.getByLabel('配信サーバー').fill('http://127.0.0.1:18002/two');
  await page.getByRole('button', { name: '再接続', exact: true }).click();
  await expect(page.locator('tbody tr')).toHaveCount(2);
  await expect(page.locator('.stat').nth(1).locator('strong')).toContainText('2');
  await expect(page.getByText('想定音源数 2', { exact: true })).toBeVisible();
  await expect(page.locator('tbody tr td:nth-child(2)')).toHaveText(['90.0°', '0°']);
  await expect(page.locator('.source-guide')).toHaveCount(2);
  await expect(page.locator('.direction-wrap line[stroke-width="2"]')).toHaveCount(2);
  await expect(page.getByTestId('enhanced-source')).toHaveCount(2);
  await expect(page.getByTestId('enhanced-rms')).toHaveText(['-30.1', '-22.2']);
  for (const waveform of await page.locator('.enhanced-waveform canvas').all()) {
    await waveform.scrollIntoViewIfNeeded();
    await expect(waveform).not.toHaveAttribute('data-packets', '0');
    await expect.poll(() => waveform.evaluate((canvas) => {
      const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
      let count = 0;
      for (let i = 0; i < pixels.length; i += 4) if (pixels[i] > 45 && pixels[i + 1] > 140
        && pixels[i + 2] > 120 && pixels[i + 1] > pixels[i] * 1.4) count++;
      return count;
    })).toBeGreaterThan(40);
  }
});

test('removes the enhanced signal when its localized direction disappears', async ({ page }) => {
  await page.goto('/');
  await page.getByLabel('配信サーバー').fill('http://127.0.0.1:18002/switch');
  await page.getByRole('button', { name: '再接続', exact: true }).click();
  await expect(page.getByTestId('enhanced-source')).toHaveCount(2);
  await expect(page.getByTestId('enhanced-source')).toHaveCount(1);
  await expect(page.getByTestId('enhanced-source')).toHaveAttribute('data-direction-id', '18');
});
