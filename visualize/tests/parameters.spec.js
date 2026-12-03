import { test, expect } from '@playwright/test';

const api = prefix => `http://127.0.0.1:18002/${prefix}`;
const input = (page, key) => page.getByRole('spinbutton', { name: key, exact: true });

async function connect(page, prefix) {
  await page.goto('/');
  await page.getByLabel('配信サーバー').fill(api(prefix));
  await page.getByRole('button', { name: '再接続', exact: true }).click();
  await expect(input(page, 'thresh')).toHaveValue('33');
  await expect(page.getByTestId('azimuth')).toHaveText('90.0°');
}

async function settings(page, prefix) {
  return (await page.request.get(`${api(prefix)}/api/config`)).json();
}

test('automatically applies all six parameters and updates results without reconnecting', async ({ page }) => {
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  await connect(page, 'settings-all');
  const before = await page.locator('.capture-clock strong').innerText();
  for (const [key, value] of Object.entries({ 'min-freq': '1000', 'max-freq': '6000',
    'music-src-num': '2', thresh: '200', max_diff_deg: '7.5', min_interval_seconds: '.25' })) {
    await input(page, key).fill(value);
  }
  await expect(page.locator('.parameter-status')).toHaveText('反映済み');
  await expect(page.getByTestId('azimuth')).toHaveText('—');
  await expect(page.locator('tbody')).toContainText('閾値を超えた音源はありません');
  await expect(page.getByText('想定音源数 2', { exact: true })).toBeVisible();
  await expect(page.locator('.app-footer')).toContainText('1000–6000 Hz');
  const config = await settings(page, 'settings-all');
  expect(config.parameters).toEqual({ min_freq: 1000, max_freq: 6000, music_src_num: 2,
    thresh: 200, max_diff_deg: 7.5, min_interval_seconds: .25 });
  await expect(page.locator('.capture-clock strong')).not.toHaveText(before);
  await expect(page.getByRole('status')).toHaveText('受信中');
  await input(page, 'thresh').fill('20');
  await expect(page.locator('tbody tr')).toHaveCount(2);
  expect(errors).toEqual([]);
});

test('rejects invalid edits locally and sends the corrected frequency pair atomically', async ({ page }) => {
  await connect(page, 'settings-invalid');
  const requests = [];
  page.on('request', request => { if (request.method() === 'PATCH') requests.push(request.postDataJSON()); });
  await input(page, 'max-freq').fill('200');
  await expect(page.getByRole('alert')).toContainText('周波数は');
  expect(requests).toEqual([]);
  expect((await settings(page, 'settings-invalid')).config_revision).toBe(0);
  await input(page, 'min-freq').fill('100');
  await expect(page.locator('.parameter-status')).toHaveText('反映済み');
  expect(requests).toEqual([{ min_freq: 100, max_freq: 200 }]);
  await expect(page.getByRole('alert')).toHaveCount(0);
});

test('serializes rapid edits and keeps newer input while an earlier request finishes', async ({ page }) => {
  await connect(page, 'settings-race');
  const patches = [];
  await page.route('**/settings-race/api/config', async route => {
    if (route.request().method() !== 'PATCH') { await route.continue(); return; }
    patches.push(route.request().postDataJSON());
    if (patches.length === 1) await new Promise(resolve => setTimeout(resolve, 400));
    const response = await route.fetch();
    await route.fulfill({ response });
  });
  const sending = page.waitForRequest(request => request.method() === 'PATCH');
  await input(page, 'thresh').fill('40'); await sending;
  await input(page, 'thresh').fill('45');
  await input(page, 'max_diff_deg').fill('12');
  await expect(input(page, 'thresh')).toHaveValue('45');
  await expect(page.locator('.parameter-status')).toHaveText('反映済み');
  expect((await settings(page, 'settings-race')).parameters.thresh).toBe(45);
  expect((await settings(page, 'settings-race')).parameters.max_diff_deg).toBe(12);
  expect(patches).toEqual([{ thresh: 40 }, { thresh: 45, max_diff_deg: 12 }]);
});

test('synchronizes settings and results across two connected browsers', async ({ page, context }) => {
  const peer = await context.newPage();
  await connect(page, 'settings-shared');
  await connect(peer, 'settings-shared');
  await input(page, 'thresh').fill('200');
  await expect(input(peer, 'thresh')).toHaveValue('200');
  await expect(peer.getByTestId('azimuth')).toHaveText('—');
  await input(peer, 'thresh').fill('20');
  await expect(input(page, 'thresh')).toHaveValue('20');
  await expect(page.getByTestId('azimuth')).toHaveText('90.0°');
  await peer.close();
});

test('reports a rejected request and recovers on the next edit', async ({ page }) => {
  await connect(page, 'settings-error');
  let reject = true;
  await page.route('**/settings-error/api/config', async route => {
    if (route.request().method() === 'PATCH' && reject) {
      reject = false;
      await route.fulfill({ status: 400, contentType: 'application/json', body: JSON.stringify({ error: 'Test parameter rejected' }) });
    } else await route.continue();
  });
  await input(page, 'thresh').fill('40');
  await expect(page.getByRole('alert')).toContainText('Test parameter rejected');
  expect((await settings(page, 'settings-error')).parameters.thresh).toBe(33);
  await input(page, 'thresh').fill('41');
  await expect(page.locator('.parameter-status')).toHaveText('反映済み');
  await expect(page.getByRole('alert')).toHaveCount(0);
  expect((await settings(page, 'settings-error')).parameters.thresh).toBe(41);
});

test('recovers config from HTTP when a changed SSE config event is missing', async ({ page }) => {
  await connect(page, 'settings-resync');
  let reads = 0;
  page.on('request', request => { if (request.method() === 'GET' && request.url().endsWith('/settings-resync/api/config')) reads++; });
  await page.request.patch(`${api('settings-resync')}/api/config`, { data: { thresh: 200 } });
  await expect(input(page, 'thresh')).toHaveValue('200');
  await expect(page.getByTestId('azimuth')).toHaveText('—');
  expect(reads).toBeGreaterThan(0);
});

test('mobile settings fit the viewport and remain editable', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await connect(page, 'settings-mobile');
  await input(page, 'min_interval_seconds').fill('2');
  await expect(page.locator('.parameter-status')).toHaveText('反映済み');
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});
