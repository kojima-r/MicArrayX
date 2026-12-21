import { test, expect } from '@playwright/test';

async function connect(page, prefix) {
  await page.goto('/');
  await page.getByLabel('配信サーバー').fill(`http://127.0.0.1:18002/${prefix}`);
  await page.getByRole('button', { name: '再接続', exact: true }).click();
  await expect(page.getByTestId('enhanced-source')).toHaveCount(2);
}
const card = (page, id) => page.locator(`[data-testid="enhanced-source"][data-source-id="${id}"]`);
const toggle = (page, id) => page.getByRole('checkbox', { name: `音源ID ${id} のテキスト化` });

test('transcribes only enabled sources, displays partial/final text and stops each independently', async ({ page }) => {
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await connect(page, 'transcribe-two');
  await expect(toggle(page, 0)).not.toBeChecked();
  await expect(toggle(page, 1)).not.toBeChecked();
  await toggle(page, 0).check();
  await expect(card(page, 0).locator('.transcript-partial')).toContainText('Apples');
  await expect(card(page, 1).getByTestId('transcript-text')).toContainText('無効');
  await toggle(page, 1).check();
  await expect(card(page, 0).locator('.transcript-final').first()).toContainText('Apples and oranges.');
  await expect(card(page, 1).locator('.transcript-final').first()).toContainText('The train will arrive.');
  await expect(card(page, 0)).not.toContainText('The train');
  await toggle(page, 0).uncheck();
  await expect(card(page, 0)).toContainText('書き起こし停止');
  await expect(toggle(page, 1)).toBeChecked();
  await expect(card(page, 0).getByTestId('transcript-text')).toContainText('Apples');
  expect(errors).toEqual([]);
});

test('preserves transcription through motion, pauses only visualization, and resyncs on reconnect', async ({ page }) => {
  await connect(page, 'transcribe-moving');
  await toggle(page, 0).check();
  await expect(card(page, 0).locator('.transcript-final').first()).toContainText('Apples and oranges.');
  await expect(card(page, 0)).toHaveAttribute('data-direction-id', '19');
  await page.getByRole('button', { name: '表示を一時停止' }).click();
  await expect(card(page, 0).locator('.transcript-final')).toHaveCount(2);
  await page.getByRole('button', { name: '再接続', exact: true }).click();
  await expect(toggle(page, 0)).toBeChecked();
  await expect(card(page, 0).getByTestId('transcript-text')).toContainText('Apples and oranges.');
});

test('shares per-source state and results across viewers', async ({ page, context }) => {
  const peer = await context.newPage();
  await connect(page, 'transcribe-shared');
  await connect(peer, 'transcribe-shared');
  await toggle(page, 1).check();
  await expect(toggle(peer, 1)).toBeChecked();
  await expect(card(peer, 1).locator('.transcript-final').first()).toContainText('The train will arrive.');
  await toggle(peer, 1).uncheck();
  await expect(toggle(page, 1)).not.toBeChecked();
  await peer.close();
});

test('recovers a missed transcription event from frame revisions', async ({ page }) => {
  await connect(page, 'transcribe-resync');
  await toggle(page, 0).check();
  await expect(card(page, 0).locator('.transcript-final').first()).toContainText('Apples and oranges.');
});

test('reports API errors while MUSIC and audio continue, and disables controls when no key is configured', async ({ page }) => {
  await connect(page, 'transcribe-error');
  await toggle(page, 0).check();
  await expect(card(page, 0).getByRole('alert')).toContainText('invalid_api_key');
  await expect(toggle(page, 0)).not.toBeChecked();
  await expect(page.getByRole('status')).toHaveText('受信中');
  await expect(card(page, 1).getByRole('button', { name: /強調音声を再生/ })).toBeEnabled();
  await connect(page, 'transcribe-no-key');
  await expect(toggle(page, 0)).toBeDisabled();
  await expect(card(page, 0)).toContainText('OPENAI_API_KEY');
});

test('fits transcription controls and text on a phone', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await connect(page, 'transcribe-mobile');
  await toggle(page, 1).check();
  await expect(card(page, 1).locator('.transcript-final').first()).toContainText('The train will arrive.');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test('keeps completed text visible after the enhanced source expires', async ({ page }) => {
  await connect(page, 'transcribe-expire');
  await toggle(page, 0).check();
  await expect(card(page, 0).locator('.transcript-final').first()).toContainText('Apples and oranges.');
  await expect(card(page, 0)).toHaveCount(0);
  const retired = page.getByTestId('retired-transcript');
  await expect(retired).toContainText('音源 0');
  await expect(retired).toContainText('Apples and oranges.');
  await expect(card(page, 1)).toBeVisible();
  await expect(toggle(page, 1)).not.toBeChecked();
});

test('transcribe-all in the settings panel transcribes every localized source and is shared', async ({ page, context }) => {
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const all = p => p.getByRole('checkbox', { name: '定位した音源をすべてテキスト化' });
  await connect(page, 'transcribe-all');
  await expect(all(page)).not.toBeChecked();
  await toggle(page, 1).check();  // a source enabled by hand before the switch
  await all(page).check();
  await expect(toggle(page, 0)).toBeChecked();
  await expect(card(page, 0).locator('.transcript-final').first()).toContainText('Apples and oranges.');
  const peer = await context.newPage();
  await connect(peer, 'transcribe-all');
  await expect(all(peer)).toBeChecked();
  await all(peer).uncheck();
  await expect(all(page)).not.toBeChecked();
  await expect(card(page, 0)).toContainText('書き起こし停止');
  await expect(toggle(page, 1)).toBeChecked();  // the manual one keeps running
  await peer.close();
  expect(errors).toEqual([]);
});

test('transcribe-all is disabled with the reason when the server cannot transcribe', async ({ page }) => {
  await connect(page, 'transcribe-no-key');
  await expect(page.getByRole('checkbox', { name: '定位した音源をすべてテキスト化' })).toBeDisabled();
  await expect(page.locator('.transcribe-all')).toContainText('OPENAI_API_KEY');
});

test('names the streamed signal and says it is the one being transcribed', async ({ page }) => {
  await connect(page, 'transcribe-ds-out');
  await expect(page.getByTestId('audio-output')).toContainText('遅延和ビーム');
  await expect(page.getByTestId('audio-output')).toContainText('書き起こしと同じ音声');
  await expect(page.locator('.enhanced-state').first()).not.toHaveText('学習中');
});

test('names the adaptive GSC and when it learns (the server default)', async ({ page }) => {
  await connect(page, 'transcribe-two');
  await expect(page.getByTestId('audio-output')).toContainText('GSC（DS・話者のいない区間で学習）');
  await expect(page.getByTestId('audio-output')).toContainText('書き起こしと同じ音声');
});
