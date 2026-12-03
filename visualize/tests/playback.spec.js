import { test, expect } from '@playwright/test';

// Observe real Web Audio nodes and rendered samples, rather than substituting
// a fake player. Route the gain through an analyser before the audio output.
async function installAudioProbe(page) {
  await page.addInitScript(() => {
    const NativeContext = window.AudioContext;
    window.audioProbe = { contexts: [], analysers: [], gains: [], starts: [], stops: 0 };
    window.AudioContext = class extends NativeContext {
      constructor(options) { super(options); window.audioProbe.contexts.push(this); }
      createGain() {
        const gain = super.createGain(), analyser = super.createAnalyser();
        analyser.fftSize = 2048;
        gain.connect(analyser);
        gain.connect = (destination, ...args) => analyser.connect(destination, ...args);
        window.audioProbe.gains.push(gain); window.audioProbe.analysers.push(analyser);
        return gain;
      }
      createBufferSource() {
        const source = super.createBufferSource();
        const start = source.start.bind(source), stop = source.stop.bind(source);
        source.start = (when, ...args) => {
          const samples = source.buffer.getChannelData(0);
          window.audioProbe.starts.push({ when, count: samples.length, rate: source.buffer.sampleRate,
            peak: samples.reduce((peak, sample) => Math.max(peak, Math.abs(sample)), 0) });
          return start(when, ...args);
        };
        source.stop = (...args) => { window.audioProbe.stops++; return stop(...args); };
        return source;
      }
    };
  });
}

async function openTwoSources(page, path = 'two') {
  await page.goto('/');
  await page.getByLabel('配信サーバー').fill(`http://127.0.0.1:18002/${path}`);
  await page.getByRole('button', { name: '再接続', exact: true }).click();
  await expect(page.getByTestId('enhanced-source')).toHaveCount(2);
}

function directionButton(page, id) {
  return page.locator(`[data-testid="enhanced-source"][data-direction-id="${id}"] button`);
}

const renderedRms = (page) => page.evaluate(() => {
  const analyser = window.audioProbe.analysers.at(-1);
  if (!analyser) return 0;
  const samples = new Float32Array(analyser.fftSize);
  analyser.getFloatTimeDomainData(samples);
  return Math.sqrt(samples.reduce((sum, sample) => sum + sample * sample, 0) / samples.length);
});

test('plays the selected PCM, switches direction, adjusts volume, and stops while the view is paused', async ({ page }) => {
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await installAudioProbe(page);
  await openTwoSources(page);
  expect(await page.evaluate(() => window.audioProbe.contexts.length)).toBe(0);
  await directionButton(page, 18).click();
  await expect(directionButton(page, 18)).toHaveAttribute('aria-pressed', 'true');
  await expect.poll(() => renderedRms(page)).toBeGreaterThan(.005);
  expect(await page.evaluate(() => window.audioProbe.starts.at(-1).rate)).toBe(16000);
  expect(await page.evaluate(() => window.audioProbe.starts.at(-1).peak)).toBeGreaterThan(.1);

  await page.getByRole('button', { name: '表示を一時停止' }).click();
  const end = await page.locator('.enhanced-waveform canvas').first().getAttribute('data-sample-end');
  const before = await page.evaluate(() => window.audioProbe.starts.length);
  await expect.poll(() => page.evaluate(() => window.audioProbe.starts.length)).toBeGreaterThan(before + 2);
  await expect(page.locator('.enhanced-waveform canvas').first()).toHaveAttribute('data-sample-end', end);

  await directionButton(page, 0).click();
  await expect(directionButton(page, 18)).toHaveAttribute('aria-pressed', 'false');
  await expect(directionButton(page, 0)).toHaveAttribute('aria-pressed', 'true');
  await expect.poll(() => page.evaluate(() => window.audioProbe.starts.at(-1).peak)).toBeLessThan(.061);
  expect(await page.evaluate(() => window.audioProbe.stops)).toBeGreaterThan(0);
  await expect.poll(() => renderedRms(page)).toBeGreaterThan(.002);

  const volume = page.getByRole('slider', { name: '再生音量', exact: true });
  await volume.focus(); await volume.press('Home');
  await expect(volume).toHaveValue('0');
  await expect.poll(() => renderedRms(page)).toBeLessThan(1e-6);
  await volume.press('End');
  await expect(volume).toHaveValue('100');
  await expect.poll(() => renderedRms(page)).toBeGreaterThan(.002);
  await page.getByRole('button', { name: '再生を停止', exact: true }).click();
  await expect(directionButton(page, 0)).toHaveAttribute('aria-pressed', 'false');
  await expect.poll(() => renderedRms(page)).toBeLessThan(1e-6);
  const stopped = await page.evaluate(() => window.audioProbe.starts.length);
  await page.waitForTimeout(350);
  expect(await page.evaluate(() => window.audioProbe.starts.length)).toBe(stopped);
  expect(errors).toEqual([]);
});

test('stops when the selected direction disappears', async ({ page }) => {
  await installAudioProbe(page);
  await openTwoSources(page, 'switch');
  await directionButton(page, 0).click();
  await expect.poll(() => renderedRms(page)).toBeGreaterThan(.002);
  await expect(page.getByTestId('enhanced-source')).toHaveCount(1);
  await expect(page.getByText('選択した音源の検出が終了したため、再生を停止しました。')).toBeVisible();
  await expect.poll(() => renderedRms(page)).toBeLessThan(1e-6);
  await expect(page.locator('.audio-playback-status')).toHaveText('再生停止中');
});

test('reconnecting clears selection and never replays old buffered audio', async ({ page }) => {
  await installAudioProbe(page);
  await openTwoSources(page);
  await directionButton(page, 18).click();
  await expect.poll(() => renderedRms(page)).toBeGreaterThan(.005);
  await page.getByRole('button', { name: '再接続', exact: true }).click();
  await expect(directionButton(page, 18)).toHaveAttribute('aria-pressed', 'false');
  await expect.poll(() => renderedRms(page)).toBeLessThan(1e-6);
  const stopped = await page.evaluate(() => window.audioProbe.starts.length);
  await page.waitForTimeout(350);
  expect(await page.evaluate(() => window.audioProbe.starts.length)).toBe(stopped);
});

test('reports unsupported browser audio without breaking visualization', async ({ page }) => {
  await page.addInitScript(() => { window.AudioContext = undefined; window.webkitAudioContext = undefined; });
  await page.goto('/');
  await expect(page.getByTestId('enhanced-source')).toHaveCount(1);
  await directionButton(page, 18).click();
  await expect(page.getByRole('alert')).toContainText('このブラウザーは音声再生に対応していません。');
  await expect(page.getByTestId('azimuth')).toHaveText('90.0°');
});

test('keeps the same source card and playback through direction changes and a brief detection gap', async ({ page }) => {
  await installAudioProbe(page);
  await page.goto('/');
  await page.getByLabel('配信サーバー').fill('http://127.0.0.1:18002/tracked');
  await page.getByRole('button', { name: '再接続', exact: true }).click();
  const card = page.locator('[data-testid="enhanced-source"][data-source-id="0"]');
  await expect(card).toBeVisible();
  const original = await card.elementHandle();
  await card.getByRole('button').click();
  await expect.poll(() => renderedRms(page)).toBeGreaterThan(.005);
  await expect(card).toHaveAttribute('data-direction-id', '19');
  await expect(page.locator('.audio-playback-status')).toContainText('95.0°');
  await expect(card.getByText('再検出待ち', { exact: true })).toBeVisible();
  await expect(page.locator('tbody')).toContainText('閾値を超えた音源はありません');
  await expect(card.getByRole('button')).toHaveAttribute('aria-pressed', 'true');
  const before = await page.evaluate(() => window.audioProbe.starts.length);
  await expect.poll(() => page.evaluate(() => window.audioProbe.starts.length)).toBeGreaterThan(before + 1);
  await expect(card.getByText('再検出待ち', { exact: true })).toHaveCount(0);
  await expect(card.getByRole('button')).toHaveAttribute('aria-pressed', 'true');
  expect(await original.evaluate(element => element === document.querySelector('[data-testid="enhanced-source"][data-source-id="0"]'))).toBe(true);
  expect(await page.evaluate(() => window.audioProbe.stops)).toBe(0);
});
