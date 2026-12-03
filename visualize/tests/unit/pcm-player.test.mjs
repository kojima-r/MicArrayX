import assert from 'node:assert/strict';
import { test } from 'node:test';
import { PCMStreamPlayer } from '../../src/pcmPlayer.js';

const targets = [{ audio_stream_id: 'front', direction_id: 0, azimuth_deg: 0 },
  { audio_stream_id: 'left', direction_id: 18, azimuth_deg: 90 }];

class Context {
  constructor() {
    this.state = 'suspended'; this.currentTime = 10; this.destination = {};
    this.nodes = []; this.buffers = [];
  }
  createGain() { return this.gain = { gain: { value: 1 }, connect() {} }; }
  resume() { this.state = 'running'; return Promise.resolve(); }
  close() { this.state = 'closed'; return Promise.resolve(); }
  createBuffer(channels, count, rate) {
    const buffer = { numberOfChannels: channels, sampleRate: rate, length: count,
      samples: new Float32Array(count), getChannelData() { return this.samples; } };
    this.buffers.push(buffer); return buffer;
  }
  createBufferSource() {
    const node = { connect() {}, disconnect() { this.disconnected = true; },
      start(at) { this.startTime = at; }, stop() { this.stopped = true; } };
    this.nodes.push(node); return node;
  }
}

function packet({ id = 'front', start = 0, count = 1024, sequence = 1, samples, ...extra } = {}) {
  const pcm = Buffer.alloc(count * 2);
  for (let i = 0; i < count; i++) pcm.writeInt16LE(samples?.[i] ?? 8192, i * 2);
  return { audio_stream_id: id, sequence, channels: 1, encoding: 'pcm_s16le',
    sample_rate: 16000, sample_start: start, sample_end: start + count,
    sample_count: count, pcm_base64: pcm.toString('base64'), ended: false, ...extra };
}

function setup(options = {}) {
  const context = new Context(); const states = [];
  const player = new PCMStreamPlayer({ contextFactory: () => context, onChange: state => states.push(state), ...options });
  player.updateTargets(targets);
  return { player, context, states };
}

test('creates no audio context or buffers until the user selects an active stream', async () => {
  let contexts = 0;
  const { player } = setup({ contextFactory: () => { contexts++; return new Context(); } });
  player.push(packet());
  assert.equal(contexts, 0);
  await player.play('missing');
  assert.equal(contexts, 0);
  await player.play('front');
  assert.equal(contexts, 1);
});

test('decodes signed little-endian PCM with the original rate and schedules contiguous audio', async () => {
  const { player, context } = setup();
  await player.play('front');
  player.push(packet({ count: 4, samples: [-32768, -16384, 0, 32767] }));
  player.push(packet({ start: 4, count: 4, sequence: 2 }));
  assert.deepEqual([...context.buffers[0].samples], [-1, -.5, 0, 32767 / 32768]);
  assert.equal(context.buffers[0].sampleRate, 16000);
  assert.equal(context.buffers[0].numberOfChannels, 1);
  assert.equal(context.nodes[0].startTime, 10.12);
  assert.ok(Math.abs(context.nodes[1].startTime - context.nodes[0].startTime - 4 / 16000) < 1e-10);
  assert.equal(context.gain.gain.value, .8);
});

test('plays only the selected direction and cancels every old source when switching or stopping', async () => {
  const { player, context } = setup();
  await player.play('front');
  player.push(packet({ id: 'left' }));
  assert.equal(context.nodes.length, 0);
  player.push(packet());
  await player.play('left');
  assert.equal(context.nodes[0].stopped, true);
  player.push(packet({ start: 1024, sequence: 2 }));
  assert.equal(context.nodes.length, 1);
  player.push(packet({ id: 'left' }));
  player.stop();
  assert.equal(context.nodes[1].stopped, true);
  assert.equal(player.sources.size, 0);
  assert.equal(player.selection, null);
});

test('sample positions preserve short packet gaps and duplicates do not replay', async () => {
  const { player, context } = setup();
  await player.play('front');
  player.push(packet());
  player.push(packet());
  player.push(packet({ start: 2048, sequence: 3 }));
  assert.equal(context.nodes.length, 2);
  assert.ok(Math.abs(context.nodes[1].startTime - context.nodes[0].startTime - 2048 / 16000) < 1e-10);
});

test('long pre-roll and a backlog are bounded and resume at the current signal', async () => {
  const { player, context } = setup();
  await player.play('front');
  player.push(packet({ count: 160000 }));
  assert.equal(context.buffers[0].length, 4000);
  assert.equal(player.lastSample, 160000);
  context.currentTime = 30;
  player.push(packet({ start: 160000, sequence: 2 }));
  assert.equal(context.nodes[0].stopped, true);
  assert.ok(Math.abs(context.nodes[1].startTime - 30.12) < 1e-10);
  player.push(packet({ start: 200000, sequence: 3 }));
  assert.equal(context.nodes[1].stopped, true);
  assert.ok(context.nodes[2].startTime + 1024 / 16000 <= context.currentTime + .5);
});

test('target disappearance, reconnect and close stop audio and release resources', async () => {
  const { player, context, states } = setup();
  await player.play('front'); player.push(packet());
  player.updateTargets(targets.slice(1));
  assert.equal(player.selection, null);
  assert.equal(context.nodes[0].stopped, true);
  assert.match(states.at(-1).message, /検出が終了/);
  await player.play('left'); player.push(packet({ id: 'left' }));
  player.reset();
  assert.equal(player.targets.size, 0);
  assert.equal(context.nodes[1].stopped, true);
  player.close();
  assert.equal(context.state, 'closed');
});

test('a tracked source can move and become undetected without restarting audio', async () => {
  const { player, context } = setup();
  await player.play('front'); player.push(packet());
  player.updateTargets([{ ...targets[0], direction_id: 5, azimuth_deg: 5, source_id: 7, detected: false }]);
  assert.equal(player.selection.audio_stream_id, 'front');
  assert.equal(player.selection.direction_id, 5);
  assert.equal(player.selection.detected, false);
  assert.equal(context.nodes[0].stopped, undefined);
  player.push(packet({ start: 1024, sequence: 2 }));
  assert.equal(context.nodes.length, 2);
  assert.equal(player.lastSample, 2048);
});

test('audio is muted by gain without changing PCM and malformed packets stop playback', async () => {
  const { player, context, states } = setup();
  await player.play('front');
  player.setVolume(0);
  player.push(packet());
  assert.equal(context.gain.gain.value, 0);
  assert.equal(context.buffers[0].samples[0], .25);
  player.push(packet({ sequence: 2, pcm_base64: 'AA==' }));
  assert.equal(player.selection, null);
  assert.equal(context.nodes[0].stopped, true);
  assert.equal(states.at(-1).phase, 'error');
});

test('waits during an underrun and finishes only after the final queued audio ends', async () => {
  const { player, context, states } = setup();
  await player.play('front'); player.push(packet());
  context.nodes[0].onended();
  assert.equal(states.at(-1).phase, 'waiting');
  assert.equal(player.selection.audio_stream_id, 'front');
  player.push(packet({ start: 1024, sequence: 2, ended: true }));
  assert.equal(player.selection.audio_stream_id, 'front');
  context.nodes[1].onended();
  assert.equal(player.selection, null);
  assert.equal(states.at(-1).phase, 'stopped');
});

test('resume failures and a canceled start cannot enable stale audio', async () => {
  const { player, context, states } = setup();
  context.resume = () => Promise.reject(new Error('Audio permission denied'));
  await player.play('front');
  assert.equal(states.at(-1).error, 'Audio permission denied');
  let resume;
  context.resume = () => new Promise(resolve => { resume = resolve; });
  const starting = player.play('front');
  player.stop();
  resume(); await starting;
  assert.equal(player.ready, false);
  assert.equal(player.selection, null);
});
