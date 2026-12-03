// Deterministic SSE fixture for browser tests; never opens an audio device.
import http from 'node:http';

const stream_id = 'browser-test-stream';
const directions = Array.from({ length: 72 }, (_, id) => ({ id, azimuth_deg: id * 5,
  elevation_deg: 0, position: [Math.cos(id * Math.PI / 36), Math.sin(id * Math.PI / 36), 0] }));
const config = { protocol_version: 3, stream_id, channels: 8, sample_rate: 16000, device: 'micarrayx_capture',
  src_num: 1, threshold_db: 33, fft_len: 512, stft_step: 128, min_freq: 312.5,
  max_freq_exclusive: 8000, update_interval_seconds: .12, directions,
  gsc: { enabled: true, mode: 'ds', encoding: 'pcm_s16le', channels: 1 },
  transcription: { available: true, reason: null, model: 'gpt-live-transcribe', sample_rate: 24000 },
  tracker: { max_diff_deg: 10, min_interval_seconds: 1 } };
const sessions = new Map();
function session(prefix) {
  if (!sessions.has(prefix)) sessions.set(prefix, { revision: 0, clients: new Set(), transcriptionRevision: 0, transcriptions: [], parameters: {
    min_freq: 300, max_freq: 8000, music_src_num: ['/two', '/switch'].includes(prefix) || prefix.startsWith('/transcribe') ? 2 : 1,
    thresh: 33, max_diff_deg: 10, min_interval_seconds: 1,
  } });
  return sessions.get(prefix);
}
function configuration(state, prefix = '') {
  const p = state.parameters;
  return { ...config, config_revision: state.revision, parameters: p, src_num: p.music_src_num,
    transcription: { ...config.transcription, available: prefix !== '/transcribe-no-key',
      reason: prefix === '/transcribe-no-key' ? 'サーバーの OPENAI_API_KEY を設定して再起動してください。' : null },
    threshold_db: p.thresh, min_freq: Math.ceil(p.min_freq / 31.25) * 31.25,
    max_freq_exclusive: Math.floor(p.max_freq / 31.25) * 31.25,
    tracker: { max_diff_deg: p.max_diff_deg, min_interval_seconds: p.min_interval_seconds } };
}
const transcriptionSnapshot = state => ({ stream_id, revision: state.transcriptionRevision,
  sessions: state.transcriptions.map(({ ticks, ...item }) => item) });
function broadcastTranscription(state, prefix) {
  state.transcriptionRevision++;
  if (!prefix.includes('resync')) for (const send of state.clients) send('transcription', transcriptionSnapshot(state));
}
const server = http.createServer(async (request, response) => {
  response.setHeader('Access-Control-Allow-Origin', '*');
  response.setHeader('Access-Control-Allow-Methods', 'GET, PATCH, OPTIONS');
  response.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  if (request.method === 'OPTIONS') { response.writeHead(204); response.end(); return; }
  const match = request.url.match(/^(.*)\/api\/(events|config|transcription)$/);
  if (!match) {
    response.writeHead(200, { 'Content-Type': 'application/json' });
    response.end(JSON.stringify({ state: 'running' }));
    return;
  }
  const [, prefix, endpoint] = match;
  const state = session(prefix);
  if (endpoint === 'transcription') {
    if (request.method === 'PATCH') {
      const parts = [];
      for await (const part of request) parts.push(part);
      const patch = JSON.parse(Buffer.concat(parts).toString());
      let item = state.transcriptions.findLast(item => item.audio_stream_id === patch.audio_stream_id);
      if (patch.enabled && (!item || !item.enabled)) {
        item = { session_id: `transcription-${state.transcriptions.length}`, audio_stream_id: patch.audio_stream_id,
          source_id: Number(patch.audio_stream_id.split('-').at(-1)), enabled: true, state: 'connecting', error: null,
          utterances: [], ticks: 0 };
        state.transcriptions.push(item);
      } else if (item && !patch.enabled) {
        item.enabled = false; item.state = 'stopped';
        item.utterances.forEach(utterance => { utterance.final = true; });
      }
      broadcastTranscription(state, prefix);
    }
    response.writeHead(200, { 'Content-Type': 'application/json' });
    response.end(JSON.stringify(transcriptionSnapshot(state))); return;
  }
  if (endpoint === 'config') {
    if (request.method === 'PATCH') {
      try {
        const parts = [];
        for await (const part of request) parts.push(part);
        const patch = JSON.parse(Buffer.concat(parts).toString());
        const next = { ...state.parameters, ...patch };
        if (Object.keys(patch).some(key => !(key in state.parameters))
            || Object.values(next).some(value => typeof value !== 'number' || !Number.isFinite(value))
            || !(0 <= next.min_freq && next.min_freq < next.max_freq && next.max_freq <= 8000)
            || !Number.isInteger(next.music_src_num) || next.music_src_num < 1 || next.music_src_num > 7
            || next.max_diff_deg < 0 || next.max_diff_deg > 180 || next.min_interval_seconds < 0) throw Error('Invalid parameter');
        state.parameters = next; state.revision++;
        if (!prefix.includes('resync')) for (const send of state.clients) send('config', configuration(state, prefix));
      } catch (error) {
        response.writeHead(400, { 'Content-Type': 'application/json' });
        response.end(JSON.stringify({ error: error.message })); return;
      }
    }
    response.writeHead(200, { 'Content-Type': 'application/json' });
    response.end(JSON.stringify(configuration(state, prefix))); return;
  }
  const tracked = prefix === '/tracked' || prefix === '/transcribe-moving';
  response.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', 'Access-Control-Allow-Origin': '*' });
  const send = (name, payload) => response.write(`event: ${name}\ndata: ${JSON.stringify(payload)}\n\n`);
  state.clients.add(send);
  send('config', configuration(state, prefix));
  send('status', { stream_id, state: 'running', error: null });
  send('transcription', transcriptionSnapshot(state));
  let sequence = 0;
  const interval = setInterval(() => {
    sequence++;
    for (const item of state.transcriptions) {
      if (!item.enabled) continue;
      if (prefix === '/transcribe-expire' && sequence > 20 && item.source_id === 0) {
        item.enabled = false; item.state = 'stopped';
        item.utterances.forEach(utterance => { utterance.final = true; });
        broadcastTranscription(state, prefix);
        continue;
      }
      item.ticks++;
      item.state = 'streaming';
      if (prefix === '/transcribe-error') {
        item.state = 'error'; item.enabled = false; item.error = 'OpenAI transcription error: invalid_api_key';
      } else {
        const turn = Math.floor((item.ticks - 1) / 8);
        const final = item.ticks % 8 === 0;
        const text = item.source_id === 0 ? 'Apples and oranges.' : 'The train will arrive.';
        const utterance = { item_id: `turn-${turn}`, text: final ? text : text.slice(0, Math.min(text.length, 6 + item.ticks % 8 * 2)), final, order: turn };
        const old = item.utterances.findIndex(old => old.item_id === utterance.item_id);
        if (old < 0) item.utterances.push(utterance); else item.utterances[old] = utterance;
      }
      broadcastTranscription(state, prefix);
    }
    const sourceCount = state.parameters.music_src_num;
    let sources = [{ source_id: 0, direction_id: tracked && sequence >= 4 ? 19 : 18,
      azimuth_deg: tracked && sequence >= 4 ? 95 : 90, elevation_deg: 0, power_db: 62, position: [0, 1, 0] },
      ...(sourceCount >= 2 && !(prefix === '/switch' && sequence > 10)
        ? [{ source_id: 1, direction_id: 0, azimuth_deg: 0, elevation_deg: 0, power_db: 58, position: [1, 0, 0] }] : [])];
    if (prefix === '/transcribe-expire' && sequence > 20) sources = sources.filter(source => source.source_id !== 0);
    const missing = tracked && sequence >= 7 && sequence <= 13;
    const targets = sources.map((source) => ({ ...source, audio_stream_id: `audio-source-${source.source_id}`,
      mode: 'ds', detected: !missing, silence_seconds: missing ? (sequence - 6) * .12 : 0 }));
    send('frame', { stream_id, sequence, config_revision: state.revision, transcription_revision: state.transcriptionRevision,
      published_at: Date.now() / 1000, processing_ms: 16.2,
      enhanced_sources: targets,
      levels: directions.slice(0, 8).map((_, channel) => ({ channel, rms_dbfs: -28 + channel, peak_dbfs: -12, clipping: false })),
      result: { sample_start: (sequence - 1) * 1920, sample_end: (sequence - 1) * 1920 + 6784,
        sample_rate: 16000, time_start: (sequence - 1) * .12, time_end: (sequence - 1) * .12 + .424,
        direction_ids: directions.map((direction) => direction.id),
        power_db: directions.map((direction) => 10 + 52 * Math.exp(-Math.pow((direction.azimuth_deg - 90) / 18, 2)) + (sourceCount === 2 ? 48 * Math.exp(-Math.pow(direction.azimuth_deg / 18, 2)) : 0)),
        sources: missing ? [] : sources.filter(source => source.power_db > state.parameters.thresh),
        tracks: targets, expired_source_ids: [] } });
    targets.forEach((target) => {
      const count = sequence === 1 ? 6400 : 1920;
      const end = 6400 + (sequence - 1) * 1920;
      const pcm = Buffer.alloc(count * 2);
      const amplitude = target.source_id === 0 ? .15 : .06;
      const samples = Array.from({ length: count }, (_, index) => amplitude * Math.sin((end - count + index) * .17) * (.7 + .3 * Math.sin(index * .013 + sequence)));
      samples.forEach((value, index) => pcm.writeInt16LE(Math.round(value * 32768), index * 2));
      const bins = Array.from({ length: 128 }, (_, index) => samples.slice(index * count / 128, (index + 1) * count / 128));
      send('audio', { ...target, stream_id, sequence, config_revision: state.revision, sample_rate: 16000,
        sample_start: end - count, sample_end: end,
        sample_count: count, channels: 1, encoding: 'pcm_s16le', pcm_base64: pcm.toString('base64'),
        waveform: { min: bins.map((bin) => Math.min(...bin)), max: bins.map((bin) => Math.max(...bin)) },
        rms_dbfs: target.source_id === 0 ? -22.2 : -30.1,
        peak_dbfs: 20 * Math.log10(amplitude), clipping: false, filter_updates: sequence,
        warming_up: false, ended: false });
    });
  }, 120);
  request.on('close', () => { clearInterval(interval); state.clients.delete(send); });
});
server.listen(18002, '127.0.0.1');
process.on('SIGTERM', () => { server.closeAllConnections(); server.close(); });
