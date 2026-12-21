// Deterministic SSE fixture for browser tests; never opens an audio device.
import http from 'node:http';

const stream_id = 'browser-test-stream';
const directions = Array.from({ length: 72 }, (_, id) => ({ id, azimuth_deg: id * 5,
  elevation_deg: 0, position: [Math.cos(id * Math.PI / 36), Math.sin(id * Math.PI / 36), 0] }));
const config = { protocol_version: 3, stream_id, channels: 8, sample_rate: 16000, device: 'micarrayx_capture',
  src_num: 1, threshold_db: 33, fft_len: 512, stft_step: 128, min_freq: 312.5,
  max_freq_exclusive: 8000, update_interval_seconds: .12, directions,
  gsc: { enabled: true, mode: 'ds', output: 'gsc', adapt: 'target_absent', encoding: 'pcm_s16le', channels: 1 },
  transcription: { available: true, reason: null, model: 'gpt-live-transcribe', sample_rate: 24000 },
  source_history: { enabled: true, max_sources: 20 },
  input_gain: { min_db: -40, max_db: 40, mode: 'software', clipping: 'full_scale' },
  tracker: { max_diff_deg: 10, min_interval_seconds: 1 } };
const sessions = new Map();
// Inclusive azimuth search range; -180 and 180 name the same direction.
const inRange = (azimuth, p) => [-360, 0, 360].some(shift => {
  const angle = ((azimuth + 180) % 360 + 360) % 360 - 180 + shift;
  return angle >= p.min_deg && angle <= p.max_deg;
});
function session(prefix) {
  if (!sessions.has(prefix)) sessions.set(prefix, { revision: 0, clients: new Set(), transcriptionRevision: 0, transcriptions: [],
    historyRevision: 0, sourceHistory: [], parameters: { input_gain_db: 0,
    min_freq: 300, max_freq: 8000, music_src_num: ['/two', '/switch'].includes(prefix) || prefix.startsWith('/transcribe') || prefix.startsWith('/completed') ? 2 : 1,
    thresh: 33, min_deg: -180, max_deg: 180, max_diff_deg: 10, min_interval_seconds: 1,
  } });
  return sessions.get(prefix);
}
function configuration(state, prefix = '') {
  const p = state.parameters;
  return { ...config, config_revision: state.revision, parameters: p, src_num: p.music_src_num,
    gsc: prefix.includes('ds-out') ? { ...config.gsc, output: 'ds' } : config.gsc,
    transcription: { ...config.transcription, available: prefix !== '/transcribe-no-key',
      reason: prefix === '/transcribe-no-key' ? 'サーバーの OPENAI_API_KEY を設定して再起動してください。' : null },
    threshold_db: p.thresh, min_freq: Math.ceil(p.min_freq / 31.25) * 31.25,
    max_freq_exclusive: Math.floor(p.max_freq / 31.25) * 31.25,
    active_direction_ids: directions.filter(direction => inRange(direction.azimuth_deg, p)).map(direction => direction.id),
    tracker: { max_diff_deg: p.max_diff_deg, min_interval_seconds: p.min_interval_seconds } };
}
const transcriptionSnapshot = state => ({ stream_id, revision: state.transcriptionRevision,
  auto_all: Boolean(state.autoAll), sessions: state.transcriptions.map(({ ticks, ...item }) => item) });
const historySnapshot = state => ({ stream_id, revision: state.historyRevision, sources: state.sourceHistory });
function broadcastTranscription(state, prefix) {
  state.transcriptionRevision++;
  if (!prefix.includes('resync')) for (const send of state.clients) send('transcription', transcriptionSnapshot(state));
}
const server = http.createServer(async (request, response) => {
  response.setHeader('Access-Control-Allow-Origin', '*');
  response.setHeader('Access-Control-Allow-Methods', 'GET, PATCH, OPTIONS');
  response.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  if (request.method === 'OPTIONS') { response.writeHead(204); response.end(); return; }
  const match = request.url.match(/^(.*)\/api\/(events|config|transcription|source-history)$/);
  if (!match) {
    response.writeHead(200, { 'Content-Type': 'application/json' });
    response.end(JSON.stringify({ state: 'running' }));
    return;
  }
  const [, prefix, endpoint] = match;
  const state = session(prefix);
  if (endpoint === 'source-history') {
    response.writeHead(200, { 'Content-Type': 'application/json' });
    response.end(JSON.stringify(historySnapshot(state))); return;
  }
  if (endpoint === 'transcription') {
    if (request.method === 'PATCH') {
      const parts = [];
      for await (const part of request) parts.push(part);
      const patch = JSON.parse(Buffer.concat(parts).toString());
      if ('auto_all' in patch) {
        // Mirrors SourceTranscriber.set_auto_all: off stops only what auto-all started.
        state.autoAll = patch.auto_all;
        if (!patch.auto_all) for (const item of state.transcriptions) if (item.auto && item.enabled) {
          item.enabled = false; item.state = 'stopped';
          item.utterances.forEach(utterance => { utterance.final = true; });
        }
        broadcastTranscription(state, prefix);
        response.writeHead(200, { 'Content-Type': 'application/json' });
        response.end(JSON.stringify(transcriptionSnapshot(state))); return;
      }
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
            || next.input_gain_db < -40 || next.input_gain_db > 40
            || !(-180 <= next.min_deg && next.min_deg < next.max_deg && next.max_deg <= 180)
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
  send('source_history', historySnapshot(state));
  let sequence = 0;
  const interval = setInterval(() => {
    sequence++;
    const completed = prefix.startsWith('/completed');
    const expires = prefix === '/transcribe-expire' || completed;
    const expired = expires && (sequence > 20 || state.sourceHistory.some(source => source.source_id === 0));
    if (expired && !state.sourceHistory.some(source => source.source_id === 0)) {
      state.sourceHistory.push({ source_id: 0, audio_stream_id: 'audio-source-0', observation_count: 20,
        mean_power_db: completed ? 10 * Math.log10((10 ** 4 + 10 ** 6) / 2) : 62,
        start_direction: { azimuth_deg: completed ? 175 : 90, elevation_deg: 0 },
        end_direction: { azimuth_deg: completed ? -175 : 90, elevation_deg: 0 },
        mean_direction: { azimuth_deg: completed ? 180 : 90, elevation_deg: 0 },
        sample_rate: 16000, sample_start: 0, sample_end: 43264, completed_sample_end: 45184, reason: 'expired' });
      state.historyRevision++;
      if (!prefix.includes('resync')) for (const send of state.clients) send('source_history', historySnapshot(state));
    }
    for (const item of state.transcriptions) {
      if (!item.enabled) continue;
      if (expired && item.source_id === 0) {
        item.enabled = false; item.state = prefix === '/completed-late' ? 'finishing' : 'stopped';
        if (prefix === '/completed-late') setTimeout(() => {
          item.state = 'stopped';
          item.utterances.forEach(utterance => { utterance.final = true; utterance.text = 'Apples and oranges.'; });
          broadcastTranscription(state, prefix);
        }, 800);
        else item.utterances.forEach(utterance => { utterance.final = true; });
        broadcastTranscription(state, prefix);
        continue;
      }
      item.ticks++;
      item.state = 'streaming';
      if (prefix === '/transcribe-error') {
        item.state = 'error'; item.enabled = false; item.error = 'OpenAI transcription error: invalid_api_key';
      } else {
        const turn = Math.floor((item.ticks - 1) / 8);
        const final = item.ticks % 8 === 0 && !(prefix === '/completed-late' && item.source_id === 0);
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
    if (completed) sources[0] = { ...sources[0], direction_id: sequence <= 10 ? 35 : 37,
      azimuth_deg: sequence <= 10 ? 175 : -175, power_db: sequence <= 10 ? 40 : 60 };
    if (expired) sources = sources.filter(source => source.source_id !== 0);
    const missing = tracked && sequence >= 7 && sequence <= 13;
    const targets = sources.map((source) => ({ ...source, audio_stream_id: `audio-source-${source.source_id}`,
      mode: 'ds', detected: !missing, silence_seconds: missing ? (sequence - 6) * .12 : 0 }));
    if (state.autoAll) {
      state.autoTried ??= new Set();
      for (const target of targets) {
        if (state.autoTried.has(target.audio_stream_id)) continue;
        state.autoTried.add(target.audio_stream_id);
        if (state.transcriptions.some(item => item.audio_stream_id === target.audio_stream_id && item.enabled)) continue;
        state.transcriptions.push({ session_id: `transcription-${state.transcriptions.length}`, audio_stream_id: target.audio_stream_id,
          source_id: target.source_id, enabled: true, state: 'connecting', error: null, utterances: [], ticks: 0, auto: true });
        broadcastTranscription(state, prefix);
      }
    } else state.autoTried = new Set();
    send('frame', { stream_id, sequence, config_revision: state.revision, transcription_revision: state.transcriptionRevision,
      source_history_revision: state.historyRevision,
      published_at: Date.now() / 1000, processing_ms: 16.2,
      enhanced_sources: targets,
      levels: directions.slice(0, 8).map((_, channel) => ({ channel,
        rms_dbfs: Math.min(0, -28 + channel + state.parameters.input_gain_db),
        peak_dbfs: Math.min(0, -12 + state.parameters.input_gain_db), clipping: state.parameters.input_gain_db >= 12 })),
      result: { sample_start: (sequence - 1) * 1920, sample_end: (sequence - 1) * 1920 + 6784,
        sample_rate: 16000, time_start: (sequence - 1) * .12, time_end: (sequence - 1) * .12 + .424,
        direction_ids: directions.map((direction) => direction.id),
        power_db: directions.map((direction) => !inRange(direction.azimuth_deg, state.parameters) ? null : 10 + 52 * Math.exp(-Math.pow((direction.azimuth_deg - 90) / 18, 2)) + (sourceCount === 2 ? 48 * Math.exp(-Math.pow(direction.azimuth_deg / 18, 2)) : 0)),
        sources: missing ? [] : sources.filter(source => source.power_db > state.parameters.thresh
          && inRange(source.azimuth_deg, state.parameters)),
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
