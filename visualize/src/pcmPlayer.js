// Live mono PCM16 playback. No PCM history is kept outside scheduled buffers.
export class PCMStreamPlayer {
  constructor({ contextFactory, onChange = () => {}, volume = .8 } = {}) {
    this.contextFactory = contextFactory ?? (() => {
      const Context = globalThis.AudioContext ?? globalThis.webkitAudioContext;
      if (!Context) throw new Error('このブラウザーは音声再生に対応していません。');
      return new Context({ latencyHint: 'interactive' });
    });
    this.onChange = onChange;
    this.volume = volume;
    this.context = null;
    this.gain = null;
    this.targets = new Map();
    this.sources = new Set();
    this.generation = 0;
    this.selection = null;
    this.ready = false;
    this.phase = 'stopped';
    this.anchor = null;
    this.lastSequence = null;
    this.lastSample = null;
    this.ending = false;
  }

  _notify(phase, error = null, message = null) {
    this.phase = phase;
    this.error = error;
    this.message = message;
    this.onChange({ phase, error, message, target: this.selection, volume: this.volume });
  }

  _clearAudio() {
    for (const source of this.sources) {
      source.onended = null;
      try { source.stop(); } catch { /* Already ended. */ }
      source.disconnect();
    }
    this.sources.clear();
    this.anchor = null;
  }

  stop(message = null, { notify = true } = {}) {
    this.generation++;
    this._clearAudio();
    this.selection = null;
    this.ready = false;
    this.lastSequence = this.lastSample = null;
    this.ending = false;
    if (notify) this._notify('stopped', null, message);
  }

  reset(message = null) {
    this.targets.clear();
    this.stop(message);
  }

  updateTargets(targets) {
    this.targets = new Map(targets.map((target) => [target.audio_stream_id, target]));
    if (this.selection && !this.targets.has(this.selection.audio_stream_id)) {
      this.stop('選択した音源の検出が終了したため、再生を停止しました。');
    } else if (this.selection) {
      // A source keeps its audio stream while moving or briefly undetected.
      this.selection = this.targets.get(this.selection.audio_stream_id);
      this._notify(this.phase, this.error, this.message);
    }
  }

  async play(id) {
    this.stop();
    if (!this.targets.has(id)) {
      this._notify('stopped', null, 'この音源の検出は終了しています。');
      return;
    }
    this.selection = this.targets.get(id);
    const generation = this.generation;
    this._notify('starting');
    try {
      // Create/resume synchronously from the button's user gesture.
      if (!this.context || this.context.state === 'closed') {
        this.context = this.contextFactory();
        this.gain = this.context.createGain();
        this.gain.gain.value = this.volume;
        this.gain.connect(this.context.destination);
        const context = this.context;
        context.onstatechange = () => {
          if (context === this.context && this.ready && context.state !== 'running') {
            this.stop();
            this._notify('error', '音声出力が中断されました。再生ボタンをもう一度押してください。');
          }
        };
      }
      await this.context.resume();
      if (generation !== this.generation) return;
      if (this.context.state !== 'running') throw new Error('音声出力を開始できませんでした。再生ボタンをもう一度押してください。');
      this.ready = true;
      this._notify('waiting');
    } catch (error) {
      if (generation !== this.generation) return;
      this.stop();
      this._notify('error', error.message || '音声を再生できませんでした。');
    }
  }

  setVolume(volume) {
    if (!Number.isFinite(volume)) return;
    this.volume = Math.min(1, Math.max(0, volume));
    if (this.gain) this.gain.gain.value = this.volume;
    this._notify(this.phase, this.error, this.message);
  }

  push(packet) {
    if (!this.ready || this.context?.state !== 'running'
        || packet.audio_stream_id !== this.selection?.audio_stream_id) return;
    if (this.lastSequence != null && packet.sequence <= this.lastSequence) return;
    try {
      if (packet.encoding !== 'pcm_s16le' || packet.channels !== 1
          || !Number.isSafeInteger(packet.sequence) || packet.sequence < 1
          || !Number.isInteger(packet.sample_rate) || packet.sample_rate <= 0
          || !Number.isInteger(packet.sample_count) || packet.sample_count < 0
          || !Number.isSafeInteger(packet.sample_start) || !Number.isSafeInteger(packet.sample_end)
          || packet.sample_end - packet.sample_start !== packet.sample_count) {
        throw new Error('再生用の音声形式が正しくありません。');
      }
      this.lastSequence = packet.sequence;
      this.ending = Boolean(packet.ended);
      if (!packet.sample_count) {
        if (this.ending && !this.sources.size) this.stop('選択した音声の配信が終了しました。');
        else if (!this.sources.size) this._notify('waiting');
        return;
      }
      const raw = atob(packet.pcm_base64);
      if (raw.length !== packet.sample_count * 2) throw new Error('再生用PCMデータの長さが正しくありません。');
      // New targets can include a long training pre-roll. Start near its tail;
      // normal 64 ms packets remain intact. Never accumulate an old recording.
      let offset = Math.max(0, packet.sample_count - Math.floor(packet.sample_rate * .25));
      if (this.lastSample != null) offset = Math.max(offset, this.lastSample - packet.sample_start);
      if (offset >= packet.sample_count) return;
      const count = packet.sample_count - offset;
      const sampleStart = packet.sample_start + offset;
      const now = this.context.currentTime;
      const anchor = () => ({ sample: sampleStart, time: now + .12, rate: packet.sample_rate });
      if (!this.anchor || this.anchor.rate !== packet.sample_rate) {
        this._clearAudio();
        this.anchor = anchor();
      }
      let when = this.anchor.time + (sampleStart - this.anchor.sample) / packet.sample_rate;
      if (when < now + .01 || when + count / packet.sample_rate > now + .5 || this.sources.size >= 128) {
        this._clearAudio();
        this.anchor = anchor();
        when = this.anchor.time;
      }
      const buffer = this.context.createBuffer(1, count, packet.sample_rate);
      const samples = buffer.getChannelData(0);
      for (let index = 0; index < count; index++) {
        const at = (offset + index) * 2;
        const value = raw.charCodeAt(at) | (raw.charCodeAt(at + 1) << 8);
        samples[index] = (value >= 32768 ? value - 65536 : value) / 32768;
      }
      const source = this.context.createBufferSource();
      source.buffer = buffer;
      source.connect(this.gain);
      source.onended = () => {
        this.sources.delete(source);
        source.disconnect();
        if (this.ending && !this.sources.size) this.stop('選択した音声の配信が終了しました。');
        else if (!this.sources.size) this._notify('waiting');
      };
      this.sources.add(source);
      source.start(when);
      this.lastSample = packet.sample_end;
      if (this.phase !== 'playing') this._notify('playing');
    } catch (error) {
      this.stop();
      this._notify('error', error.message || '音声データを再生できませんでした。');
    }
  }

  close() {
    this.stop(null, { notify: false });
    this.targets.clear();
    const context = this.context;
    this.context = this.gain = null;
    if (context) {
      context.onstatechange = null;
      if (context.state !== 'closed') void context.close().catch(() => {});
    }
  }
}
