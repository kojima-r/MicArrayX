import React, { useEffect, useRef } from 'react';
import SourceTranscript from './SourceTranscript.jsx';
import CompletedSources from './CompletedSources.jsx';

function Waveform({ signal }) {
  const canvas = useRef(null);
  const { packets, latest, target } = signal;
  useEffect(() => {
    const element = canvas.current;
    const draw = () => {
      const width = element.clientWidth, height = element.clientHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      element.width = Math.round(width * dpr);
      element.height = Math.round(height * dpr);
      const context = element.getContext('2d');
      context.scale(dpr, dpr);
      context.fillStyle = '#0c1626';
      context.fillRect(0, 0, width, height);
      const left = 34, right = width - 12, top = 12, bottom = height - 12;
      const y = (value) => top + (1 - value) / 2 * (bottom - top);
      context.font = '12px system-ui';
      context.fillStyle = '#9db5cc';
      context.strokeStyle = '#20354b';
      [1, 0, -1].forEach((value) => {
        context.fillText(String(value), 5, y(value) + 4);
        context.beginPath(); context.moveTo(left, y(value)); context.lineTo(right, y(value)); context.stroke();
      });
      if (!latest) return;
      const end = latest.sample_end, start = end - latest.sample_rate * 2;
      const x = (sample) => left + (sample - start) / (end - start) * (right - left);
      context.save();
      context.beginPath(); context.rect(left, top, right - left, bottom - top); context.clip();
      context.fillStyle = '#5eead4';
      // Preserve bin extrema and leave packet gaps blank on the input timeline.
      packets.forEach((packet) => {
        const count = packet.waveform.min.length;
        packet.waveform.min.forEach((minimum, index) => {
          const a = x(packet.sample_start + Math.floor(index * packet.sample_count / count));
          const b = x(packet.sample_start + Math.floor((index + 1) * packet.sample_count / count));
          const high = y(packet.waveform.max[index]), low = y(minimum);
          context.fillRect(a, high, Math.max(1, b - a), Math.max(1, low - high));
        });
      });
      context.restore();
    };
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(element);
    return () => observer.disconnect();
  }, [packets, latest]);
  return <div className="enhanced-waveform"><canvas ref={canvas} role="img"
    aria-label={`音源ID ${target.source_id ?? target.direction_id} の強調信号波形`}
    data-packets={packets.length} data-sample-end={latest?.sample_end ?? 0} />
    {!latest && <span className="enhanced-waiting">強調信号を待っています</span>}</div>;
}

// Which signal the server streams: the fixed delay-and-sum beam (default) or the
// adaptive GSC output. Playback, waveform, levels and transcription all use it.
const outputLabel = (config) => config?.gsc?.output === 'ds' ? '遅延和ビーム'
  : `GSC（${(config?.gsc?.mode ?? '').toUpperCase()}・${config?.gsc?.adapt === 'always' ? '常時学習' : '話者のいない区間で学習'}）`;

const level = (value) => value == null ? '—' : value <= -120 ? '−∞' : value.toFixed(1);
const angle = (value) => `${Math.abs(value) < .05 ? 0 : value.toFixed(1)}°`;

export default function EnhancedSignals({ config, enhanced, playback, transcription, sourceHistory }) {
  const adaptive = config?.gsc?.output !== 'ds';
  const signals = Object.values(enhanced).sort((a, b) => a.target.azimuth_deg - b.target.azimuth_deg
    || (a.target.source_id ?? a.target.direction_id) - (b.target.source_id ?? b.target.direction_id));
  const enabled = config?.gsc?.enabled;
  const selected = playback.target?.audio_stream_id;
  const playbackLabel = playback.error ? '再生エラー' : !selected ? '再生停止中'
    : `${angle(playback.target.azimuth_deg)} の強調音声 ${playback.phase === 'playing' ? '再生中' : '受信待ち'}`;
  return <section className="card enhanced-card" aria-label="定位方向のGSC強調信号">
    <div className="section-heading"><div><span className="eyebrow">DIRECTIONAL GSC AUDIO</span><h2>定位方向の強調信号</h2></div>
      <span className="muted" data-testid="audio-output">{enabled ? `${outputLabel(config)} · モノラル / ${(config.sample_rate / 1000).toFixed(1)} kHz · 書き起こしと同じ音声` : 'GSC'}</span></div>
    {enabled && <div className="audio-controls" aria-label="強調音声の再生操作">
      <p className={`audio-playback-status ${selected ? 'audio-is-playing' : ''}`} aria-live="polite">{playbackLabel}</p>
      <label htmlFor="audio-volume">再生音量<input id="audio-volume" aria-label="再生音量" type="range" min="0" max="100" step="1"
        value={Math.round(playback.volume * 100)} aria-valuetext={`${Math.round(playback.volume * 100)}%`}
        onChange={(event) => playback.setVolume(Number(event.target.value) / 100)} />
        <output htmlFor="audio-volume" aria-hidden="true">{Math.round(playback.volume * 100)}%</output></label>
      {selected && <button type="button" className="button-secondary" onClick={playback.stop}>再生を停止</button>}
    </div>}
    {playback.error && <p className="audio-message audio-error" role="alert">{playback.error}</p>}
    {playback.message && <p className="audio-message" aria-live="polite">{playback.message}</p>}
    {signals.length ? <div className="enhanced-grid">{signals.map((signal) => <article className="enhanced-source"
      key={signal.target.audio_stream_id} data-testid="enhanced-source" data-direction-id={signal.target.direction_id}
      data-source-id={signal.target.source_id ?? signal.target.direction_id}>
      <div className="enhanced-heading"><h3><span className="source-tag">音源 {signal.target.source_id ?? signal.target.direction_id}</span><span>{angle(signal.target.azimuth_deg)}</span></h3>
        <span className={`enhanced-state ${signal.latest?.clipping ? 'clip-label' : ''}`}>{signal.latest?.clipping ? 'CLIP' : signal.ended ? '入力終了' : signal.target.detected === false ? '再検出待ち' : !signal.latest ? '準備中' : adaptive && signal.latest.warming_up ? '学習中' : '強調中'}</span></div>
      <Waveform signal={signal} />
      <div className="enhanced-listen"><button type="button" className={`button-secondary ${selected === signal.target.audio_stream_id ? 'audio-selected' : ''}`}
        aria-label={`音源ID ${signal.target.source_id ?? signal.target.direction_id}（${angle(signal.target.azimuth_deg)}）の${selected === signal.target.audio_stream_id ? '再生を停止' : '強調音声を再生'}`}
        aria-pressed={selected === signal.target.audio_stream_id}
        disabled={selected !== signal.target.audio_stream_id && (!signal.latest || signal.ended || !playback.available(signal.target.audio_stream_id))}
        onClick={() => selected === signal.target.audio_stream_id ? playback.stop() : playback.play(signal.target.audio_stream_id)}>
        {selected === signal.target.audio_stream_id ? '再生を停止' : 'この音声を再生'}</button></div>
      <div className="enhanced-metrics"><span>RMS <strong data-testid="enhanced-rms">{level(signal.latest?.rms_dbfs)}</strong> dBFS</span>
        <span>PEAK <strong>{level(signal.latest?.peak_dbfs)}</strong> dBFS</span></div>
      <div className="enhanced-foot"><span>方向ID {signal.target.direction_id} · 直近2秒</span><span>{signal.latest ? `${(signal.latest.sample_end / signal.latest.sample_rate).toFixed(2)} s` : '—'}
        {signal.dropped > 0 ? ` · 受信欠落 ${signal.dropped} 件` : ''}</span></div>
      <SourceTranscript target={signal.target} config={config} transcription={transcription} ended={signal.ended} />
    </article>)}</div> : <p className="enhanced-empty">{enabled === false ? 'サーバーでGSC音声の配信が無効になっています。' : !config?.gsc ? 'GSC音声の配信設定を待っています。' : '音源を検出すると、その方向を強調した音声波形とレベルを表示します。'}</p>}
    {enabled && <p className="card-note">各方向の「この音声を再生」で、選択した強調音声を聴けます。表示の一時停止中も再生は続きます。波形・レベルは再生音量を変える前の値です。</p>}
    {enabled && <p className="card-note">ここに表示・再生している強調音声と同じものを、「テキスト化」を有効にした音源について書き起こしサーバーへ送り、音源IDごとに書き起こします。設定は接続中の全画面で共有され、表示の一時停止中や画面を閉じた後も送信を続けます。停止するにはチェックを外してください。</p>}
    <CompletedSources transcription={transcription} enhanced={enhanced} sourceHistory={sourceHistory} />
  </section>;
}
