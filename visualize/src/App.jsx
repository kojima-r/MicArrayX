import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useMusicStream } from './useMusicStream.js';
import EnhancedSignals from './EnhancedSignals.jsx';
import RuntimeSettings from './RuntimeSettings.jsx';

const degrees = (value) => value == null ? '—' : `${Math.abs(value) < 0.05 ? 0 : value.toFixed(1)}°`;
const normalizeAngle = (value) => ((value + 180) % 360 + 360) % 360 - 180;
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const colors = Array.from({ length: 256 }, (_, index) => {
  const t = index / 255;
  const stops = [[12, 22, 38], [30, 70, 115], [31, 147, 151], [93, 225, 184], [255, 216, 123]];
  const at = Math.min(3, Math.floor(t * 4));
  const blend = t * 4 - at;
  return `rgb(${stops[at].map((value, axis) => Math.round(value + (stops[at + 1][axis] - value) * blend)).join(',')})`;
});

function SectionTitle({ eyebrow, title, children }) {
  return <div className="section-heading"><div><span className="eyebrow">{eyebrow}</span><h2>{title}</h2></div>{children}</div>;
}

function Spectrum({ columns, latest, maxDb, threshold, range }) {
  const container = useRef(null);
  const [width, setWidth] = useState(840);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(280, entry.contentRect.width)));
    observer.observe(container.current);
    return () => observer.disconnect();
  }, []);
  const height = 268;
  const area = { left: 46, right: width - 22, top: 26, bottom: 220 };
  const powers = latest?.result.power_db ?? [];
  const x = (angle) => area.left + (angle + 180) / 360 * (area.right - area.left);
  const y = (power) => area.bottom - clamp(power / maxDb, 0, 1) * (area.bottom - area.top);
  // Directions outside the azimuth search range are not computed (null).
  const points = columns.filter((column) => powers[column.index] != null).map((column) => [x(column.angle), y(powers[column.index])]);
  const [minDeg, maxDeg] = range ?? [-180, 180];
  const excluded = [[-180, minDeg], [maxDeg, 180]].filter(([from, to]) => to > from);
  const line = points.map(([px, py], i) => `${i === 0 ? 'M' : 'L'}${px},${py}`).join(' ');
  const fill = points.length ? `${line} L${points.at(-1)[0]},${area.bottom} L${points[0][0]},${area.bottom} Z` : '';
  return <div className="chart-container" ref={container}>
    <svg viewBox={`0 0 ${width} ${height}`} className="spectrum-chart" role="img" aria-label="方向別MUSICスペクトル">
      <defs><linearGradient id="spectrum-fill" x1="0" y1="0" x2="0" y2="1"><stop stopColor="#5eead4" stopOpacity=".25" /><stop offset="1" stopColor="#5eead4" stopOpacity="0" /></linearGradient></defs>
      {[0, 1, 2, 3, 4].map((tick) => <g key={tick}><line className="grid-line" x1={area.left} x2={area.right} y1={y(tick * maxDb / 4)} y2={y(tick * maxDb / 4)} /><text className="axis-text" x={area.left - 12} y={y(tick * maxDb / 4) + 4} textAnchor="end">{tick * maxDb / 4}</text></g>)}
      {[-180, -90, 0, 90, 180].map((angle) => <g key={angle}><line className="grid-line vertical" x1={x(angle)} x2={x(angle)} y1={area.top} y2={area.bottom} /><text className="axis-text" x={x(angle)} y={area.bottom + 26} textAnchor="middle">{angle}°</text></g>)}
      {excluded.map(([from, to]) => <rect key={from} className="excluded-range" data-testid="excluded-range" x={x(from)} y={area.top} width={x(to) - x(from)} height={area.bottom - area.top} />)}
      {threshold > 0 && threshold <= maxDb && <g><line className="threshold-line" x1={area.left} x2={area.right} y1={y(threshold)} y2={y(threshold)} /><text className="axis-text" x={area.right} y={y(threshold) - 7} textAnchor="end">閾値 {threshold} dB</text></g>}
      {latest && <><path d={fill} fill="url(#spectrum-fill)" /><path d={line} className="spectrum-line" /></>}
      {latest?.result.sources.map((source) => <g key={source.direction_id}><line className="source-guide" x1={x(normalizeAngle(source.azimuth_deg))} x2={x(normalizeAngle(source.azimuth_deg))} y1={y(source.power_db)} y2={area.bottom} /><circle cx={x(normalizeAngle(source.azimuth_deg))} cy={y(source.power_db)} r="4.5" fill="#ffd07a" /></g>)}
      <text className="axis-text" x={area.left} y="13">dB</text>
    </svg>
    {!latest && <div className="chart-empty">音声データを待っています<span>サーバーを起動し、仮想マイクへWAVを送信してください</span></div>}
  </div>;
}

function Direction({ latest }) {
  const position = (angle, radius) => [150 - Math.sin(angle * Math.PI / 180) * radius, 139 - Math.cos(angle * Math.PI / 180) * radius];
  const sources = latest?.result.sources ?? [];
  return <div className="direction-wrap"><svg viewBox="0 0 300 272" role="img" aria-label="音源の推定方向、上が正面0度">
    {[36, 72, 106].map((radius) => <circle key={radius} cx="150" cy="139" r={radius} className="polar-ring" />)}
    {[0, 45, 90, 135].map((angle) => { const a = position(angle, 106), b = position(angle + 180, 106); return <line key={angle} className="grid-line" x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} />; })}
    {[[0, '0° · 正面'], [90, '90°'], [-90, '−90°'], [180, '180°']].map(([angle, label]) => { const p = position(angle, 125); return <text key={angle} className="axis-text" x={p[0]} y={p[1] + 4} textAnchor="middle">{label}</text>; })}
    {sources.map((source, index) => { const p = position(source.azimuth_deg, 89); return <g key={source.direction_id}><line x1="150" y1="139" x2={p[0]} y2={p[1]} stroke={index === 0 ? '#ffd07a' : '#5eead4'} strokeWidth="2" /><circle cx={p[0]} cy={p[1]} r="11" fill={index === 0 ? '#ffd07a' : '#5eead4'} fillOpacity=".15" /><circle cx={p[0]} cy={p[1]} r="5" fill={index === 0 ? '#ffd07a' : '#5eead4'} /></g>; })}
    <circle cx="150" cy="139" r="9" fill="#172a3c" stroke="#7a91aa" /><circle cx="150" cy="139" r="3" fill="#9db5cc" />
  </svg><div className="direction-caption">{sources.length ? 'マイクアレイを中心とした到来方向' : '閾値を超えた音源を検出すると表示します'}</div></div>;
}

function History({ columns, history, maxDb }) {
  const canvas = useRef(null);
  useEffect(() => {
    const element = canvas.current;
    const draw = () => {
      const width = element.clientWidth;
      const height = element.clientHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      element.width = Math.round(width * dpr);
      element.height = Math.round(height * dpr);
      const context = element.getContext('2d');
      context.scale(dpr, dpr);
      context.fillStyle = '#0c1626';
      context.fillRect(0, 0, width, height);
      if (!columns.length) return;
      const rowHeight = height / Math.max(history.length, 1);
      history.forEach((frame, row) => columns.forEach((column, col) => {
        const power = frame.result.power_db[column.index] ?? 0;
        context.fillStyle = colors[Math.round(clamp(power / maxDb, 0, 1) * 255)];
        // Place candidates by their physical azimuth, even for an irregular grid.
        const previous = col > 0 ? columns[col - 1].angle : columns.at(-1).angle - 360;
        const next = col < columns.length - 1 ? columns[col + 1].angle : columns[0].angle + 360;
        const left = ((previous + column.angle) / 2 + 180) / 360 * width;
        const right = ((next + column.angle) / 2 + 180) / 360 * width;
        const top = row * rowHeight;
        context.fillRect(left, top, Math.ceil(right - left), Math.ceil(rowHeight));
        if (left < 0) context.fillRect(left + width, top, Math.ceil(right - left), Math.ceil(rowHeight));
        if (right > width) context.fillRect(left - width, top, Math.ceil(right - left), Math.ceil(rowHeight));
      }));
    };
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(element);
    return () => observer.disconnect();
  }, [columns, history, maxDb]);
  return <div className="history-wrap"><div className="heatmap-body"><canvas ref={canvas} aria-label="MUSICスペクトルの時系列ヒートマップ" />{history.length === 0 && <div className="heatmap-empty">受信したスペクトルの履歴を表示します</div>}</div><div className="heatmap-axis">{[-180, -90, 0, 90, 180].map((value) => <span key={value}>{value}°</span>)}</div><div className="heatmap-foot"><span>↑ {history[0]?.result.time_start.toFixed(2) ?? '—'} s　↓ 最新 {history.at(-1)?.result.time_end.toFixed(2) ?? '—'} s</span><span className="color-legend">0 <i /> {maxDb} dB</span></div></div>;
}

function InputLevels({ config, latest }) {
  const levels = latest?.levels ?? Array.from({ length: config?.channels ?? 8 }, (_, channel) => ({ channel, rms_dbfs: -120, peak_dbfs: -120 }));
  return <div className="levels"><div className="level-scale"><span>CHANNEL</span><span>RMS · dBFS</span></div>{levels.map((level) => <div className="level-row" key={level.channel}><span className="channel-name">CH {String(level.channel + 1).padStart(2, '0')}</span><div className="meter"><div className={`meter-value ${level.clipping ? 'clipping' : ''}`} style={{ width: `${clamp((level.rms_dbfs + 60) / 60, 0, 1) * 100}%` }} /><i className="meter-peak" style={{ left: `${clamp((level.peak_dbfs + 60) / 60, 0, 1) * 100}%` }} /></div><span className={`level-number ${level.clipping ? 'clip-label' : ''}`}>{level.clipping ? 'CLIP' : level.rms_dbfs <= -120 ? '−∞' : level.rms_dbfs.toFixed(1)}</span></div>)}<p className="card-note">バー：RMS　縦線：ピーク　表示範囲 −60〜0 dBFS</p></div>;
}

export default function App() {
  const [urlInput, setUrlInput] = useState(import.meta.env.VITE_API_URL || '');
  const [baseUrl, setBaseUrl] = useState(import.meta.env.VITE_API_URL || '');
  const [connectionId, setConnectionId] = useState(0);
  const [paused, setPaused] = useState(false);
  const [maxDb, setMaxDb] = useState(80);
  const stream = useMusicStream(baseUrl, connectionId, paused);
  const { config, status, transport, latest, history, enhanced, skipped, error } = stream;
  const columns = useMemo(() => (config?.directions ?? []).map((direction, index) => ({ ...direction, angle: normalizeAngle(direction.azimuth_deg), index })).sort((a, b) => a.angle - b.angle), [config]);
  const sources = latest?.result.sources ?? [];
  const state = transport !== 'connected' ? transport : status?.state ?? 'starting';
  const labels = { connecting: '接続中', reconnecting: '再接続中', starting: '入力準備中', running: '受信中', error: '入力エラー', stopped: '入力停止' };
  const connect = (event) => { event.preventDefault(); setBaseUrl(urlInput.trim()); setConnectionId((value) => value + 1); setPaused(false); };

  return <div className="app-shell">
    <header className="app-header"><a className="brand" href="./" aria-label="MicArrayX ホーム"><span className="brand-mark">{[12, 24, 34, 19, 28].map((height, i) => <i key={i} style={{ height }} />)}</span><span>MicArray<span className="brand-x">X</span><small>ACOUSTIC OBSERVATORY</small></span></a><div className="header-right"><span className="header-caption">ONLINE MUSIC</span><span className={`status-badge status-${state}`} role="status"><i />{labels[state] ?? state}</span></div></header>
    <main>
      <div className="page-heading"><div><div className="eyebrow">LIVE LOCALIZATION</div><h1>音源定位モニター</h1><p>音の到来方向と空間スペクトルを、リアルタイムに。</p></div><div className="capture-clock"><span>CAPTURE TIME</span><strong>{latest ? latest.result.time_end.toFixed(2) : '0.00'}<small>s</small></strong></div></div>
      <section className="connection-bar" aria-label="接続設定"><form onSubmit={connect}><label htmlFor="server-url">配信サーバー</label><input id="server-url" type="url" value={urlInput} onChange={(event) => setUrlInput(event.target.value)} placeholder="同じホスト（既定） / http://127.0.0.1:8000" /><button type="submit" className="button-secondary">再接続</button></form><div className="view-controls"><button className={`button-secondary ${paused ? 'is-paused' : ''}`} onClick={() => setPaused((value) => !value)} aria-pressed={paused}>{paused ? '表示を再開' : '表示を一時停止'}</button><button className="button-quiet" onClick={stream.clearHistory}>履歴をクリア</button></div></section>
      {(status?.error || error || transport === 'reconnecting') && <div className={`notice ${status?.error || error ? 'notice-error' : ''}`} role="alert">{status?.error || error || 'サーバーへの接続を再試行しています。Pythonサーバーの起動と接続先を確認してください。'}</div>}
      {paused && <div className="notice">表示を一時停止しています。音声の処理と配信は続いています。</div>}
      <section className="stats-grid" aria-label="最新の定位情報"><div className="stat"><span>推定方位</span><strong className="accent-amber" data-testid="azimuth">{degrees(sources[0]?.azimuth_deg)}</strong><small>最も強い検出音源</small></div><div className="stat"><span>検出音源</span><strong>{sources.length}<small> sources</small></strong><small>想定音源数 {config?.src_num ?? '—'}</small></div><div className="stat"><span>音声入力</span><strong>{config?.channels ?? '—'}<small> ch / {config ? (config.sample_rate / 1000).toFixed(1) : '—'} kHz</small></strong><small>{config?.device ?? '仮想マイクへ接続中'}</small></div><div className="stat"><span>MUSIC処理時間</span><strong>{latest ? latest.processing_ms.toFixed(1) : '—'}<small> ms</small></strong><small>更新間隔 {config ? (config.update_interval_seconds * 1000).toFixed(0) : '—'} ms</small></div></section>
      <RuntimeSettings key={`${baseUrl}|${connectionId}|${config?.stream_id ?? ''}`} config={config}
        baseUrl={baseUrl} onApplied={stream.acceptConfig} transcription={stream.transcription} />
      <div className="dashboard-grid"><section className="card spectrum-card"><SectionTitle eyebrow="SPATIAL SPECTRUM" title="方向別MUSICスペクトル"><span className="line-legend"><i />MUSIC power</span></SectionTitle><Spectrum columns={columns} latest={latest} maxDb={maxDb} threshold={config?.threshold_db ?? 0} range={config?.parameters?.min_deg == null ? null : [config.parameters.min_deg, config.parameters.max_deg]} /><div className="chart-toolbar"><span>方位角 / azimuth　·　正面 0°</span><label>表示上限 <input type="range" min="40" max="140" step="10" value={maxDb} onChange={(event) => setMaxDb(Number(event.target.value))} />{maxDb} dB</label></div></section>
        <section className="card"><SectionTitle eyebrow="SOURCE DIRECTION" title="音源の到来方向" /><Direction latest={latest} /></section>
        <section className="card history-card"><SectionTitle eyebrow="SPECTRUM HISTORY" title="方位スペクトルの履歴"><span className="muted">{history.length} / 180 窓</span></SectionTitle><History columns={columns} history={history} maxDb={maxDb} /></section>
        <section className="card"><SectionTitle eyebrow="MULTICHANNEL INPUT" title="チャンネル別入力レベル" /><InputLevels config={config} latest={latest} /></section>
      </div>
      <EnhancedSignals config={config} enhanced={enhanced} playback={stream.playback} transcription={stream.transcription} sourceHistory={stream.sourceHistory} />
      <section className="card sources-card"><SectionTitle eyebrow="DETECTED SOURCES" title="最新の定位結果"><span className="muted">閾値 {config?.threshold_db ?? '—'} dB</span></SectionTitle><div className="table-scroll"><table><thead><tr><th>音源ID / 方向ID</th><th>方位角</th><th>仰角</th><th>MUSIC power</th><th>位置 (x, y, z)</th></tr></thead><tbody>{sources.length ? sources.map((source) => <tr key={source.source_id ?? source.direction_id}><td><span className="source-tag">{source.source_id == null ? `D${source.direction_id}` : `S${source.source_id} · D${source.direction_id}`}</span></td><td className="accent-amber">{degrees(source.azimuth_deg)}</td><td>{degrees(source.elevation_deg)}</td><td>{source.power_db.toFixed(1)} dB</td><td className="mono muted">{source.position.map((value) => value.toFixed(2)).join(', ')}</td></tr>) : <tr><td colSpan="5" className="table-empty">{latest ? '閾値を超えた音源はありません' : '定位データを待っています'}</td></tr>}</tbody></table></div></section>
      <footer className="app-footer"><span>MicArrayX <i /> ALSA virtual microphone</span><span>{config ? `FFT ${config.fft_len} · HOP ${config.stft_step} · ${config.min_freq.toFixed(0)}–${config.max_freq_exclusive.toFixed(0)} Hz` : '仮想マイクからのデータを待っています'}</span><span>FRAME {latest?.sequence ?? '—'}{skipped > 0 ? ` · 画面更新省略 ${skipped} 件` : ''}</span></footer>
    </main>
  </div>;
}
