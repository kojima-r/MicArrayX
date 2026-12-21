import React, { useEffect, useRef, useState } from 'react';

const fields = [
  { key: 'input_gain_db', title: '入力ゲイン', name: 'input-gain-db', unit: 'dB', step: 0.5 },
  { key: 'min_freq', title: '最低周波数', name: 'min-freq', unit: 'Hz', min: 0 },
  { key: 'max_freq', title: '最高周波数', name: 'max-freq', unit: 'Hz', min: 0 },
  { key: 'music_src_num', title: '想定音源数', name: 'music-src-num', unit: '音源', min: 1, step: 1 },
  { key: 'thresh', title: '検出閾値', name: 'thresh', unit: 'dB' },
  { key: 'min_deg', title: '探索する最小方位', name: 'min-deg', unit: '°', min: -180, max: 180 },
  { key: 'max_deg', title: '探索する最大方位', name: 'max-deg', unit: '°', min: -180, max: 180 },
  { key: 'max_diff_deg', title: '追跡の角度差', name: 'max_diff_deg', unit: '°', min: 0, max: 180 },
  { key: 'min_interval_seconds', title: 'IDを保持する無音時間', name: 'min_interval_seconds', unit: '秒', min: 0 },
];

// Older servers have no input gain; show only the parameters they report.
const available = config => fields.filter(({ key }) => key in (config?.parameters ?? {}));
const gainRange = config => [config?.input_gain?.min_db ?? -40, config?.input_gain?.max_db ?? 40];

function validate(values, config) {
  if (Object.values(values).some(value => !Number.isFinite(value))) return 'すべての項目に数値を入力してください。';
  const [minGain, maxGain] = gainRange(config);
  if ('input_gain_db' in values && (values.input_gain_db < minGain || values.input_gain_db > maxGain)) {
    return `入力ゲインは${minGain}〜${maxGain} dBにしてください。`;
  }
  if (!(0 <= values.min_freq && values.min_freq < values.max_freq && values.max_freq <= config.sample_rate / 2)) {
    return `周波数は 0 ≤ min-freq < max-freq ≤ ${config.sample_rate / 2} Hz にしてください。`;
  }
  if (!Number.isInteger(values.music_src_num) || values.music_src_num < 1 || values.music_src_num >= config.channels) {
    return `想定音源数は1〜${config.channels - 1}の整数にしてください。`;
  }
  if ('min_deg' in values && !(-180 <= values.min_deg && values.min_deg < values.max_deg && values.max_deg <= 180)) {
    return '方位は −180 ≤ min-deg < max-deg ≤ 180° にしてください。';
  }
  if (values.max_diff_deg < 0 || values.max_diff_deg > 180) return '追跡の角度差は0〜180°にしてください。';
  if (values.min_interval_seconds < 0) return '無音時間は0秒以上にしてください。';
  return null;
}

// 条件（閾値・探索方位・想定音源数・追跡）を満たして定位された音源を、すべて書き起こす。
// サーバー側の状態なので、画面を閉じても新しく定位した音源の書き起こしを始め続ける。
function TranscribeAll({ config, transcription }) {
  if (!transcription) return null;
  const available = config?.transcription?.available;
  const pending = transcription.autoAllPending;
  const checked = pending ? pending.enabled : transcription.autoAll;
  const disabled = Boolean(pending) || (!checked && (!available || !transcription.connected));
  return <div className="transcribe-all">
    <label htmlFor="transcribe-all"><input id="transcribe-all" type="checkbox" checked={checked} disabled={disabled}
      aria-label="定位した音源をすべてテキスト化" onChange={event => transcription.setAutoAll(event.target.checked)} />
      <span>定位した音源をすべてテキスト化<small>transcribe-all</small></span></label>
    <span className="muted" aria-live="polite">{pending ? '変更中…' : checked ? 'ON' : 'OFF'}</span>
    {transcription.autoAllError && <p className="audio-error transcript-message" role="alert">{transcription.autoAllError}</p>}
    {!available && config && <p className="transcript-message">{config.transcription?.reason || 'このサーバーは書き起こしに対応していません。'}</p>}
    <p className="parameter-note">ONの間は、上の条件を満たして定位された音源をすべて書き起こします（同時8音源まで）。
      各音源の「テキスト化」を外した音源は再開しません。OFFにすると、この設定で始めた書き起こしだけを止めます。</p>
  </div>;
}

export default function RuntimeSettings({ config, baseUrl, onApplied, transcription }) {
  const supported = Boolean(config?.parameters);
  const [draft, setDraft] = useState(() => Object.fromEntries(fields.map(({ key }) => [key, String(config?.parameters?.[key] ?? '')])));
  const [phase, setPhase] = useState('idle');
  const [message, setMessage] = useState(null);
  const server = useRef(config), dirty = useRef({}), inFlight = useRef(false);
  const timer = useRef(null), controller = useRef(null), alive = useRef(true);
  const lastEdit = useRef(0), send = useRef(null);
  const schedule = (immediate = false) => {
    clearTimeout(timer.current);
    timer.current = setTimeout(() => send.current(), immediate ? 0 : Math.max(0, 250 - (Date.now() - lastEdit.current)));
  };

  useEffect(() => {
    alive.current = true;
    return () => { alive.current = false; clearTimeout(timer.current); controller.current?.abort(); };
  }, []);

  useEffect(() => {
    if (!config?.parameters || (server.current?.config_revision ?? -1) > config.config_revision) return;
    server.current = config;
    setDraft(previous => Object.fromEntries(fields.map(({ key }) => [key,
      key in dirty.current ? previous[key] : String(config.parameters[key] ?? '')])));
    if (Object.keys(dirty.current).length) schedule();
  }, [config]);

  send.current = async () => {
    if (inFlight.current || !server.current?.parameters || !alive.current) return;
    const snapshot = { ...dirty.current };
    if (!Object.keys(snapshot).length) return;
    const patch = Object.fromEntries(Object.entries(snapshot).map(([key, value]) => [key, value.trim() === '' ? NaN : Number(value)]));
    const values = { ...server.current.parameters, ...patch };
    const invalid = validate(values, server.current);
    if (invalid) { setPhase('invalid'); setMessage(invalid); return; }
    for (const key of Object.keys(patch)) if (patch[key] === server.current.parameters[key]) delete patch[key];
    if (!Object.keys(patch).length) {
      for (const key of Object.keys(snapshot)) if (dirty.current[key] === snapshot[key]) delete dirty.current[key];
      setPhase('applied'); setMessage(null); return;
    }
    inFlight.current = true;
    controller.current = new AbortController();
    setPhase('saving'); setMessage(null);
    let success = false;
    try {
      const response = await fetch(`${baseUrl.replace(/\/$/, '')}/api/config`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch), signal: controller.current.signal,
      });
      const updated = await response.json();
      if (!response.ok) throw new Error(updated.error || '設定の反映に失敗しました。');
      if (!updated.parameters || updated.stream_id !== server.current.stream_id) throw new Error('サーバーが切り替わりました。再接続してください。');
      if (!alive.current) return;
      if (updated.config_revision >= server.current.config_revision) server.current = updated;
      onApplied(updated);
      for (const key of Object.keys(snapshot)) if (dirty.current[key] === snapshot[key]) delete dirty.current[key];
      setDraft(previous => Object.fromEntries(fields.map(({ key }) => [key,
        key in dirty.current ? previous[key] : String(server.current.parameters[key] ?? '')])));
      success = true;
      setPhase(Object.keys(dirty.current).length ? 'editing' : 'applied');
    } catch (error) {
      if (alive.current && error.name !== 'AbortError') {
        setPhase('error'); setMessage(error.message || '設定の反映に失敗しました。');
      }
    } finally {
      inFlight.current = false;
      controller.current = null;
      const editedDuringRequest = Object.entries(dirty.current).some(([key, value]) => snapshot[key] !== value);
      if (alive.current && Object.keys(dirty.current).length && (success || editedDuringRequest)) schedule();
    }
  };

  const change = (key, value) => {
    dirty.current[key] = value;
    lastEdit.current = Date.now();
    setDraft(previous => ({ ...previous, [key]: value }));
    setPhase('editing'); setMessage(null); schedule();
  };
  const labels = { idle: '接続先の設定', editing: '入力中', saving: '反映中…', applied: '反映済み', invalid: '入力を確認', error: '反映エラー' };

  return <section className="card runtime-settings" aria-label="入力ゲイン・定位・追跡パラメータ">
    <div className="section-heading"><div><span className="eyebrow">LIVE PARAMETERS</span><h2>入力ゲイン・定位・追跡の設定</h2></div>
      <span className={`parameter-status parameter-${phase}`} aria-live="polite">{labels[phase]}</span></div>
    <fieldset disabled={!supported} className="parameter-fields"><legend className="visually-hidden">処理パラメータ</legend>
      {(supported ? available(config) : fields).map(field => <label key={field.key} htmlFor={`parameter-${field.key}`}><span>{field.title}<small>{field.name}</small></span>
        <div className="parameter-input"><input id={`parameter-${field.key}`} aria-label={field.name} type="number"
          min={field.key === 'input_gain_db' ? gainRange(config)[0] : field.min}
          max={field.key === 'input_gain_db' ? gainRange(config)[1] : field.max ?? (config && field.key === 'music_src_num' ? config.channels - 1
            : config && ['min_freq', 'max_freq'].includes(field.key) ? config.sample_rate / 2 : undefined)}
          step={field.step ?? 'any'} value={draft[field.key]} onChange={event => change(field.key, event.target.value)} />
          <span>{field.unit}</span></div></label>)}
    </fieldset>
    <TranscribeAll config={config} transcription={transcription} />
    {message && <div className="parameter-message" role="alert">{message}
      {phase === 'error' && <button type="button" className="button-secondary" onClick={() => schedule(true)}>再試行</button>}</div>}
    <p className="parameter-note">{supported ? '入力後、自動で反映します。設定は接続中のすべての画面で共有されます。'
      : config ? 'このサーバーは画面からの設定変更に対応していません。' : 'サーバーの設定を受信すると変更できます。'}</p>
  </section>;
}
