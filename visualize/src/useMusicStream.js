import { useCallback, useEffect, useRef, useState } from 'react';
import { useAudioPlayback } from './useAudioPlayback.js';

export function useMusicStream(baseUrl, connectionId, paused) {
  const playback = useAudioPlayback();
  const audioReceiver = playback.receiver;
  const [config, setConfig] = useState(null);
  const [status, setStatus] = useState(null);
  const [transport, setTransport] = useState('connecting');
  const [latest, setLatest] = useState(null);
  const [history, setHistory] = useState([]);
  const [enhanced, setEnhanced] = useState({});
  const [transcription, setTranscription] = useState({ sessions: [] });
  const [sourceHistory, setSourceHistory] = useState({ sources: [] });
  const [transcriptionPending, setTranscriptionPending] = useState({});
  const [transcriptionErrors, setTranscriptionErrors] = useState({});
  // 「定位した音源をすべてテキスト化」の切り替え中/失敗。状態そのものはサーバーの
  // transcription スナップショット（auto_all）が持ち、全画面で共有される。
  const [autoAllPending, setAutoAllPending] = useState(null);
  const [autoAllError, setAutoAllError] = useState(null);
  const [skipped, setSkipped] = useState(0);
  const [error, setError] = useState(null);
  const pausedRef = useRef(paused);
  const configConsumer = useRef(() => {});
  const transcriptionControl = useRef(async () => {});
  const autoAllControl = useRef(async () => {});
  const selectTranscription = useCallback((id, enabled) => transcriptionControl.current(id, enabled), []);
  const setTranscribeAll = useCallback(enabled => autoAllControl.current(enabled), []);
  const acceptConfig = useCallback(next => configConsumer.current(next), []);
  pausedRef.current = paused;

  useEffect(() => {
    let epoch = null;
    let currentConfig = null;
    let refresh = null;
    let transcriptionRefresh = null;
    let transcriptionRevision = -1;
    let sourceHistoryRevision = -1;
    let sourceHistoryRefresh = null;
    let disposed = false;
    const refreshController = new AbortController();
    let lastSequence = null;
    let active = new Map();
    const audioSequences = new Map();
    setConfig(null);
    setStatus(null);
    setLatest(null);
    setHistory([]);
    setEnhanced({});
    setTranscription({ sessions: [] });
    setSourceHistory({ sources: [] });
    setTranscriptionPending({});
    setTranscriptionErrors({});
    setAutoAllPending(null);
    setAutoAllError(null);
    setSkipped(0);
    setError(null);
    setTransport('connecting');
    const source = new EventSource(`${baseUrl.replace(/\/$/, '')}/api/events`);
    source.onopen = () => { setTransport('connected'); setError(null); };
    source.onerror = () => {
      setTransport('reconnecting');
      audioReceiver.reset('サーバーとの接続が切れたため、再生を停止しました。');
    };

    const listen = (name, consume) => source.addEventListener(name, (event) => {
      try {
        consume(JSON.parse(event.data));
      } catch {
        setError('配信データを読み取れません。接続先とサーバーのバージョンを確認してください。');
      }
    });
    const consumeConfig = (next) => {
      if (next.stream_id === epoch && (next.config_revision ?? 0) < (currentConfig?.config_revision ?? 0)) return;
      if (epoch !== next.stream_id) {
        epoch = next.stream_id;
        lastSequence = null;
        setLatest(null);
        setHistory([]);
        setEnhanced({});
        setTranscription({ sessions: [] });
        setSourceHistory({ sources: [] });
        setTranscriptionPending({});
        setTranscriptionErrors({});
        setAutoAllPending(null);
        setAutoAllError(null);
        transcriptionRevision = -1;
        sourceHistoryRevision = -1;
        active = new Map();
        audioSequences.clear();
        audioReceiver.reset();
        setSkipped(0);
      }
      currentConfig = next;
      setConfig(next);
      setError(null);
    };
    configConsumer.current = consumeConfig;
    listen('config', consumeConfig);
    const consumeTranscription = next => {
      if (next.stream_id !== epoch || next.revision < transcriptionRevision) return;
      if (!Array.isArray(next.sessions)) throw new Error('Invalid transcription snapshot');
      transcriptionRevision = next.revision;
      setTranscription(next);
    };
    listen('transcription', consumeTranscription);
    const consumeSourceHistory = next => {
      if (next.stream_id !== epoch || next.revision < sourceHistoryRevision) return;
      if (!Array.isArray(next.sources)) throw new Error('Invalid source history snapshot');
      sourceHistoryRevision = next.revision;
      setSourceHistory(next);
    };
    listen('source_history', consumeSourceHistory);
    transcriptionControl.current = async (id, enabled) => {
      const requestEpoch = epoch;
      setTranscriptionPending(previous => ({ ...previous, [id]: { enabled } }));
      setTranscriptionErrors(previous => ({ ...previous, [id]: null }));
      try {
        const response = await fetch(`${baseUrl.replace(/\/$/, '')}/api/transcription`, {
          method: 'PATCH', headers: { 'Content-Type': 'application/json' }, signal: refreshController.signal,
          body: JSON.stringify({ stream_id: requestEpoch, audio_stream_id: id, enabled }),
        });
        const next = await response.json();
        if (!response.ok) throw new Error(next.error || '書き起こしの設定に失敗しました。');
        if (!disposed && requestEpoch === epoch) consumeTranscription(next);
      } catch (error) {
        if (!disposed && requestEpoch === epoch && error.name !== 'AbortError')
          setTranscriptionErrors(previous => ({ ...previous, [id]: error.message }));
      } finally {
        if (!disposed && requestEpoch === epoch) setTranscriptionPending(previous => ({ ...previous, [id]: false }));
      }
    };
    autoAllControl.current = async enabled => {
      const requestEpoch = epoch;
      setAutoAllPending({ enabled });
      setAutoAllError(null);
      try {
        const response = await fetch(`${baseUrl.replace(/\/$/, '')}/api/transcription`, {
          method: 'PATCH', headers: { 'Content-Type': 'application/json' }, signal: refreshController.signal,
          body: JSON.stringify({ stream_id: requestEpoch, auto_all: enabled }),
        });
        const next = await response.json();
        if (!response.ok) throw new Error(next.error || '一括テキスト化の切り替えに失敗しました。');
        if (!disposed && requestEpoch === epoch) consumeTranscription(next);
      } catch (error) {
        if (!disposed && requestEpoch === epoch && error.name !== 'AbortError') setAutoAllError(error.message);
      } finally {
        if (!disposed && requestEpoch === epoch) setAutoAllPending(null);
      }
    };
    listen('status', (next) => {
      setStatus(next);
      if (['error', 'stopped'].includes(next.state)) audioReceiver.reset('音声入力が停止したため、再生を停止しました。');
    });
    const consumeFrame = (frame) => {
      if (!frame.result || !Array.isArray(frame.result.power_db)) throw new Error('Invalid frame');
      if (frame.stream_id !== epoch) return;
      if ((frame.source_history_revision ?? -1) > sourceHistoryRevision && !sourceHistoryRefresh) {
        sourceHistoryRefresh = fetch(`${baseUrl.replace(/\/$/, '')}/api/source-history`, { signal: refreshController.signal })
          .then(async response => {
            if (!response.ok) throw new Error('検知完了した音源の同期に失敗しました。');
            const next = await response.json();
            if (!disposed) consumeSourceHistory(next);
          }).catch(error => { if (!disposed && error.name !== 'AbortError') setError(error.message); })
          .finally(() => { sourceHistoryRefresh = null; });
      }
      if ((frame.transcription_revision ?? -1) > transcriptionRevision && !transcriptionRefresh) {
        transcriptionRefresh = fetch(`${baseUrl.replace(/\/$/, '')}/api/transcription`, { signal: refreshController.signal })
          .then(async response => {
            if (!response.ok) throw new Error('書き起こしの同期に失敗しました。');
            const next = await response.json();
            if (!disposed) consumeTranscription(next);
          }).catch(error => { if (!disposed && error.name !== 'AbortError') setError(error.message); })
          .finally(() => { transcriptionRefresh = null; });
      }
      const revision = frame.config_revision ?? 0;
      if (revision < (currentConfig?.config_revision ?? 0)) return;
      if (revision > (currentConfig?.config_revision ?? 0)) {
        // A bounded SSE queue may drop a config event for a slow viewer.
        // Recover the current settings before showing its newer results.
        if (!refresh) refresh = fetch(`${baseUrl.replace(/\/$/, '')}/api/config`, { signal: refreshController.signal })
          .then(async response => {
            if (!response.ok) throw new Error('設定の同期に失敗しました。');
            const next = await response.json();
            if (!disposed && next.stream_id === epoch) consumeConfig(next);
          }).finally(() => { refresh = null; });
        refresh.then(() => {
          if (!disposed && revision === (currentConfig?.config_revision ?? 0)) consumeFrame(frame);
        }).catch(error => { if (!disposed && error.name !== 'AbortError') setError(error.message); });
        return;
      }
      if (lastSequence !== null && frame.sequence <= lastSequence) return;
      if (lastSequence !== null && frame.sequence > lastSequence + 1) {
        setSkipped((count) => count + frame.sequence - lastSequence - 1);
      }
      lastSequence = frame.sequence;
      active = new Map((frame.enhanced_sources ?? []).map((target) => [target.audio_stream_id, target]));
      audioReceiver.targets([...active.values()]);
      for (const id of audioSequences.keys()) if (!active.has(id)) audioSequences.delete(id);
      if (!pausedRef.current) {
        setLatest(frame);
        setHistory((items) => [...items, frame].slice(-180));
        setEnhanced((previous) => Object.fromEntries([...active].map(([id, target]) =>
          [id, previous[id] ? { ...previous[id], target } : { target, packets: [], latest: null, dropped: 0 }])));
      }
    };
    listen('frame', consumeFrame);
    listen('audio', (packet) => {
      if (packet.stream_id !== epoch || !active.has(packet.audio_stream_id)) return;
      if (!Array.isArray(packet.waveform?.min) || !Array.isArray(packet.waveform?.max)
          || packet.waveform.min.length !== packet.waveform.max.length
          || packet.sample_end - packet.sample_start !== packet.sample_count) throw new Error('Invalid audio');
      const id = packet.audio_stream_id;
      const previousSequence = audioSequences.get(id);
      if (previousSequence != null && packet.sequence <= previousSequence) return;
      audioSequences.set(id, packet.sequence);
      // Audio continues while drawing is paused. Only the selected direction
      // is decoded; PCM is never put into React's waveform history.
      audioReceiver.packet(packet);
      if (pausedRef.current) return;
      const dropped = previousSequence == null ? 0 : Math.max(0, packet.sequence - previousSequence - 1);
      // Keep only the compact envelope, rather than the base64 PCM, in UI history.
      const { pcm_base64, ...display } = packet;
      const target = active.get(id);
      setEnhanced((previous) => {
        const current = previous[id] ?? { target, packets: [], latest: null, dropped: 0 };
        const packets = [...current.packets, ...(packet.sample_count ? [display] : [])]
          .filter((item) => item.sample_end > packet.sample_end - packet.sample_rate * 2).slice(-128);
        return { ...previous, [id]: { target, packets,
          latest: packet.sample_count ? display : current.latest,
          dropped: current.dropped + dropped, ended: packet.ended } };
      });
    });
    return () => {
      disposed = true;
      refreshController.abort();
      configConsumer.current = () => {};
      transcriptionControl.current = async () => {};
      autoAllControl.current = async () => {};
      source.close(); audioReceiver.reset();
    };
  }, [baseUrl, connectionId, audioReceiver]);

  return { config, status, transport, latest, history, enhanced, playback, acceptConfig, skipped, error, sourceHistory,
    transcription: { ...transcription, pending: transcriptionPending, errors: transcriptionErrors,
      select: selectTranscription, connected: transport === 'connected' && status?.state === 'running',
      autoAll: Boolean(transcription.auto_all), autoAllPending, autoAllError, setAutoAll: setTranscribeAll },
    clearHistory: () => { setHistory([]); setEnhanced((items) => Object.fromEntries(
      Object.entries(items).map(([id, item]) => [id, { ...item, packets: [] }]))); } };
}
