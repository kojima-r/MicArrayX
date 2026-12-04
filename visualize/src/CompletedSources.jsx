import React from 'react';
import { TranscriptText } from './SourceTranscript.jsx';

const angle = value => Number.isFinite(value) ? `${Math.abs(value) < .05 ? '0.0' : value.toFixed(1)}°` : '—';

function Direction({ value, undefinedMean = false }) {
  if (!value) return <span>{undefinedMean ? '算出不可' : '—'}</span>;
  return <><span>{angle(value.azimuth_deg)}</span><small>仰角 {angle(value.elevation_deg)}</small></>;
}

export default function CompletedSources({ transcription, enhanced, sourceHistory }) {
  const allSessions = transcription?.sessions ?? [];
  const summaries = sourceHistory?.sources ?? [];
  const recorded = new Set(summaries.map(source => source.source_id));
  const active = new Set(Object.values(enhanced).filter(signal => !signal.ended).map(signal => signal.target.audio_stream_id));
  // Retain transcripts from older servers or histories pruned independently of
  // ASR sessions. Unknown statistics remain visibly unknown.
  const legacy = new Map();
  for (const session of allSessions) {
    if (!recorded.has(session.source_id) && !active.has(session.audio_stream_id))
      legacy.set(session.audio_stream_id, { source_id: session.source_id, audio_stream_id: session.audio_stream_id });
  }
  const completed = [...summaries, ...legacy.values()];
  if (!completed.length) return null;
  return <details className="retired-transcripts" open><summary>検知完了した音源</summary>
    <p className="completed-note">平均パワーは検出窓のMUSICパワーを線形平均した値です。方向は方位角と仰角で表示します。</p>
    <div className="completed-sources">{completed.map(source => {
      const sessions = allSessions.filter(session => source.audio_stream_id
        ? session.audio_stream_id === source.audio_stream_id : session.source_id === source.source_id);
      const finalizing = sessions.some(session => session.state === 'finishing');
      return <article key={`${source.source_id}/${source.audio_stream_id ?? 'localization'}`}
        className="completed-source" data-testid="retired-transcript" data-source-id={source.source_id}>
        <div className="completed-heading"><h3>音源 {source.source_id}</h3>
          {Number.isFinite(source.observation_count) && <span className="muted">検出 {source.observation_count} 窓</span>}</div>
        <dl className="completed-metrics">
          <div><dt>平均パワー（MUSIC）</dt><dd data-testid="completed-power">{Number.isFinite(source.mean_power_db) ? `${source.mean_power_db.toFixed(1)} dB` : '—'}</dd></div>
          <div><dt><span>トラッキング</span><span>開始時の方向</span></dt><dd data-testid="completed-start"><Direction value={source.start_direction} /></dd></div>
          <div><dt>終了時の方向</dt><dd data-testid="completed-end"><Direction value={source.end_direction} /></dd></div>
          <div><dt>平均方向</dt><dd data-testid="completed-mean"><Direction value={source.mean_direction}
            undefinedMean={source.mean_direction === null && source.observation_count > 0} /></dd></div>
        </dl>
        <h4>書き起こし</h4>
        <TranscriptText sessions={sessions} emptyText={finalizing ? '最後のテキストを確定しています。' : '書き起こしなし'} />
        {!source.observation_count && <p className="completed-note">この音源の統計情報はありません。</p>}
        {sessions.at(-1)?.error && <p className="audio-error">{sessions.at(-1).error}</p>}
      </article>;
    })}</div>
  </details>;
}
