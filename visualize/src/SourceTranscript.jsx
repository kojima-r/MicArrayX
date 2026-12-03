import React, { useEffect, useRef } from 'react';

const stateLabel = {
  connecting: 'APIに接続中', streaming: '書き起こし中', finishing: '最後のテキストを確定中',
  stopped: '書き起こし停止', error: '書き起こしエラー',
};

export function TranscriptText({ sessions }) {
  const element = useRef(null);
  const follow = useRef(true);
  useEffect(() => {
    if (follow.current && element.current) element.current.scrollTop = element.current.scrollHeight;
  }, [sessions]);
  const items = sessions.flatMap(session => session.utterances.map(item => ({ ...item, session: session.session_id })));
  return <div ref={element} className="transcript-text" aria-live="polite" aria-relevant="text additions" data-testid="transcript-text"
    onScroll={event => { const node = event.currentTarget; follow.current = node.scrollHeight - node.scrollTop - node.clientHeight < 36; }}>
    {items.some(item => item.text) ? items.map(item => item.text && <p key={`${item.session}/${item.item_id}`}
      className={item.final ? 'transcript-final' : 'transcript-partial'} data-final={item.final}>
      <span className="transcript-kind">{item.final ? '確定' : '途中'}</span>{item.text}</p>)
      : <p className="muted transcript-empty">{sessions.some(session => session.enabled) ? '発話を待っています。' : '書き起こしは無効です。'}</p>}
  </div>;
}

export default function SourceTranscript({ target, config, transcription, ended }) {
  const id = target.audio_stream_id;
  const sessions = (transcription?.sessions ?? []).filter(session => session.audio_stream_id === id);
  const current = sessions.at(-1);
  const available = config?.transcription?.available;
  const pending = transcription?.pending[id];
  const enabled = pending ? pending.enabled : Boolean(current?.enabled);
  const error = transcription?.errors[id] || current?.error;
  return <div className="source-transcript" data-testid="source-transcript">
    <div className="transcript-controls"><label>
      <input type="checkbox" checked={enabled} aria-label={`音源ID ${target.source_id} のテキスト化`}
        disabled={Boolean(pending) || (!enabled && (!available || ended || !transcription?.connected || current?.state === 'finishing'))}
        onChange={event => transcription.select(id, event.target.checked)} />テキスト化</label>
      <span className="muted" aria-live="polite">{pending ? '変更中…' : current ? stateLabel[current.state] : 'OFF'}</span>
    </div>
    {!available && <p className="transcript-message">{config?.transcription?.reason || '書き起こしに対応したサーバーへ接続してください。'}</p>}
    {error && <p className="audio-error transcript-message" role="alert">{error}</p>}
    <TranscriptText sessions={sessions} />
  </div>;
}

export function RetiredTranscripts({ transcription, enhanced }) {
  const active = new Set(Object.keys(enhanced));
  const retired = (transcription?.sessions ?? []).filter(session => !active.has(session.audio_stream_id));
  if (!retired.length) return null;
  const sources = [...new Set(retired.map(session => session.audio_stream_id))];
  return <details className="retired-transcripts" open><summary>終了した音源の書き起こし</summary>
    {sources.map(id => {
      const sessions = retired.filter(session => session.audio_stream_id === id);
      return <div key={id} data-testid="retired-transcript"><h3>音源 {sessions[0].source_id}</h3>
        <TranscriptText sessions={sessions} />
        {sessions.at(-1)?.error && <p className="audio-error">{sessions.at(-1).error}</p>}
      </div>;
    })}
  </details>;
}
