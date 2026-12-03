import { useEffect, useMemo, useRef, useState } from 'react';
import { PCMStreamPlayer } from './pcmPlayer.js';

export function useAudioPlayback() {
  const [state, setState] = useState({ phase: 'stopped', error: null, message: null, target: null, volume: .8 });
  const player = useRef(null);
  if (!player.current) player.current = new PCMStreamPlayer({ onChange: setState });
  useEffect(() => () => player.current.close(), []);
  const controls = useMemo(() => ({
    play: (id) => player.current.play(id),
    stop: () => player.current.stop(),
    setVolume: (value) => player.current.setVolume(value),
    available: (id) => player.current.targets.has(id),
    receiver: {
      reset: (message) => player.current.reset(message),
      targets: (targets) => player.current.updateTargets(targets),
      packet: (packet) => player.current.push(packet),
    },
  }), []);
  return { ...state, ...controls };
}
