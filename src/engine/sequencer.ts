import { SequencerCue } from './types';

export interface SequencerTickState {
  activeIndex: number;
  nextIndex: number;
  elapsedInCue: number;
  fadeProgress: number; // 0 during hold, ramps 0..1 during fade window at end of cue
  cueChanged: boolean;
  finished: boolean;
}

/**
 * Pure deterministic step function for the timeline cue sequencer.
 */
export function stepCueSequencer(
  cues: SequencerCue[],
  activeIndex: number,
  elapsedInCue: number,
  dt: number,
  looping: boolean,
): SequencerTickState {
  if (cues.length === 0) {
    return {
      activeIndex: 0,
      nextIndex: 0,
      elapsedInCue: 0,
      fadeProgress: 0,
      cueChanged: false,
      finished: true,
    };
  }

  const safeIdx = Math.max(0, Math.min(cues.length - 1, activeIndex));
  const curCue = cues[safeIdx];
  const dur = Math.max(1, curCue.durationSec);
  const fade = Math.max(0.2, Math.min(dur * 0.85, curCue.fadeSec));

  let nextElapsed = elapsedInCue + Math.max(0, dt);
  let nextActive = safeIdx;
  let cueChanged = false;
  let finished = false;

  if (nextElapsed >= dur) {
    if (safeIdx + 1 < cues.length) {
      nextActive = safeIdx + 1;
      nextElapsed -= dur;
      cueChanged = true;
    } else if (looping) {
      nextActive = 0;
      nextElapsed -= dur;
      cueChanged = true;
    } else {
      nextElapsed = dur;
      finished = true;
    }
  }

  const activeCue = cues[nextActive];
  const activeDur = Math.max(1, activeCue.durationSec);
  const activeFade = Math.max(0.2, Math.min(activeDur * 0.85, activeCue.fadeSec));
  const hasNext = nextActive + 1 < cues.length || looping;
  const nextIdx = hasNext ? (nextActive + 1) % cues.length : nextActive;

  let fadeProgress = 0;
  if (hasNext && !finished && nextElapsed > activeDur - activeFade) {
    fadeProgress = Math.max(0, Math.min(1, (nextElapsed - (activeDur - activeFade)) / activeFade));
  }

  return {
    activeIndex: nextActive,
    nextIndex: nextIdx,
    elapsedInCue: nextElapsed,
    fadeProgress,
    cueChanged,
    finished,
  };
}
