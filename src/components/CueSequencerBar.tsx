import React from 'react';
import {
  ChevronDown,
  ChevronUp,
  Pause,
  Play,
  Plus,
  Repeat,
  X,
} from 'lucide-react';
import { SequencerCue } from '../engine/types';

interface CueSequencerBarProps {
  cues: SequencerCue[];
  activeIndex: number;
  elapsedInCue: number;
  playing: boolean;
  looping: boolean;
  expanded: boolean;
  onToggleExpanded: () => void;
  onTogglePlay: () => void;
  onToggleLoop: () => void;
  onAddCue: () => void;
  onSelectCue: (index: number) => void;
  onRemoveCue: (id: string) => void;
}

export const CueSequencerBar: React.FC<CueSequencerBarProps> = ({
  cues,
  activeIndex,
  elapsedInCue,
  playing,
  looping,
  expanded,
  onToggleExpanded,
  onTogglePlay,
  onToggleLoop,
  onAddCue,
  onSelectCue,
  onRemoveCue,
}) => {
  const safeIdx = cues.length > 0 ? Math.max(0, Math.min(cues.length - 1, activeIndex)) : 0;
  const activeCue = cues[safeIdx];
  const progressPct = activeCue
    ? Math.min(100, Math.max(0, (elapsedInCue / Math.max(1, activeCue.durationSec)) * 100))
    : 0;

  return (
    <section
      aria-label="Timeline cue sequencer"
      className="w-full bg-[#111111]/95 border-t border-[#26252B] font-td-mono select-none shrink-0"
    >
      <div className="flex items-center justify-between gap-2 px-3 h-7 text-[10px]">
        <div className="flex items-center gap-1.5 min-w-0">
          <button
            type="button"
            onClick={onToggleExpanded}
            aria-expanded={expanded}
            className="px-1.5 py-0.5 border border-[#26252B] bg-[#161619] text-[#E6E3EC] hover:border-[#A89FBD] flex items-center gap-1 cursor-pointer whitespace-nowrap shrink-0"
          >
            {expanded ? <ChevronDown className="w-3 h-3" /> : <ChevronUp className="w-3 h-3" />}
            <span>Sequencer ({cues.length})</span>
          </button>

          <button
            type="button"
            onClick={onTogglePlay}
            aria-label={playing ? 'Pause cue sequencer' : 'Play cue sequencer'}
            className={`px-1.5 py-0.5 border flex items-center gap-1 cursor-pointer whitespace-nowrap shrink-0 ${
              playing
                ? 'border-[#A89FBD] bg-[#A89FBD]/20 text-[#E6E3EC]'
                : 'border-[#26252B] bg-[#161619] text-[#8A8694] hover:text-[#E6E3EC]'
            }`}
          >
            {playing ? <Pause className="w-3 h-3 text-[#A89FBD]" /> : <Play className="w-3 h-3 text-[#A89FBD]" />}
            <span>{playing ? 'Playing' : 'Play'}</span>
          </button>

          <button
            type="button"
            onClick={onToggleLoop}
            aria-pressed={looping}
            aria-label="Toggle sequencer loop"
            className={`px-1.5 py-0.5 border flex items-center gap-1 cursor-pointer whitespace-nowrap shrink-0 ${
              looping
                ? 'border-[#A89FBD] bg-[#A89FBD]/15 text-[#E6E3EC]'
                : 'border-[#26252B] bg-[#161619] text-[#8A8694] hover:text-[#E6E3EC]'
            }`}
          >
            <Repeat className="w-2.5 h-2.5" />
            <span>Loop</span>
          </button>

          <button
            type="button"
            onClick={onAddCue}
            aria-label="Capture current state as timeline cue"
            className="px-1.5 py-0.5 border border-[#26252B] bg-[#161619] text-[#8A8694] hover:text-[#E6E3EC] hover:border-[#A89FBD] flex items-center gap-1 cursor-pointer whitespace-nowrap shrink-0"
          >
            <Plus className="w-3 h-3 text-[#A89FBD]" />
            <span>Add Cue</span>
          </button>
        </div>

        <div className="flex items-center gap-2 text-[#8A8694] shrink-0">
          {activeCue ? (
            <>
              <span className="hidden sm:inline truncate max-w-[180px]">
                Cue {safeIdx + 1}/{cues.length}:{' '}
                <strong className="text-[#E6E3EC] font-normal">{activeCue.label}</strong>
              </span>
              <div className="w-16 h-1.5 bg-[#1D1C22] border border-[#26252B]">
                <div
                  className="h-full bg-[#A89FBD] transition-all duration-100"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
            </>
          ) : (
            <span>No cues</span>
          )}
        </div>
      </div>

      {expanded && (
        <div className="px-3 py-1.5 bg-[#09090B]/95 border-t border-[#26252B] flex items-center gap-1.5 overflow-x-auto td-scroll">
          {cues.map((cue, idx) => {
            const isActive = idx === safeIdx;
            return (
              <div
                key={cue.id}
                className={`relative min-w-[164px] border p-1.5 flex flex-col gap-0.5 shrink-0 ${
                  isActive
                    ? 'bg-[#A89FBD]/14 border-[#A89FBD]'
                    : 'bg-[#111111] border-[#26252B] hover:border-[#494655]'
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <button
                    type="button"
                    onClick={() => onSelectCue(idx)}
                    className="text-left text-[10px] text-[#E6E3EC] truncate flex-1 cursor-pointer"
                  >
                    {idx + 1}. {cue.label}
                  </button>
                  {cues.length > 1 && (
                    <button
                      type="button"
                      onClick={() => onRemoveCue(cue.id)}
                      aria-label={`Remove cue ${cue.label}`}
                      className="text-[#666270] hover:text-[#e07a96] cursor-pointer shrink-0"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  )}
                </div>
                <div className="flex items-center justify-between text-[9px] text-[#8A8694] uppercase">
                  <span>
                    {cue.lensMode} · {cue.cameraAngle}
                  </span>
                  <span className="tabular-nums">{cue.durationSec}s</span>
                </div>
                {isActive && (
                  <div className="w-full h-0.5 bg-[#1D1C22] mt-0.5">
                    <div
                      className="h-full bg-[#A89FBD]"
                      style={{ width: `${progressPct}%` }}
                    />
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
};
