import React from 'react';
import { Bookmark, Camera, EyeOff, Film, Square } from 'lucide-react';
import { CURATED_PRESETS } from '../engine/presets';
import { PresetId } from '../engine/types';

interface TopBarProps {
  activePreset: PresetId;
  onSelectPreset: (id: PresetId) => void;
  onSnapshot: () => void;
  onToggleRecord: () => void;
  isRecording: boolean;
  onToggleExhibition: () => void;
  patchesOpen: boolean;
  onTogglePatches: () => void;
  savedPatchCount: number;
}

export const TopBar: React.FC<TopBarProps> = ({
  activePreset,
  onSelectPreset,
  onSnapshot,
  onToggleRecord,
  isRecording,
  onToggleExhibition,
  patchesOpen,
  onTogglePatches,
  savedPatchCount,
}) => {
  return (
    <header className="w-full bg-[#111111]/95 border-b border-[#26252B] px-3 py-1.5 md:py-0 md:h-11 flex flex-wrap md:flex-nowrap items-center justify-between gap-x-4 gap-y-1.5 select-none z-20 shrink-0">
      {/* Zone 1: Brand wordmark */}
      <div className="flex items-center gap-2 shrink-0">
        <span className="text-xs font-semibold tracking-wide text-[#E6E3EC] whitespace-nowrap">
          Visceral Frosted Glass Hand
        </span>
      </div>

      {/* Zone 2: Curated Magical Presets + Saved Patch Bank */}
      <nav
        aria-label="Curated presets"
        className="order-3 md:order-2 w-full md:w-auto flex items-center gap-1 overflow-x-auto td-scroll py-0.5"
      >
        {CURATED_PRESETS.map((preset) => {
          const active = preset.id === activePreset;
          return (
            <button
              key={preset.id}
              type="button"
              onClick={() => onSelectPreset(preset.id)}
              title={preset.subtitle}
              className={`px-2.5 py-1 text-[11px] font-td-mono border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                active
                  ? 'bg-[#A89FBD]/18 border-[#A89FBD] text-[#E6E3EC]'
                  : 'bg-[#161619] border-[#26252B] text-[#8A8694] hover:text-[#E6E3EC] hover:border-[#494655]'
              }`}
            >
              {preset.name}
            </button>
          );
        })}

        <button
          type="button"
          data-patches-trigger="true"
          aria-expanded={patchesOpen}
          onClick={onTogglePatches}
          className={`ml-1 px-2.5 py-1 text-[11px] font-td-mono border flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
            patchesOpen
              ? 'bg-[#A89FBD]/22 border-[#A89FBD] text-[#E6E3EC]'
              : 'bg-[#161619] border-[#34323D] text-[#E6E3EC] hover:border-[#A89FBD]'
          }`}
        >
          <Bookmark className="w-3 h-3 text-[#A89FBD]" />
          <span>Patches{savedPatchCount > 0 ? ` (${savedPatchCount})` : ''}</span>
        </button>
      </nav>

      {/* Zone 3: Capture & Exhibition Actions */}
      <div className="order-2 md:order-3 flex items-center gap-1.5 shrink-0">
        <button
          type="button"
          onClick={onSnapshot}
          aria-label="Capture PNG snapshot"
          className="px-2 py-1 text-[11px] font-td-mono border border-[#26252B] bg-[#161619] text-[#E6E3EC] hover:border-[#A89FBD] flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer transition-colors"
        >
          <Camera className="w-3 h-3 text-[#A89FBD]" />
          <span>Snapshot</span>
        </button>

        <button
          type="button"
          onClick={onToggleRecord}
          aria-label={isRecording ? 'Stop WebM recording' : 'Start WebM recording'}
          className={`px-2 py-1 text-[11px] font-td-mono border flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
            isRecording
              ? 'border-[#d96b8a] bg-[#d96b8a]/20 text-[#ffccd8]'
              : 'border-[#26252B] bg-[#161619] text-[#E6E3EC] hover:border-[#A89FBD]'
          }`}
        >
          {isRecording ? (
            <Square className="w-3 h-3 text-[#ff6f91]" />
          ) : (
            <Film className="w-3 h-3 text-[#A89FBD]" />
          )}
          <span>{isRecording ? 'Stop Rec' : 'Record'}</span>
        </button>

        <button
          type="button"
          onClick={onToggleExhibition}
          aria-label="Toggle Exhibition Mode (H)"
          className="px-2 py-1 text-[11px] font-td-mono border border-[#26252B] bg-[#161619] text-[#E6E3EC] hover:border-[#A89FBD] flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer transition-colors"
        >
          <EyeOff className="w-3 h-3 text-[#A89FBD]" />
          <span>Exhibit [H]</span>
        </button>
      </div>
    </header>
  );
};
