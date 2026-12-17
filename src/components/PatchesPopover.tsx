import React, { useEffect, useRef, useState } from 'react';
import { Check, Link2, Save, Trash2, X } from 'lucide-react';
import { SavedPatchRecord } from '../engine/types';

interface PatchesPopoverProps {
  open: boolean;
  onClose: () => void;
  savedPatches: SavedPatchRecord[];
  onSavePatch: (name: string) => void;
  onLoadPatch: (id: string) => void;
  onDeletePatch: (id: string) => void;
  onCopyShareLink: () => Promise<boolean>;
}

export const PatchesPopover: React.FC<PatchesPopoverProps> = ({
  open,
  onClose,
  savedPatches,
  onSavePatch,
  onLoadPatch,
  onDeletePatch,
  onCopyShareLink,
}) => {
  const [name, setName] = useState('');
  const [copied, setCopied] = useState(false);
  const panelRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as HTMLElement | null;
      if (!target) return;
      if (panelRef.current?.contains(target)) return;
      if (target.closest('[data-patches-trigger="true"]')) return;
      onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('pointerdown', onPointerDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('pointerdown', onPointerDown);
    };
  }, [open, onClose]);

  if (!open) return null;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = name.trim();
    if (!trimmed) return;
    onSavePatch(trimmed);
    setName('');
  };

  const handleCopy = async () => {
    const ok = await onCopyShareLink();
    if (ok) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    }
  };

  return (
    <div
      ref={panelRef}
      role="dialog"
      aria-label="Saved patches and share link"
      className="absolute top-[calc(100%+4px)] right-3 z-40 w-[304px] bg-[#111111]/98 border border-[#A89FBD] p-2.5 flex flex-col gap-2 font-td-mono"
    >
      <div className="flex items-center justify-between border-b border-[#26252B] pb-1.5">
        <span className="text-[11px] font-medium text-[#E6E3EC]">
          Patch Bank &amp; URL Share
        </span>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close patches panel"
          className="text-[#8A8694] hover:text-[#E6E3EC] cursor-pointer"
        >
          <X className="w-3.5 h-3.5" />
        </button>
      </div>

      <form onSubmit={handleSubmit} className="flex items-center gap-1.5">
        <input
          type="text"
          value={name}
          onChange={(e) => setName(e.target.value)}
          maxLength={40}
          placeholder="New patch name..."
          aria-label="New patch name"
          className="flex-1 min-w-0 bg-[#161619] border border-[#26252B] px-2 py-1 text-[11px] text-[#E6E3EC] placeholder:text-[#666270] focus:outline-none focus:border-[#A89FBD]"
        />
        <button
          type="submit"
          aria-label="Save current patch"
          className="px-2 py-1 text-[11px] border border-[#A89FBD] bg-[#A89FBD]/18 text-[#E6E3EC] hover:bg-[#A89FBD]/28 flex items-center gap-1 whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Save className="w-3 h-3 text-[#A89FBD]" />
          <span>Save</span>
        </button>
      </form>

      <button
        type="button"
        onClick={() => void handleCopy()}
        className="w-full py-1 px-2 text-[11px] border border-[#26252B] bg-[#161619] text-[#E6E3EC] hover:border-[#A89FBD] flex items-center justify-between cursor-pointer transition-colors"
      >
        <span className="flex items-center gap-1.5">
          {copied ? (
            <Check className="w-3 h-3 text-[#8ce6ff]" />
          ) : (
            <Link2 className="w-3 h-3 text-[#A89FBD]" />
          )}
          <span>{copied ? 'Share Link Copied' : 'Copy Shareable URL Link'}</span>
        </span>
        <span className="text-[9px] text-[#8A8694]">#patch</span>
      </button>

      <div className="flex flex-col gap-1 max-h-44 overflow-y-auto td-scroll border-t border-[#26252B] pt-1.5">
        {savedPatches.length === 0 ? (
          <p className="text-[10px] text-[#8A8694] py-2 text-center">
            No saved patches in browser storage.
          </p>
        ) : (
          savedPatches.map((rec) => (
            <div
              key={rec.id}
              className="flex items-center justify-between gap-1.5 bg-[#161619] border border-[#26252B] hover:border-[#494655] px-2 py-1"
            >
              <button
                type="button"
                onClick={() => onLoadPatch(rec.id)}
                className="flex-1 min-w-0 text-left cursor-pointer"
              >
                <div className="text-[11px] text-[#E6E3EC] truncate">{rec.name}</div>
                <div className="text-[9px] text-[#8A8694] uppercase truncate">
                  {rec.params.lensMode} · {rec.params.cameraAngle}
                </div>
              </button>
              <button
                type="button"
                onClick={() => onDeletePatch(rec.id)}
                aria-label={`Delete patch ${rec.name}`}
                className="text-[#666270] hover:text-[#e07a96] p-0.5 cursor-pointer shrink-0"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </div>
          ))
        )}
      </div>
    </div>
  );
};
