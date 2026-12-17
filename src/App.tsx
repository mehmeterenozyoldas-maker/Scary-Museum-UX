import { useCallback, useEffect, useRef, useState } from 'react';
import { Eye } from 'lucide-react';
import { TopBar } from './components/TopBar';
import { PatchesPopover } from './components/PatchesPopover';
import { CueSequencerBar } from './components/CueSequencerBar';
import { OperatorNetwork } from './components/OperatorNetwork';
import { FrostedGlassEngine } from './engine/FrostedGlassEngine';
import {
  CURATED_PRESETS,
  DEFAULT_PARAMS,
  DEFAULT_WIRES,
  getPresetById,
} from './engine/presets';
import {
  decodePatchHash,
  encodePatchHash,
  loadSavedPatches,
  loadSequencerCues,
  savePatchesToStorage,
  saveSequencerCues,
} from './engine/patchStorage';
import { stepCueSequencer } from './engine/sequencer';
import {
  InputSourceMode,
  InstallationParams,
  LiveTelemetry,
  OperatorId,
  PresetId,
  SavedPatchRecord,
  SequencerCue,
  WireConnection,
} from './engine/types';

const INITIAL_TELEMETRY: LiveTelemetry = {
  gestureWeights: { press: 0.7, pinch: 0.05, fist: 0.05, spread: 0.2 },
  dominantGesture: 'press',
  handSpeed: 0,
  contactStrength: 0.5,
  mirrorProximity: 0,
  faceProximity: 0,
  activeParticles: 2625,
  activeDropletEnergy: 0,
  fractureIntensity: 0,
  cameraFocusDepth: 0.25,
  writeActive: false,
  propEnergy: 0,
  crystalCoverage: 0.12,
  activeLens: 'dermal',
  activeCameraAngle: 'front',
  wireValues: {},
  fps: 60,
  choreographyActive: false,
  webcamActive: false,
  trackingStatus: 'pointer',
  webcamError: null,
  chimeCount: 0,
};

const INTERPOLATED_CUE_KEYS: Array<keyof InstallationParams> = [
  'frostDensity',
  'refractionStrength',
  'chromaticDispersion',
  'iridescenceStrength',
  'bloomStrength',
  'dofStrength',
  'trailPersistence',
  'diffusionSpread',
  'evaporationRate',
  'dropletIntensity',
  'particleDensity',
  'turbulence',
  'buoyancy',
  'fingertipEmission',
];

const TARGET_PARAM_FOR_OP: Record<OperatorId, WireConnection['targetParam']> = {
  cam1: 'refraction',
  gesture1: 'refraction',
  feedback1: 'persistence',
  particles1: 'emission',
  displace1: 'dispersion',
  audio1: 'reverbMix',
};

export default function App() {
  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const miniCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const engineRef = useRef<FrostedGlassEngine | null>(null);

  const [initialHashPayload] = useState(() =>
    typeof window !== 'undefined' ? decodePatchHash(window.location.hash) : null,
  );

  const [activePreset, setActivePreset] = useState<PresetId>(
    () => initialHashPayload?.presetId ?? CURATED_PRESETS[0].id,
  );
  const [params, setParams] = useState<InstallationParams>(() => {
    const presetBase = getPresetById(initialHashPayload?.presetId ?? CURATED_PRESETS[0].id).params;
    return {
      ...DEFAULT_PARAMS,
      ...presetBase,
      ...(initialHashPayload?.params ?? {}),
    };
  });
  const [wires, setWires] = useState<WireConnection[]>(() =>
    initialHashPayload?.wires
      ? initialHashPayload.wires.map((w) => ({ ...w }))
      : DEFAULT_WIRES.map((w) => ({ ...w })),
  );
  const [inputMode, setInputMode] = useState<InputSourceMode>('pointer');
  const [telemetry, setTelemetry] = useState<LiveTelemetry>(INITIAL_TELEMETRY);
  const [exhibitionMode, setExhibitionMode] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    return new URLSearchParams(window.location.search).get('exhibit') === '1';
  });
  const [networkCollapsed, setNetworkCollapsed] = useState(false);
  const [contextLost, setContextLost] = useState(false);
  const [isRecording, setIsRecording] = useState(false);

  // MVP2: Saved Patch Bank & Timeline Cue Sequencer
  const [savedPatches, setSavedPatches] = useState<SavedPatchRecord[]>(() => loadSavedPatches());
  const [patchesOpen, setPatchesOpen] = useState(false);
  const [cues, setCues] = useState<SequencerCue[]>(() => loadSequencerCues());
  const [seqPlaying, setSeqPlaying] = useState(false);
  const [seqLooping, setSeqLooping] = useState(true);
  const [seqExpanded, setSeqExpanded] = useState(false);
  const [activeCueIndex, setActiveCueIndex] = useState(0);
  const [elapsedInCue, setElapsedInCue] = useState(0);
  const cueStateRef = useRef({ index: 0, elapsed: 0 });

  // Mount WebGL engine once
  useEffect(() => {
    const mountEl = canvasMountRef.current;
    if (!mountEl) return;

    const engine = new FrostedGlassEngine(mountEl, params, wires, {
      onTelemetry: (t) => setTelemetry(t),
      onContextLost: (lost) => setContextLost(lost),
      onRecordingChange: (rec) => setIsRecording(rec),
    });
    engineRef.current = engine;
    engine.setMiniPreviewCanvas(miniCanvasRef.current);

    return () => {
      engine.dispose();
      engineRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Keep mini preview canvas bound across collapse/expand transitions
  useEffect(() => {
    if (engineRef.current) {
      engineRef.current.setMiniPreviewCanvas(
        exhibitionMode || networkCollapsed ? null : miniCanvasRef.current,
      );
    }
  }, [exhibitionMode, networkCollapsed]);

  // Sync params to engine
  useEffect(() => {
    engineRef.current?.updateParams(params);
  }, [params]);

  // Sync interactive wiring to engine
  useEffect(() => {
    engineRef.current?.updateWires(wires);
  }, [wires]);

  // Expose live state attributes on body for deterministic inspection
  useEffect(() => {
    document.body.dataset.exhibition = exhibitionMode ? 'true' : 'false';
    document.body.dataset.gesture = telemetry.dominantGesture;
    document.body.dataset.mirror = params.mirrorHand ? 'true' : 'false';
    document.body.dataset.counterpoint = params.dualCounterpoint ? 'true' : 'false';
    document.body.dataset.faceProx = telemetry.faceProximity.toFixed(2);
    document.body.dataset.preset = activePreset;
    document.body.dataset.writeMode = params.writeMode ? 'true' : 'false';
    document.body.dataset.writeActive = telemetry.writeActive ? 'true' : 'false';
    document.body.dataset.lens = params.lensMode;
    document.body.dataset.cameraAngle = params.cameraAngle;
    document.body.dataset.seqPlaying = seqPlaying ? 'true' : 'false';
  }, [
    exhibitionMode,
    telemetry.dominantGesture,
    telemetry.faceProximity,
    telemetry.writeActive,
    params.mirrorHand,
    params.dualCounterpoint,
    params.writeMode,
    params.lensMode,
    params.cameraAngle,
    seqPlaying,
    activePreset,
  ]);

  const handleSelectPreset = useCallback((id: PresetId) => {
    const preset = getPresetById(id);
    setActivePreset(id);
    setParams((prev) => ({
      ...prev,
      ...preset.params,
    }));
  }, []);

  const handleChangeParams = useCallback((patch: Partial<InstallationParams>) => {
    setParams((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleChangeInputMode = useCallback((mode: InputSourceMode) => {
    setInputMode(mode);
    void engineRef.current?.setInputMode(mode);
  }, []);

  const handleToggleOrAddWire = useCallback((from: OperatorId, to: OperatorId) => {
    const id = `${from}->${to}`;
    setWires((prev) => {
      const existing = prev.find((w) => w.id === id);
      if (existing) {
        return prev.map((w) => (w.id === id ? { ...w, active: !w.active } : w));
      }
      return [
        ...prev,
        {
          id,
          from,
          to,
          targetParam: TARGET_PARAM_FOR_OP[to],
          gain: 0.72,
          polarity: 1,
          active: true,
        },
      ];
    });
  }, []);

  const handleToggleWireActive = useCallback((wireId: string) => {
    setWires((prev) =>
      prev.map((w) => (w.id === wireId ? { ...w, active: !w.active } : w)),
    );
  }, []);

  const handleUpdateWire = useCallback(
    (wireId: string, patch: Partial<WireConnection>) => {
      setWires((prev) =>
        prev.map((w) => (w.id === wireId ? { ...w, ...patch } : w)),
      );
    },
    [],
  );

  const handleSnapshot = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    const dataUrl = engine.captureSnapshot();
    const link = document.createElement('a');
    link.href = dataUrl;
    link.download = `frosted-glass-hand-${activePreset}-${Date.now()}.png`;
    link.click();
  }, [activePreset]);

  const handleToggleRecord = useCallback(() => {
    engineRef.current?.toggleRecording();
  }, []);

  const handleClearFeedback = useCallback(() => {
    engineRef.current?.clearCondensation();
  }, []);

  const applyCueImmediate = useCallback((cue: SequencerCue) => {
    const preset = getPresetById(cue.presetId);
    setActivePreset(cue.presetId);
    setParams((prev) => ({
      ...prev,
      ...preset.params,
      lensMode: cue.lensMode,
      cameraAngle: cue.cameraAngle,
      forcedGesture: cue.gesture,
    }));
  }, []);

  // Timeline Cue Sequencer continuous loop (stays active in Exhibition Mode [H])
  useEffect(() => {
    if (!seqPlaying || cues.length === 0) return;

    let rafId = 0;
    let lastMs = performance.now();

    const stepLoop = () => {
      const now = performance.now();
      const dt = Math.min(0.1, Math.max(0.001, (now - lastMs) / 1000));
      lastMs = now;

      const tick = stepCueSequencer(
        cues,
        cueStateRef.current.index,
        cueStateRef.current.elapsed,
        dt,
        seqLooping,
      );
      cueStateRef.current.index = tick.activeIndex;
      cueStateRef.current.elapsed = tick.elapsedInCue;

      setActiveCueIndex(tick.activeIndex);
      setElapsedInCue(tick.elapsedInCue);

      const curCue = cues[tick.activeIndex];
      const nextCue = cues[tick.nextIndex];

      if (tick.cueChanged && curCue) {
        applyCueImmediate(curCue);
      } else if (tick.fadeProgress > 0 && curCue && nextCue && curCue.id !== nextCue.id) {
        const aParams = getPresetById(curCue.presetId).params;
        const bParams = getPresetById(nextCue.presetId).params;
        const t = tick.fadeProgress * tick.fadeProgress * (3 - 2 * tick.fadeProgress);
        const blended: Partial<InstallationParams> = {};
        for (const key of INTERPOLATED_CUE_KEYS) {
          const va = (aParams[key] ?? DEFAULT_PARAMS[key]) as number;
          const vb = (bParams[key] ?? DEFAULT_PARAMS[key]) as number;
          (blended as Record<string, number>)[key] = va + (vb - va) * t;
        }
        setParams((prev) => ({ ...prev, ...blended }));
      }

      if (tick.finished) {
        setSeqPlaying(false);
        return;
      }
      rafId = requestAnimationFrame(stepLoop);
    };

    rafId = requestAnimationFrame(stepLoop);
    return () => cancelAnimationFrame(rafId);
  }, [seqPlaying, cues, seqLooping, applyCueImmediate]);

  const handleSavePatch = useCallback(
    (name: string) => {
      const record: SavedPatchRecord = {
        id: `patch-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        name,
        createdAt: Date.now(),
        presetId: activePreset,
        params: { ...params, audioEnabled: false },
        wires: wires.map((w) => ({ ...w })),
      };
      setSavedPatches((prev) => {
        const next = [record, ...prev];
        savePatchesToStorage(next);
        return next;
      });
    },
    [activePreset, params, wires],
  );

  const handleLoadPatch = useCallback(
    (id: string) => {
      const found = savedPatches.find((p) => p.id === id);
      if (!found) return;
      setSeqPlaying(false);
      setActivePreset(found.presetId);
      setParams((prev) => ({
        ...prev,
        ...found.params,
        audioEnabled: prev.audioEnabled,
      }));
      if (found.wires.length > 0) {
        setWires(found.wires.map((w) => ({ ...w })));
      }
      setPatchesOpen(false);
    },
    [savedPatches],
  );

  const handleDeletePatch = useCallback((id: string) => {
    setSavedPatches((prev) => {
      const next = prev.filter((p) => p.id !== id);
      savePatchesToStorage(next);
      return next;
    });
  }, []);

  const handleCopyShareLink = useCallback(async (): Promise<boolean> => {
    const hash = encodePatchHash(params, wires, activePreset);
    try {
      window.history.replaceState(null, '', hash);
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(window.location.href);
      }
      return true;
    } catch {
      return false;
    }
  }, [params, wires, activePreset]);

  const handleSelectCue = useCallback(
    (index: number) => {
      const cue = cues[index];
      if (!cue) return;
      cueStateRef.current = { index, elapsed: 0 };
      setActiveCueIndex(index);
      setElapsedInCue(0);
      applyCueImmediate(cue);
    },
    [cues, applyCueImmediate],
  );

  const handleToggleSeqPlay = useCallback(() => {
    setSeqPlaying((prev) => {
      if (!prev && cues[cueStateRef.current.index]) {
        applyCueImmediate(cues[cueStateRef.current.index]);
      }
      return !prev;
    });
  }, [cues, applyCueImmediate]);

  const handleAddCue = useCallback(() => {
    const presetName = getPresetById(activePreset).name.split(' ')[0];
    const newCue: SequencerCue = {
      id: `cue-${Date.now()}`,
      label: `${presetName} · ${params.lensMode}`,
      presetId: activePreset,
      lensMode: params.lensMode,
      cameraAngle: params.cameraAngle,
      gesture: params.forcedGesture,
      durationSec: 6,
      fadeSec: 1.8,
    };
    setCues((prev) => {
      const next = [...prev, newCue];
      saveSequencerCues(next);
      return next;
    });
    setSeqExpanded(true);
  }, [activePreset, params.lensMode, params.cameraAngle, params.forcedGesture]);

  const handleRemoveCue = useCallback((id: string) => {
    setCues((prev) => {
      if (prev.length <= 1) return prev;
      const next = prev.filter((c) => c.id !== id);
      saveSequencerCues(next);
      const clampedIdx = Math.min(cueStateRef.current.index, next.length - 1);
      cueStateRef.current = { index: clampedIdx, elapsed: 0 };
      setActiveCueIndex(clampedIdx);
      setElapsedInCue(0);
      return next;
    });
  }, []);

  // Keyboard shortcuts: H = Exhibition Mode, M = Mirror Hand, 0-4 = Gestures
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' && (e.target as HTMLInputElement).type === 'text') return;

      const key = e.key.toLowerCase();
      if (key === 'h') {
        setExhibitionMode((v) => !v);
      } else if (key === 'm') {
        setParams((prev) => ({ ...prev, mirrorHand: !prev.mirrorHand }));
      } else if (key === 'w') {
        setParams((prev) => ({ ...prev, writeMode: !prev.writeMode }));
      } else if (key === '0') {
        setParams((prev) => ({ ...prev, forcedGesture: 'auto' }));
      } else if (key === '1') {
        setParams((prev) => ({ ...prev, forcedGesture: 'press' }));
      } else if (key === '2') {
        setParams((prev) => ({ ...prev, forcedGesture: 'pinch' }));
      } else if (key === '3') {
        setParams((prev) => ({ ...prev, forcedGesture: 'fist' }));
      } else if (key === '4') {
        setParams((prev) => ({ ...prev, forcedGesture: 'spread' }));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  return (
    <div className="relative w-full h-full overflow-hidden bg-[#070709] text-[#E6E3EC]">
      {/* Isolated Full-Viewport WebGL Canvas Mount */}
      <div
        ref={canvasMountRef}
        className="absolute inset-0 w-full h-full z-0"
      />

      {/* WebGL Context Lost Recovery Overlay */}
      {contextLost && (
        <div
          role="alert"
          className="absolute inset-0 z-50 bg-[#070709]/95 flex items-center justify-center p-6"
        >
          <div className="bg-[#111111] border border-[#A89FBD] p-5 max-w-sm text-center">
            <h2 className="font-td-mono text-sm text-[#E6E3EC] mb-2">
              WebGL Context Interrupted
            </h2>
            <p className="text-xs text-[#8A8694]">
              Restoring optical frosted glass pipeline and thermal buffers automatically.
            </p>
          </div>
        </div>
      )}

      {/* TouchDesigner Operator Chrome (hidden completely in Exhibition Mode [H]) */}
      <div
        className={`absolute inset-0 z-10 pointer-events-none flex flex-col justify-between transition-opacity duration-200 ${
          exhibitionMode ? 'opacity-0' : 'opacity-100'
        }`}
      >
        <div className={`relative ${exhibitionMode ? 'pointer-events-none' : 'pointer-events-auto'}`}>
          <TopBar
            activePreset={activePreset}
            onSelectPreset={handleSelectPreset}
            onSnapshot={handleSnapshot}
            onToggleRecord={handleToggleRecord}
            isRecording={isRecording}
            onToggleExhibition={() => setExhibitionMode(true)}
            patchesOpen={patchesOpen}
            onTogglePatches={() => setPatchesOpen((v) => !v)}
            savedPatchCount={savedPatches.length}
          />
          <PatchesPopover
            open={patchesOpen && !exhibitionMode}
            onClose={() => setPatchesOpen(false)}
            savedPatches={savedPatches}
            onSavePatch={handleSavePatch}
            onLoadPatch={handleLoadPatch}
            onDeletePatch={handleDeletePatch}
            onCopyShareLink={handleCopyShareLink}
          />
        </div>

        {/* Central 3D Viewport stays 100% unobstructed */}
        <main className="flex-1 pointer-events-none" />

        <div className={exhibitionMode ? 'pointer-events-none' : 'pointer-events-auto'}>
          <CueSequencerBar
            cues={cues}
            activeIndex={activeCueIndex}
            elapsedInCue={elapsedInCue}
            playing={seqPlaying}
            looping={seqLooping}
            expanded={seqExpanded}
            onToggleExpanded={() => setSeqExpanded((v) => !v)}
            onTogglePlay={handleToggleSeqPlay}
            onToggleLoop={() => setSeqLooping((v) => !v)}
            onAddCue={handleAddCue}
            onSelectCue={handleSelectCue}
            onRemoveCue={handleRemoveCue}
          />
          <OperatorNetwork
            params={params}
            onChangeParams={handleChangeParams}
            inputMode={inputMode}
            onChangeInputMode={handleChangeInputMode}
            wires={wires}
            onToggleOrAddWire={handleToggleOrAddWire}
            onToggleWireActive={handleToggleWireActive}
            onUpdateWire={handleUpdateWire}
            telemetry={telemetry}
            miniCanvasRef={miniCanvasRef}
            onClearFeedback={handleClearFeedback}
            collapsed={networkCollapsed}
            onToggleCollapsed={() => setNetworkCollapsed((v) => !v)}
          />
        </div>
      </div>

      {/* Discreet Exit Exhibition Mode control */}
      {exhibitionMode && (
        <button
          type="button"
          onClick={() => setExhibitionMode(false)}
          aria-label="Exit Exhibition Mode (H)"
          className="absolute bottom-3 right-3 z-30 px-2.5 py-1 text-[11px] font-td-mono bg-[#111111]/85 border border-[#26252B] text-[#8A8694] hover:text-[#E6E3EC] hover:border-[#A89FBD] flex items-center gap-1.5 opacity-35 hover:opacity-100 focus-visible:opacity-100 transition-opacity cursor-pointer"
        >
          <Eye className="w-3 h-3 text-[#A89FBD]" />
          <span>Show Operators [H]</span>
        </button>
      )}
    </div>
  );
}
