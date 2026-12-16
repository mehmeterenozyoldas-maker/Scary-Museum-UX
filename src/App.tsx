import { useCallback, useEffect, useRef, useState } from 'react';
import { Eye } from 'lucide-react';
import { TopBar } from './components/TopBar';
import { OperatorNetwork } from './components/OperatorNetwork';
import { FrostedGlassEngine } from './engine/FrostedGlassEngine';
import {
  CURATED_PRESETS,
  DEFAULT_PARAMS,
  DEFAULT_WIRES,
  getPresetById,
} from './engine/presets';
import {
  InputSourceMode,
  InstallationParams,
  LiveTelemetry,
  OperatorId,
  PresetId,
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
  wireValues: {},
  fps: 60,
  choreographyActive: false,
  webcamActive: false,
  trackingStatus: 'pointer',
  webcamError: null,
  chimeCount: 0,
};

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

  const [activePreset, setActivePreset] = useState<PresetId>(CURATED_PRESETS[0].id);
  const [params, setParams] = useState<InstallationParams>(() => ({
    ...DEFAULT_PARAMS,
    ...CURATED_PRESETS[0].params,
  }));
  const [wires, setWires] = useState<WireConnection[]>(() =>
    DEFAULT_WIRES.map((w) => ({ ...w })),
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
  }, [
    exhibitionMode,
    telemetry.dominantGesture,
    telemetry.faceProximity,
    telemetry.writeActive,
    params.mirrorHand,
    params.dualCounterpoint,
    params.writeMode,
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
        <div className={exhibitionMode ? 'pointer-events-none' : 'pointer-events-auto'}>
          <TopBar
            activePreset={activePreset}
            onSelectPreset={handleSelectPreset}
            onSnapshot={handleSnapshot}
            onToggleRecord={handleToggleRecord}
            isRecording={isRecording}
            onToggleExhibition={() => setExhibitionMode(true)}
          />
        </div>

        {/* Central 3D Viewport stays 100% unobstructed */}
        <main className="flex-1 pointer-events-none" />

        <div className={exhibitionMode ? 'pointer-events-none' : 'pointer-events-auto'}>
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
