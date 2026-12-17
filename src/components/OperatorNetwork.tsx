import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  PenTool,
  RotateCcw,
  Volume2,
  VolumeX,
  Webcam,
  X,
} from 'lucide-react';
import {
  CameraAnglePreset,
  GestureKind,
  InputSourceMode,
  InstallationParams,
  LiveTelemetry,
  MaterialLensMode,
  OperatorId,
  QualityTier,
  WireConnection,
} from '../engine/types';

interface OperatorNetworkProps {
  params: InstallationParams;
  onChangeParams: (patch: Partial<InstallationParams>) => void;
  inputMode: InputSourceMode;
  onChangeInputMode: (mode: InputSourceMode) => void;
  wires: WireConnection[];
  onToggleOrAddWire: (from: OperatorId, to: OperatorId) => void;
  onToggleWireActive: (wireId: string) => void;
  onUpdateWire: (wireId: string, patch: Partial<WireConnection>) => void;
  telemetry: LiveTelemetry;
  miniCanvasRef: React.RefObject<HTMLCanvasElement | null>;
  onClearFeedback: () => void;
  collapsed: boolean;
  onToggleCollapsed: () => void;
}

interface WirePathGeom {
  id: string;
  d: string;
  midX: number;
  midY: number;
  screenX: number;
  active: boolean;
  polarity: 1 | -1;
  value: number;
  label: string;
}

const OPERATOR_TARGETS: Record<OperatorId, OperatorId[]> = {
  cam1: ['gesture1', 'feedback1', 'particles1'],
  gesture1: ['feedback1', 'particles1', 'displace1', 'audio1'],
  feedback1: ['displace1', 'particles1', 'audio1'],
  particles1: ['displace1', 'audio1'],
  displace1: [],
  audio1: [],
};

const WIRE_TARGET_OPTIONS: Array<{
  value: WireConnection['targetParam'];
  label: string;
}> = [
  { value: 'refraction', label: 'Refraction' },
  { value: 'dispersion', label: 'Dispersion' },
  { value: 'bloom', label: 'HDR Bloom' },
  { value: 'emission', label: 'Spore Emit' },
  { value: 'turbulence', label: 'Turbulence' },
  { value: 'persistence', label: 'Persistence' },
  { value: 'reverbMix', label: 'Glass Reverb' },
  { value: 'cameraDolly', label: 'Camera Dolly' },
];

const ParameterSlider: React.FC<{
  id: string;
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  onChange: (val: number) => void;
}> = ({ id, label, value, min = 0, max = 1, step = 0.01, onChange }) => (
  <div className="flex flex-col gap-0.5">
    <div className="flex items-center justify-between text-[10px] leading-none">
      <label htmlFor={id} className="text-[#8A8694] truncate">
        {label}
      </label>
      <span className="font-td-mono text-[#E6E3EC] tabular-nums">
        {value.toFixed(2)}
      </span>
    </div>
    <input
      id={id}
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
      className="td-slider"
    />
  </div>
);

export const OperatorNetwork: React.FC<OperatorNetworkProps> = ({
  params,
  onChangeParams,
  inputMode,
  onChangeInputMode,
  wires,
  onToggleOrAddWire,
  onToggleWireActive,
  onUpdateWire,
  telemetry,
  miniCanvasRef,
  onClearFeedback,
  collapsed,
  onToggleCollapsed,
}) => {
  const [pendingSource, setPendingSource] = useState<OperatorId | null>(null);
  const [inspectedWireId, setInspectedWireId] = useState<string | null>(null);
  const [wireGeoms, setWireGeoms] = useState<WirePathGeom[]>([]);
  const sectionRef = useRef<HTMLElement | null>(null);
  const networkContainerRef = useRef<HTMLDivElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const outPortRefs = useRef<Partial<Record<OperatorId, HTMLButtonElement | null>>>({});
  const inPortRefs = useRef<Partial<Record<OperatorId, HTMLButtonElement | null>>>({});

  // Close wire inspector when Escape pressed or clicking outside inspector/wire badges
  useEffect(() => {
    if (!inspectedWireId) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setInspectedWireId(null);
    };
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as HTMLElement | null;
      if (!target) return;
      if (popoverRef.current?.contains(target)) return;
      if (target.closest('[data-wire-badge="true"]')) return;
      setInspectedWireId(null);
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('pointerdown', onPointerDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('pointerdown', onPointerDown);
    };
  }, [inspectedWireId]);

  useEffect(() => {
    if (collapsed) setInspectedWireId(null);
  }, [collapsed]);

  // Measure port coordinates for SVG Bezier signal wires
  useLayoutEffect(() => {
    if (collapsed) {
      setWireGeoms([]);
      return;
    }

    const computePaths = () => {
      const container = networkContainerRef.current;
      const section = sectionRef.current;
      if (!container) return;
      const cRect = container.getBoundingClientRect();
      const sRect = section ? section.getBoundingClientRect() : cRect;
      const scrollLeft = container.scrollLeft;

      const next: WirePathGeom[] = [];
      for (const wire of wires) {
        const fromEl = outPortRefs.current[wire.from];
        const toEl = inPortRefs.current[wire.to];
        if (!fromEl || !toEl) continue;

        const r1 = fromEl.getBoundingClientRect();
        const r2 = toEl.getBoundingClientRect();

        const x1 = r1.left - cRect.left + r1.width * 0.5 + scrollLeft;
        const y1 = r1.top - cRect.top + r1.height * 0.5;
        const x2 = r2.left - cRect.left + r2.width * 0.5 + scrollLeft;
        const y2 = r2.top - cRect.top + r2.height * 0.5;

        const dx = Math.max(24, Math.abs(x2 - x1) * 0.48);
        const d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
        const val = telemetry.wireValues[wire.id] ?? 0;
        const screenX = (r1.left + r2.left + r1.width * 0.5 + r2.width * 0.5) * 0.5 - sRect.left;

        next.push({
          id: wire.id,
          d,
          midX: (x1 + x2) * 0.5,
          midY: (y1 + y2) * 0.5,
          screenX,
          active: wire.active,
          polarity: wire.polarity ?? 1,
          value: val,
          label: `${wire.from}→${wire.to}`,
        });
      }
      setWireGeoms(next);
    };

    computePaths();
    const container = networkContainerRef.current;
    window.addEventListener('resize', computePaths);
    container?.addEventListener('scroll', computePaths);
    return () => {
      window.removeEventListener('resize', computePaths);
      container?.removeEventListener('scroll', computePaths);
    };
  }, [wires, collapsed, telemetry.wireValues]);

  const handleOutPortClick = (op: OperatorId) => {
    setPendingSource((prev) => (prev === op ? null : op));
  };

  const handleInPortClick = (targetOp: OperatorId) => {
    if (!pendingSource || pendingSource === targetOp) return;
    if (OPERATOR_TARGETS[pendingSource]?.includes(targetOp)) {
      onToggleOrAddWire(pendingSource, targetOp);
    }
    setPendingSource(null);
  };

  const renderPortSockets = (op: OperatorId, hasIn: boolean, hasOut: boolean) => {
    const isCompatibleTarget =
      pendingSource !== null && OPERATOR_TARGETS[pendingSource]?.includes(op);

    return (
      <>
        {hasIn && (
          <button
            ref={(el) => {
              inPortRefs.current[op] = el;
            }}
            type="button"
            onClick={() => handleInPortClick(op)}
            aria-label={`Input port for ${op}`}
            title={
              pendingSource
                ? isCompatibleTarget
                  ? `Connect ${pendingSource} to ${op}`
                  : `Cannot route ${pendingSource} here`
                : `${op} signal input`
            }
            className={`absolute -left-[6px] top-1/2 -translate-y-1/2 w-3 h-3 border cursor-pointer transition-colors z-20 ${
              isCompatibleTarget
                ? 'bg-[#A89FBD] border-[#E6E3EC]'
                : 'bg-[#161619] border-[#484554] hover:border-[#A89FBD]'
            }`}
          />
        )}
        {hasOut && (
          <button
            ref={(el) => {
              outPortRefs.current[op] = el;
            }}
            type="button"
            onClick={() => handleOutPortClick(op)}
            aria-label={`Output port for ${op}`}
            title={`Click to route signal from ${op} to a target operator input`}
            className={`absolute -right-[6px] top-1/2 -translate-y-1/2 w-3 h-3 border cursor-pointer transition-colors z-20 ${
              pendingSource === op
                ? 'bg-[#A89FBD] border-[#E6E3EC]'
                : 'bg-[#161619] border-[#484554] hover:border-[#A89FBD]'
            }`}
          />
        )}
      </>
    );
  };

  const gestures: Array<{ id: GestureKind | 'auto'; label: string }> = [
    { id: 'auto', label: 'Auto' },
    { id: 'press', label: 'Press' },
    { id: 'pinch', label: 'Pinch' },
    { id: 'fist', label: 'Fist' },
    { id: 'spread', label: 'Spread' },
  ];

  const cameraAngles: Array<{ id: CameraAnglePreset; label: string }> = [
    { id: 'front', label: 'Front' },
    { id: 'macro', label: 'Macro' },
    { id: 'oblique', label: 'Oblique' },
    { id: 'overhead', label: 'Top' },
  ];

  const lensModes: Array<{ id: MaterialLensMode; label: string }> = [
    { id: 'dermal', label: 'Dermal' },
    { id: 'xray', label: 'X-Ray' },
    { id: 'thermal', label: 'Thermal' },
    { id: 'hybrid', label: 'Hybrid' },
  ];

  const inspectedWire = inspectedWireId
    ? wires.find((w) => w.id === inspectedWireId) ?? null
    : null;
  const inspectedGeom = inspectedWireId
    ? wireGeoms.find((wg) => wg.id === inspectedWireId) ?? null
    : null;
  const sectionWidth = sectionRef.current?.clientWidth ?? 1200;
  const inspectorLeft = inspectedGeom
    ? Math.max(12, Math.min(inspectedGeom.screenX - 122, sectionWidth - 256))
    : 12;

  return (
    <section
      ref={sectionRef}
      aria-label="TouchDesigner operator network"
      className="relative w-full z-20 select-none shrink-0 flex flex-col"
    >
      {/* Anchored Live Wire Inspector Popover */}
      {!collapsed && inspectedWire && (
        <div
          ref={popoverRef}
          role="dialog"
          aria-label={`Signal wire inspector ${inspectedWire.from} to ${inspectedWire.to}`}
          style={{ left: `${inspectorLeft}px` }}
          className="absolute bottom-[calc(100%+6px)] z-40 w-[244px] bg-[#111111]/98 border border-[#A89FBD] p-2.5 flex flex-col gap-2 shadow-none"
        >
          <div className="flex items-center justify-between border-b border-[#26252B] pb-1.5">
            <span className="font-td-mono text-[11px] text-[#E6E3EC]">
              {inspectedWire.from} → {inspectedWire.to}
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => onToggleWireActive(inspectedWire.id)}
                className={`px-1.5 py-0.5 text-[9px] font-td-mono border cursor-pointer ${
                  inspectedWire.active
                    ? 'border-[#A89FBD] bg-[#A89FBD]/18 text-[#E6E3EC]'
                    : 'border-[#26252B] bg-[#161619] text-[#8A8694]'
                }`}
              >
                {inspectedWire.active ? 'ACTIVE' : 'MUTED'}
              </button>
              <button
                type="button"
                onClick={() => setInspectedWireId(null)}
                aria-label="Close wire inspector"
                className="text-[#8A8694] hover:text-[#E6E3EC] cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          <ParameterSlider
            id={`wire-gain-${inspectedWire.id}`}
            label="Signal Gain"
            min={0}
            max={1.5}
            step={0.01}
            value={inspectedWire.gain}
            onChange={(val) => onUpdateWire(inspectedWire.id, { gain: val })}
          />

          <div className="flex items-center justify-between gap-2 text-[10px]">
            <span className="text-[#8A8694]">Polarity</span>
            <div className="grid grid-cols-2 gap-1 w-[132px]">
              <button
                type="button"
                onClick={() => onUpdateWire(inspectedWire.id, { polarity: 1 })}
                className={`py-0.5 text-[9px] font-td-mono border cursor-pointer ${
                  (inspectedWire.polarity ?? 1) === 1
                    ? 'border-[#A89FBD] bg-[#A89FBD]/18 text-[#E6E3EC]'
                    : 'border-[#26252B] bg-[#161619] text-[#8A8694]'
                }`}
              >
                +1 Normal
              </button>
              <button
                type="button"
                onClick={() => onUpdateWire(inspectedWire.id, { polarity: -1 })}
                className={`py-0.5 text-[9px] font-td-mono border cursor-pointer ${
                  inspectedWire.polarity === -1
                    ? 'border-[#A89FBD] bg-[#A89FBD]/18 text-[#E6E3EC]'
                    : 'border-[#26252B] bg-[#161619] text-[#8A8694]'
                }`}
              >
                -1 Invert
              </button>
            </div>
          </div>

          <div className="flex items-center justify-between gap-2 text-[10px]">
            <label htmlFor={`wire-param-${inspectedWire.id}`} className="text-[#8A8694]">
              Destination
            </label>
            <select
              id={`wire-param-${inspectedWire.id}`}
              value={inspectedWire.targetParam}
              onChange={(e) =>
                onUpdateWire(inspectedWire.id, {
                  targetParam: e.target.value as WireConnection['targetParam'],
                })
              }
              className="w-[132px] bg-[#161619] border border-[#26252B] text-[#E6E3EC] font-td-mono text-[10px] px-1.5 py-0.5 focus:outline-none focus:border-[#A89FBD] cursor-pointer"
            >
              {WIRE_TARGET_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>
      )}

      {/* Slim collapse/expand handle bar */}
      <div className="flex items-center justify-between px-3 h-7 bg-[#111111]/95 border-t border-[#26252B] text-[11px] font-td-mono">
        <div className="flex items-center gap-3 text-[#8A8694] truncate">
          <span className="text-[#E6E3EC]">
            Patchbay
          </span>
          <span aria-hidden="true">·</span>
          <span>
            Gesture: <strong className="text-[#A89FBD] font-normal capitalize">{telemetry.dominantGesture}</strong>
          </span>
          <span aria-hidden="true">·</span>
          <span className="tabular-nums">
            Spores: {telemetry.activeParticles}
          </span>
          <span aria-hidden="true">·</span>
          <span className="uppercase">
            Lens: <strong className="text-[#E6E3EC] font-normal">{telemetry.activeLens}</strong>
          </span>
          <span aria-hidden="true">·</span>
          <span className="uppercase">
            Cam: <strong className="text-[#E6E3EC] font-normal">{telemetry.activeCameraAngle}</strong>
          </span>
          <span aria-hidden="true">·</span>
          <span className="tabular-nums">
            DOF: {telemetry.cameraFocusDepth.toFixed(2)}
          </span>
          {(params.writeMode || telemetry.writeActive) && (
            <>
              <span aria-hidden="true">·</span>
              <span className={telemetry.writeActive ? 'text-[#A89FBD]' : 'text-[#E6E3EC]'}>
                {telemetry.writeActive ? 'Write Active' : 'Write Ready'}
              </span>
            </>
          )}
          {telemetry.fractureIntensity > 0.08 && (
            <>
              <span aria-hidden="true">·</span>
              <span className="text-[#e07a96] tabular-nums">
                Stress {(telemetry.fractureIntensity * 100).toFixed(0)}%
              </span>
            </>
          )}
          <span aria-hidden="true">·</span>
          <span className="tabular-nums">
            {telemetry.choreographyActive
              ? 'Idle Choreography'
              : inputMode === 'webcam'
                ? telemetry.trackingStatus === 'mediapipe'
                  ? 'Webcam · MediaPipe 21-pt'
                  : 'Webcam Active'
                : 'Pointer Active'}
          </span>
          {pendingSource && (
            <span className="text-[#A89FBD]">
              · Select target IN port for {pendingSource}
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={onToggleCollapsed}
          aria-expanded={!collapsed}
          className="px-2 py-0.5 border border-[#26252B] bg-[#161619] text-[#E6E3EC] hover:border-[#A89FBD] flex items-center gap-1 cursor-pointer whitespace-nowrap shrink-0"
        >
          {collapsed ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
          <span>{collapsed ? 'Expand Operators' : 'Collapse'}</span>
        </button>
      </div>

      {/* Operator Nodes & SVG Wire Overlay */}
      {!collapsed && (
        <div
          ref={networkContainerRef}
          className="relative w-full bg-[#09090B]/95 border-t border-[#26252B] px-4 py-2.5 overflow-x-auto td-scroll"
        >
          {/* SVG Signal Wires */}
          <svg
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 w-full h-full z-0"
          >
            {wireGeoms.map((wg) => (
              <path
                key={wg.id}
                d={wg.d}
                fill="none"
                stroke={
                  wg.id === inspectedWireId
                    ? '#E6E3EC'
                    : wg.active
                      ? '#A89FBD'
                      : '#2E2C36'
                }
                strokeWidth={wg.id === inspectedWireId ? 2 : wg.active ? 1.5 : 1}
                strokeDasharray={wg.active ? undefined : '3 3'}
                opacity={wg.active ? 0.55 + Math.min(0.45, wg.value * 0.45) : 0.45}
              />
            ))}
          </svg>

          {/* Clickable Wire Modulation Readout Badges (opens Live Wire Inspector) */}
          {wireGeoms.map((wg) => (
            <button
              key={`badge-${wg.id}`}
              data-wire-badge="true"
              type="button"
              onClick={() =>
                setInspectedWireId((prev) => (prev === wg.id ? null : wg.id))
              }
              title={`Inspect wire ${wg.label}`}
              aria-label={`Inspect signal wire ${wg.label}`}
              style={{
                left: `${wg.midX}px`,
                top: `${wg.midY}px`,
                transform: 'translate(-50%, -50%)',
              }}
              className={`absolute z-20 px-1 py-0 text-[9px] font-td-mono tabular-nums border cursor-pointer transition-colors ${
                wg.id === inspectedWireId
                  ? 'bg-[#A89FBD] border-[#E6E3EC] text-[#070709]'
                  : wg.active
                    ? 'bg-[#111111] border-[#A89FBD]/70 text-[#E6E3EC] hover:border-[#E6E3EC]'
                    : 'bg-[#111111] border-[#26252B] text-[#666270] hover:text-[#A89FBD]'
              }`}
            >
              {wg.active
                ? `${wg.polarity === -1 ? '-' : ''}${wg.value.toFixed(2)}`
                : 'OFF'}
            </button>
          ))}

          {/* 6 TouchDesigner Operator Nodes */}
          <div className="relative z-10 grid grid-cols-6 gap-10 min-w-[1320px] pointer-events-none">
            {/* 1. cam1 TOP */}
            <div className="pointer-events-auto relative bg-[#111111] border border-[#26252B] p-2.5 flex flex-col gap-1.5">
              {renderPortSockets('cam1', false, true)}
              <div className="flex items-center justify-between border-b border-[#26252B] pb-1">
                <span className="font-td-mono text-[11px] font-medium text-[#E6E3EC]">
                  cam1
                </span>
                <span className="font-td-mono text-[10px] text-[#A89FBD]">TOP</span>
              </div>

              <div className="grid grid-cols-3 gap-1">
                {(['pointer', 'webcam', 'choreography'] as InputSourceMode[]).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => onChangeInputMode(m)}
                    className={`py-1 text-[10px] font-td-mono border cursor-pointer capitalize ${
                      inputMode === m
                        ? 'border-[#A89FBD] bg-[#A89FBD]/18 text-[#E6E3EC]'
                        : 'border-[#26252B] bg-[#161619] text-[#8A8694] hover:text-[#E6E3EC]'
                    }`}
                  >
                    {m === 'choreography' ? 'Choreo' : m}
                  </button>
                ))}
              </div>

              <div className="flex items-center justify-between text-[10px] font-td-mono text-[#8A8694]">
                <span className="flex items-center gap-1">
                  <Webcam className="w-3 h-3 text-[#A89FBD]" />
                  <span>Vel / Face</span>
                </span>
                <span className="text-[#E6E3EC] tabular-nums">
                  {telemetry.handSpeed.toFixed(2)} / {telemetry.faceProximity.toFixed(2)}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <ParameterSlider
                  id="cam-face-prox"
                  label="Face Prox"
                  value={params.faceProximityBias}
                  onChange={(v) => onChangeParams({ faceProximityBias: v })}
                />
                <ParameterSlider
                  id="cam-rig"
                  label="Camera Rig"
                  value={params.cinematicRigIntensity}
                  onChange={(v) => onChangeParams({ cinematicRigIntensity: v })}
                />
              </div>

              <div className="grid grid-cols-4 gap-1" role="group" aria-label="Camera angle presets">
                {cameraAngles.map((ang) => (
                  <button
                    key={ang.id}
                    type="button"
                    aria-pressed={params.cameraAngle === ang.id}
                    onClick={() => onChangeParams({ cameraAngle: ang.id })}
                    className={`py-0.5 text-[9px] font-td-mono border cursor-pointer ${
                      params.cameraAngle === ang.id
                        ? 'border-[#A89FBD] bg-[#A89FBD]/18 text-[#E6E3EC]'
                        : 'border-[#26252B] bg-[#161619] text-[#8A8694] hover:text-[#E6E3EC]'
                    }`}
                  >
                    {ang.label}
                  </button>
                ))}
              </div>

              <div className="grid grid-cols-[1fr_auto] gap-1.5 items-center pt-0.5">
                <button
                  type="button"
                  aria-pressed={params.writeMode}
                  onClick={() => onChangeParams({ writeMode: !params.writeMode })}
                  className={`py-1 px-2 text-[10px] font-td-mono border flex items-center justify-center gap-1.5 cursor-pointer transition-colors ${
                    params.writeMode
                      ? 'border-[#A89FBD] bg-[#A89FBD]/20 text-[#E6E3EC]'
                      : 'border-[#26252B] bg-[#161619] text-[#8A8694] hover:text-[#E6E3EC]'
                  }`}
                >
                  <PenTool className="w-3 h-3 text-[#A89FBD]" />
                  <span>Write Mode</span>
                </button>
                <label
                  title="Idle Choreography (10s)"
                  className="flex items-center gap-1 text-[10px] text-[#8A8694] cursor-pointer whitespace-nowrap"
                >
                  <input
                    type="checkbox"
                    checked={params.idleChoreography}
                    onChange={(e) => onChangeParams({ idleChoreography: e.target.checked })}
                    className="accent-[#A89FBD]"
                  />
                  <span>Choreo</span>
                </label>
              </div>

              {telemetry.webcamError && (
                <p className="text-[9px] text-[#e07a96] leading-tight truncate" title={telemetry.webcamError}>
                  {telemetry.webcamError}
                </p>
              )}
            </div>

            {/* 2. gesture1 CHOP */}
            <div className="pointer-events-auto relative bg-[#111111] border border-[#26252B] p-2.5 flex flex-col gap-1.5">
              {renderPortSockets('gesture1', true, true)}
              <div className="flex items-center justify-between border-b border-[#26252B] pb-1">
                <span className="font-td-mono text-[11px] font-medium text-[#E6E3EC]">
                  gesture1
                </span>
                <span className="font-td-mono text-[10px] text-[#A89FBD]">CHOP</span>
              </div>

              <div className="grid grid-cols-5 gap-1">
                {gestures.map((g) => (
                  <button
                    key={g.id}
                    type="button"
                    onClick={() => onChangeParams({ forcedGesture: g.id })}
                    className={`py-0.5 text-[9px] font-td-mono border cursor-pointer ${
                      params.forcedGesture === g.id
                        ? 'border-[#A89FBD] bg-[#A89FBD]/18 text-[#E6E3EC]'
                        : 'border-[#26252B] bg-[#161619] text-[#8A8694] hover:text-[#E6E3EC]'
                    }`}
                  >
                    {g.label}
                  </button>
                ))}
              </div>

              {/* Damped Gesture Classifier Bars */}
              <div className="grid grid-cols-2 gap-x-2 gap-y-1 text-[9px] font-td-mono">
                {(['press', 'pinch', 'fist', 'spread'] as GestureKind[]).map((k) => {
                  const v = telemetry.gestureWeights[k];
                  return (
                    <div key={k} className="flex flex-col gap-0.5">
                      <div className="flex justify-between text-[#8A8694]">
                        <span className="capitalize">{k}</span>
                        <span className="text-[#E6E3EC] tabular-nums">{v.toFixed(2)}</span>
                      </div>
                      <div className="w-full h-1 bg-[#1D1C22]">
                        <div
                          className="h-full bg-[#A89FBD]"
                          style={{ width: `${Math.round(v * 100)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>

              <ParameterSlider
                id="gest-physics"
                label="Dual Physics"
                value={params.dualPhysicsTension}
                onChange={(v) => onChangeParams({ dualPhysicsTension: v })}
              />

              <div className="grid grid-cols-2 gap-2">
                <label className="flex items-center justify-between text-[10px] text-[#8A8694] cursor-pointer">
                  <span>Dual Hands</span>
                  <input
                    type="checkbox"
                    checked={params.mirrorHand}
                    onChange={(e) => onChangeParams({ mirrorHand: e.target.checked })}
                    className="accent-[#A89FBD]"
                  />
                </label>

                <label
                  className={`flex items-center justify-between text-[10px] cursor-pointer ${
                    params.mirrorHand ? 'text-[#8A8694]' : 'text-[#55525E] opacity-60'
                  }`}
                >
                  <span>Counterpoint</span>
                  <input
                    type="checkbox"
                    disabled={!params.mirrorHand}
                    checked={params.dualCounterpoint}
                    onChange={(e) => onChangeParams({ dualCounterpoint: e.target.checked })}
                    className="accent-[#A89FBD]"
                  />
                </label>
              </div>
            </div>

            {/* 3. feedback1 TOP (with live mini-viewport) */}
            <div className="pointer-events-auto relative bg-[#111111] border border-[#26252B] p-2.5 flex flex-col gap-1.5">
              {renderPortSockets('feedback1', true, true)}
              <div className="flex items-center justify-between border-b border-[#26252B] pb-1">
                <span className="font-td-mono text-[11px] font-medium text-[#E6E3EC]">
                  feedback1
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={onClearFeedback}
                    aria-label="Clear condensation trails"
                    title="Clear thermal & condensation buffer"
                    className="text-[#8A8694] hover:text-[#E6E3EC] cursor-pointer"
                  >
                    <RotateCcw className="w-3 h-3" />
                  </button>
                  <span className="font-td-mono text-[10px] text-[#A89FBD]">TOP</span>
                </div>
              </div>

              <div className="flex gap-2 items-center">
                <canvas
                  ref={miniCanvasRef}
                  width={48}
                  height={48}
                  aria-label="Live condensation trail buffer preview"
                  className="w-12 h-12 border border-[#26252B] bg-[#070709] shrink-0"
                />
                <div className="flex-1 flex flex-col gap-1 min-w-0">
                  <ParameterSlider
                    id="fb-persist"
                    label="Persistence"
                    value={params.trailPersistence}
                    onChange={(v) => onChangeParams({ trailPersistence: v })}
                  />
                  <ParameterSlider
                    id="fb-diff"
                    label="Diffusion"
                    value={params.diffusionSpread}
                    onChange={(v) => onChangeParams({ diffusionSpread: v })}
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <ParameterSlider
                  id="fb-evap"
                  label="Evap"
                  value={params.evaporationRate}
                  onChange={(v) => onChangeParams({ evaporationRate: v })}
                />
                <ParameterSlider
                  id="fb-droplets"
                  label="Droplets"
                  value={params.dropletIntensity}
                  onChange={(v) => onChangeParams({ dropletIntensity: v })}
                />
              </div>

              <div className="grid grid-cols-[1fr_auto] gap-2 items-center">
                <ParameterSlider
                  id="fb-crystal"
                  label="Frost Crystals"
                  value={params.crystalGrowthRate}
                  onChange={(v) => onChangeParams({ crystalGrowthRate: v })}
                />
                <label className="flex items-center gap-1.5 cursor-pointer pt-1">
                  <span className="text-[10px] text-[#8A8694]">Heat</span>
                  <input
                    type="color"
                    aria-label="Heat tint color"
                    value={params.heatTint}
                    onChange={(e) => onChangeParams({ heatTint: e.target.value })}
                    className="w-5 h-4 bg-transparent border border-[#26252B] p-0 cursor-pointer"
                  />
                </label>
              </div>
            </div>

            {/* 4. particles1 SOP */}
            <div className="pointer-events-auto relative bg-[#111111] border border-[#26252B] p-2.5 flex flex-col gap-1.5">
              {renderPortSockets('particles1', true, true)}
              <div className="flex items-center justify-between border-b border-[#26252B] pb-1">
                <span className="font-td-mono text-[11px] font-medium text-[#E6E3EC]">
                  particles1
                </span>
                <span className="font-td-mono text-[10px] text-[#A89FBD]">SOP</span>
              </div>

              <ParameterSlider
                id="pt-density"
                label="Particle Density"
                value={params.particleDensity}
                onChange={(v) => onChangeParams({ particleDensity: v })}
              />
              <ParameterSlider
                id="pt-turb"
                label="Curl Turbulence"
                value={params.turbulence}
                onChange={(v) => onChangeParams({ turbulence: v })}
              />
              <div className="grid grid-cols-2 gap-2">
                <ParameterSlider
                  id="pt-buoy"
                  label="Buoyancy"
                  min={-0.5}
                  max={1}
                  value={params.buoyancy}
                  onChange={(v) => onChangeParams({ buoyancy: v })}
                />
                <ParameterSlider
                  id="pt-emit"
                  label="Emission"
                  value={params.fingertipEmission}
                  onChange={(v) => onChangeParams({ fingertipEmission: v })}
                />
              </div>
              <div className="grid grid-cols-2 gap-2">
                <ParameterSlider
                  id="pt-props"
                  label="Glass Props"
                  value={params.propDensity}
                  onChange={(v) => onChangeParams({ propDensity: v })}
                />
                <ParameterSlider
                  id="pt-bounce"
                  label="Bounce"
                  value={params.propBounciness}
                  onChange={(v) => onChangeParams({ propBounciness: v })}
                />
              </div>
            </div>

            {/* 5. displace1 MAT */}
            <div className="pointer-events-auto relative bg-[#111111] border border-[#26252B] p-2.5 flex flex-col gap-1.5">
              {renderPortSockets('displace1', true, false)}
              <div className="flex items-center justify-between border-b border-[#26252B] pb-1">
                <span className="font-td-mono text-[11px] font-medium text-[#E6E3EC]">
                  displace1
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() =>
                      onChangeParams({
                        qualityTier: (params.qualityTier === 'ultra'
                          ? 'balanced'
                          : 'ultra') as QualityTier,
                      })
                    }
                    aria-label="Toggle optical shader quality tier"
                    className="px-1 py-0 text-[9px] font-td-mono border border-[#26252B] bg-[#161619] text-[#8A8694] hover:border-[#A89FBD] hover:text-[#E6E3EC] uppercase cursor-pointer"
                  >
                    {params.qualityTier}
                  </button>
                  <span className="font-td-mono text-[10px] text-[#A89FBD]">MAT</span>
                </div>
              </div>

              <div className="grid grid-cols-4 gap-1" role="group" aria-label="Optical material lens modes">
                {lensModes.map((lens) => (
                  <button
                    key={lens.id}
                    type="button"
                    aria-pressed={params.lensMode === lens.id}
                    onClick={() => onChangeParams({ lensMode: lens.id })}
                    className={`py-0.5 text-[9px] font-td-mono border cursor-pointer ${
                      params.lensMode === lens.id
                        ? 'border-[#A89FBD] bg-[#A89FBD]/18 text-[#E6E3EC]'
                        : 'border-[#26252B] bg-[#161619] text-[#8A8694] hover:text-[#E6E3EC]'
                    }`}
                  >
                    {lens.label}
                  </button>
                ))}
              </div>

              <div className="grid grid-cols-2 gap-2">
                <ParameterSlider
                  id="dp-frost"
                  label="Frost"
                  value={params.frostDensity}
                  onChange={(v) => onChangeParams({ frostDensity: v })}
                />
                <ParameterSlider
                  id="dp-refract"
                  label="Refraction"
                  value={params.refractionStrength}
                  onChange={(v) => onChangeParams({ refractionStrength: v })}
                />
              </div>
              <div className="grid grid-cols-2 gap-2">
                <ParameterSlider
                  id="dp-disp"
                  label="Dispersion"
                  value={params.chromaticDispersion}
                  onChange={(v) => onChangeParams({ chromaticDispersion: v })}
                />
                <ParameterSlider
                  id="dp-irid"
                  label="Iridescence"
                  value={params.iridescenceStrength}
                  onChange={(v) => onChangeParams({ iridescenceStrength: v })}
                />
              </div>
              <div className="grid grid-cols-2 gap-2">
                <ParameterSlider
                  id="dp-bloom"
                  label="HDR Bloom"
                  value={params.bloomStrength}
                  onChange={(v) => onChangeParams({ bloomStrength: v })}
                />
                <ParameterSlider
                  id="dp-dof"
                  label="DOF Focus"
                  value={params.dofStrength}
                  onChange={(v) => onChangeParams({ dofStrength: v })}
                />
              </div>
            </div>

            {/* 6. audio1 CHOP */}
            <div className="pointer-events-auto relative bg-[#111111] border border-[#26252B] p-2.5 flex flex-col gap-1.5">
              {renderPortSockets('audio1', true, false)}
              <div className="flex items-center justify-between border-b border-[#26252B] pb-1">
                <span className="font-td-mono text-[11px] font-medium text-[#E6E3EC]">
                  audio1
                </span>
                <span className="font-td-mono text-[10px] text-[#A89FBD]">CHOP</span>
              </div>

              <button
                type="button"
                onClick={() => onChangeParams({ audioEnabled: !params.audioEnabled })}
                className={`w-full py-1 px-2 text-[10px] font-td-mono border flex items-center justify-between cursor-pointer transition-colors ${
                  params.audioEnabled
                    ? 'border-[#A89FBD] bg-[#A89FBD]/18 text-[#E6E3EC]'
                    : 'border-[#26252B] bg-[#161619] text-[#8A8694] hover:text-[#E6E3EC]'
                }`}
              >
                <span className="flex items-center gap-1.5">
                  {params.audioEnabled ? (
                    <Volume2 className="w-3 h-3 text-[#A89FBD]" />
                  ) : (
                    <VolumeX className="w-3 h-3" />
                  )}
                  <span>{params.audioEnabled ? 'Audio Active' : 'Enable Audio'}</span>
                </span>
                <span className="tabular-nums">Chimes: {telemetry.chimeCount}</span>
              </button>

              <ParameterSlider
                id="au-gain"
                label="Synth Gain"
                value={params.audioGain}
                onChange={(v) => onChangeParams({ audioGain: v })}
              />
              <ParameterSlider
                id="au-reverb"
                label="Glass Reverb"
                value={params.reverbMix}
                onChange={(v) => onChangeParams({ reverbMix: v })}
              />
            </div>
          </div>
        </div>
      )}
    </section>
  );
};

