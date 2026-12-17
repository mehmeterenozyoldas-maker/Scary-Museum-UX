import { CURATED_PRESETS, DEFAULT_PARAMS, DEFAULT_WIRES } from './presets';
import {
  CameraAnglePreset,
  GestureKind,
  InstallationParams,
  MaterialLensMode,
  PresetId,
  SavedPatchRecord,
  SequencerCue,
  WireConnection,
} from './types';

const SAVED_PATCHES_KEY = 'vfgh_saved_patches_v1';
const SEQUENCER_CUES_KEY = 'vfgh_sequencer_cues_v1';

const VALID_LENSES = new Set<MaterialLensMode>(['dermal', 'xray', 'thermal', 'hybrid']);
const VALID_ANGLES = new Set<CameraAnglePreset>(['front', 'macro', 'oblique', 'overhead']);
const VALID_GESTURES = new Set<GestureKind | 'auto'>(['auto', 'press', 'pinch', 'fist', 'spread']);
const VALID_PRESETS = new Set<PresetId>(CURATED_PRESETS.map((p) => p.id));

export const DEFAULT_SEQUENCER_CUES: SequencerCue[] = [
  {
    id: 'cue-1',
    label: 'Frost Awakening',
    presetId: 'bioluminescent_frost',
    lensMode: 'dermal',
    cameraAngle: 'front',
    gesture: 'press',
    durationSec: 6,
    fadeSec: 1.8,
  },
  {
    id: 'cue-2',
    label: 'X-Ray Resonance',
    presetId: 'astral_mercury',
    lensMode: 'xray',
    cameraAngle: 'oblique',
    gesture: 'pinch',
    durationSec: 6,
    fadeSec: 2.0,
  },
  {
    id: 'cue-3',
    label: 'Thermal Pulse',
    presetId: 'blood_quartz',
    lensMode: 'thermal',
    cameraAngle: 'macro',
    gesture: 'spread',
    durationSec: 6,
    fadeSec: 1.8,
  },
];

function clampNum(v: unknown, min: number, max: number, fallback: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) return fallback;
  return v < min ? min : v > max ? max : v;
}

function toBase64Url(str: string): string {
  const bytes = new TextEncoder().encode(str);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i]);
  }
  const b64 = typeof btoa === 'function' ? btoa(bin) : Buffer.from(bytes).toString('base64');
  return b64.replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

function fromBase64Url(encoded: string): string {
  const padded = encoded.replace(/-/g, '+').replace(/_/g, '/') + '==='.slice((encoded.length + 3) % 4);
  if (typeof atob === 'function') {
    const bin = atob(padded);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
    return new TextDecoder().decode(bytes);
  }
  return Buffer.from(padded, 'base64').toString('utf8');
}

export function sanitizeParamsPatch(raw: Record<string, unknown>): Partial<InstallationParams> {
  const out: Partial<InstallationParams> = {};
  const numRanges: Array<[keyof InstallationParams, number, number]> = [
    ['frostDensity', 0, 1],
    ['refractionStrength', 0, 1],
    ['chromaticDispersion', 0, 1],
    ['iridescenceStrength', 0, 1],
    ['bloomStrength', 0, 1],
    ['dofStrength', 0, 1],
    ['trailPersistence', 0, 1],
    ['diffusionSpread', 0, 1],
    ['evaporationRate', 0, 1],
    ['dropletIntensity', 0, 1],
    ['crystalGrowthRate', 0, 1],
    ['particleDensity', 0, 1],
    ['turbulence', 0, 1],
    ['buoyancy', -1, 1],
    ['fingertipEmission', 0, 1],
    ['propDensity', 0, 1],
    ['propBounciness', 0, 1],
    ['dualPhysicsTension', 0, 1],
    ['cinematicRigIntensity', 0, 1],
    ['faceProximityBias', 0, 1],
    ['audioGain', 0, 1],
    ['reverbMix', 0, 1],
  ];

  for (const [key, min, max] of numRanges) {
    if (key in raw && typeof raw[key] === 'number' && Number.isFinite(raw[key])) {
      (out as Record<string, unknown>)[key] = clampNum(
        raw[key],
        min,
        max,
        DEFAULT_PARAMS[key] as number,
      );
    }
  }

  const boolKeys: Array<keyof InstallationParams> = [
    'writeMode',
    'mirrorHand',
    'dualCounterpoint',
    'idleChoreography',
  ];
  for (const key of boolKeys) {
    if (typeof raw[key] === 'boolean') {
      (out as Record<string, unknown>)[key] = raw[key];
    }
  }

  const hexKeys: Array<keyof InstallationParams> = [
    'heatTint',
    'frostTint',
    'sporeColorA',
    'sporeColorB',
    'bgTint',
    'handTint',
  ];
  for (const key of hexKeys) {
    const val = raw[key];
    if (typeof val === 'string' && /^#[0-9a-fA-F]{6}$/.test(val)) {
      (out as Record<string, unknown>)[key] = val;
    }
  }

  if (typeof raw.lensMode === 'string' && VALID_LENSES.has(raw.lensMode as MaterialLensMode)) {
    out.lensMode = raw.lensMode as MaterialLensMode;
  }
  if (typeof raw.cameraAngle === 'string' && VALID_ANGLES.has(raw.cameraAngle as CameraAnglePreset)) {
    out.cameraAngle = raw.cameraAngle as CameraAnglePreset;
  }
  if (typeof raw.forcedGesture === 'string' && VALID_GESTURES.has(raw.forcedGesture as GestureKind | 'auto')) {
    out.forcedGesture = raw.forcedGesture as GestureKind | 'auto';
  }
  if (raw.qualityTier === 'ultra' || raw.qualityTier === 'balanced') {
    out.qualityTier = raw.qualityTier;
  }

  return out;
}

/**
 * Encodes diffed installation parameters, active preset ID, and patchbay wires into a compact `#patch=...` URL hash.
 */
export function encodePatchHash(
  params: InstallationParams,
  wires: WireConnection[],
  presetId: PresetId = 'bioluminescent_frost',
): string {
  const diff: Record<string, unknown> = {};
  (Object.keys(DEFAULT_PARAMS) as Array<keyof InstallationParams>).forEach((key) => {
    if (key === 'audioEnabled') return; // Never force unmuted audio on page load from URL
    if (params[key] !== DEFAULT_PARAMS[key]) {
      diff[key] = params[key];
    }
  });

  const payload = {
    v: 2,
    pr: presetId,
    p: diff,
    w: wires.map((w) => [w.id, w.from, w.to, w.targetParam, Number(w.gain.toFixed(2)), w.polarity, w.active ? 1 : 0]),
  };

  return `#patch=${toBase64Url(JSON.stringify(payload))}`;
}

export interface DecodedPatchPayload {
  presetId: PresetId;
  params: Partial<InstallationParams>;
  wires?: WireConnection[];
}

/**
 * Decodes and validates a `#patch=...` URL hash safely. Returns null on empty or malformed hashes.
 */
export function decodePatchHash(hashStr: string): DecodedPatchPayload | null {
  if (!hashStr || !hashStr.includes('patch=')) return null;
  const match = hashStr.match(/patch=([A-Za-z0-9\-_]+)/);
  if (!match) return null;

  try {
    const parsed = JSON.parse(fromBase64Url(match[1])) as Record<string, unknown>;
    if (!parsed || typeof parsed !== 'object') return null;

    const presetId: PresetId =
      typeof parsed.pr === 'string' && VALID_PRESETS.has(parsed.pr as PresetId)
        ? (parsed.pr as PresetId)
        : 'bioluminescent_frost';

    const params =
      parsed.p && typeof parsed.p === 'object'
        ? sanitizeParamsPatch(parsed.p as Record<string, unknown>)
        : {};

    let wires: WireConnection[] | undefined;
    if (Array.isArray(parsed.w)) {
      const validIds = new Set(['cam1', 'gesture1', 'feedback1', 'particles1', 'displace1', 'audio1']);
      const validTargets = new Set([
        'refraction',
        'dispersion',
        'bloom',
        'emission',
        'turbulence',
        'persistence',
        'reverbMix',
        'cameraDolly',
      ]);
      const built: WireConnection[] = [];
      for (const row of parsed.w) {
        if (!Array.isArray(row) || row.length < 7) continue;
        const [id, from, to, targetParam, gain, polarity, active] = row;
        if (
          typeof id === 'string' &&
          validIds.has(String(from)) &&
          validIds.has(String(to)) &&
          validTargets.has(String(targetParam))
        ) {
          built.push({
            id,
            from: from as WireConnection['from'],
            to: to as WireConnection['to'],
            targetParam: targetParam as WireConnection['targetParam'],
            gain: clampNum(gain, 0, 1.5, 0.72),
            polarity: polarity === -1 ? -1 : 1,
            active: Boolean(active),
          });
        }
      }
      if (built.length > 0) wires = built;
    }

    return { presetId, params, wires };
  } catch {
    return null;
  }
}

export function loadSavedPatches(): SavedPatchRecord[] {
  if (typeof window === 'undefined' || !window.localStorage) return [];
  try {
    const raw = window.localStorage.getItem(SAVED_PATCHES_KEY);
    if (!raw) return [];
    const arr = JSON.parse(raw);
    if (!Array.isArray(arr)) return [];
    return arr
      .filter((item) => item && typeof item.id === 'string' && typeof item.name === 'string' && item.params)
      .map((item) => ({
        id: item.id,
        name: String(item.name).slice(0, 40),
        createdAt: typeof item.createdAt === 'number' ? item.createdAt : Date.now(),
        presetId: VALID_PRESETS.has(item.presetId) ? item.presetId : 'bioluminescent_frost',
        params: {
          ...DEFAULT_PARAMS,
          ...sanitizeParamsPatch(item.params as Record<string, unknown>),
          audioEnabled: false,
        },
        wires: Array.isArray(item.wires) && item.wires.length > 0
          ? item.wires
          : DEFAULT_WIRES.map((w) => ({ ...w })),
      }));
  } catch {
    return [];
  }
}

export function savePatchesToStorage(records: SavedPatchRecord[]): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(SAVED_PATCHES_KEY, JSON.stringify(records));
  } catch {
    // Ignore storage quota errors
  }
}

export function loadSequencerCues(): SequencerCue[] {
  if (typeof window === 'undefined' || !window.localStorage) {
    return DEFAULT_SEQUENCER_CUES.map((c) => ({ ...c }));
  }
  try {
    const raw = window.localStorage.getItem(SEQUENCER_CUES_KEY);
    if (!raw) return DEFAULT_SEQUENCER_CUES.map((c) => ({ ...c }));
    const arr = JSON.parse(raw);
    if (!Array.isArray(arr) || arr.length === 0) {
      return DEFAULT_SEQUENCER_CUES.map((c) => ({ ...c }));
    }
    return arr.map((c, idx) => ({
      id: typeof c.id === 'string' ? c.id : `cue-${idx + 1}`,
      label: typeof c.label === 'string' && c.label.trim() ? c.label.slice(0, 32) : `Cue ${idx + 1}`,
      presetId: VALID_PRESETS.has(c.presetId) ? c.presetId : 'bioluminescent_frost',
      lensMode: VALID_LENSES.has(c.lensMode) ? c.lensMode : 'dermal',
      cameraAngle: VALID_ANGLES.has(c.cameraAngle) ? c.cameraAngle : 'front',
      gesture: VALID_GESTURES.has(c.gesture) ? c.gesture : 'auto',
      durationSec: clampNum(c.durationSec, 2, 30, 6),
      fadeSec: clampNum(c.fadeSec, 0.4, 6, 1.8),
    }));
  } catch {
    return DEFAULT_SEQUENCER_CUES.map((c) => ({ ...c }));
  }
}

export function saveSequencerCues(cues: SequencerCue[]): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    window.localStorage.setItem(SEQUENCER_CUES_KEY, JSON.stringify(cues));
  } catch {
    // Ignore quota errors
  }
}
