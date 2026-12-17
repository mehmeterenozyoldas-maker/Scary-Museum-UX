export type GestureKind = 'press' | 'pinch' | 'fist' | 'spread';

export type PresetId =
  | 'bioluminescent_frost'
  | 'astral_mercury'
  | 'blood_quartz'
  | 'solar_eclipse'
  | 'frosted_alabaster';

export type InputSourceMode = 'pointer' | 'webcam' | 'choreography';

export type OperatorId =
  | 'cam1'
  | 'gesture1'
  | 'feedback1'
  | 'particles1'
  | 'displace1'
  | 'audio1';

export type OperatorFamily = 'TOP' | 'CHOP' | 'SOP' | 'MAT';

export type QualityTier = 'ultra' | 'balanced';

export type MaterialLensMode = 'dermal' | 'xray' | 'thermal' | 'hybrid';

export type CameraAnglePreset = 'front' | 'macro' | 'oblique' | 'overhead';

export interface WireConnection {
  id: string;
  from: OperatorId;
  to: OperatorId;
  targetParam:
    | 'refraction'
    | 'dispersion'
    | 'bloom'
    | 'emission'
    | 'turbulence'
    | 'persistence'
    | 'reverbMix'
    | 'cameraDolly';
  gain: number; // 0..1.5
  polarity: 1 | -1;
  active: boolean;
}

export interface GestureWeights {
  press: number;
  pinch: number;
  fist: number;
  spread: number;
}

export interface JointPose3D {
  x: number;
  y: number;
  z: number;
}

export interface HandPoseTelemetry {
  wrist: JointPose3D;
  palmNormal: JointPose3D;
  fingertips: [JointPose3D, JointPose3D, JointPose3D, JointPose3D, JointPose3D];
  fingerCurls: [number, number, number, number, number];
  fingerSplays: [number, number, number, number, number];
  pinchDistance: number;
  velocity: number;
  contactDepth: number;
}

export interface InstallationParams {
  // Optical frost, lens bending & HDR VFX (displace1)
  frostDensity: number; // 0..1
  refractionStrength: number; // 0..1
  chromaticDispersion: number; // 0..1
  iridescenceStrength: number; // 0..1
  bloomStrength: number; // 0..1 Selective HDR bloom
  dofStrength: number; // 0..1 Depth-of-field rack focus
  qualityTier: QualityTier;
  lensMode: MaterialLensMode;
  // Condensation droplets, crystal growth, writing & thermal feedback (feedback1)
  trailPersistence: number; // 0..1
  diffusionSpread: number; // 0..1
  evaporationRate: number; // 0..1
  dropletIntensity: number; // 0..1 gravity condensation runoff
  crystalGrowthRate: number; // 0..1 face-breath dendritic frost crystal growth
  heatTint: string; // hex color
  // Sub-glass particles & physical chamber props (particles1)
  particleDensity: number; // 0..1 (scales 1500..3000)
  turbulence: number; // 0..1
  buoyancy: number; // -1..1
  fingertipEmission: number; // 0..1
  propDensity: number; // 0..1 floating prisms & spheres behind glass
  propBounciness: number; // 0..1 prop spring restitution
  // Dual-hand, Writing, Camera & Face Proximity (gesture1 / cam1)
  writeMode: boolean; // Persistent finger-writing on frosted glass
  mirrorHand: boolean; // Two hands active
  dualCounterpoint: boolean; // True = organic dual-hand counterpoint, False = exact symmetry
  dualPhysicsTension: number; // 0..1 magnetic & compression coupling
  cinematicRigIntensity: number; // 0..1 reactive camera dolly & rim lighting
  cameraAngle: CameraAnglePreset;
  forcedGesture: GestureKind | 'auto';
  idleChoreography: boolean;
  faceProximityBias: number; // 0..1 manual/auto face proximity boost
  // Audio (audio1)
  audioEnabled: boolean;
  audioGain: number; // 0..1
  reverbMix: number; // 0..1
  // Palette
  frostTint: string;
  sporeColorA: string;
  sporeColorB: string;
  bgTint: string;
  handTint: string;
}

export interface PresetDefinition {
  id: PresetId;
  name: string;
  subtitle: string;
  params: Partial<InstallationParams>;
}

export interface SavedPatchRecord {
  id: string;
  name: string;
  createdAt: number;
  presetId: PresetId;
  params: InstallationParams;
  wires: WireConnection[];
}

export interface SequencerCue {
  id: string;
  label: string;
  presetId: PresetId;
  lensMode: MaterialLensMode;
  cameraAngle: CameraAnglePreset;
  gesture: GestureKind | 'auto';
  durationSec: number;
  fadeSec: number;
}

export interface LiveTelemetry {
  gestureWeights: GestureWeights;
  dominantGesture: GestureKind;
  handSpeed: number;
  contactStrength: number;
  mirrorProximity: number;
  faceProximity: number;
  activeParticles: number;
  activeDropletEnergy: number;
  fractureIntensity: number;
  propEnergy: number;
  crystalCoverage: number;
  activeLens: MaterialLensMode;
  activeCameraAngle: CameraAnglePreset;
  cameraFocusDepth: number;
  writeActive: boolean;
  wireValues: Record<string, number>;
  fps: number;
  choreographyActive: boolean;
  webcamActive: boolean;
  trackingStatus: 'pointer' | 'mediapipe' | 'optical-flow';
  webcamError: string | null;
  chimeCount: number;
}
