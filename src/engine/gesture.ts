import * as THREE from 'three';
import {
  GestureKind,
  GestureWeights,
  HandPoseTelemetry,
  JointPose3D,
  WireConnection,
} from './types';
import { FingerJointTriple, QuatPose, TrackedHandPose } from './landmarkMapping';
export type { FingerJointTriple, QuatPose };

export interface GestureSpringState {
  weights: GestureWeights;
  velocities: GestureWeights;
  prevPinchWeight: number;
  pinchReleased: boolean;
  dominant: GestureKind;
}

export interface PointerPoseInput {
  ndcX: number; // -1..1
  ndcY: number; // -1..1
  pressed: boolean;
  glassPressBias: number; // 0..1
  spreadBias: number; // 0..1
  forcedGesture: GestureKind | 'auto';
}

export interface ProceduralHandFrame {
  wrist: JointPose3D;
  wristRot: JointPose3D; // Euler radians
  wristQuat?: QuatPose; // Unclamped SO(3) quaternion when tracked in full 3D
  curls: [number, number, number, number, number]; // thumb, index, middle, ring, pinky (0..1)
  jointBends?: [
    FingerJointTriple,
    FingerJointTriple,
    FingerJointTriple,
    FingerJointTriple,
    FingerJointTriple,
  ];
  thumbOpposition?: number;
  splays: [number, number, number, number, number]; // angular splay (-1..1)
  fingertips: [JointPose3D, JointPose3D, JointPose3D, JointPose3D, JointPose3D];
  palmNormal: JointPose3D;
  pinchDistance: number;
  contactDepth: number;
}

export const WEBXR_JOINT_NAMES = [
  'wrist',
  'thumb-metacarpal',
  'thumb-phalanx-proximal',
  'thumb-phalanx-distal',
  'thumb-tip',
  'index-finger-metacarpal',
  'index-finger-phalanx-proximal',
  'index-finger-phalanx-intermediate',
  'index-finger-phalanx-distal',
  'index-finger-tip',
  'middle-finger-metacarpal',
  'middle-finger-phalanx-proximal',
  'middle-finger-phalanx-intermediate',
  'middle-finger-phalanx-distal',
  'middle-finger-tip',
  'ring-finger-metacarpal',
  'ring-finger-phalanx-proximal',
  'ring-finger-phalanx-intermediate',
  'ring-finger-phalanx-distal',
  'ring-finger-tip',
  'pinky-finger-metacarpal',
  'pinky-finger-phalanx-proximal',
  'pinky-finger-phalanx-intermediate',
  'pinky-finger-phalanx-distal',
  'pinky-finger-tip',
] as const;

export function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function createGestureSpringState(): GestureSpringState {
  return {
    weights: { press: 0.7, pinch: 0.05, fist: 0.05, spread: 0.2 },
    velocities: { press: 0, pinch: 0, fist: 0, spread: 0 },
    prevPinchWeight: 0.05,
    pinchReleased: false,
    dominant: 'press',
  };
}

/**
 * Classifies raw 0..1 target gesture weights from finger curls, splays, pinch distance, and contact depth.
 */
export function classifyGestureTargets(
  pose: Pick<HandPoseTelemetry, 'fingerCurls' | 'fingerSplays' | 'pinchDistance' | 'contactDepth'>,
  forcedGesture: GestureKind | 'auto' = 'auto',
): GestureWeights {
  if (forcedGesture !== 'auto') {
    return {
      press: forcedGesture === 'press' ? 1 : 0,
      pinch: forcedGesture === 'pinch' ? 1 : 0,
      fist: forcedGesture === 'fist' ? 1 : 0,
      spread: forcedGesture === 'spread' ? 1 : 0,
    };
  }

  const [thumbCurl, indexCurl, middleCurl, ringCurl, pinkyCurl] = pose.fingerCurls;
  const nonThumbCurl = (indexCurl + middleCurl + ringCurl + pinkyCurl) * 0.25;
  const extension = clamp01(1 - nonThumbCurl * 1.15);

  const avgSplaySpan =
    (Math.abs(pose.fingerSplays[1] - pose.fingerSplays[2]) +
      Math.abs(pose.fingerSplays[2] - pose.fingerSplays[3]) +
      Math.abs(pose.fingerSplays[3] - pose.fingerSplays[4])) /
    3;

  const pinchProximity = clamp01(1 - (pose.pinchDistance - 0.14) / 0.36);
  const outerOpen = clamp01(1 - (middleCurl + ringCurl + pinkyCurl) / 2.2);
  const rawPinch = clamp01(
    pinchProximity * (0.45 + 0.55 * outerOpen) * (1 - clamp01((nonThumbCurl - 0.55) * 2)),
  );

  const rawFist = clamp01((nonThumbCurl - 0.42) / 0.48) * clamp01((thumbCurl + 0.35) / 1.1);

  const splayScore = clamp01((avgSplaySpan - 0.14) / 0.28);
  const rawSpread = clamp01(extension * splayScore * (1 - rawPinch * 0.7));

  const contactBoost = clamp01(0.45 + pose.contactDepth * 0.55);
  const rawPress = clamp01(extension * contactBoost * (1 - rawSpread * 0.55) * (1 - rawPinch * 0.8));

  const sum = rawPress + rawPinch + rawFist + rawSpread;
  if (sum < 0.0001) {
    return { press: 1, pinch: 0, fist: 0, spread: 0 };
  }

  return {
    press: rawPress / sum,
    pinch: rawPinch / sum,
    fist: rawFist / sum,
    spread: rawSpread / sum,
  };
}

/**
 * Second-order spring damping for smooth gesture state transitions (0..1) and pinch-release detection.
 */
export function stepGestureSpringState(
  state: GestureSpringState,
  targets: GestureWeights,
  dt: number,
  stiffness = 78,
  damping = 14,
): GestureSpringState {
  const safeDt = Math.min(Math.max(dt, 0.001), 0.05);
  const keys: GestureKind[] = ['press', 'pinch', 'fist', 'spread'];

  state.prevPinchWeight = state.weights.pinch;

  for (const k of keys) {
    const x = state.weights[k];
    const v = state.velocities[k];
    const accel = (targets[k] - x) * stiffness - v * damping;
    const nextV = v + accel * safeDt;
    const nextX = clamp01(x + nextV * safeDt);
    state.velocities[k] = nextV;
    state.weights[k] = nextX;
  }

  state.pinchReleased = state.prevPinchWeight >= 0.42 && state.weights.pinch < 0.42;

  let dom: GestureKind = 'press';
  let maxW = -1;
  for (const k of keys) {
    if (state.weights[k] > maxW) {
      maxW = state.weights[k];
      dom = k;
    }
  }
  state.dominant = dom;
  return state;
}

function finalizeHandFingertips(
  wristX: number,
  wristY: number,
  wristZ: number,
  wristRot: JointPose3D,
  curls: [number, number, number, number, number],
  splays: [number, number, number, number, number],
  mirrorSign: number,
): ProceduralHandFrame {
  const palmCenterY = wristY + 0.42;
  const fingerBaseOffsets: [number, number, number][] = [
    [-0.36 * mirrorSign, 0.26, 0.12],
    [-0.22 * mirrorSign, 0.58, 0.04],
    [-0.02 * mirrorSign, 0.64, 0.03],
    [0.18 * mirrorSign, 0.6, 0.03],
    [0.35 * mirrorSign, 0.5, 0.04],
  ];
  const fingerLengths = [0.46, 0.68, 0.74, 0.69, 0.55];

  const fingertips: [JointPose3D, JointPose3D, JointPose3D, JointPose3D, JointPose3D] = [
    { x: 0, y: 0, z: 0 },
    { x: 0, y: 0, z: 0 },
    { x: 0, y: 0, z: 0 },
    { x: 0, y: 0, z: 0 },
    { x: 0, y: 0, z: 0 },
  ];

  for (let i = 0; i < 5; i++) {
    const curl = curls[i];
    const splay = splays[i] * mirrorSign;
    const len = fingerLengths[i];
    const reachY = len * Math.cos(curl * 1.45);
    const reachZ = len * Math.sin(curl * 1.45) * 0.65;
    const bx = wristX + fingerBaseOffsets[i][0] + Math.sin(splay) * len * 0.65;
    const by = palmCenterY + (fingerBaseOffsets[i][1] - 0.42) + reachY;
    const bz = wristZ + fingerBaseOffsets[i][2] + reachZ * (i === 0 ? 0.35 : 0.65);

    fingertips[i] = { x: bx, y: by, z: bz };
  }

  const pinchFactor = clamp01((curls[0] + curls[1] - 0.7) * 1.45);
  if (pinchFactor > 0.01) {
    const mx = (fingertips[0].x + fingertips[1].x) * 0.5;
    const my = (fingertips[0].y + fingertips[1].y) * 0.5;
    const mz = (fingertips[0].z + fingertips[1].z) * 0.5;
    fingertips[0].x = lerp(fingertips[0].x, mx - 0.02 * mirrorSign, pinchFactor);
    fingertips[0].y = lerp(fingertips[0].y, my, pinchFactor);
    fingertips[0].z = lerp(fingertips[0].z, mz, pinchFactor);
    fingertips[1].x = lerp(fingertips[1].x, mx + 0.02 * mirrorSign, pinchFactor);
    fingertips[1].y = lerp(fingertips[1].y, my, pinchFactor);
    fingertips[1].z = lerp(fingertips[1].z, mz, pinchFactor);
  }

  const dx = fingertips[0].x - fingertips[1].x;
  const dy = fingertips[0].y - fingertips[1].y;
  const dz = fingertips[0].z - fingertips[1].z;
  const pinchDistance = Math.hypot(dx, dy, dz);

  let closestZ = -10;
  for (let i = 0; i < 5; i++) {
    if (fingertips[i].z > closestZ) closestZ = fingertips[i].z;
  }
  const contactDepth = clamp01((closestZ + 0.38) / 0.42);

  return {
    wrist: { x: wristX, y: wristY, z: wristZ },
    wristRot,
    curls,
    splays,
    fingertips,
    palmNormal: { x: Math.sin(wristRot.y) * 0.3, y: 0.1, z: 0.95 },
    pinchDistance,
    contactDepth,
  };
}

/**
 * Converts a live 21-point MediaPipe TrackedHandPose directly into a 26-bone rig frame
 * preserving full 3D quaternion wrist orientation, 15 per-joint angles, and thumb opposition.
 */
export function trackedPoseToHandFrame(pose: TrackedHandPose): ProceduralHandFrame {
  const mirrorSign = pose.side === 'right' ? -1 : 1;
  const frame = finalizeHandFingertips(
    pose.wrist.x,
    pose.wrist.y,
    pose.wrist.z,
    pose.wristRot,
    pose.curls,
    pose.splays,
    mirrorSign,
  );
  frame.wristQuat = { ...pose.wristQuat };
  frame.jointBends = pose.jointBends.map((jb) => [...jb] as FingerJointTriple) as [
    FingerJointTriple,
    FingerJointTriple,
    FingerJointTriple,
    FingerJointTriple,
    FingerJointTriple,
  ];
  frame.thumbOpposition = pose.thumbOpposition;
  return frame;
}

/**
 * Mirrors a tracked hand frame cleanly across X=0 onto the opposite hand rig.
 */
export function mirrorFrameToOppositeSide(frame: ProceduralHandFrame): ProceduralHandFrame {
  return {
    wrist: { x: -frame.wrist.x, y: frame.wrist.y, z: frame.wrist.z },
    wristRot: { x: frame.wristRot.x, y: -frame.wristRot.y, z: -frame.wristRot.z },
    wristQuat: frame.wristQuat
      ? {
          x: frame.wristQuat.x,
          y: -frame.wristQuat.y,
          z: -frame.wristQuat.z,
          w: frame.wristQuat.w,
        }
      : undefined,
    curls: [...frame.curls] as [number, number, number, number, number],
    jointBends: frame.jointBends
      ? (frame.jointBends.map((jb) => [...jb] as FingerJointTriple) as [
          FingerJointTriple,
          FingerJointTriple,
          FingerJointTriple,
          FingerJointTriple,
          FingerJointTriple,
        ])
      : undefined,
    thumbOpposition: frame.thumbOpposition,
    splays: [...frame.splays] as [number, number, number, number, number],
    fingertips: frame.fingertips.map((t) => ({ x: -t.x, y: t.y, z: t.z })) as [
      JointPose3D,
      JointPose3D,
      JointPose3D,
      JointPose3D,
      JointPose3D,
    ],
    palmNormal: { x: -frame.palmNormal.x, y: frame.palmNormal.y, z: frame.palmNormal.z },
    pinchDistance: frame.pinchDistance,
    contactDepth: frame.contactDepth,
  };
}

/**
 * Computes an expressive 25-bone pose frame for the primary (Left) hand.
 * When dual-hand mode is active, shifts natural default anchor slightly left (-0.42) so both hands frame gracefully.
 */
export function computeProceduralHandFrame(
  time: number,
  choreographyBlend: number,
  input: PointerPoseInput,
  webcamCentroid?: { x: number; y: number; spread: number; pinch: number; active: boolean },
  dualHandsActive = true,
): ProceduralHandFrame {
  const phase = (time * 0.25) % 4;
  const dualOffset = dualHandsActive ? -0.48 : 0;
  const choreoX = dualOffset + Math.sin(time * 0.55) * 0.34 + Math.sin(time * 0.23) * 0.12;
  const choreoY = Math.cos(time * 0.42) * 0.26 - 0.16;
  const pressPulse = 0.5 + 0.5 * Math.sin(time * 0.78);
  const choreoZ = -0.3 + pressPulse * 0.24;

  const bloomWeight = clamp01(1 - Math.abs(phase - 2.1) * 1.15);
  const pinchWeight = clamp01(1 - Math.abs(phase - 3.35) * 1.45);
  const fistWeight = clamp01(1 - Math.abs(phase - 1.15) * 1.7) * 0.55;

  const baseInputX = webcamCentroid?.active
    ? webcamCentroid.x * 1.15
    : dualHandsActive
      ? input.ndcX * 0.75 - 0.46
      : input.ndcX * 1.25;
  const baseInputY = webcamCentroid?.active ? webcamCentroid.y * 0.9 - 0.16 : input.ndcY * 0.85 - 0.18;

  const wristX = lerp(baseInputX, choreoX, choreographyBlend);
  const wristY = lerp(baseInputY, choreoY, choreographyBlend);

  const manualDepth = input.pressed ? -0.1 : -0.34 + input.glassPressBias * 0.24;
  const wristZ = lerp(manualDepth, choreoZ, choreographyBlend);

  let curls: [number, number, number, number, number] = [0.16, 0.1, 0.12, 0.16, 0.21];
  let splays: [number, number, number, number, number] = [-0.55, -0.18, 0.0, 0.18, 0.38];
  let thumbOpp = 0.22;

  if (choreographyBlend > 0.5 && input.forcedGesture === 'auto') {
    const cFist = fistWeight * 0.82;
    const cPinch = pinchWeight;
    thumbOpp = clamp01(0.24 + cPinch * 0.62 + cFist * 0.44 - bloomWeight * 0.18);
    curls = [
      0.18 + cPinch * 0.48 + cFist * 0.52,
      0.09 + cPinch * 0.58 + cFist * 0.82 - bloomWeight * 0.06,
      0.11 + cFist * 0.86 + cPinch * 0.14 - bloomWeight * 0.08,
      0.15 + cFist * 0.88 + cPinch * 0.2 - bloomWeight * 0.1,
      0.2 + cFist * 0.9 + cPinch * 0.24 - bloomWeight * 0.12,
    ];
    const spreadAmp = 1 + bloomWeight * 0.95 - cFist * 0.55;
    splays = [
      -0.55 - bloomWeight * 0.22,
      -0.18 * spreadAmp + cPinch * 0.12,
      0.0,
      0.18 * spreadAmp,
      0.38 * spreadAmp,
    ];
  } else if (input.forcedGesture === 'fist') {
    thumbOpp = 0.68;
    curls = [0.76, 0.92, 0.95, 0.96, 0.96];
    splays = [-0.25, -0.06, 0, 0.06, 0.12];
  } else if (input.forcedGesture === 'pinch') {
    thumbOpp = 0.78;
    curls = [0.22, 0.76, 0.22, 0.28, 0.34];
    splays = [-0.18, -0.04, 0.04, 0.18, 0.34];
  } else if (input.forcedGesture === 'spread') {
    thumbOpp = 0.08;
    curls = [0.05, 0.02, 0.02, 0.03, 0.05];
    splays = [-0.88, -0.44, 0.0, 0.42, 0.78];
  } else {
    const pinchAmt = webcamCentroid?.active ? webcamCentroid.pinch : input.pressed ? 0.95 : 0;
    const spreadAmt = webcamCentroid?.active ? webcamCentroid.spread : input.spreadBias;
    const restCascade = clamp01(1 - input.glassPressBias * 1.15);
    thumbOpp = clamp01(0.18 + pinchAmt * 0.64 - spreadAmt * 0.14);
    curls = [
      0.09 + pinchAmt * 0.42,
      0.08 + restCascade * 0.05 + pinchAmt * 0.58 - spreadAmt * 0.08,
      0.08 + restCascade * 0.09 + pinchAmt * 0.14 - spreadAmt * 0.06,
      0.1 + restCascade * 0.13 + pinchAmt * 0.18 - spreadAmt * 0.06,
      0.13 + restCascade * 0.17 + pinchAmt * 0.24 - spreadAmt * 0.08,
    ];
    const amp = 1 + spreadAmt * 1.05;
    splays = [
      -0.6 - spreadAmt * 0.3,
      -0.18 * amp + pinchAmt * 0.14,
      0,
      0.18 * amp,
      0.38 * amp,
    ];
  }

  const wristRot: JointPose3D = {
    x: -0.16 + Math.sin(time * 0.7) * 0.07 + wristY * 0.16,
    y: (dualHandsActive ? 0.16 : 0) + Math.sin(time * 0.45) * 0.1 - wristX * 0.18,
    z: Math.cos(time * 0.5) * 0.07 - wristX * 0.12,
  };

  const frame = finalizeHandFingertips(wristX, wristY, wristZ, wristRot, curls, splays, 1);
  frame.thumbOpposition = thumbOpp;
  const q = new THREE.Quaternion().setFromEuler(
    new THREE.Euler(wristRot.x, wristRot.y, wristRot.z, 'XYZ'),
  );
  frame.wristQuat = { x: q.x, y: q.y, z: q.z, w: q.w };
  return frame;
}

/**
 * Computes the companion Right hand pose: either organic counterpoint interplay or exact mirror symmetry,
 * or tracks the secondary webcam hand blob directly when available.
 */
export function computeCounterpartHandFrame(
  time: number,
  primary: ProceduralHandFrame,
  counterpoint: boolean,
  forcedGesture: GestureKind | 'auto',
  rightWebcam?: { x: number; y: number; spread: number; pinch: number; active: boolean },
): ProceduralHandFrame {
  if (rightWebcam?.active) {
    const rx = rightWebcam.x * 1.15;
    const ry = rightWebcam.y * 0.9 - 0.16;
    const rz = -0.24 + (1 - rightWebcam.pinch) * 0.14;
    const curls: [number, number, number, number, number] = [
      0.16 + rightWebcam.pinch * 0.48,
      0.1 + rightWebcam.pinch * 0.56,
      0.1 + rightWebcam.pinch * 0.14,
      0.12 + rightWebcam.pinch * 0.18,
      0.16 + rightWebcam.pinch * 0.22,
    ];
    const amp = 1 + rightWebcam.spread * 0.9;
    const splays: [number, number, number, number, number] = [
      -0.55 - rightWebcam.spread * 0.24,
      -0.18 * amp,
      0,
      0.18 * amp,
      0.38 * amp,
    ];
    const rightFrame = finalizeHandFingertips(
      rx,
      ry,
      rz,
      { x: -0.14 + ry * 0.15, y: -0.15 - rx * 0.18, z: -rx * 0.1 },
      curls,
      splays,
      -1,
    );
    rightFrame.thumbOpposition = clamp01(0.18 + rightWebcam.pinch * 0.64 - rightWebcam.spread * 0.14);
    return rightFrame;
  }

  if (!counterpoint) {
    return mirrorFrameToOppositeSide(primary);
  }

  // Organic Dual-Hand Counterpoint: companion hand glides in rhythmic phase offset & sympathetic tilt
  const phaseDriftX = Math.sin(time * 0.44 + 1.45) * 0.18;
  const phaseDriftY = Math.cos(time * 0.62 + 0.9) * 0.14;
  const phaseDriftZ = Math.sin(time * 0.82 + 2.1) * 0.08;

  const rawRx = -primary.wrist.x * 0.85 + 0.14 + phaseDriftX;
  const rx = clampRange(Math.max(rawRx, primary.wrist.x + 0.64), -1.15, 1.15);
  const ry = clampRange(primary.wrist.y * 0.82 + phaseDriftY - 0.04, -0.75, 0.55);
  const rz = clampRange(primary.wrist.z + phaseDriftZ, -0.5, -0.04);

  const gestureRipple = forcedGesture === 'auto' ? 0.5 + 0.5 * Math.sin(time * 0.68 + 1.8) : 0;
  const curlScale = forcedGesture === 'auto' ? 0.85 : 0.96;
  const curls: [number, number, number, number, number] = [
    clamp01(primary.curls[0] * curlScale + gestureRipple * 0.16),
    clamp01(primary.curls[1] * curlScale + gestureRipple * 0.18),
    clamp01(primary.curls[2] * curlScale + gestureRipple * 0.22),
    clamp01(primary.curls[3] * curlScale + gestureRipple * 0.24),
    clamp01(primary.curls[4] * curlScale + gestureRipple * 0.26),
  ];
  const splays: [number, number, number, number, number] = [
    primary.splays[0] - gestureRipple * 0.12,
    primary.splays[1] * (1 + gestureRipple * 0.25),
    0,
    primary.splays[3] * (1 + gestureRipple * 0.25),
    primary.splays[4] * (1 + gestureRipple * 0.25),
  ];

  const wristRot: JointPose3D = {
    x: primary.wristRot.x + Math.sin(time * 0.58 + 1.1) * 0.09,
    y: -primary.wristRot.y - 0.14 + Math.cos(time * 0.49) * 0.08,
    z: -primary.wristRot.z + Math.sin(time * 0.52) * 0.08,
  };

  const rightFrame = finalizeHandFingertips(rx, ry, rz, wristRot, curls, splays, -1);
  rightFrame.thumbOpposition = primary.thumbOpposition;
  const q = new THREE.Quaternion().setFromEuler(
    new THREE.Euler(wristRot.x, wristRot.y, wristRot.z, 'XYZ'),
  );
  rightFrame.wristQuat = { x: q.x, y: q.y, z: q.z, w: q.w };
  return rightFrame;
}

function clampRange(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Computes user close-range proximity (0..1) that awakens the abstract spectral face behind the frosted glass.
 */
export function computeFaceProximity(
  time: number,
  manualBias: number,
  glassPressBias: number,
  pointerDown: boolean,
  choreographyActive: boolean,
  webcamHeadProximity?: number,
): number {
  if (typeof webcamHeadProximity === 'number' && webcamHeadProximity > 0.01) {
    return clamp01(Math.max(manualBias * 0.65, webcamHeadProximity));
  }

  // Slow breathing emergence during choreography or when user presses/scrolls close to glass
  const choreoWave = choreographyActive ? Math.pow(0.5 + 0.5 * Math.sin(time * 0.34 - 0.5), 1.4) * 0.72 : 0;
  const pointerApproach = pointerDown ? 0.45 : Math.max(0, (glassPressBias - 0.45) * 1.1);

  return clamp01(Math.max(manualBias, choreoWave, manualBias * 0.55 + pointerApproach));
}

export interface MirrorResonanceResult {
  proximity: number; // 0..1 when opposing hands approach
  shockwaveTrigger: boolean;
  filamentPairs: Array<{ a: JointPose3D; b: JointPose3D; strength: number }>;
}

/**
 * Computes opposing fingertip filament bridges & shockwave proximity between Left and Right hands.
 */
export function computeMirrorResonance(
  leftTips: JointPose3D[],
  rightTipsOrPrevProx: JointPose3D[] | number,
  maybePrevProximity = 0,
): MirrorResonanceResult {
  const rightTips: JointPose3D[] = Array.isArray(rightTipsOrPrevProx)
    ? rightTipsOrPrevProx
    : leftTips.map((a) => ({ x: -a.x, y: a.y, z: a.z }));
  const prevProximity = Array.isArray(rightTipsOrPrevProx)
    ? maybePrevProximity
    : rightTipsOrPrevProx;

  const filamentPairs: Array<{ a: JointPose3D; b: JointPose3D; strength: number }> = [];
  let minDist = 10;

  for (let i = 0; i < leftTips.length; i++) {
    const a = leftTips[i];
    const b = rightTips[i] ?? { x: -a.x, y: a.y, z: a.z };
    const dist = Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
    if (dist < minDist) minDist = dist;
    const strength = clamp01(1 - (dist - 0.14) / 1.45);
    if (strength > 0.04) {
      filamentPairs.push({ a, b, strength });
    }
  }

  const proximity = clamp01(1 - (minDist - 0.18) / 1.2);
  const shockwaveTrigger = prevProximity < 0.62 && proximity >= 0.62;

  return { proximity, shockwaveTrigger, filamentPairs };
}

export interface ModulatedOutputs {
  refractionDelta: number;
  dispersionDelta: number;
  bloomDelta: number;
  emissionDelta: number;
  turbulenceDelta: number;
  persistenceDelta: number;
  reverbMixDelta: number;
  cameraDollyDelta: number;
  wireValues: Record<string, number>;
}

/**
 * Evaluates live TouchDesigner node-wiring signal flow into signed modulated parameter offsets.
 */
export function evaluateModulationMatrix(
  wires: WireConnection[],
  gesture: GestureWeights,
  handSpeed: number,
  contactStrength: number,
  feedbackEnergy: number,
): ModulatedOutputs {
  const out: ModulatedOutputs = {
    refractionDelta: 0,
    dispersionDelta: 0,
    bloomDelta: 0,
    emissionDelta: 0,
    turbulenceDelta: 0,
    persistenceDelta: 0,
    reverbMixDelta: 0,
    cameraDollyDelta: 0,
    wireValues: {},
  };

  for (let i = 0; i < wires.length; i++) {
    const w = wires[i];
    if (!w.active) {
      out.wireValues[w.id] = 0;
      continue;
    }

    let sourceSignal = 0;
    switch (w.from) {
      case 'cam1':
        sourceSignal = clamp01(handSpeed * 0.7 + contactStrength * 0.35);
        break;
      case 'gesture1':
        sourceSignal = clamp01(
          gesture.spread * 0.45 + gesture.pinch * 0.42 + gesture.press * 0.35 + gesture.fist * 0.28,
        );
        break;
      case 'feedback1':
        sourceSignal = clamp01(feedbackEnergy);
        break;
      case 'particles1':
        sourceSignal = clamp01(handSpeed * 0.55 + gesture.spread * 0.45);
        break;
      default:
        sourceSignal = 0.25;
    }

    const polarity = w.polarity === -1 ? -1 : 1;
    const magnitude = clampRange(sourceSignal * w.gain, 0, 1.5);
    const signed = magnitude * polarity;
    out.wireValues[w.id] = magnitude;

    switch (w.targetParam) {
      case 'refraction':
        out.refractionDelta += signed * 0.28;
        break;
      case 'dispersion':
        out.dispersionDelta += signed * 0.35;
        break;
      case 'bloom':
        out.bloomDelta += signed * 0.38;
        break;
      case 'emission':
        out.emissionDelta += signed * 0.4;
        break;
      case 'turbulence':
        out.turbulenceDelta += signed * 0.32;
        break;
      case 'persistence':
        out.persistenceDelta += signed * 0.16;
        break;
      case 'reverbMix':
        out.reverbMixDelta += signed * 0.32;
        break;
      case 'cameraDolly':
        out.cameraDollyDelta += signed * 0.36;
        break;
    }
  }

  return out;
}

export interface DualPhysicsResult {
  tension: number; // 0..1 magnetic field coupling strength
  fractureImpulse: number; // 0..1 micro-crack stress trigger
}

/**
 * Applies smooth magnetic attraction at mid-range and soft repulsion before palm overlap,
 * returning magnetic tension and stress-fracture impulse for heavy fist/dual compression.
 */
export function applyDualHandMagneticPhysics(
  left: ProceduralHandFrame,
  right: ProceduralHandFrame,
  tensionWeight: number,
  fistWeight: number,
  contactStrength: number,
): DualPhysicsResult {
  const dx = right.wrist.x - left.wrist.x;
  const dy = right.wrist.y - left.wrist.y;
  const dz = right.wrist.z - left.wrist.z;
  const dist = Math.hypot(dx, dy, dz);

  let tension = 0;
  if (tensionWeight > 0.01 && dist > 1e-4) {
    // Mid-range magnetic pull (0.48..1.18m), soft collision cushion (<0.42m)
    const attractBand = clamp01(1 - Math.abs(dist - 0.68) / 0.55);
    const repelBand = clamp01((0.42 - dist) / 0.28);
    const force = (attractBand * 0.075 - repelBand * 0.16) * tensionWeight;

    const nx = dx / dist;
    const ny = dy / dist;
    const nz = dz / dist;

    left.wrist.x = clampRange(left.wrist.x + nx * force * 0.5, -1.25, 1.25);
    left.wrist.y = clampRange(left.wrist.y + ny * force * 0.35, -0.88, 0.58);
    left.wrist.z = clampRange(left.wrist.z + nz * force * 0.3, -0.54, 0.08);

    right.wrist.x = clampRange(right.wrist.x - nx * force * 0.5, -1.25, 1.25);
    right.wrist.y = clampRange(right.wrist.y - ny * force * 0.35, -0.88, 0.58);
    right.wrist.z = clampRange(right.wrist.z - nz * force * 0.3, -0.54, 0.08);

    tension = clamp01((attractBand + repelBand) * tensionWeight);
  }

  const compression = clamp01(fistWeight * contactStrength * 1.15 + tension * contactStrength * 0.45);
  const fractureImpulse = compression > 0.52 ? clamp01((compression - 0.52) / 0.42) : 0;
  return { tension, fractureImpulse };
}

export interface CinematicCameraTarget {
  posX: number;
  posY: number;
  posZ: number;
  lookX: number;
  lookY: number;
  fov: number;
  focusDepth: number; // 0 (glass frost plane) .. 1 (deep human bust behind frost)
}

/**
 * Computes spring-targeted cinematic camera dolly, subtle parallax sway, FOV breathing, and DOF focus rack.
 */
export function computeCinematicCameraTargets(
  aspect: number,
  faceProximity: number,
  weights: GestureWeights,
  handCenterX: number,
  handCenterY: number,
  intensity: number,
  dollyModDelta = 0,
  cameraAngle: 'front' | 'macro' | 'oblique' | 'overhead' = 'front',
): CinematicCameraTarget {
  const portraitBoost = aspect < 1 ? 1 / Math.max(0.55, aspect) : 1;
  const baseZ = 2.65 * Math.min(1.65, portraitBoost);

  let angleOffsetX = 0;
  let angleOffsetY = 0;
  let angleOffsetZ = 0;
  let angleLookX = 0;
  let angleLookY = 0;
  let angleFovDelta = 0;

  switch (cameraAngle) {
    case 'macro':
      angleOffsetZ = -0.66;
      angleOffsetY = -0.02;
      angleLookY = 0.08;
      angleFovDelta = -5.0;
      break;
    case 'oblique':
      angleOffsetX = 0.92;
      angleOffsetY = 0.14;
      angleOffsetZ = -0.22;
      angleLookX = -0.04;
      angleLookY = 0.11;
      angleFovDelta = 1.5;
      break;
    case 'overhead':
      angleOffsetX = 0.0;
      angleOffsetY = 0.88;
      angleOffsetZ = -0.18;
      angleLookY = 0.04;
      angleFovDelta = 2.5;
      break;
    case 'front':
    default:
      break;
  }

  const dollyIn =
    (faceProximity * 0.38 + weights.pinch * 0.24 - weights.spread * 0.14 + dollyModDelta * 0.35) *
    intensity;
  const posZ = clampRange(baseZ + angleOffsetZ - dollyIn, 1.48, 3.85);
  const posX = clampRange(angleOffsetX + handCenterX * 0.16 * intensity, -1.15, 1.15);
  const posY = clampRange(
    0.12 + angleOffsetY + handCenterY * 0.11 * intensity + faceProximity * 0.05 * intensity,
    -0.2,
    1.15,
  );

  const lookX = clampRange(angleLookX + handCenterX * 0.08 * intensity, -0.25, 0.25);
  const lookY = clampRange(0.1 + angleLookY + faceProximity * 0.05 * intensity, -0.08, 0.28);

  const fov = clampRange(
    42 + angleFovDelta + (weights.spread * 4.5 - weights.pinch * 3.8 - faceProximity * 2.5) * intensity,
    31,
    52,
  );

  // Focus smoothly racks from glass surface (0) onto pressed fingertips (0.45) to approaching face (0.9)
  const focusDepth = clamp01(
    faceProximity * 0.72 + (1 - weights.press) * 0.18 + weights.pinch * 0.1,
  );

  return { posX, posY, posZ, lookX, lookY, fov, focusDepth };
}

/**
 * Returns 0..1 writing intensity when explicit writeMode is active or when an index-pointing pose touches the glass.
 */
export function detectWritingGesture(
  frame: ProceduralHandFrame,
  writeModeEnabled: boolean,
  pointerDown: boolean,
  webcamActive: boolean,
): { active: boolean; strength: number } {
  const indexExtended = frame.curls[1] < 0.36;
  const othersCurled = frame.curls[2] > 0.44 && frame.curls[3] > 0.46;
  const indexPointPose = indexExtended && othersCurled;

  if (writeModeEnabled) {
    const active = pointerDown || webcamActive || frame.contactDepth > 0.18;
    const strength = active ? clamp01(0.65 + frame.contactDepth * 0.35) : 0;
    return { active, strength };
  }

  if (webcamActive && indexPointPose && frame.contactDepth > 0.25) {
    return { active: true, strength: clamp01(0.55 + frame.contactDepth * 0.45) };
  }

  return { active: false, strength: 0 };
}
