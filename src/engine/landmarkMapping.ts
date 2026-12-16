import * as THREE from 'three';
import { JointPose3D } from './types';

export interface Landmark3D {
  x: number;
  y: number;
  z: number;
}

export interface QuatPose {
  x: number;
  y: number;
  z: number;
  w: number;
}

export type FingerJointTriple = [number, number, number];

export interface TrackedHandPose {
  active: boolean;
  side: 'left' | 'right';
  wrist: JointPose3D;
  wristRot: JointPose3D;
  wristQuat: QuatPose;
  curls: [number, number, number, number, number];
  jointBends: [
    FingerJointTriple,
    FingerJointTriple,
    FingerJointTriple,
    FingerJointTriple,
    FingerJointTriple,
  ];
  thumbOpposition: number; // 0 (flat open) .. 1 (opposed across palm)
  splays: [number, number, number, number, number];
  pinchDistance: number;
  spread: number;
  pinch: number;
}

export interface TrackedFacePose {
  active: boolean;
  proximity: number; // 0..1
  yaw: number;
  pitch: number;
  roll: number;
  blinkLeft: number;
  blinkRight: number;
  jawOpen: number;
  gazeX: number;
  gazeY: number;
}

const _vx = new THREE.Vector3();
const _vy = new THREE.Vector3();
const _vz = new THREE.Vector3();
const _mat = new THREE.Matrix4();
const _quat = new THREE.Quaternion();
const _euler = new THREE.Euler();

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function sub(a: Landmark3D, b: Landmark3D): Landmark3D {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

function dot(a: Landmark3D, b: Landmark3D): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function len(a: Landmark3D): number {
  return Math.hypot(a.x, a.y, a.z);
}

function norm(a: Landmark3D): Landmark3D {
  const l = len(a);
  if (l < 1e-6) return { x: 0, y: 1, z: 0 };
  return { x: a.x / l, y: a.y / l, z: a.z / l };
}

function cross(a: Landmark3D, b: Landmark3D): Landmark3D {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function angleBetween(u: Landmark3D, v: Landmark3D): number {
  const nu = norm(u);
  const nv = norm(v);
  return Math.acos(clamp(dot(nu, nv), -1, 1));
}

/**
 * Converts MediaPipe 21-point hand landmarks (normalized image + 3D world coords)
 * into unclamped 3D quaternion wrist orientation, 15 per-joint flexion angles,
 * thumb palmar opposition, and 5 lateral finger splays.
 * Input landmarks come from a horizontally-mirrored canvas.
 */
export function mapMediaPipeHandToRigPose(
  imageLandmarks: Landmark3D[],
  worldLandmarks: Landmark3D[] | undefined,
  side: 'left' | 'right',
): TrackedHandPose {
  const wl = worldLandmarks && worldLandmarks.length >= 21 ? worldLandmarks : imageLandmarks;

  // Convert MediaPipe right-handed (+X right, +Y down, +Z away) to Three.js (+X right, +Y up, +Z toward viewer)
  const pts: Landmark3D[] = wl.map((p) => ({
    x: p.x,
    y: -p.y,
    z: -p.z,
  }));

  const wristImg = imageLandmarks[0];
  const midMcpImg = imageLandmarks[9];
  const palmImgSize = Math.hypot(midMcpImg.x - wristImg.x, midMcpImg.y - wristImg.y);

  // Map normalized screen (0..1) to Three.js scene coordinates & responsive Z depth
  const wristX = clamp((wristImg.x - 0.5) * 2.3, -1.25, 1.25);
  const wristY = clamp(-(wristImg.y - 0.56) * 1.85 - 0.08, -0.88, 0.55);
  const wristZ = clamp(-0.44 + (palmImgSize - 0.13) * 2.05, -0.52, 0.06);

  // Orthonormal hand palm basis aligned with leftRig/rightRig local axes:
  // +Y = wrist -> middle MCP, +Z = out of palm toward glass, +X = index->pinky (left) / pinky->index (right)
  const upAxis = norm(sub(pts[9], pts[0]));
  const rawAcross = side === 'left' ? sub(pts[17], pts[5]) : sub(pts[5], pts[17]);
  let zAxis = cross(rawAcross, upAxis);
  if (len(zAxis) < 1e-4) {
    zAxis = { x: 0, y: 0, z: 1 };
  } else {
    zAxis = norm(zAxis);
  }
  const xAxis = norm(cross(upAxis, zAxis));
  zAxis = norm(cross(xAxis, upAxis));

  // Unclamped SO(3) Quaternion extraction via Matrix4 (zero gimbal lock or 180-deg flip clamping)
  _vx.set(xAxis.x, xAxis.y, xAxis.z);
  _vy.set(upAxis.x, upAxis.y, upAxis.z);
  _vz.set(zAxis.x, zAxis.y, zAxis.z);
  _mat.makeBasis(_vx, _vy, _vz);
  _quat.setFromRotationMatrix(_mat).normalize();
  _euler.setFromQuaternion(_quat, 'XYZ');

  // Side sign in rig local space: left (+X = pinky, -X = thumb), right (-X = pinky, +X = thumb)
  const palmPinkyAxis = norm(sub(pts[17], pts[5]));

  const fingerChains: [number, number, number, number][] = [
    [1, 2, 3, 4], // thumb
    [5, 6, 7, 8], // index
    [9, 10, 11, 12], // middle
    [13, 14, 15, 16], // ring
    [17, 18, 19, 20], // pinky
  ];

  const curls: [number, number, number, number, number] = [0, 0, 0, 0, 0];
  const splays: [number, number, number, number, number] = [0, 0, 0, 0, 0];
  const jointBends: [
    FingerJointTriple,
    FingerJointTriple,
    FingerJointTriple,
    FingerJointTriple,
    FingerJointTriple,
  ] = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];

  const palmLen = Math.max(0.03, len(sub(pts[9], pts[0])));
  let thumbOpposition = 0.25;

  for (let f = 0; f < 5; f++) {
    const [a, b, c, d] = fingerChains[f];
    const seg1 = sub(pts[b], pts[a]);
    const seg2 = sub(pts[c], pts[b]);
    const seg3 = sub(pts[d], pts[c]);

    const bend1 = angleBetween(seg1, seg2);
    const bend2 = angleBetween(seg2, seg3);

    if (f === 0) {
      // Thumb 3D kinematics: palmar opposition (forward + across palm) + joint flexion + radial abduction
      const thumbDir = norm(sub(pts[4], pts[1]));
      const fwdZ = dot(thumbDir, zAxis);
      const acrossPinky = dot(thumbDir, palmPinkyAxis);
      thumbOpposition = clamp01(fwdZ * 0.65 + (acrossPinky + 0.3) * 0.55);

      const cmcAngle = clamp(angleBetween(upAxis, seg1) - 0.34, -0.1, 0.72);
      const mcpAngle = clamp(bend1 * 1.15, 0, 1.05);
      const ipAngle = clamp(bend2 * 1.15, 0, 1.25);
      jointBends[0] = [cmcAngle, mcpAngle, ipAngle];

      const tipToPinkyBase = len(sub(pts[4], pts[17])) / palmLen;
      const angleCurl = clamp01((bend1 + bend2 - 0.22) / 1.45);
      const distCurl = clamp01((1.22 - tipToPinkyBase) / 0.72);
      curls[0] = clamp01(angleCurl * 0.65 + distCurl * 0.35);

      const lat = dot(thumbDir, palmPinkyAxis); // negative = open outward away from palm, positive = across palm
      const fwd = Math.max(0.25, dot(thumbDir, upAxis));
      const rawSplay = Math.atan2(lat, fwd);
      splays[0] = clamp(rawSplay + 0.12, -0.95, 0.45);
    } else {
      // Project proximal segment into palm flexion plane (upAxis, zAxis) so splay doesn't fake flexion
      const flexY = dot(norm(seg1), upAxis);
      const flexZ = dot(norm(seg1), zAxis);
      const mcpAngle = clamp(Math.atan2(flexZ, flexY), -0.18, 1.55);
      const pipAngle = clamp(bend1 * 1.08, 0, 1.85);
      const dipAngle = clamp(bend2 * 1.05, 0, 1.45);
      jointBends[f] = [mcpAngle, pipAngle, dipAngle];

      curls[f] = clamp01((mcpAngle * 0.4 + pipAngle * 0.42 + dipAngle * 0.18) / 1.32);

      // Lateral splay in palm plane toward pinky (+) / toward index (-)
      const fingerDir = norm(sub(pts[c], pts[a]));
      const lat = dot(fingerDir, palmPinkyAxis);
      const fwd = Math.max(0.25, dot(fingerDir, upAxis));
      const splayRad = Math.atan2(lat, fwd);
      splays[f] = clamp(splayRad, -0.85, 0.85);
    }
  }

  const pinchDistNorm = len(sub(pts[4], pts[8])) / palmLen;
  const pinch = clamp01(1 - (pinchDistNorm - 0.26) / 0.55);
  const avgSplay =
    (Math.abs(splays[1] - splays[2]) +
      Math.abs(splays[2] - splays[3]) +
      Math.abs(splays[3] - splays[4])) /
    3;
  const avgFingerExt = clamp01(1 - (curls[1] + curls[2] + curls[3] + curls[4]) * 0.25);
  const spread = clamp01(avgFingerExt * clamp01(avgSplay * 2.1));

  return {
    active: true,
    side,
    wrist: { x: wristX, y: wristY, z: wristZ },
    wristRot: { x: _euler.x, y: _euler.y, z: _euler.z },
    wristQuat: { x: _quat.x, y: _quat.y, z: _quat.z, w: _quat.w },
    curls,
    jointBends,
    thumbOpposition,
    splays,
    pinchDistance: pinchDistNorm * 0.32,
    spread,
    pinch,
  };
}

/**
 * Maps MediaPipe FaceLandmarker 468/478 landmarks + blendshapes into human head pose & proximity.
 */
export function mapMediaPipeFaceToPose(
  landmarks: Landmark3D[],
  blendshapes?: Array<{ categoryName: string; score: number }>,
): TrackedFacePose {
  if (landmarks.length < 400) {
    return {
      active: false,
      proximity: 0,
      yaw: 0,
      pitch: 0,
      roll: 0,
      blinkLeft: 0,
      blinkRight: 0,
      jawOpen: 0,
      gazeX: 0,
      gazeY: 0,
    };
  }

  const leftEye = landmarks[33];
  const rightEye = landmarks[263];
  const nose = landmarks[1];
  const forehead = landmarks[10];
  const chin = landmarks[152];

  const interOcular = Math.hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y);
  const proximity = clamp01((interOcular - 0.085) / 0.19);

  const eyeMidX = (leftEye.x + rightEye.x) * 0.5;
  const eyeMidY = (leftEye.y + rightEye.y) * 0.5;
  const faceHeight = Math.max(0.05, Math.hypot(chin.x - forehead.x, chin.y - forehead.y));

  const yaw = clamp(((nose.x - eyeMidX) / Math.max(0.04, interOcular)) * 1.45, -0.65, 0.65);
  const pitch = clamp(((nose.y - eyeMidY) / faceHeight - 0.16) * 2.1, -0.45, 0.45);
  const roll = clamp(-Math.atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x), -0.5, 0.5);

  let blinkLeft = 0;
  let blinkRight = 0;
  let jawOpen = 0;
  let lookOutL = 0;
  let lookInL = 0;
  if (blendshapes) {
    for (let i = 0; i < blendshapes.length; i++) {
      const b = blendshapes[i];
      if (b.categoryName === 'eyeBlinkLeft') blinkLeft = b.score;
      else if (b.categoryName === 'eyeBlinkRight') blinkRight = b.score;
      else if (b.categoryName === 'jawOpen') jawOpen = b.score;
      else if (b.categoryName === 'eyeLookOutLeft') lookOutL = b.score;
      else if (b.categoryName === 'eyeLookInLeft') lookInL = b.score;
    }
  }

  return {
    active: true,
    proximity,
    yaw,
    pitch,
    roll,
    blinkLeft: clamp01(blinkLeft),
    blinkRight: clamp01(blinkRight),
    jawOpen: clamp01(jawOpen),
    gazeX: clamp(lookInL - lookOutL, -0.6, 0.6),
    gazeY: clamp(-pitch * 0.6, -0.4, 0.4),
  };
}
