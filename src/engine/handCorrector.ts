import * as THREE from 'three';
import { FingerJointTriple, ProceduralHandFrame } from './gesture';

export interface HandCorrectionOptions {
  glassZ?: number;
  maxWristPitch?: number;
  maxWristYaw?: number;
  maxWristRoll?: number;
}

const _qIn = new THREE.Quaternion();
const _qOut = new THREE.Quaternion();
const _eulerTmp = new THREE.Euler(0, 0, 0, 'XYZ');

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/**
 * Enforces physiological wrist range-of-motion (ROM) and natural finger biomechanics:
 * 1. Soft-clamps wrist flexion/extension, ulnar/radial deviation, and pronation/supination.
 * 2. Enforces DIP-PIP tendon linkage (FDP/FDS coupling) so fingertips never snap backward.
 * 3. Applies juncturae tendinum synergy between middle, ring, and pinky fingers.
 * 4. Prevents adjacent finger lateral splay collisions & thumb-into-palm clipping.
 * 5. Clamps depth against the frosted glass plane so fingers press flush without piercing through.
 */
export function correctHandBiomechanics(
  frame: ProceduralHandFrame,
  options: HandCorrectionOptions = {},
): ProceduralHandFrame {
  const glassZ = options.glassZ ?? 0.16;
  const maxPitch = options.maxWristPitch ?? 1.15;
  const maxYaw = options.maxWristYaw ?? 1.05;
  const maxRoll = options.maxWristRoll ?? 0.78;

  // 1. Clamp wrist orientation within natural anatomical wrist ROM
  const clampedRot = {
    x: clamp(frame.wristRot.x, -maxPitch, maxPitch),
    y: clamp(frame.wristRot.y, -maxYaw, maxYaw),
    z: clamp(frame.wristRot.z, -maxRoll, maxRoll),
  };

  let clampedQuat = frame.wristQuat ? { ...frame.wristQuat } : undefined;
  if (clampedQuat) {
    _qIn.set(clampedQuat.x, clampedQuat.y, clampedQuat.z, clampedQuat.w);
    if (_qIn.lengthSq() < 1e-6) {
      _qIn.set(0, 0, 0, 1);
    } else {
      _qIn.normalize();
    }
    _eulerTmp.setFromQuaternion(_qIn, 'XYZ');
    _eulerTmp.x = clamp(_eulerTmp.x, -maxPitch, maxPitch);
    _eulerTmp.y = clamp(_eulerTmp.y, -maxYaw, maxYaw);
    _eulerTmp.z = clamp(_eulerTmp.z, -maxRoll, maxRoll);
    _qOut.setFromEuler(_eulerTmp);
    clampedQuat = { x: _qOut.x, y: _qOut.y, z: _qOut.z, w: _qOut.w };
    clampedRot.x = _eulerTmp.x;
    clampedRot.y = _eulerTmp.y;
    clampedRot.z = _eulerTmp.z;
  }

  // 2. Normalize curls & enforce physiological juncturae tendinum synergy (middle <-> ring <-> pinky)
  const rawCurls: [number, number, number, number, number] = [
    clamp01(frame.curls[0]),
    clamp01(frame.curls[1]),
    clamp01(frame.curls[2]),
    clamp01(frame.curls[3]),
    clamp01(frame.curls[4]),
  ];

  // Ring finger cannot stay hyper-flexed while both middle and pinky are completely flat, and vice-versa
  const neighborAvgRing = (rawCurls[2] + rawCurls[4]) * 0.5;
  const ringDiff = rawCurls[3] - neighborAvgRing;
  if (Math.abs(ringDiff) > 0.42) {
    const excess = (Math.abs(ringDiff) - 0.42) * Math.sign(ringDiff);
    rawCurls[3] = clamp01(rawCurls[3] - excess * 0.35);
    rawCurls[2] = clamp01(rawCurls[2] + Math.max(0, excess * 0.2));
    rawCurls[4] = clamp01(rawCurls[4] + Math.max(0, excess * 0.25));
  }

  // If pinky curls strongly, ring picks up subtle natural cascade drag
  if (rawCurls[4] > rawCurls[3] + 0.38) {
    rawCurls[3] = clamp01(lerp(rawCurls[3], rawCurls[4] - 0.22, 0.35));
  }

  // 3. Enforce per-joint flexion ranges and DIP-PIP anatomical linkage when jointBends are supplied
  let correctedJointBends:
    | [FingerJointTriple, FingerJointTriple, FingerJointTriple, FingerJointTriple, FingerJointTriple]
    | undefined = undefined;

  if (frame.jointBends) {
    correctedJointBends = frame.jointBends.map((jb, f) => {
      if (f === 0) {
        const cmc = clamp(jb[0], -0.14, 0.72);
        const mcp = clamp(jb[1], 0, 1.02);
        // Thumb IP tracks MCP softly when MCP is flexed
        const ip = clamp(jb[2], mcp * 0.28, 1.18);
        return [cmc, mcp, ip] as FingerJointTriple;
      }
      const mcp = clamp(jb[0], -0.18, 1.48);
      const pip = clamp(jb[1], 0, 1.78);
      // Physiological FDP/FDS coupling: DIP stays within [0.42*PIP, 0.92*PIP + 0.14]
      const minDip = pip * 0.42;
      const maxDip = Math.min(1.36, pip * 0.92 + 0.14);
      const dip = clamp(jb[2], minDip, maxDip);
      return [mcp, pip, dip] as FingerJointTriple;
    }) as [
      FingerJointTriple,
      FingerJointTriple,
      FingerJointTriple,
      FingerJointTriple,
      FingerJointTriple,
    ];
  }

  // 4. Enforce non-overlapping lateral finger splay clearances (thumb < index < middle < ring < pinky)
  const splays: [number, number, number, number, number] = [
    clamp(frame.splays[0], -0.98, 0.32),
    clamp(frame.splays[1], -0.58, 0.26),
    clamp(frame.splays[2], -0.24, 0.24),
    clamp(frame.splays[3], -0.22, 0.56),
    clamp(frame.splays[4], -0.12, 0.88),
  ];

  // Maintain minimum angular separation proportional to finger extension (straight fingers can't overlap)
  const ext12 = 1 - Math.max(rawCurls[1], rawCurls[2]) * 0.55;
  const minGap12 = 0.06 * ext12;
  if (splays[1] > splays[2] - minGap12) {
    const mid = (splays[1] + splays[2]) * 0.5;
    splays[1] = mid - minGap12 * 0.5;
    splays[2] = mid + minGap12 * 0.5;
  }

  const ext23 = 1 - Math.max(rawCurls[2], rawCurls[3]) * 0.55;
  const minGap23 = 0.06 * ext23;
  if (splays[3] < splays[2] + minGap23) {
    splays[3] = splays[2] + minGap23;
  }

  const ext34 = 1 - Math.max(rawCurls[3], rawCurls[4]) * 0.55;
  const minGap34 = 0.07 * ext34;
  if (splays[4] < splays[3] + minGap34) {
    splays[4] = splays[3] + minGap34;
  }

  // 5. Prevent thumb-into-palm clipping during fist / high curl, and smooth pinch pad opposition
  let thumbOpp = frame.thumbOpposition ?? clamp01(0.2 + rawCurls[0] * 0.65);
  const fistFactor = clamp01((rawCurls[1] + rawCurls[2] + rawCurls[3]) / 2.65);
  if (fistFactor > 0.72) {
    // In a tight fist, thumb must wrap outside/over index & middle rather than burying inside the palm
    rawCurls[0] = Math.min(rawCurls[0], 0.78);
    thumbOpp = clamp(thumbOpp, 0.52, 0.74);
    splays[0] = Math.min(splays[0], -0.18);
  } else if (thumbOpp > 0.62 && rawCurls[1] > 0.48 && rawCurls[2] < 0.42) {
    // Precision pinch envelope: keep thumb opposition and thumb curl balanced so pads meet cleanly
    rawCurls[0] = clamp(rawCurls[0], 0.16, 0.46);
    thumbOpp = clamp(thumbOpp, 0.64, 0.84);
  }

  // 6. Clamp wrist depth against glass plane so hand never passes through the front glass
  const clampedWrist = {
    x: clamp(frame.wrist.x, -1.35, 1.35),
    y: clamp(frame.wrist.y, -0.95, 0.65),
    z: clamp(frame.wrist.z, -0.68, glassZ - 0.16),
  };

  // Clamp fingertip z safely behind the glass surface (allow slight contact compression up to glassZ)
  const clampedTips = frame.fingertips.map((t) => ({
    x: t.x,
    y: t.y,
    z: Math.min(t.z, glassZ - 0.005),
  })) as ProceduralHandFrame['fingertips'];

  return {
    ...frame,
    wrist: clampedWrist,
    wristRot: clampedRot,
    wristQuat: clampedQuat,
    curls: rawCurls,
    splays,
    jointBends: correctedJointBends,
    thumbOpposition: thumbOpp,
    fingertips: clampedTips,
  };
}

/**
 * Automatically separates Left and Right hand frames if wrists or palms come close enough
 * to intersect or clip through each other in 3D space.
 */
export function enforceDualHandSeparation(
  left: ProceduralHandFrame,
  right: ProceduralHandFrame,
  minWristDistance = 0.44,
): void {
  // 1. Ensure left hand never crosses to the right of the right hand
  const minLateralSpan = Math.min(minWristDistance, 0.34);
  if (left.wrist.x > right.wrist.x - minLateralSpan) {
    const midX = (left.wrist.x + right.wrist.x) * 0.5;
    left.wrist.x = clamp(midX - minLateralSpan * 0.5, -1.35, 1.35);
    right.wrist.x = clamp(midX + minLateralSpan * 0.5, -1.35, 1.35);
  }

  // 2. Enforce full 3D palm/wrist clearance
  const dx = right.wrist.x - left.wrist.x;
  const dy = right.wrist.y - left.wrist.y;
  const dz = right.wrist.z - left.wrist.z;
  const dist = Math.hypot(dx, dy, dz);

  if (dist < minWristDistance) {
    if (dist < 1e-4) {
      left.wrist.x = clamp(left.wrist.x - minWristDistance * 0.5, -1.35, 1.35);
      right.wrist.x = clamp(right.wrist.x + minWristDistance * 0.5, -1.35, 1.35);
    } else {
      const push = (minWristDistance - dist) * 0.5;
      const nx = dx / dist;
      const ny = dy / dist;
      const nz = dz / dist;
      left.wrist.x = clamp(left.wrist.x - nx * push, -1.35, 1.35);
      left.wrist.y = clamp(left.wrist.y - ny * push * 0.4, -0.95, 0.65);
      left.wrist.z = clamp(left.wrist.z - nz * push * 0.4, -0.68, 0.04);

      right.wrist.x = clamp(right.wrist.x + nx * push, -1.35, 1.35);
      right.wrist.y = clamp(right.wrist.y + ny * push * 0.4, -0.95, 0.65);
      right.wrist.z = clamp(right.wrist.z + nz * push * 0.4, -0.68, 0.04);
    }
  }
}
