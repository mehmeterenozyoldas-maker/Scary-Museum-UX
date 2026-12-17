import { GestureWeights, JointPose3D } from './types';

export type ChamberPropKind = 'sphere' | 'prism' | 'shard';

export interface ChamberPropBody {
  id: number;
  kind: ChamberPropKind;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  rx: number;
  ry: number;
  rz: number;
  avx: number;
  avy: number;
  avz: number;
  radius: number;
  restX: number;
  restY: number;
  restZ: number;
  phase: number;
  lastImpactMs: number;
  impactFlash: number;
}

export interface ChamberPropsStepResult {
  impactIntensity: number;
  impactX: number;
  impactY: number;
  impactPropIndex: number;
  totalEnergy: number;
  activeCount: number;
}

export const MAX_CHAMBER_PROPS = 9;

const PROP_LAYOUT: Array<{
  kind: ChamberPropKind;
  x: number;
  y: number;
  z: number;
  radius: number;
}> = [
  { kind: 'prism', x: -0.68, y: 0.38, z: -0.18, radius: 0.092 },
  { kind: 'sphere', x: 0.66, y: 0.4, z: -0.2, radius: 0.082 },
  { kind: 'shard', x: -0.24, y: 0.54, z: -0.34, radius: 0.072 },
  { kind: 'sphere', x: 0.26, y: 0.52, z: -0.32, radius: 0.076 },
  { kind: 'prism', x: 0.0, y: -0.22, z: -0.24, radius: 0.088 },
  { kind: 'shard', x: -0.92, y: -0.06, z: -0.44, radius: 0.074 },
  { kind: 'sphere', x: 0.92, y: -0.04, z: -0.42, radius: 0.078 },
  { kind: 'prism', x: -0.44, y: -0.38, z: -0.52, radius: 0.084 },
  { kind: 'shard', x: 0.46, y: -0.34, z: -0.5, radius: 0.07 },
];

export function createChamberPropsState(): ChamberPropBody[] {
  return PROP_LAYOUT.map((spec, idx) => ({
    id: idx,
    kind: spec.kind,
    x: spec.x,
    y: spec.y,
    z: spec.z,
    vx: 0,
    vy: 0,
    vz: 0,
    rx: idx * 0.6,
    ry: idx * 0.9,
    rz: idx * 0.4,
    avx: 0.22 * (idx % 2 === 0 ? 1 : -1),
    avy: 0.31,
    avz: 0.16,
    radius: spec.radius,
    restX: spec.x,
    restY: spec.y,
    restZ: spec.z,
    phase: idx * 1.13,
    lastImpactMs: -1000,
    impactFlash: 0,
  }));
}

function clampRange(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Zero-GC 3D spring-damper & collision solver for tactile floating prisms/spheres behind the frosted glass.
 */
export function stepChamberProps(
  props: ChamberPropBody[],
  fingertips: JointPose3D[],
  weights: GestureWeights,
  mirrorProximity: number,
  pinchCenter: JointPose3D | null,
  propDensity: number,
  bounciness: number,
  dt: number,
  time: number,
  nowMs: number,
  glassZ = 0.16,
): ChamberPropsStepResult {
  const safeDt = clampRange(dt, 0.001, 0.05);
  const activeCount = propDensity <= 0.02
    ? 0
    : Math.max(2, Math.min(props.length, Math.round(2 + propDensity * (props.length - 2))));

  const restitution = 0.42 + clampRange(bounciness, 0, 1) * 0.48;
  let impactIntensity = 0;
  let impactX = 0;
  let impactY = 0;
  let impactPropIndex = -1;
  let energyAccum = 0;

  // Find closest prop for Pinch cradling
  let pinchTargetIdx = -1;
  if (pinchCenter && weights.pinch > 0.45 && activeCount > 0) {
    let bestDist = 0.56;
    for (let i = 0; i < activeCount; i++) {
      const p = props[i];
      const d = Math.hypot(p.x - pinchCenter.x, p.y - pinchCenter.y, p.z - pinchCenter.z);
      if (d < bestDist) {
        bestDist = d;
        pinchTargetIdx = i;
      }
    }
  }

  for (let i = 0; i < activeCount; i++) {
    const p = props[i];
    p.impactFlash *= Math.exp(-safeDt * 4.2);

    // Gentle zero-gravity drift around organic rest anchor
    const targetX = p.restX + Math.sin(time * 0.45 + p.phase) * 0.09;
    const targetY = p.restY + Math.cos(time * 0.38 + p.phase * 1.3) * 0.08;
    const targetZ = p.restZ + Math.sin(time * 0.52 + p.phase * 0.7) * 0.06;

    let ax = (targetX - p.x) * 1.35;
    let ay = (targetY - p.y) * 1.35;
    let az = (targetZ - p.z) * 1.45;

    // Pinch cradles nearest prism/sphere gently in front of thumb-index orbit
    if (i === pinchTargetIdx && pinchCenter) {
      const orbitAngle = time * 1.8 + p.phase;
      const goalX = pinchCenter.x + Math.cos(orbitAngle) * 0.05;
      const goalY = pinchCenter.y + Math.sin(orbitAngle) * 0.04;
      const goalZ = Math.min(glassZ - p.radius - 0.04, pinchCenter.z - 0.08);
      ax += (goalX - p.x) * 14.0;
      ay += (goalY - p.y) * 14.0;
      az += (goalZ - p.z) * 14.0;
      p.avy += 2.4 * safeDt;
    }

    // Dual-hand harmonic resonance orbits central props toward center axis
    if (mirrorProximity > 0.45) {
      ax += -p.x * mirrorProximity * 1.8;
      ay += (0.08 - p.y) * mirrorProximity * 1.4;
    }

    // Fingertip collision impulse & Spread outward scatter
    for (let t = 0; t < fingertips.length; t++) {
      const tip = fingertips[t];
      const dx = p.x - tip.x;
      const dy = p.y - tip.y;
      const dz = p.z - tip.z;
      const distSq = dx * dx + dy * dy + dz * dz;
      const hitRadius = p.radius + 0.055;

      if (weights.spread > 0.35 && distSq < 0.42 && distSq > 1e-5) {
        const d = Math.sqrt(distSq);
        const scatter = weights.spread * (1.0 - d / 0.65) * 4.2;
        ax += (dx / d) * scatter;
        ay += (dy / d) * scatter;
        az -= scatter * 0.35;
      }

      if (distSq < hitRadius * hitRadius && distSq > 1e-6) {
        const dist = Math.sqrt(distSq);
        const nx = dx / dist;
        const ny = dy / dist;
        const nz = dz / dist;
        const pen = hitRadius - dist;

        // Positional push-out so props never clip inside fingers
        p.x += nx * pen * 0.72;
        p.y += ny * pen * 0.72;
        p.z += nz * pen * 0.72;

        const impulse = (1.15 + pen * 14.0) * (0.65 + restitution * 0.6);
        p.vx += nx * impulse;
        p.vy += ny * impulse;
        p.vz += nz * impulse;
        p.avx += ny * impulse * 3.5;
        p.avy -= nx * impulse * 3.5;

        const hitMag = clampRange(impulse * 0.36, 0.15, 1.0);
        if (nowMs - p.lastImpactMs > 180) {
          p.lastImpactMs = nowMs;
          p.impactFlash = Math.max(p.impactFlash, hitMag);
          if (hitMag > impactIntensity) {
            impactIntensity = hitMag;
            impactX = p.x;
            impactY = p.y;
            impactPropIndex = i;
          }
        }
      }
    }

    p.vx += ax * safeDt;
    p.vy += ay * safeDt;
    p.vz += az * safeDt;

    const drag = Math.exp(-safeDt * (2.6 - restitution * 1.1));
    p.vx *= drag;
    p.vy *= drag;
    p.vz *= drag;

    p.x += p.vx * safeDt;
    p.y += p.vy * safeDt;
    p.z += p.vz * safeDt;

    // Glass front boundary + chamber walls bounce
    const maxZ = glassZ - p.radius - 0.015;
    if (p.z > maxZ) {
      p.z = maxZ;
      if (p.vz > 0.25 && nowMs - p.lastImpactMs > 220) {
        const hitMag = clampRange(p.vz * 0.45, 0.15, 1.0);
        p.lastImpactMs = nowMs;
        p.impactFlash = Math.max(p.impactFlash, hitMag);
        if (hitMag > impactIntensity) {
          impactIntensity = hitMag;
          impactX = p.x;
          impactY = p.y;
          impactPropIndex = i;
        }
      }
      p.vz = -Math.abs(p.vz) * restitution;
    } else if (p.z < -0.95) {
      p.z = -0.95;
      p.vz = Math.abs(p.vz) * restitution;
    }

    if (p.x > 1.38) {
      p.x = 1.38;
      p.vx = -Math.abs(p.vx) * restitution;
    } else if (p.x < -1.38) {
      p.x = -1.38;
      p.vx = Math.abs(p.vx) * restitution;
    }

    if (p.y > 0.85) {
      p.y = 0.85;
      p.vy = -Math.abs(p.vy) * restitution;
    } else if (p.y < -0.78) {
      p.y = -0.78;
      p.vy = Math.abs(p.vy) * restitution;
    }

    const angDrag = Math.exp(-safeDt * 1.4);
    p.avx = p.avx * angDrag + 0.12 * Math.sin(time * 0.4 + p.phase) * safeDt;
    p.avy = p.avy * angDrag + 0.18 * safeDt;
    p.avz = p.avz * angDrag;
    p.rx += p.avx * safeDt;
    p.ry += p.avy * safeDt;
    p.rz += p.avz * safeDt;

    energyAccum += Math.hypot(p.vx, p.vy, p.vz);
  }

  // Pairwise elastic prop-prop collisions
  for (let i = 0; i < activeCount; i++) {
    const a = props[i];
    for (let j = i + 1; j < activeCount; j++) {
      const b = props[j];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dz = b.z - a.z;
      const minDist = a.radius + b.radius + 0.015;
      const distSq = dx * dx + dy * dy + dz * dz;
      if (distSq < minDist * minDist && distSq > 1e-6) {
        const dist = Math.sqrt(distSq);
        const nx = dx / dist;
        const ny = dy / dist;
        const nz = dz / dist;
        const overlap = (minDist - dist) * 0.5;
        a.x -= nx * overlap;
        a.y -= ny * overlap;
        a.z -= nz * overlap;
        b.x += nx * overlap;
        b.y += ny * overlap;
        b.z += nz * overlap;

        const relV = (b.vx - a.vx) * nx + (b.vy - a.vy) * ny + (b.vz - a.vz) * nz;
        if (relV < 0) {
          const jImp = -(1 + restitution) * relV * 0.5;
          a.vx -= nx * jImp;
          a.vy -= ny * jImp;
          a.vz -= nz * jImp;
          b.vx += nx * jImp;
          b.vy += ny * jImp;
          b.vz += nz * jImp;
        }
      }
    }
  }

  return {
    impactIntensity,
    impactX,
    impactY,
    impactPropIndex,
    totalEnergy: activeCount > 0 ? clampRange(energyAccum / (activeCount * 1.4), 0, 1) : 0,
    activeCount,
  };
}
