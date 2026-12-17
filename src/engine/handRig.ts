import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { FingerJointTriple, ProceduralHandFrame, WEBXR_JOINT_NAMES } from './gesture';
import { MaterialLensMode } from './types';

export interface HandRigInstance {
  side: 'left' | 'right';
  root: THREE.Group;
  skeleton: THREE.Skeleton;
  skinnedMesh: THREE.SkinnedMesh;
  joints: Record<string, THREE.Object3D>;
  tipNodes: THREE.Object3D[];
  skinMaterial: THREE.MeshPhysicalMaterial;
  nailMaterial: THREE.MeshPhysicalMaterial;
  jointMaterial: THREE.MeshPhysicalMaterial;
  boneMaterial: THREE.MeshPhysicalMaterial;
  lensUniform: { value: number };
  disposables: Array<{ dispose: () => void }>;
}

export interface FingerSpec {
  name: 'thumb' | 'index' | 'middle' | 'ring' | 'pinky';
  basePos: [number, number, number];
  baseSpreadAngle: number;
  segmentLengths: [number, number, number];
  segmentRadii: [number, number, number];
  jointKeys: string[];
}

/**
 * Medically proportioned osteological finger specifications:
 * - Transverse metacarpal arch (+Z curvature across index -> pinky, forward thumb base)
 * - Anthropometric 2D:4D ring-index symmetry & pinky tip aligned to ring DIP crease
 * - Physiological proximal : middle : distal phalanx ratios (~1.0 : 0.62 : 0.44)
 */
export const FINGER_SPECS: FingerSpec[] = [
  {
    name: 'thumb',
    basePos: [-0.098, 0.144, 0.036],
    baseSpreadAngle: 0.52,
    segmentLengths: [0.156, 0.128, 0.102],
    segmentRadii: [0.048, 0.038, 0.032],
    jointKeys: ['thumb-metacarpal', 'thumb-phalanx-proximal', 'thumb-phalanx-distal', 'thumb-tip'],
  },
  {
    name: 'index',
    basePos: [-0.118, 0.458, 0.012],
    baseSpreadAngle: 0.09,
    segmentLengths: [0.214, 0.138, 0.098],
    segmentRadii: [0.042, 0.034, 0.028],
    jointKeys: [
      'index-finger-metacarpal',
      'index-finger-phalanx-proximal',
      'index-finger-phalanx-intermediate',
      'index-finger-phalanx-distal',
      'index-finger-tip',
    ],
  },
  {
    name: 'middle',
    basePos: [-0.028, 0.484, 0.002],
    baseSpreadAngle: 0.0,
    segmentLengths: [0.238, 0.156, 0.106],
    segmentRadii: [0.044, 0.036, 0.029],
    jointKeys: [
      'middle-finger-metacarpal',
      'middle-finger-phalanx-proximal',
      'middle-finger-phalanx-intermediate',
      'middle-finger-phalanx-distal',
      'middle-finger-tip',
    ],
  },
  {
    name: 'ring',
    basePos: [0.062, 0.456, 0.008],
    baseSpreadAngle: -0.075,
    segmentLengths: [0.220, 0.144, 0.098],
    segmentRadii: [0.041, 0.033, 0.027],
    jointKeys: [
      'ring-finger-metacarpal',
      'ring-finger-phalanx-proximal',
      'ring-finger-phalanx-intermediate',
      'ring-finger-phalanx-distal',
      'ring-finger-tip',
    ],
  },
  {
    name: 'pinky',
    basePos: [0.144, 0.402, 0.022],
    baseSpreadAngle: -0.17,
    segmentLengths: [0.168, 0.112, 0.086],
    segmentRadii: [0.035, 0.028, 0.023],
    jointKeys: [
      'pinky-finger-metacarpal',
      'pinky-finger-phalanx-proximal',
      'pinky-finger-phalanx-intermediate',
      'pinky-finger-phalanx-distal',
      'pinky-finger-tip',
    ],
  },
];

// Pre-allocated math helpers for zero-GC per-frame updates
const _euler = new THREE.Euler();
const _quat = new THREE.Quaternion();
const _invWristQuat = new THREE.Quaternion();
const _targetForearmQuat = new THREE.Quaternion();
const _worldDown = new THREE.Vector3();
const _localDown = new THREE.Vector3();
const _axisY = new THREE.Vector3(0, -1, 0);
const _vecA = new THREE.Vector3();

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(1e-5, edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

/**
 * Computes anatomical palmar convergence & metacarpal arch cupping during flexion (cascade kinematics).
 */
export function computeCascadeFingerCoupling(
  fingerIndex: number,
  curl: number,
): { convergenceZ: number; archCupX: number; archPronateY: number } {
  if (fingerIndex === 0) {
    return { convergenceZ: 0, archCupX: 0, archPronateY: 0 };
  }
  const c = clamp01(curl);
  // Index tilts slightly ulnarly toward scaphoid; ring & pinky converge strongly toward thumb/scaphoid center
  const convergenceWeights = [0, 0.075, -0.015, -0.115, -0.21];
  // Ring & pinky 4th/5th CMC joints cup forward around the transverse metacarpal arch
  const archWeights = [0, 0.03, 0.01, 0.12, 0.24];
  const pronateWeights = [0, -0.02, 0.0, 0.07, 0.16];
  return {
    convergenceZ: convergenceWeights[fingerIndex] * c || 0,
    archCupX: archWeights[fingerIndex] * c || 0,
    archPronateY: pronateWeights[fingerIndex] * c || 0,
  };
}

/**
 * Generates a 1024x1024 seamless circumferential anatomical dermal atlas:
 * - u = 0.25 -> Palmar / Anterior (palmar creases, dermatoglyphics, thenar/pulp capillary blush)
 * - u = 0.75 -> Dorsal / Posterior (dorsal venous arch, extensor tendons, concentric knuckle wrinkles)
 * - v = 0..0.62 -> Forearm -> Wrist Rascetta -> Palm/Dorsum
 * - v = 0.62..1.0 -> Phalanges -> PIP/DIP creases -> Distal fingerprint whorls / nail matrix
 */
function createHumanHandTextures(maxAnisotropy: number): {
  colorMap: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
} {
  const size = 1024;
  const cCan = document.createElement('canvas');
  cCan.width = size;
  cCan.height = size;
  const cCtx = cCan.getContext('2d')!;

  const bCan = document.createElement('canvas');
  bCan.width = size;
  bCan.height = size;
  const bCtx = bCan.getContext('2d')!;

  const rCan = document.createElement('canvas');
  rCan.width = size;
  rCan.height = size;
  const rCtx = rCan.getContext('2d')!;

  // Base dermal gradient from cooler forearm to warmer vascular distal fingertips
  // Note: Canvas y=0 is UV v=1 (fingertip), y=size is UV v=0 (forearm)
  const baseGrad = cCtx.createLinearGradient(0, size, 0, 0);
  baseGrad.addColorStop(0.0, '#c2b1b9');
  baseGrad.addColorStop(0.28, '#cfbcc2');
  baseGrad.addColorStop(0.58, '#dabfc4');
  baseGrad.addColorStop(0.84, '#e4c2c7');
  baseGrad.addColorStop(1.0, '#ecc4ca');
  cCtx.fillStyle = baseGrad;
  cCtx.fillRect(0, 0, size, size);

  // Subtle dorsal melanin warmth vs paler palmar skin tone
  const dorsalTint = cCtx.createLinearGradient(size * 0.5, 0, size, 0);
  dorsalTint.addColorStop(0, 'rgba(176, 134, 128, 0.0)');
  dorsalTint.addColorStop(0.5, 'rgba(174, 132, 126, 0.14)');
  dorsalTint.addColorStop(1, 'rgba(176, 134, 128, 0.0)');
  cCtx.fillStyle = dorsalTint;
  cCtx.fillRect(size * 0.5, 0, size * 0.5, size);

  // Subcutaneous Dorsal Venous Arch + Cephalic/Basilic forearm veins (centered near u = 0.75 -> x = 768)
  cCtx.save();
  cCtx.strokeStyle = 'rgba(84, 108, 152, 0.25)';
  cCtx.lineCap = 'round';
  cCtx.filter = 'blur(4.5px)';
  for (const [x0, x1, x2, y0, y1, y2, w] of [
    [size * 0.69, size * 0.73, size * 0.7, size * 0.96, size * 0.72, size * 0.44, 7.5],
    [size * 0.82, size * 0.78, size * 0.83, size * 0.95, size * 0.7, size * 0.47, 6.2],
    [size * 0.7, size * 0.76, size * 0.82, size * 0.52, size * 0.44, size * 0.5, 4.8],
    [size * 0.75, size * 0.74, size * 0.77, size * 0.78, size * 0.58, size * 0.42, 4.0],
    // Ventral wrist superficial veins near u = 0.25 -> x = 256
    [size * 0.21, size * 0.23, size * 0.22, size * 0.96, size * 0.78, size * 0.68, 4.4],
    [size * 0.29, size * 0.27, size * 0.28, size * 0.95, size * 0.77, size * 0.69, 3.8],
  ] as const) {
    cCtx.lineWidth = w;
    cCtx.beginPath();
    cCtx.moveTo(x0, y0);
    cCtx.quadraticCurveTo(x1, y1, x2, y2);
    cCtx.stroke();
  }
  cCtx.filter = 'none';
  cCtx.restore();

  // Vascular capillary blush: Thenar pad, Hypothenar pad, MCP palmar pads, Fingertip pulps
  for (const [bx, by, rad, alpha] of [
    [size * 0.16, size * 0.54, 78, 0.16],
    [size * 0.34, size * 0.54, 72, 0.15],
    [size * 0.25, size * 0.41, 86, 0.17],
    [size * 0.25, size * 0.08, 120, 0.22],
    [size * 0.75, size * 0.42, 94, 0.12],
  ] as const) {
    const blush = cCtx.createRadialGradient(bx, by, 6, bx, by, rad);
    blush.addColorStop(0, `rgba(218, 118, 136, ${alpha})`);
    blush.addColorStop(1, 'rgba(218, 118, 136, 0)');
    cCtx.fillStyle = blush;
    cCtx.beginPath();
    cCtx.arc(bx, by, rad, 0, Math.PI * 2);
    cCtx.fill();
  }

  // Palmar & phalangeal anatomical crease tinting (subtle warm rose-sienna cavity shadow)
  cCtx.save();
  cCtx.strokeStyle = 'rgba(132, 70, 82, 0.30)';
  cCtx.lineCap = 'round';
  cCtx.filter = 'blur(1.5px)';
  for (const [x0, x1, x2, y0, y1, y2, w] of [
    // Wrist rascetta creases (v ~ 0.30 -> canvas y ~ 0.70)
    [size * 0.12, size * 0.25, size * 0.38, size * 0.705, size * 0.71, size * 0.705, 3.0],
    [size * 0.14, size * 0.25, size * 0.36, size * 0.682, size * 0.688, size * 0.682, 2.4],
    // Thenar / Life crease curving around thumb base
    [size * 0.19, size * 0.24, size * 0.16, size * 0.51, size * 0.58, size * 0.66, 3.2],
    // Proximal & distal transverse palmar creases
    [size * 0.14, size * 0.25, size * 0.36, size * 0.49, size * 0.47, size * 0.45, 2.8],
    [size * 0.15, size * 0.26, size * 0.37, size * 0.44, size * 0.425, size * 0.41, 2.6],
    // Finger MCP, PIP & DIP palmar flexion creases (v = 0.625, 0.785, 0.895)
    [size * 0.08, size * 0.25, size * 0.42, size * 0.375, size * 0.378, size * 0.375, 2.6],
    [size * 0.08, size * 0.25, size * 0.42, size * 0.215, size * 0.218, size * 0.215, 2.4],
    [size * 0.09, size * 0.25, size * 0.41, size * 0.105, size * 0.108, size * 0.105, 2.0],
    // Dorsal MCP/PIP/DIP knuckle crease bands (u = 0.58..0.92)
    [size * 0.59, size * 0.75, size * 0.91, size * 0.375, size * 0.37, size * 0.375, 2.8],
    [size * 0.61, size * 0.75, size * 0.89, size * 0.215, size * 0.21, size * 0.215, 2.5],
    [size * 0.62, size * 0.75, size * 0.88, size * 0.105, size * 0.102, size * 0.105, 2.1],
  ] as const) {
    cCtx.lineWidth = w;
    cCtx.beginPath();
    cCtx.moveTo(x0, y0);
    cCtx.quadraticCurveTo(x1, y1, x2, y2);
    cCtx.stroke();
  }
  cCtx.filter = 'none';
  cCtx.restore();

  // Pixel-level micro-pore, dermatoglyphic friction ridges, knuckle wrinkles & anatomical crease bump/roughness maps
  const bImg = bCtx.createImageData(size, size);
  const rImg = rCtx.createImageData(size, size);
  let seed = 424242;

  for (let y = 0; y < size; y++) {
    const v = 1 - y / size; // 0 = forearm base, 1 = fingertip
    // Wrist rascetta & PIP/DIP palmar/dorsal joint positions along V
    const isPalm = smoothstep(0.28, 0.34, v) * (1 - smoothstep(0.58, 0.64, v));
    const isFinger = smoothstep(0.60, 0.64, v);
    const pipV = 0.785;
    const dipV = 0.895;
    const mcpV = 0.625;

    const pipZone = Math.exp(-Math.pow((v - pipV) * 48, 2));
    const dipZone = Math.exp(-Math.pow((v - dipV) * 52, 2));
    const mcpZone = Math.exp(-Math.pow((v - mcpV) * 42, 2));
    const wristZone = Math.exp(-Math.pow((v - 0.305) * 65, 2));

    for (let x = 0; x < size; x++) {
      seed = (seed * 16807) % 2147483647;
      const grain = seed / 2147483647;

      const u = x / size;
      const angle = u * Math.PI * 2;
      const sinA = Math.sin(angle); // +1 palmar, -1 dorsal
      const palmarMask = smoothstep(-0.1, 0.65, sinA);
      const dorsalMask = smoothstep(-0.1, 0.65, -sinA);

      // Friction ridges / dermatoglyphics (periodic across u so zero seam!)
      const whorlDist = Math.hypot((u - 0.25) * 4.5, (v - 0.945) * 14.0);
      const fingerprint =
        isFinger * palmarMask * smoothstep(0.68, 0.96, v) * (Math.sin(whorlDist * 48.0) * 0.5 + 0.5);
      const palmarRidges =
        (isPalm + isFinger * 0.7) * palmarMask * (Math.sin((v * 260.0 + Math.cos(angle) * 2.4)) * 0.5 + 0.5);

      // Dorsal concentric knuckle wrinkles at MCP, PIP, DIP
      const knuckleFolds =
        dorsalMask *
        (mcpZone + pipZone * 1.1 + dipZone * 0.85) *
        (0.5 + 0.5 * Math.cos((v * 320.0) + Math.sin(angle * 3.0) * 1.2));

      // Palmar flexion creases (sharp indentations in bump, higher roughness)
      const palmarCrease =
        palmarMask * (pipZone * 0.42 + dipZone * 0.36 + wristZone * 0.32);

      // Micro dermal skin pores & cross-hatch lines
      const crossHatch =
        Math.sin((u * 96 + v * 72) * Math.PI) * Math.sin((u * 96 - v * 72) * Math.PI);
      const pore = grain > 0.89 ? 0.22 : 0.74;

      const bumpNorm = clamp01(
        0.52 +
          crossHatch * 0.08 +
          palmarRidges * 0.14 +
          fingerprint * 0.22 +
          (grain - 0.5) * 0.16 +
          (pore - 0.5) * 0.14 -
          knuckleFolds * 0.22 -
          palmarCrease,
      );

      // Natural skin roughness (0.64..0.88) to avoid glossy/plastic highlights under studio rim lights
      const roughNorm = clamp01(
        0.72 +
          crossHatch * 0.04 +
          knuckleFolds * 0.12 +
          palmarCrease * 0.14 -
          palmarMask * 0.05 +
          (1 - pore) * 0.08,
      );

      const idx = (y * size + x) * 4;
      const bVal = Math.round(bumpNorm * 255);
      const rVal = Math.round(roughNorm * 255);

      bImg.data[idx] = bImg.data[idx + 1] = bImg.data[idx + 2] = bVal;
      bImg.data[idx + 3] = 255;

      rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = rVal;
      rImg.data[idx + 3] = 255;
    }
  }
  bCtx.putImageData(bImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);

  const colorMap = new THREE.CanvasTexture(cCan);
  colorMap.colorSpace = THREE.SRGBColorSpace;
  colorMap.wrapS = THREE.RepeatWrapping;
  colorMap.wrapT = THREE.ClampToEdgeWrapping;
  colorMap.anisotropy = maxAnisotropy;

  const bumpMap = new THREE.CanvasTexture(bCan);
  bumpMap.wrapS = THREE.RepeatWrapping;
  bumpMap.wrapT = THREE.ClampToEdgeWrapping;
  bumpMap.anisotropy = maxAnisotropy;

  const roughnessMap = new THREE.CanvasTexture(rCan);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.ClampToEdgeWrapping;
  roughnessMap.anisotropy = maxAnisotropy;

  return { colorMap, bumpMap, roughnessMap };
}

/**
 * Generates procedural anatomical fingernail textures with lunula crescent,
 * vascular pink nail bed, subtle longitudinal keratin striations, and ivory free edge.
 */
function createAnatomicalNailTextures(maxAnisotropy: number): {
  nailColorMap: THREE.CanvasTexture;
  nailRoughnessMap: THREE.CanvasTexture;
} {
  const size = 256;
  const cCan = document.createElement('canvas');
  cCan.width = size;
  cCan.height = size;
  const cCtx = cCan.getContext('2d')!;

  const rCan = document.createElement('canvas');
  rCan.width = size;
  rCan.height = size;
  const rCtx = rCan.getContext('2d')!;

  // Base longitudinal vascular nail plate gradient (v=0 cuticle -> v=1 free edge)
  const vGrad = cCtx.createLinearGradient(0, size, 0, 0);
  vGrad.addColorStop(0.0, '#eddde2'); // eponychium junction
  vGrad.addColorStop(0.2, '#e2b6be'); // vascular nail bed
  vGrad.addColorStop(0.76, '#e8c4ca'); // distal pink bed
  vGrad.addColorStop(0.86, '#efe6e4'); // onychodermal band
  vGrad.addColorStop(1.0, '#f4eeeb'); // ivory free edge
  cCtx.fillStyle = vGrad;
  cCtx.fillRect(0, 0, size, size);

  // Pale crescent Lunula at proximal nail matrix (canvas bottom)
  const lunula = cCtx.createRadialGradient(
    size * 0.5,
    size * 1.04,
    size * 0.04,
    size * 0.5,
    size * 1.02,
    size * 0.34,
  );
  lunula.addColorStop(0.0, 'rgba(248, 240, 242, 0.85)');
  lunula.addColorStop(0.65, 'rgba(246, 234, 238, 0.45)');
  lunula.addColorStop(1.0, 'rgba(246, 234, 238, 0.0)');
  cCtx.fillStyle = lunula;
  cCtx.fillRect(0, size * 0.62, size, size * 0.38);

  // Faint longitudinal keratin ridges + smooth glossy plate roughness
  const rImg = rCtx.createImageData(size, size);
  for (let y = 0; y < size; y++) {
    const v = 1 - y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const ridge = Math.sin(u * 140) * 0.03;
      const tipMatte = smoothstep(0.84, 0.98, v) * 0.16;
      const rough = clamp01(0.14 + ridge + tipMatte);
      const idx = (y * size + x) * 4;
      const rv = Math.round(rough * 255);
      rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = rv;
      rImg.data[idx + 3] = 255;
    }
  }
  rCtx.putImageData(rImg, 0, 0);

  const nailColorMap = new THREE.CanvasTexture(cCan);
  nailColorMap.colorSpace = THREE.SRGBColorSpace;
  nailColorMap.anisotropy = maxAnisotropy;

  const nailRoughnessMap = new THREE.CanvasTexture(rCan);
  nailRoughnessMap.anisotropy = maxAnisotropy;

  return { nailColorMap, nailRoughnessMap };
}

/**
 * Helper to finalize normalized 4-bone skin weights on a BufferGeometry.
 */
function attachSkinAttributes(
  geo: THREE.BufferGeometry,
  vertexBones: Array<[number, number, number, number]>,
  vertexWeights: Array<[number, number, number, number]>,
): void {
  const count = geo.attributes.position.count;
  const idxArr = new Uint16Array(count * 4);
  const wArr = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    const b = vertexBones[i];
    const w = vertexWeights[i];
    const sum = w[0] + w[1] + w[2] + w[3] || 1;
    idxArr[i * 4] = b[0];
    idxArr[i * 4 + 1] = b[1];
    idxArr[i * 4 + 2] = b[2];
    idxArr[i * 4 + 3] = b[3];
    wArr[i * 4] = w[0] / sum;
    wArr[i * 4 + 1] = w[1] / sum;
    wArr[i * 4 + 2] = w[2] / sum;
    wArr[i * 4 + 3] = w[3] / sum;
  }
  geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(idxArr, 4));
  geo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(wArr, 4));
}

/**
 * Builds high-resolution seamless Forearm -> Carpal Wrist (Styloid Processes & Ventral Tendons)
 * -> Cupped Palm (Thenar/Hypothenar, Palmar Creases, Transverse Metacarpal Arch & Dorsal Knuckles).
 */
function buildPalmForearmSubMesh(
  sideSign: number,
  boneIndexMap: Record<string, number>,
): THREE.BufferGeometry {
  const rings = 44;
  const segs = 48;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const vBones: Array<[number, number, number, number]> = [];
  const vWeights: Array<[number, number, number, number]> = [];

  const forearmBone = boneIndexMap['forearm'];
  const wristBone = boneIndexMap['wrist'];
  const thumbMeta = boneIndexMap['thumb-metacarpal'];
  const indexMeta = boneIndexMap['index-finger-metacarpal'];
  const middleMeta = boneIndexMap['middle-finger-metacarpal'];
  const ringMeta = boneIndexMap['ring-finger-metacarpal'];
  const pinkyMeta = boneIndexMap['pinky-finger-metacarpal'];

  for (let r = 0; r <= rings; r++) {
    const t = r / rings;
    let ringY: number;
    if (t < 0.42) {
      ringY = lerp(-0.94, 0.0, t / 0.42);
    } else {
      ringY = lerp(0.0, 0.468, (t - 0.42) / 0.58);
    }

    const endCapScale =
      r === 0 ? 0.04 : r === rings ? 0.16 : r === rings - 1 ? 0.78 : 1.0;

    for (let s = 0; s <= segs; s++) {
      const u = s / segs;
      const angle = u * Math.PI * 2;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle); // +1 palmar (+Z), -1 dorsal (-Z)

      let y = ringY;
      let rx: number;
      let rz: number;
      let centerX = 0;
      let centerZ = 0;

      if (ringY <= 0) {
        const armT = clamp01(-ringY / 0.94);
        const wristTaper = Math.exp(-Math.pow((ringY + 0.02) / 0.14, 2)) * 0.005;
        const forearmBelly = Math.sin(armT * Math.PI * 0.82) * 0.024;
        rx = (0.092 + armT * 0.036 + forearmBelly - wristTaper) * endCapScale;
        rz = (0.051 + armT * 0.04 + forearmBelly * 0.62 - wristTaper * 0.4) * endCapScale;
        centerZ = -armT * 0.014;
      } else {
        const palmT = clamp01(ringY / 0.468);
        // Smooth anatomical carpus-to-palm flare starting immediately from wrist crease (eliminates lower-palm shelf)
        const carpusFlare = Math.sin(Math.pow(palmT, 0.68) * Math.PI * 0.56);
        const widthProfile = carpusFlare * (1.0 - 0.08 * palmT * palmT);
        // Asymmetric lateral fullness over thenar (-cosA) and hypothenar (+cosA) bases
        const latSide = cosA * sideSign;
        const thenarOutline =
          latSide < 0 ? Math.exp(-Math.pow((palmT - 0.34) / 0.24, 2)) * (-latSide) * 0.022 : 0;
        const hypoOutline =
          latSide > 0 ? Math.exp(-Math.pow((palmT - 0.38) / 0.28, 2)) * latSide * 0.01 : 0;
        rx = (0.088 + widthProfile * 0.086 + thenarOutline + hypoOutline) * endCapScale;
        rz = (0.049 - palmT * 0.008 + Math.sin(palmT * Math.PI) * 0.007) * endCapScale;

        // Anatomical oblique distal knuckle slope toward pinky side
        if (palmT > 0.66 && latSide > 0.18) {
          y -= smoothstep(0.66, 1.0, palmT) * (latSide - 0.18) * 0.06;
        }
      }

      const x = centerX + cosA * rx;
      let z = centerZ + sinA * rz;
      const lx = x * sideSign; // -lx = thumb side, +lx = pinky side

      // Carpal styloid prominences & ventral wrist flexor tendons
      if (y > -0.35 && y < 0.08) {
        const wristZone = Math.exp(-Math.pow((y + 0.015) / 0.055, 2));
        // Ulnar styloid bump on dorsal-pinky side
        const ulnarBump =
          wristZone * smoothstep(0.55, 0.96, cosA * sideSign) * smoothstep(0.2, -0.45, sinA) * 0.012;
        // Radial styloid bump on thumb side
        const radialBump =
          wristZone * smoothstep(-0.55, -0.96, cosA * sideSign) * 0.008;
        z += (cosA > 0 ? ulnarBump : radialBump) * (sinA >= 0 ? 0.35 : -0.85) * endCapScale;

        // Palmaris longus & flexor carpi radialis tendon ridges on anterior wrist
        if (sinA > 0.5) {
          const tendonEnv = smoothstep(-0.34, -0.04, y) * (1 - smoothstep(-0.01, 0.07, y));
          const tendonPair =
            Math.exp(-Math.pow((lx + 0.018) / 0.013, 2)) * 0.0045 +
            Math.exp(-Math.pow((lx - 0.014) / 0.012, 2)) * 0.004;
          z += tendonPair * tendonEnv * smoothstep(0.5, 0.9, sinA) * endCapScale;
        }
      }

      // Sculpted Palmar Cup, Thenar/Hypothenar Eminences, Palmar Pads & Dorsal MCP Knuckles
      const palmSculptEnv = smoothstep(-0.02, 0.12, y);
      if (palmSculptEnv > 0.001) {
        // Gentle transverse metacarpal arch curvature across palm
        const archCup =
          (0.01 - Math.cos(clamp01(Math.abs(lx) / 0.16) * Math.PI * 0.5) * 0.01) *
          smoothstep(0.08, 0.42, y);

        if (sinA > 0) {
          const palmarMask = smoothstep(0.0, 0.84, sinA) * palmSculptEnv;
          const thenar =
            Math.exp(-Math.pow((lx + 0.074) / 0.068, 2) - Math.pow((y - 0.165) / 0.11, 2)) *
            0.04;
          const hypothenar =
            Math.exp(-Math.pow((lx - 0.09) / 0.058, 2) - Math.pow((y - 0.19) / 0.125, 2)) *
            0.03;
          const knucklePad =
            Math.exp(-Math.pow((y - 0.405) / 0.058, 2)) * (0.016 - Math.abs(lx) * 0.018);
          const palmHollow =
            Math.exp(-Math.pow(lx / 0.072, 2) - Math.pow((y - 0.27) / 0.095, 2)) * 0.022;
          // Subtle anatomical palmar crease indent
          const distCrease =
            Math.exp(-Math.pow((y - 0.345 + lx * 0.15) / 0.012, 2)) *
            smoothstep(0.02, 0.13, Math.abs(lx - 0.01)) *
            0.0045;
          z +=
            (thenar + hypothenar + knucklePad - palmHollow - distCrease - archCup * 0.45) *
            palmarMask *
            endCapScale;
        } else {
          const dorsalMask = smoothstep(0.0, 0.84, -sinA) * palmSculptEnv;
          const dorsalCurve =
            Math.exp(-Math.pow(lx / 0.128, 2) - Math.pow((y - 0.24) / 0.18, 2)) * 0.013;
          // 4 Extensor digitorum tendon cords aligned toward index/middle/ring/pinky MCPs
          const ext1 = Math.exp(-Math.pow((lx + 0.105) / 0.014, 2));
          const ext2 = Math.exp(-Math.pow((lx + 0.028) / 0.015, 2));
          const ext3 = Math.exp(-Math.pow((lx - 0.055) / 0.014, 2));
          const ext4 = Math.exp(-Math.pow((lx - 0.125) / 0.013, 2));
          const tendonCords = (ext1 + ext2 + ext3 + ext4) * 0.0052 * smoothstep(0.06, 0.38, y);

          // 4 sculpted Dorsal MCP Knuckle Head bumps
          const mcpKnuckle =
            (Math.exp(-Math.pow((lx + 0.118) / 0.024, 2) - Math.pow((y - 0.435) / 0.032, 2)) +
              Math.exp(-Math.pow((lx + 0.028) / 0.026, 2) - Math.pow((y - 0.452) / 0.034, 2)) * 1.15 +
              Math.exp(-Math.pow((lx - 0.062) / 0.024, 2) - Math.pow((y - 0.432) / 0.032, 2)) +
              Math.exp(-Math.pow((lx - 0.138) / 0.022, 2) - Math.pow((y - 0.39) / 0.03, 2)) * 0.9) *
            0.011;

          z -= (dorsalCurve + tendonCords + mcpKnuckle - archCup * 0.55) * dorsalMask * endCapScale;
        }
      }

      // Compute smooth bone weights across forearm, wrist, and metacarpals (wide wrist taper)
      let b0 = wristBone;
      let b1 = wristBone;
      let w0 = 1.0;
      let w1 = 0.0;

      if (ringY < 0.16) {
        const blend = smoothstep(-0.26, 0.16, ringY);
        b0 = wristBone;
        b1 = forearmBone;
        w0 = blend;
        w1 = 1 - blend;
      } else if (ringY > 0.3) {
        const metaBlend = smoothstep(0.3, 0.468, ringY) * 0.88;
        let targetMeta = middleMeta;
        if (lx < -0.075) targetMeta = indexMeta;
        else if (lx > 0.098) targetMeta = pinkyMeta;
        else if (lx > 0.02) targetMeta = ringMeta;
        b0 = wristBone;
        b1 = targetMeta;
        w0 = 1 - metaBlend;
        w1 = metaBlend;
      } else if (lx < -0.025 && ringY > 0.04 && ringY < 0.30) {
        const thenarCouple =
          smoothstep(-0.025, -0.115, lx) *
          smoothstep(0.04, 0.14, ringY) *
          (1 - smoothstep(0.22, 0.30, ringY)) *
          0.42;
        b0 = wristBone;
        b1 = thumbMeta;
        w0 = 1 - thenarCouple;
        w1 = thenarCouple;
      }

      positions.push(x, y, z);
      uvs.push(u, t * 0.62);
      vBones.push([b0, b1, 0, 0]);
      vWeights.push([w0, w1, 0, 0]);
    }
  }

  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segs; s++) {
      const a = r * (segs + 1) + s;
      const b = a + 1;
      const c = a + (segs + 1);
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  attachSkinAttributes(geo, vBones, vWeights);
  return geo;
}

/**
 * Builds the 1st Dorsal Interosseous (Purlicue) muscular thumb-index web fold
 * smoothly bridging from thumb proximal shaft into the radial side of index MCP.
 */
function buildThumbWebFoldSubMesh(
  sideSign: number,
  boneIndexMap: Record<string, number>,
): THREE.BufferGeometry {
  const rings = 14;
  const segs = 18;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const vBones: Array<[number, number, number, number]> = [];
  const vWeights: Array<[number, number, number, number]> = [];

  const wristBone = boneIndexMap['wrist'];
  const thumbMeta = boneIndexMap['thumb-metacarpal'];
  const thumbProx = boneIndexMap['thumb-phalanx-proximal'];
  const indexMeta = boneIndexMap['index-finger-metacarpal'];

  const thumbSpec = FINGER_SPECS[0];
  const indexSpec = FINGER_SPECS[1];

  const thumbAnchor = new THREE.Vector3(
    thumbSpec.basePos[0] * sideSign,
    thumbSpec.basePos[1],
    thumbSpec.basePos[2],
  );
  const thumbDir = new THREE.Vector3(0, 1, 0).applyEuler(
    new THREE.Euler(0, 0, thumbSpec.baseSpreadAngle * sideSign, 'XYZ'),
  );
  const thumbMid = thumbAnchor.clone().addScaledVector(thumbDir, 0.118);

  const indexAnchor = new THREE.Vector3(
    indexSpec.basePos[0] * sideSign,
    indexSpec.basePos[1] - 0.042,
    indexSpec.basePos[2] + 0.004,
  );

  // Mid-bridge sweeps through a realistic concave purlicue catenary curve
  const ctrlPt = thumbMid
    .clone()
    .lerp(indexAnchor, 0.46)
    .add(new THREE.Vector3(0.03 * sideSign, -0.045, -0.008));

  const spine = new THREE.QuadraticBezierCurve3(thumbMid, ctrlPt, indexAnchor);
  const p = new THREE.Vector3();
  const tan = new THREE.Vector3();
  const lat = new THREE.Vector3();
  const depthAxis = new THREE.Vector3(0, 0, 1);

  for (let r = 0; r <= rings; r++) {
    const t = r / rings;
    spine.getPoint(t, p);
    spine.getTangent(t, tan).normalize();
    lat.crossVectors(tan, depthAxis).normalize();

    // Broad muscular purlicue web tucked smoothly between thumb shaft and index palm edge
    const centerScale = 0.76 + Math.sin(t * Math.PI) * 0.34;
    const rx = 0.036 * centerScale;
    const rz = 0.025 * (0.8 + Math.sin(t * Math.PI) * 0.26);

    // Smooth 4-bone blend between thumb metacarpal/proximal and wrist/index
    const wThumb = Math.pow(1 - t, 1.35);
    const wIndex = Math.pow(t, 1.35);
    const wWrist = Math.max(0.05, 1 - wThumb - wIndex);

    for (let s = 0; s <= segs; s++) {
      const u = s / segs;
      const angle = u * Math.PI * 2;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);

      const vx = p.x + lat.x * cosA * rx;
      const vy = p.y + lat.y * cosA * rx;
      const vz = p.z + sinA * rz;

      positions.push(vx, vy, vz);
      uvs.push(u, 0.46 + Math.sin(t * Math.PI) * 0.12);
      vBones.push([thumbProx, thumbMeta, indexMeta, wristBone]);
      vWeights.push([wThumb * 0.6, wThumb * 0.4, wIndex, wWrist]);
    }
  }

  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segs; s++) {
      const a = r * (segs + 1) + s;
      const b = a + 1;
      const c = a + (segs + 1);
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  attachSkinAttributes(geo, vBones, vWeights);
  return geo;
}

/**
 * Builds sculpted interdigital web saddles bridging adjacent fingers (index-middle, middle-ring, ring-pinky)
 * with realistic ~15 deg palmar-to-dorsal natatory ligament slope.
 */
function buildInterdigitalWebSubMesh(
  specA: FingerSpec,
  specB: FingerSpec,
  sideSign: number,
  boneIndexMap: Record<string, number>,
): THREE.BufferGeometry {
  const rings = 10;
  const segs = 14;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const vBones: Array<[number, number, number, number]> = [];
  const vWeights: Array<[number, number, number, number]> = [];

  const metaA = boneIndexMap[specA.jointKeys[0]];
  const proxA = boneIndexMap[specA.jointKeys[1]];
  const metaB = boneIndexMap[specB.jointKeys[0]];
  const proxB = boneIndexMap[specB.jointKeys[1]];

  const pA = new THREE.Vector3(
    specA.basePos[0] * sideSign,
    specA.basePos[1] + 0.02,
    specA.basePos[2],
  );
  const pB = new THREE.Vector3(
    specB.basePos[0] * sideSign,
    specB.basePos[1] + 0.02,
    specB.basePos[2],
  );
  const mid = pA
    .clone()
    .lerp(pB, 0.5)
    .add(new THREE.Vector3(0, -0.024, 0.002));
  const curve = new THREE.QuadraticBezierCurve3(pA, mid, pB);

  const pt = new THREE.Vector3();
  const tan = new THREE.Vector3();
  const up = new THREE.Vector3();
  const zAxis = new THREE.Vector3(0, 0, 1);

  for (let r = 0; r <= rings; r++) {
    const t = r / rings;
    curve.getPoint(t, pt);
    curve.getTangent(t, tan).normalize();
    up.crossVectors(zAxis, tan).normalize();

    const archPinch = 1 - Math.sin(t * Math.PI) * 0.25;
    const ry = 0.032 * archPinch;
    const rz = 0.028 * archPinch;

    const wA = 1 - t;
    const wB = t;

    for (let s = 0; s <= segs; s++) {
      const u = s / segs;
      const angle = u * Math.PI * 2;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle); // +1 palmar, -1 dorsal

      // Natatory slope: dorsal edge sits higher, palmar skin slopes forward toward proximal crease
      const slopeY = sinA * 0.012;
      const vx = pt.x + up.x * cosA * ry;
      const vy = pt.y + up.y * cosA * ry + slopeY;
      const vz = pt.z + sinA * rz;

      positions.push(vx, vy, vz);
      uvs.push(u, 0.58 + Math.sin(t * Math.PI) * 0.04);
      vBones.push([metaA, proxA, metaB, proxB]);
      vWeights.push([wA * 0.65, wA * 0.35, wB * 0.65, wB * 0.35]);
    }
  }

  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segs; s++) {
      const a = r * (segs + 1) + s;
      const b = a + 1;
      const c = a + (segs + 1);
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  attachSkinAttributes(geo, vBones, vWeights);
  return geo;
}

/**
 * Builds an articulated anatomical finger or thumb SkinnedMesh sub-geometry with:
 * - Flared metacarpal root socket
 * - D-shaped anatomical cross-section (cushioned palmar pads, curved dorsal phalanx)
 * - Lateral trochlear condyle flares & palmar flexion creases at MCP/PIP/DIP joints
 * - Bulbous ungual pulp & recessed dorsal nail bed cradle with perionychium folds
 */
function buildFingerSkinnedSubMesh(
  spec: FingerSpec,
  sideSign: number,
  boneIndexMap: Record<string, number>,
): THREE.BufferGeometry {
  const rings = 38;
  const segs = 28;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const vBones: Array<[number, number, number, number]> = [];
  const vWeights: Array<[number, number, number, number]> = [];

  const [L0, L1, L2] = spec.segmentLengths;
  const [R0, R1, R2] = spec.segmentRadii;
  const totalLen = L0 + L1 + L2;
  const socketOverlap = spec.name === 'thumb' ? 0.034 : 0.05;

  const metaPos = new THREE.Vector3(
    spec.basePos[0] * sideSign,
    spec.basePos[1],
    spec.basePos[2],
  );
  const metaQuat = new THREE.Quaternion().setFromEuler(
    new THREE.Euler(0, 0, spec.baseSpreadAngle * sideSign, 'XYZ'),
  );
  const localPt = new THREE.Vector3();

  const j1 = L0;
  const j2 = L0 + L1;

  const bWrist = boneIndexMap['wrist'];
  const bMeta = boneIndexMap[spec.jointKeys[0]];
  const bProx = boneIndexMap[spec.jointKeys[1]];
  const bInter =
    spec.name === 'thumb'
      ? boneIndexMap[spec.jointKeys[2]]
      : boneIndexMap[spec.jointKeys[2]];
  const bDist =
    spec.name === 'thumb'
      ? boneIndexMap[spec.jointKeys[2]]
      : boneIndexMap[spec.jointKeys[3]];

  for (let r = 0; r <= rings; r++) {
    const t = r / rings;
    const distY = lerp(-socketOverlap, totalLen, t);

    let rx: number;
    let rz: number;
    let centerZ = 0;

    if (distY < 0) {
      const rootT = clamp01(-distY / socketOverlap);
      // Taper socket smoothly inward inside palm/thenar pad so bases never protrude as stumps
      const dome = spec.name === 'thumb' ? 1 - rootT * rootT * 0.74 : 1 - rootT * rootT * 0.56;
      rx = R0 * (spec.name === 'thumb' ? 0.92 : 1.02) * dome;
      rz = R0 * (spec.name === 'thumb' ? 0.85 : 0.9) * dome;
    } else if (distY < j1) {
      const u = distY / L0;
      const condyleFlare =
        Math.exp(-Math.pow((u - 0.05) / 0.14, 2)) * 0.11 +
        Math.exp(-Math.pow((u - 0.96) / 0.13, 2)) * 0.1;
      // Soft fleshy belly in middle of proximal phalanx
      const shaftWaist = -Math.sin(u * Math.PI) * 0.04;
      const baseR = lerp(R0, R1 * 1.04, u);
      rx = baseR * (1.0 + condyleFlare + shaftWaist);
      rz = baseR * (0.9 + condyleFlare * 0.68 + shaftWaist * 0.5);
    } else if (distY < j2) {
      const u = (distY - j1) / L1;
      const condyleFlare =
        Math.exp(-Math.pow((u - 0.04) / 0.14, 2)) * 0.1 +
        Math.exp(-Math.pow((u - 0.96) / 0.13, 2)) * 0.085;
      const shaftWaist = -Math.sin(u * Math.PI) * 0.035;
      const baseR = lerp(R1 * 1.02, R2 * 1.05, u);
      rx = baseR * (1.0 + condyleFlare + shaftWaist);
      rz = baseR * (0.89 + condyleFlare * 0.65 + shaftWaist * 0.5);
    } else {
      const u = clamp01((distY - j2) / L2);
      const dome =
        u > 0.75 ? Math.sqrt(Math.max(0.002, 1 - Math.pow((u - 0.75) / 0.25, 2))) : 1.0;
      // Bulbous tactile ungual fingertip pulp
      const padSwell = Math.exp(-Math.pow((u - 0.54) / 0.24, 2)) * 0.11;
      rx = R2 * (1.02 - u * 0.18 + padSwell) * dome;
      rz = R2 * (0.88 - u * 0.14 + padSwell * 1.15) * dome;
      centerZ = Math.sin(u * Math.PI) * R2 * 0.12;
    }

    let bi0 = bProx;
    let bi1 = bProx;
    let wi0 = 1.0;
    let wi1 = 0.0;

    if (spec.name === 'thumb') {
      if (distY < 0.015) {
        // Anchor embedded thumb root inside wrist/thenar pad so CMC spread never exposes a cylindrical stump
        const k = smoothstep(-socketOverlap * 0.85, 0.015, distY);
        bi0 = bMeta;
        bi1 = bWrist;
        wi0 = k;
        wi1 = 1 - k;
      } else if (distY < 0.075) {
        const k = smoothstep(0.015, 0.075, distY);
        bi0 = bProx;
        bi1 = bMeta;
        wi0 = k;
        wi1 = 1 - k;
      } else if (distY < j1 - 0.036) {
        bi0 = bProx;
        wi0 = 1.0;
      } else if (distY <= j1 + 0.036) {
        const k = smoothstep(j1 - 0.036, j1 + 0.036, distY);
        bi0 = bDist;
        bi1 = bProx;
        wi0 = k;
        wi1 = 1 - k;
      } else {
        bi0 = bDist;
        wi0 = 1.0;
      }
    } else {
      const blendZone = 0.048;
      if (distY < 0.0) {
        // Recessed MCP socket stays bound to metacarpal inside palm so finger flexion never unseats the base
        bi0 = bMeta;
        wi0 = 1.0;
      } else if (distY < blendZone) {
        const k = smoothstep(0.0, blendZone, distY);
        bi0 = bProx;
        bi1 = bMeta;
        wi0 = k;
        wi1 = 1 - k;
      } else if (distY < j1 - 0.032) {
        bi0 = bProx;
        wi0 = 1.0;
      } else if (distY <= j1 + 0.032) {
        const k = smoothstep(j1 - 0.032, j1 + 0.032, distY);
        bi0 = bInter;
        bi1 = bProx;
        wi0 = k;
        wi1 = 1 - k;
      } else if (distY < j2 - 0.032) {
        bi0 = bInter;
        wi0 = 1.0;
      } else if (distY <= j2 + 0.032) {
        const k = smoothstep(j2 - 0.032, j2 + 0.032, distY);
        bi0 = bDist;
        bi1 = bInter;
        wi0 = k;
        wi1 = 1 - k;
      } else {
        bi0 = bDist;
        wi0 = 1.0;
      }
    }

    for (let s = 0; s <= segs; s++) {
      const u = s / segs;
      const angle = u * Math.PI * 2;
      const cosA = Math.cos(angle);
      const sinA = Math.sin(angle);

      let lx = cosA * rx;
      // Anatomical D-shaped phalanx cross-section: broader palmar base, subtly tapered dorsal ridge
      if (sinA < 0) {
        lx *= 1 - (-sinA) * 0.08;
      }
      let lz = centerZ + sinA * rz;

      // Recessed distal dorsal nail bed + raised lateral/cuticle perionychium skin folds (-Z)
      if (distY > j2 + L2 * 0.24 && distY < j2 + L2 * 0.9 && sinA < -0.25) {
        const uNail = (distY - (j2 + L2 * 0.24)) / (L2 * 0.66);
        const nailBedIndent =
          smoothstep(-0.38, -0.82, sinA) *
          smoothstep(0.05, 0.22, uNail) *
          (1 - smoothstep(0.84, 0.98, uNail));
        const lateralFold =
          Math.exp(-Math.pow((Math.abs(sinA + 0.34)) / 0.14, 2)) *
          smoothstep(0.02, 0.2, uNail) *
          (1 - smoothstep(0.82, 0.98, uNail));
        const cuticleLip = Math.exp(-Math.pow((uNail - 0.06) / 0.055, 2)) * smoothstep(-0.25, -0.78, sinA);
        lz += R2 * (0.22 * nailBedIndent - 0.075 * lateralFold - 0.065 * cuticleLip);
      }

      // Dorsal knuckle skin prominence at PIP & DIP joints (-Z)
      if (sinA < -0.35) {
        const dMask = smoothstep(-0.35, -0.9, sinA);
        const pipBump = Math.exp(-Math.pow((distY - j1) / 0.024, 2)) * R1 * 0.11;
        const dipBump = Math.exp(-Math.pow((distY - j2) / 0.02, 2)) * R2 * 0.09;
        lz -= (pipBump + dipBump) * dMask;
      }

      // Palmar flexion crease grooves at MCP base, PIP, and DIP (+Z)
      if (sinA > 0.35) {
        const pMask = smoothstep(0.35, 0.9, sinA);
        const mcpCrease = Math.exp(-Math.pow((distY - 0.015) / 0.016, 2)) * R0 * 0.13;
        const pipCrease = Math.exp(-Math.pow((distY - j1) / 0.015, 2)) * R1 * 0.17;
        const dipCrease = Math.exp(-Math.pow((distY - j2) / 0.014, 2)) * R2 * 0.16;
        lz -= (mcpCrease + pipCrease + dipCrease) * pMask;
      }

      localPt.set(lx, distY, lz).applyQuaternion(metaQuat).add(metaPos);
      positions.push(localPt.x, localPt.y, localPt.z);
      uvs.push(u, 0.62 + t * 0.38);
      vBones.push([bi0, bi1, 0, 0]);
      vWeights.push([wi0, wi1, 0, 0]);
    }
  }

  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segs; s++) {
      const a = r * (segs + 1) + s;
      const b = a + 1;
      const c = a + (segs + 1);
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  attachSkinAttributes(geo, vBones, vWeights);
  return geo;
}

/**
 * Builds a convex anatomical fingernail plate dome that nests cleanly inside the distal nail bed cradle.
 */
function createCurvedNailGeometry(radius: number, length: number): THREE.BufferGeometry {
  const nailW = radius * 0.84;
  const nailL = length * 0.56;
  const segU = 14;
  const segV = 14;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let iv = 0; iv <= segV; iv++) {
    const v = iv / segV; // 0 = cuticle, 1 = free edge
    const widthProfile = 0.72 + Math.sin(Math.pow(v, 0.65) * Math.PI * 0.8 + 0.28) * 0.28;
    const tipRound = v > 0.8 ? Math.sqrt(Math.max(0.05, 1 - Math.pow((v - 0.8) / 0.22, 2))) : 1.0;
    const y = (v - 0.14) * nailL;
    for (let iu = 0; iu <= segU; iu++) {
      const u = iu / segU;
      const lat = (u - 0.5) * 2;
      const x = lat * nailW * widthProfile * tipRound;
      // Convex transverse arch + subtle longitudinal camber hugging dorsal nail bed (-Z)
      const transverseArch = (1 - lat * lat * 0.88) * radius * 0.76;
      const longCamber = Math.sin(v * Math.PI) * radius * 0.1;
      const cuticleDip = (1 - smoothstep(0.0, 0.24, v)) * radius * 0.14;
      const archZ = -(transverseArch + longCamber - cuticleDip);
      positions.push(x, y, archZ);
      uvs.push(u, v);
    }
  }

  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = iv * (segU + 1) + iu;
      const b = a + 1;
      const c = a + (segU + 1);
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

export function createArticulatedHandRig(
  side: 'left' | 'right',
  maxAnisotropy = 4,
): HandRigInstance {
  const disposables: Array<{ dispose: () => void }> = [];
  const root = new THREE.Group();
  root.name = `webxr-hand-${side}`;

  const sideSign = side === 'right' ? -1 : 1;
  const joints: Record<string, THREE.Object3D> = {};
  const bones: THREE.Bone[] = [];
  const boneIndexMap: Record<string, number> = {};

  const addBone = (name: string, parent: THREE.Object3D): THREE.Bone => {
    const b = new THREE.Bone();
    b.name = name;
    parent.add(b);
    boneIndexMap[name] = bones.length;
    bones.push(b);
    joints[name] = b;
    return b;
  };

  // Root bone: wrist; Child bone: forearm
  const wristBone = addBone('wrist', root);
  const forearmBone = addBone('forearm', wristBone);
  forearmBone.position.set(0, 0, 0);

  const tipNodes: THREE.Object3D[] = [];

  for (let f = 0; f < FINGER_SPECS.length; f++) {
    const spec = FINGER_SPECS[f];
    const metaBone = addBone(spec.jointKeys[0], wristBone);
    metaBone.position.set(
      spec.basePos[0] * sideSign,
      spec.basePos[1],
      spec.basePos[2],
    );
    metaBone.rotation.z = spec.baseSpreadAngle * sideSign;

    let parentBone: THREE.Bone = metaBone;
    const phalanxCount = spec.name === 'thumb' ? 2 : 3;

    for (let s = 0; s < phalanxCount; s++) {
      const key = spec.jointKeys[s + 1];
      const b = addBone(key, parentBone);
      if (s === 0) {
        b.position.set(0, 0, 0);
      } else {
        b.position.set(0, spec.segmentLengths[s - 1], 0);
      }
      parentBone = b;
    }

    const tipBone = addBone(spec.jointKeys[spec.jointKeys.length - 1], parentBone);
    const lastSegLen =
      spec.name === 'thumb'
        ? spec.segmentLengths[1] + spec.segmentLengths[2]
        : spec.segmentLengths[2];
    tipBone.position.set(0, lastSegLen, 0);
    tipNodes.push(tipBone);
  }

  for (const jName of WEBXR_JOINT_NAMES) {
    if (!joints[jName]) {
      joints[jName] = wristBone;
    }
  }

  root.updateMatrixWorld(true);
  const skeleton = new THREE.Skeleton(bones);

  const { colorMap, bumpMap, roughnessMap } = createHumanHandTextures(maxAnisotropy);
  const { nailColorMap, nailRoughnessMap } = createAnatomicalNailTextures(maxAnisotropy);
  disposables.push(colorMap, bumpMap, roughnessMap, nailColorMap, nailRoughnessMap);

  const skinMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#c8abb1'),
    map: colorMap,
    bumpMap,
    bumpScale: 0.011,
    roughnessMap,
    roughness: 0.9,
    metalness: 0.0,
    envMapIntensity: 0.14,
    clearcoat: 0.0,
    sheen: 0.14,
    sheenRoughness: 0.8,
    sheenColor: new THREE.Color('#cfb0ba'),
    emissive: new THREE.Color('#120a12'),
    emissiveIntensity: 0.05,
  });

  const lensUniform = { value: 0 };

  // Wrap Hemoglobin SSS + Glass-Contact Soft Tissue Compression + Ischemic Blanch & Lens Modes
  skinMaterial.onBeforeCompile = (shader) => {
    shader.uniforms.uHeatColor = { value: new THREE.Color('#d85278') };
    shader.uniforms.uGlassZ = { value: 0.16 };
    shader.uniforms.uContactGlow = { value: 0.3 };
    shader.uniforms.uLensMode = lensUniform;
    skinMaterial.userData.shader = shader;

    shader.vertexShader =
      'uniform float uGlassZ;\nvarying vec3 vWorldPosCustom;\nvarying vec3 vWorldNormalCustom;\n' +
      shader.vertexShader
        .replace(
          '#include <skinning_vertex>',
          `#include <skinning_vertex>
           vec4 skinWorldPre = modelMatrix * vec4(transformed, 1.0);
           if (skinWorldPre.z > uGlassZ - 0.022) {
             float excessZ = skinWorldPre.z - (uGlassZ - 0.022);
             transformed += transpose(mat3(modelMatrix)) * vec3(0.0, 0.0, -excessZ * 0.72);
           }`,
        )
        .replace(
          '#include <worldpos_vertex>',
          `#include <worldpos_vertex>
           vWorldPosCustom = (modelMatrix * vec4(transformed, 1.0)).xyz;
           vWorldNormalCustom = normalize(mat3(modelMatrix) * objectNormal);`,
        );

    shader.fragmentShader =
      `uniform vec3 uHeatColor;
       uniform float uGlassZ;
       uniform float uContactGlow;
       uniform float uLensMode;
       varying vec3 vWorldPosCustom;
       varying vec3 vWorldNormalCustom;\n` +
      shader.fragmentShader.replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>
         vec3 nW = normalize(vWorldNormalCustom);
         vec3 viewDirW = normalize(cameraPosition - vWorldPosCustom);
         float ndv = max(0.0, abs(dot(viewDirW, nW)));
         float rimSSS = pow(1.0 - ndv, 2.25);

         // Pre-integrated hemoglobin wrap scatter across key light shadow terminator
         vec3 keyAxis = normalize(vec3(0.58, 0.62, 0.42));
         float ndl = dot(nW, keyAxis);
         float wrapBand = smoothstep(-0.55, 0.35, ndl) * (1.0 - smoothstep(0.05, 0.72, ndl));
         vec3 hemoglobinSSS = vec3(0.88, 0.25, 0.29);

         // Pressure-reactive capillary blush + ischemic blanch center rimmed by hyperemic halo against glass
         float prox = smoothstep(uGlassZ - 0.32, uGlassZ + 0.015, vWorldPosCustom.z);
         float blanchCenter = smoothstep(0.68, 0.96, prox) * (0.45 + 0.55 * ndv);
         float hyperemicHalo = smoothstep(0.28, 0.64, prox) * (1.0 - smoothstep(0.7, 0.96, prox));
         float blush = prox * prox * uContactGlow + hyperemicHalo * 0.16;
         vec3 capillaryTint = mix(uHeatColor, vec3(0.92, 0.36, 0.48), 0.38);

         diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.94, 0.87, 0.86), blanchCenter * 0.36);
         totalEmissiveRadiance += capillaryTint * blush * 0.74 + hemoglobinSSS * (wrapBand * 0.14 + rimSSS * 0.16);

         if (uLensMode > 0.5 && uLensMode < 1.5) {
           // X-Ray ghostly cyan epidermis shell
           diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.32, 0.66, 0.95), 0.75);
           totalEmissiveRadiance += vec3(0.18, 0.54, 0.88) * (rimSSS * 0.95 + 0.12);
         } else if (uLensMode >= 1.5 && uLensMode < 2.5) {
           // Thermal vascular infrared emission
           float palmWarm = clamp(prox * 0.55 + (1.0 - clamp((vWorldPosCustom.y + 0.6) * 0.5, 0.0, 1.0)) * 0.25 + blush, 0.0, 1.0);
           vec3 thermCol = mix(vec3(0.38, 0.08, 0.56), vec3(1.0, 0.66, 0.18), palmWarm);
           totalEmissiveRadiance = thermCol * (0.55 + rimSSS * 0.35 + prox * 0.45);
         } else if (uLensMode >= 2.5) {
           // Hybrid Fresnel edge prism + bone reveal contour
           float edgeIso = pow(1.0 - ndv, 3.0);
           totalEmissiveRadiance += vec3(0.55, 0.78, 1.0) * edgeIso * 1.15;
         }`,
      );
  };
  disposables.push(skinMaterial);

  const nailMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#efe3e8'),
    map: nailColorMap,
    roughnessMap: nailRoughnessMap,
    roughness: 0.18,
    metalness: 0.02,
    clearcoat: 0.94,
    clearcoatRoughness: 0.1,
    sheen: 0.16,
    emissive: new THREE.Color('#2a151c'),
    emissiveIntensity: 0.12,
  });
  disposables.push(nailMaterial);

  // Assemble single continuous SkinnedMesh: forearm/palm + thumb web + 3 interdigital webs + 5 fingers
  const subGeos: THREE.BufferGeometry[] = [
    buildPalmForearmSubMesh(sideSign, boneIndexMap),
    buildThumbWebFoldSubMesh(sideSign, boneIndexMap),
    buildInterdigitalWebSubMesh(FINGER_SPECS[1], FINGER_SPECS[2], sideSign, boneIndexMap),
    buildInterdigitalWebSubMesh(FINGER_SPECS[2], FINGER_SPECS[3], sideSign, boneIndexMap),
    buildInterdigitalWebSubMesh(FINGER_SPECS[3], FINGER_SPECS[4], sideSign, boneIndexMap),
  ];
  for (let f = 0; f < FINGER_SPECS.length; f++) {
    subGeos.push(buildFingerSkinnedSubMesh(FINGER_SPECS[f], sideSign, boneIndexMap));
  }
  const mergedHandGeo = mergeGeometries(subGeos, false);
  for (const g of subGeos) g.dispose();
  if (!mergedHandGeo) {
    throw new Error('Failed to merge anatomical skinned hand geometry');
  }
  disposables.push(mergedHandGeo);

  const skinnedMesh = new THREE.SkinnedMesh(mergedHandGeo, skinMaterial);
  skinnedMesh.castShadow = true;
  skinnedMesh.receiveShadow = true;
  skinnedMesh.frustumCulled = false;
  skinnedMesh.add(wristBone);
  skinnedMesh.bind(skeleton);
  root.add(skinnedMesh);

  // Attach recessed anatomical fingernails cleanly inside each distal nail bed
  for (let f = 0; f < FINGER_SPECS.length; f++) {
    const spec = FINGER_SPECS[f];
    const distalBone =
      spec.name === 'thumb'
        ? (joints[spec.jointKeys[2]] as THREE.Bone)
        : (joints[spec.jointKeys[3]] as THREE.Bone);
    const nailGeo = createCurvedNailGeometry(spec.segmentRadii[2], spec.segmentLengths[2]);
    disposables.push(nailGeo);
    const nailMesh = new THREE.Mesh(nailGeo, nailMaterial);
    const nailOffsetY =
      spec.name === 'thumb'
        ? spec.segmentLengths[1] + spec.segmentLengths[2] * 0.36
        : spec.segmentLengths[2] * 0.36;
    nailMesh.position.set(0, nailOffsetY, 0);
    distalBone.add(nailMesh);
  }

  // Internal articulated anatomical bone skeleton for X-Ray & Hybrid lens modes
  const boneMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#eef6ff'),
    roughness: 0.32,
    metalness: 0.05,
    emissive: new THREE.Color('#6db8f2'),
    emissiveIntensity: 0.72,
    transparent: true,
    opacity: 0.92,
    visible: false,
  });
  disposables.push(boneMaterial);

  const shaftGeo = new THREE.CylinderGeometry(0.82, 1.0, 1.0, 10);
  const condyleGeo = new THREE.SphereGeometry(1.0, 10, 8);
  disposables.push(shaftGeo, condyleGeo);

  const addBoneSegment = (
    parent: THREE.Object3D,
    from: THREE.Vector3,
    to: THREE.Vector3,
    rad: number,
  ) => {
    const dir = to.clone().sub(from);
    const len = dir.length();
    if (len < 0.01) return;
    const shaft = new THREE.Mesh(shaftGeo, boneMaterial);
    shaft.position.copy(from).addScaledVector(dir, 0.5);
    shaft.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
    shaft.scale.set(rad, len * 0.94, rad * 0.88);
    parent.add(shaft);

    const jointCap = new THREE.Mesh(condyleGeo, boneMaterial);
    jointCap.position.copy(to);
    jointCap.scale.set(rad * 1.24, rad * 1.15, rad * 1.08);
    parent.add(jointCap);
  };

  // Forearm radius & ulna twin bones
  addBoneSegment(
    forearmBone,
    new THREE.Vector3(-0.042 * sideSign, -0.88, -0.008),
    new THREE.Vector3(-0.036 * sideSign, -0.02, 0.005),
    0.021,
  );
  addBoneSegment(
    forearmBone,
    new THREE.Vector3(0.042 * sideSign, -0.88, -0.01),
    new THREE.Vector3(0.036 * sideSign, -0.02, -0.004),
    0.019,
  );

  // Carpal wrist arc + 5 metacarpal shafts + articulated phalanx bones
  for (let f = 0; f < FINGER_SPECS.length; f++) {
    const spec = FINGER_SPECS[f];
    const carpalOrigin = new THREE.Vector3(
      spec.basePos[0] * 0.36 * sideSign,
      0.035,
      spec.basePos[2] * 0.4,
    );
    const mcpWorld = new THREE.Vector3(
      spec.basePos[0] * sideSign,
      spec.basePos[1],
      spec.basePos[2],
    );

    if (spec.name === 'thumb') {
      // Carpal trapezium anchor + 1st metacarpal on thumbMeta -> proximal & distal phalanges
      addBoneSegment(
        wristBone,
        new THREE.Vector3(-0.04 * sideSign, 0.02, 0.012),
        mcpWorld,
        0.018,
      );
      const bProx = joints[spec.jointKeys[1]];
      const bDist = joints[spec.jointKeys[2]];
      addBoneSegment(
        bProx,
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(0, spec.segmentLengths[0], 0),
        0.018,
      );
      addBoneSegment(
        bDist,
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(0, spec.segmentLengths[1] + spec.segmentLengths[2] * 0.85, 0),
        0.014,
      );
    } else {
      addBoneSegment(wristBone, carpalOrigin, mcpWorld, 0.017 - f * 0.0012);
      const bProx = joints[spec.jointKeys[1]];
      const bInter = joints[spec.jointKeys[2]];
      const bDist = joints[spec.jointKeys[3]];
      addBoneSegment(
        bProx,
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(0, spec.segmentLengths[0], 0),
        spec.segmentRadii[0] * 0.42,
      );
      addBoneSegment(
        bInter,
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(0, spec.segmentLengths[1], 0),
        spec.segmentRadii[1] * 0.42,
      );
      addBoneSegment(
        bDist,
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(0, spec.segmentLengths[2] * 0.82, 0),
        spec.segmentRadii[2] * 0.4,
      );
    }
  }

  return {
    side,
    root,
    skeleton,
    skinnedMesh,
    joints,
    tipNodes,
    skinMaterial,
    nailMaterial,
    jointMaterial: skinMaterial,
    boneMaterial,
    lensUniform,
    disposables,
  };
}

/**
 * Switches hand visual rendering between Dermal, X-Ray Bone, Thermal Vascular, and Hybrid Edge modes.
 */
export function setHandRigLensMode(rig: HandRigInstance, mode: MaterialLensMode): void {
  const modeFloat = mode === 'xray' ? 1 : mode === 'thermal' ? 2 : mode === 'hybrid' ? 3 : 0;
  rig.lensUniform.value = modeFloat;

  if (mode === 'xray') {
    rig.skinMaterial.transparent = true;
    rig.skinMaterial.opacity = 0.25;
    rig.skinMaterial.depthWrite = false;
    rig.skinMaterial.roughness = 0.42;
    rig.nailMaterial.opacity = 0.38;
    rig.nailMaterial.transparent = true;
    rig.boneMaterial.visible = true;
    rig.boneMaterial.opacity = 0.94;
  } else if (mode === 'thermal') {
    rig.skinMaterial.transparent = false;
    rig.skinMaterial.opacity = 1.0;
    rig.skinMaterial.depthWrite = true;
    rig.skinMaterial.roughness = 0.72;
    rig.nailMaterial.opacity = 1.0;
    rig.nailMaterial.transparent = false;
    rig.boneMaterial.visible = false;
  } else if (mode === 'hybrid') {
    rig.skinMaterial.transparent = true;
    rig.skinMaterial.opacity = 0.68;
    rig.skinMaterial.depthWrite = true;
    rig.skinMaterial.roughness = 0.65;
    rig.nailMaterial.opacity = 0.82;
    rig.nailMaterial.transparent = true;
    rig.boneMaterial.visible = true;
    rig.boneMaterial.opacity = 0.45;
  } else {
    rig.skinMaterial.transparent = false;
    rig.skinMaterial.opacity = 1.0;
    rig.skinMaterial.depthWrite = true;
    rig.skinMaterial.roughness = 0.9;
    rig.nailMaterial.opacity = 1.0;
    rig.nailMaterial.transparent = false;
    rig.boneMaterial.visible = false;
  }
}

/**
 * Retargets the 26-bone SkinnedMesh hand skeleton with full SO(3) quaternion orientation,
 * anatomical forearm counter-alignment, metacarpal arch cupping, and cascade finger convergence.
 */
export function applyPoseToHandRig(
  rig: HandRigInstance,
  frame: ProceduralHandFrame,
): void {
  const wrist = rig.joints['wrist'];
  wrist.position.set(frame.wrist.x, frame.wrist.y, frame.wrist.z);

  if (frame.wristQuat) {
    _quat
      .set(frame.wristQuat.x, frame.wristQuat.y, frame.wristQuat.z, frame.wristQuat.w)
      .normalize();
  } else {
    _euler.set(frame.wristRot.x, frame.wristRot.y, frame.wristRot.z, 'XYZ');
    _quat.setFromEuler(_euler);
  }
  wrist.quaternion.copy(_quat);

  const sideSign = rig.side === 'right' ? -1 : 1;

  // Biomechanical forearm anchor: softly align forearm toward natural downward-outward posture
  const forearm = rig.joints['forearm'];
  if (forearm) {
    _invWristQuat.copy(_quat).invert();
    _worldDown.set(0.18 * sideSign * -1, -1.0, -0.18).normalize();
    _localDown.copy(_worldDown).applyQuaternion(_invWristQuat).normalize();
    _targetForearmQuat.setFromUnitVectors(_axisY, _localDown);
    forearm.quaternion.set(0, 0, 0, 1).slerp(_targetForearmQuat, 0.16);
  }

  for (let f = 0; f < FINGER_SPECS.length; f++) {
    const spec = FINGER_SPECS[f];
    const curl = frame.curls[f];
    const splay = frame.splays[f];
    const jb: FingerJointTriple | undefined = frame.jointBends?.[f];
    const coupling = computeCascadeFingerCoupling(f, curl);

    const meta = rig.joints[spec.jointKeys[0]];
    if (meta) {
      if (f === 0) {
        const opp = frame.thumbOpposition ?? curl;
        const thumbSpread = spec.baseSpreadAngle * (1 - opp * 0.72) - splay * 0.2;
        _euler.set(
          0.08 + opp * 0.28 + (jb ? jb[0] * 0.28 : curl * 0.18),
          sideSign * (0.24 + opp * 0.44),
          thumbSpread * sideSign,
        );
      } else {
        _euler.set(
          (jb ? jb[0] * 0.12 : curl * 0.12) + coupling.archCupX,
          sideSign * coupling.archPronateY,
          (spec.baseSpreadAngle - splay * 0.52 + coupling.convergenceZ) * sideSign,
        );
      }
      meta.quaternion.setFromEuler(_euler);
    }

    if (spec.name === 'thumb') {
      const mcpBend = jb ? jb[1] : curl * 0.52;
      const ipBend = jb ? jb[2] : curl * 0.62;
      const jProx = rig.joints[spec.jointKeys[1]];
      const jDist = rig.joints[spec.jointKeys[2]];
      if (jProx) {
        _euler.set(mcpBend * 0.48, 0, 0);
        jProx.quaternion.setFromEuler(_euler);
      }
      if (jDist) {
        _euler.set(ipBend * 0.94 + mcpBend * 0.34, 0, 0);
        jDist.quaternion.setFromEuler(_euler);
      }
    } else {
      const mcp = jb ? jb[0] : curl * 1.12;
      const pip = jb ? jb[1] : curl * 1.26;
      const dip = jb ? jb[2] : curl * 0.92;
      const bends = [mcp, pip, dip];
      for (let s = 0; s < 3; s++) {
        const joint = rig.joints[spec.jointKeys[s + 1]];
        if (!joint) continue;
        // Slight progressive scaphoid convergence on proximal phalanx as fingers curl
        const proxConverge = s === 0 ? coupling.convergenceZ * 0.45 * sideSign : 0;
        _euler.set(bends[s], 0, proxConverge);
        joint.quaternion.setFromEuler(_euler);
      }
    }
  }

  rig.root.updateMatrixWorld(true);
}

/**
 * Reads exact world positions of the 5 fingertip bones into pre-allocated Vector3 slots.
 */
export function readRigFingertipsWorld(
  rig: HandRigInstance,
  outTips: THREE.Vector3[],
): void {
  for (let i = 0; i < 5; i++) {
    const node = rig.tipNodes[i];
    if (node) {
      node.getWorldPosition(_vecA);
      outTips[i].copy(_vecA);
    }
  }
}

export function disposeHandRig(rig: HandRigInstance): void {
  rig.skeleton.dispose();
  for (let i = 0; i < rig.disposables.length; i++) {
    rig.disposables[i].dispose();
  }
}
