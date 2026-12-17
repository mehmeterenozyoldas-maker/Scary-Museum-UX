import * as THREE from 'three';
import { MaterialLensMode } from './types';

export interface FacePoseInput {
  proximity: number; // 0..1 closeness to the frosted glass
  yaw: number; // radians (-0.6..0.6)
  pitch: number; // radians (-0.4..0.4)
  roll: number; // radians (-0.4..0.4)
  blinkLeft: number; // 0 (open) .. 1 (closed)
  blinkRight: number; // 0 (open) .. 1 (closed)
  jawOpen: number; // 0..1 mouth opening
  gazeX: number; // -1..1
  gazeY: number; // -1..1
}

export interface AbstractFaceRig {
  root: THREE.Group;
  headGroup: THREE.Group;
  maskMesh: THREE.Mesh;
  maskMaterial: THREE.MeshPhysicalMaterial;
  update: (
    time: number,
    proximity: number,
    pointerX: number,
    pointerY: number,
    heatHex: string,
    liveFace?: Partial<FacePoseInput>,
    lensMode?: MaterialLensMode,
  ) => void;
  getBreathWorldPos: (out: THREE.Vector3) => THREE.Vector3;
  dispose: () => void;
}

const _mouthWorld = new THREE.Vector3();

const HEAD_RX = 0.335;
const HEAD_RY = 0.435;
const HEAD_RZ = 0.375;

function gauss(x: number, y: number, cx: number, cy: number, sx: number, sy: number): number {
  const dx = (x - cx) / sx;
  const dy = (y - cy) / sy;
  return Math.exp(-(dx * dx + dy * dy));
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/**
 * Evaluates human anatomical facial relief directly in 3D head-space meters (x, y)
 * so geometry, orbital sockets, brows, nose, lips, and canvas textures register 1:1.
 */
function evalHumanFaceRelief(x: number, y: number): {
  dz: number;
  dx: number;
  dy: number;
} {
  let dz = 0;
  let dx = 0;
  let dy = 0;

  // Forehead eminence & brow ridge aligned directly above eyes (x = ±0.115)
  dz += gauss(x, y, 0, 0.2, 0.19, 0.095) * 0.018;
  dz += gauss(x, y, -0.115, 0.106, 0.068, 0.022) * 0.024;
  dz += gauss(x, y, 0.115, 0.106, 0.068, 0.022) * 0.024;
  dz += gauss(x, y, 0, 0.095, 0.04, 0.022) * 0.015;

  // Orbital eye sockets at x = ±0.115, y = 0.042 + soft upper/lower eyelid creases
  dz -= gauss(x, y, -0.115, 0.042, 0.062, 0.036) * 0.062;
  dz -= gauss(x, y, 0.115, 0.042, 0.062, 0.036) * 0.062;
  dz += gauss(x, y, -0.115, 0.072, 0.052, 0.011) * 0.015;
  dz += gauss(x, y, 0.115, 0.072, 0.052, 0.011) * 0.015;
  dz += gauss(x, y, -0.115, 0.012, 0.05, 0.012) * 0.012;
  dz += gauss(x, y, 0.115, 0.012, 0.05, 0.012) * 0.012;

  // Zygomatic cheekbones & subtle temple hollow
  dz += gauss(x, y, -0.172, -0.028, 0.068, 0.046) * 0.03;
  dz += gauss(x, y, 0.172, -0.028, 0.068, 0.046) * 0.03;
  dz -= gauss(x, y, -0.235, 0.09, 0.045, 0.055) * 0.014;
  dz -= gauss(x, y, 0.235, 0.09, 0.045, 0.055) * 0.014;

  // Slender human nose: bridge, tip, alar wings, nostril recesses
  const bridge = gauss(x, y, 0, -0.005, 0.024, 0.072) * 0.054;
  const tip = gauss(x, y, 0, -0.066, 0.026, 0.022) * 0.068;
  const alarL = gauss(x, y, -0.031, -0.074, 0.016, 0.013) * 0.026;
  const alarR = gauss(x, y, 0.031, -0.074, 0.016, 0.013) * 0.026;
  const nostrilL = gauss(x, y, -0.021, -0.088, 0.01, 0.007) * 0.017;
  const nostrilR = gauss(x, y, 0.021, -0.088, 0.01, 0.007) * 0.017;
  dz += bridge + tip + alarL + alarR - nostrilL - nostrilR;

  // Subtle nasolabial contour & philtrum dip
  dz -= gauss(x, y, -0.066, -0.108, 0.022, 0.038) * 0.008;
  dz -= gauss(x, y, 0.066, -0.108, 0.022, 0.038) * 0.008;
  dz -= gauss(x, y, 0, -0.118, 0.012, 0.016) * 0.011;

  // Sculpted human lips (mouth width ±0.074 matching inner iris span)
  const cupidL = gauss(x, y, -0.018, -0.146, 0.022, 0.011) * 0.024;
  const cupidR = gauss(x, y, 0.018, -0.146, 0.022, 0.011) * 0.024;
  const upperLipWide = gauss(x, y, 0, -0.149, 0.056, 0.01) * 0.016;
  const lowerLip = gauss(x, y, 0, -0.175, 0.048, 0.014) * 0.032;
  const mouthCleft = gauss(x, y, 0, -0.16, 0.062, 0.0055) * 0.024;
  const cornerL = gauss(x, y, -0.072, -0.161, 0.014, 0.01) * 0.014;
  const cornerR = gauss(x, y, 0.072, -0.161, 0.014, 0.01) * 0.014;
  dz += cupidL + cupidR + upperLipWide + lowerLip - mouthCleft - cornerL - cornerR;

  // Mentolabial crease & rounded natural human chin
  dz -= gauss(x, y, 0, -0.222, 0.038, 0.014) * 0.012;
  dz += gauss(x, y, 0, -0.278, 0.058, 0.042) * 0.03;
  dy -= gauss(x, y, 0, -0.32, 0.065, 0.045) * 0.014;

  // Gentle anatomical jawline taper
  if (y < -0.06) {
    const jawFrac = clamp01((-0.06 - y) / 0.34);
    dx = -x * jawFrac * 0.14;
  }

  return { dz, dx, dy };
}

/**
 * Projects 3D head-space (x, y) on the front hemisphere onto exact spherical UV coordinates.
 */
function headXYToUV(x: number, y: number): { u: number; v: number } {
  const cosPhi = clamp(y / HEAD_RY, -0.985, 0.985);
  const phi = Math.acos(cosPhi);
  const sinPhi = Math.max(0.05, Math.sin(phi));
  const sinT = clamp(x / (HEAD_RX * sinPhi), -0.985, 0.985);
  const theta = Math.asin(sinT);
  return {
    u: 0.5 + theta / (Math.PI * 2),
    v: 1 - phi / Math.PI,
  };
}

/**
 * Generates UV-registered procedural human skin albedo, pore bump, and roughness textures.
 */
function createHumanFaceTextures(maxAnisotropy: number): {
  colorMap: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
} {
  const size = 512;
  const colorCanvas = document.createElement('canvas');
  colorCanvas.width = size;
  colorCanvas.height = size;
  const cCtx = colorCanvas.getContext('2d')!;

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bCtx = bumpCanvas.getContext('2d')!;

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext('2d')!;

  // Luminous translucent ivory-rose human skin base
  cCtx.fillStyle = '#e0cfc9';
  cCtx.fillRect(0, 0, size, size);

  const toPx = (x: number, y: number) => {
    const uv = headXYToUV(x, y);
    return { x: uv.u * size, y: (1 - uv.v) * size };
  };

  // Soft natural hairline starting higher on crown & sweeping gently around temples
  cCtx.save();
  const hairTop = toPx(0, 0.342);
  const hairGrad = cCtx.createLinearGradient(0, 0, 0, hairTop.y + 42);
  hairGrad.addColorStop(0, 'rgba(38, 30, 38, 0.94)');
  hairGrad.addColorStop(0.55, 'rgba(46, 36, 46, 0.56)');
  hairGrad.addColorStop(1, 'rgba(46, 36, 46, 0)');
  cCtx.fillStyle = hairGrad;
  cCtx.beginPath();
  cCtx.moveTo(0, 0);
  cCtx.lineTo(size, 0);
  cCtx.lineTo(size, hairTop.y + 44);
  cCtx.quadraticCurveTo(size * 0.72, hairTop.y + 8, size * 0.5, hairTop.y);
  cCtx.quadraticCurveTo(size * 0.28, hairTop.y + 8, 0, hairTop.y + 44);
  cCtx.closePath();
  cCtx.fill();

  // Back-of-head & behind-ear hair shading (far left/right edges of equirectangular UV map)
  for (const isLeft of [true, false]) {
    const sideGrad = cCtx.createLinearGradient(
      isLeft ? 0 : size,
      0,
      isLeft ? size * 0.29 : size * 0.71,
      0,
    );
    sideGrad.addColorStop(0, 'rgba(34, 28, 36, 0.96)');
    sideGrad.addColorStop(0.65, 'rgba(42, 34, 44, 0.55)');
    sideGrad.addColorStop(1, 'rgba(42, 34, 44, 0)');
    cCtx.fillStyle = sideGrad;
    cCtx.fillRect(isLeft ? 0 : size * 0.7, 0, size * 0.3, size);
  }
  cCtx.restore();

  // Warm arterial cheek, nose tip, and chin skin tone variation
  for (const [hx, hy, rad, alpha] of [
    [-0.16, -0.04, 34, 0.24],
    [0.16, -0.04, 34, 0.24],
    [0, -0.066, 18, 0.16],
    [0, -0.26, 22, 0.12],
  ] as const) {
    const p = toPx(hx, hy);
    const g = cCtx.createRadialGradient(p.x, p.y, 2, p.x, p.y, rad);
    g.addColorStop(0, `rgba(198, 120, 124, ${alpha})`);
    g.addColorStop(1, 'rgba(198, 120, 124, 0)');
    cCtx.fillStyle = g;
    cCtx.beginPath();
    cCtx.arc(p.x, p.y, rad, 0, Math.PI * 2);
    cCtx.fill();
  }

  // Exact UV-registered orbital socket shading, lashline shadow, and feathered eyebrows
  for (const side of [-1, 1]) {
    const eye = toPx(side * 0.115, 0.042);
    const sock = cCtx.createRadialGradient(eye.x, eye.y, 2, eye.x, eye.y, 22);
    sock.addColorStop(0, 'rgba(84, 60, 70, 0.48)');
    sock.addColorStop(0.65, 'rgba(112, 86, 94, 0.22)');
    sock.addColorStop(1, 'rgba(112, 86, 94, 0)');
    cCtx.fillStyle = sock;
    cCtx.beginPath();
    cCtx.ellipse(eye.x, eye.y, 20, 13, 0, 0, Math.PI * 2);
    cCtx.fill();

    // Subtle upper lashline depth framing the almond eye aperture
    cCtx.strokeStyle = 'rgba(34, 24, 28, 0.66)';
    cCtx.lineWidth = 2.0;
    cCtx.beginPath();
    cCtx.ellipse(eye.x, eye.y - 1.5, 13, 5.5, 0, Math.PI * 1.08, Math.PI * 1.92);
    cCtx.stroke();

    // Feathered natural eyebrow hairs
    const b0 = toPx(side * 0.05, 0.098);
    const b1 = toPx(side * 0.12, 0.116);
    const b2 = toPx(side * 0.184, 0.096);
    cCtx.strokeStyle = 'rgba(46, 36, 40, 0.72)';
    cCtx.lineWidth = 3.6;
    cCtx.lineCap = 'round';
    cCtx.beginPath();
    cCtx.moveTo(b0.x, b0.y);
    cCtx.quadraticCurveTo(b1.x, b1.y, b2.x, b2.y);
    cCtx.stroke();

    cCtx.strokeStyle = 'rgba(34, 26, 30, 0.48)';
    cCtx.lineWidth = 1.1;
    for (let h = 0; h < 14; h++) {
      const t = h / 13;
      const omt = 1 - t;
      const bx = omt * omt * b0.x + 2 * omt * t * b1.x + t * t * b2.x;
      const by = omt * omt * b0.y + 2 * omt * t * b1.y + t * t * b2.y;
      cCtx.beginPath();
      cCtx.moveTo(bx, by + 1.8);
      cCtx.lineTo(bx + side * 2.4, by - 2.4);
      cCtx.stroke();
    }
  }

  // Subtle nasal side shadow & nostril recesses
  for (const side of [-1, 1]) {
    const bridgeShadow = toPx(side * 0.032, -0.025);
    const sg = cCtx.createRadialGradient(
      bridgeShadow.x,
      bridgeShadow.y,
      1,
      bridgeShadow.x,
      bridgeShadow.y,
      14,
    );
    sg.addColorStop(0, 'rgba(128, 98, 102, 0.22)');
    sg.addColorStop(1, 'rgba(128, 98, 102, 0)');
    cCtx.fillStyle = sg;
    cCtx.beginPath();
    cCtx.ellipse(bridgeShadow.x, bridgeShadow.y, 7, 16, 0, 0, Math.PI * 2);
    cCtx.fill();

    const nos = toPx(side * 0.021, -0.088);
    cCtx.fillStyle = 'rgba(58, 38, 42, 0.68)';
    cCtx.beginPath();
    cCtx.ellipse(nos.x, nos.y, 3.6, 2.2, side * 0.25, 0, Math.PI * 2);
    cCtx.fill();
  }

  // Anatomical Cupid's bow upper lip + full lower lip + natural relaxed mouth line
  const lipL = toPx(-0.082, -0.161);
  const lipR = toPx(0.082, -0.161);
  const cupidL = toPx(-0.02, -0.144);
  const cupidMid = toPx(0, -0.148);
  const cupidR = toPx(0.02, -0.144);
  const lowerLipMid = toPx(0, -0.184);
  const lipCenter = toPx(0, -0.161);

  cCtx.save();
  cCtx.beginPath();
  cCtx.moveTo(lipL.x, lipL.y);
  cCtx.quadraticCurveTo((lipL.x + cupidL.x) * 0.5, cupidL.y + 1, cupidL.x, cupidL.y);
  cCtx.lineTo(cupidMid.x, cupidMid.y);
  cCtx.lineTo(cupidR.x, cupidR.y);
  cCtx.quadraticCurveTo((lipR.x + cupidR.x) * 0.5, cupidR.y + 1, lipR.x, lipR.y);
  cCtx.quadraticCurveTo(lowerLipMid.x, lowerLipMid.y, lipL.x, lipL.y);
  cCtx.closePath();

  const lipGrad = cCtx.createLinearGradient(0, cupidL.y, 0, lowerLipMid.y);
  lipGrad.addColorStop(0, 'rgba(156, 88, 98, 0.72)');
  lipGrad.addColorStop(0.5, 'rgba(178, 104, 114, 0.65)');
  lipGrad.addColorStop(1, 'rgba(166, 98, 108, 0.58)');
  cCtx.fillStyle = lipGrad;
  cCtx.filter = 'blur(1.2px)';
  cCtx.fill();
  cCtx.filter = 'none';
  cCtx.restore();

  cCtx.strokeStyle = 'rgba(68, 38, 46, 0.62)';
  cCtx.lineWidth = 1.4;
  cCtx.beginPath();
  cCtx.moveTo(lipL.x, lipL.y);
  cCtx.quadraticCurveTo(lipCenter.x, lipCenter.y + 1.4, lipR.x, lipR.y);
  cCtx.stroke();

  // Micro-pore bump & T-zone roughness variation
  const bImg = bCtx.createImageData(size, size);
  const rImg = rCtx.createImageData(size, size);
  let seed = 918273;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      seed = (seed * 16807) % 2147483647;
      const g = seed / 2147483647;
      const bump = Math.round((0.46 + g * 0.24) * 255);
      const dx = (x / size - 0.5) * 2;
      const dy = (y / size - 0.5) * 2;
      const tZone = Math.exp(-(dx * dx * 4 + dy * dy * 2.5));
      const rough = Math.round((0.64 - tZone * 0.2 + g * 0.08) * 255);

      const idx = (y * size + x) * 4;
      bImg.data[idx] = bImg.data[idx + 1] = bImg.data[idx + 2] = bump;
      bImg.data[idx + 3] = 255;
      rImg.data[idx] = rImg.data[idx + 1] = rImg.data[idx + 2] = rough;
      rImg.data[idx + 3] = 255;
    }
  }
  bCtx.putImageData(bImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);

  const colorMap = new THREE.CanvasTexture(colorCanvas);
  colorMap.colorSpace = THREE.SRGBColorSpace;
  colorMap.anisotropy = maxAnisotropy;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.anisotropy = maxAnisotropy;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.anisotropy = maxAnisotropy;

  return { colorMap, bumpMap, roughnessMap };
}

function createIrisTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  const half = size * 0.5;

  // Natural warm sclera with subtle corner vascular shadow
  const scleraGrad = ctx.createRadialGradient(half, half, 18, half, half, 62);
  scleraGrad.addColorStop(0, '#ebe5e1');
  scleraGrad.addColorStop(0.7, '#e2dad5');
  scleraGrad.addColorStop(1, '#c8b8b6');
  ctx.fillStyle = scleraGrad;
  ctx.fillRect(0, 0, size, size);

  // Realistic human iris proportion (radius 23 on 128px spherical UV map)
  const irisGrad = ctx.createRadialGradient(half, half, 4, half, half, 23);
  irisGrad.addColorStop(0, '#6a7f90');
  irisGrad.addColorStop(0.58, '#415263');
  irisGrad.addColorStop(0.92, '#1b222e');
  irisGrad.addColorStop(1, '#cfc5c2');
  ctx.fillStyle = irisGrad;
  ctx.beginPath();
  ctx.arc(half, half, 23, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = 'rgba(155, 178, 198, 0.32)';
  ctx.lineWidth = 0.9;
  for (let i = 0; i < 32; i++) {
    const a = (i / 32) * Math.PI * 2;
    ctx.beginPath();
    ctx.moveTo(half + Math.cos(a) * 8, half + Math.sin(a) * 8);
    ctx.lineTo(half + Math.cos(a) * 21, half + Math.sin(a) * 21);
    ctx.stroke();
  }

  ctx.fillStyle = '#07080c';
  ctx.beginPath();
  ctx.arc(half, half, 8.5, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = 'rgba(255, 255, 255, 0.88)';
  ctx.beginPath();
  ctx.arc(half - 4, half - 4, 2.8, 0, Math.PI * 2);
  ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  return tex;
}

function buildHumanHeadGeometry(): {
  geometry: THREE.BufferGeometry;
  basePositions: Float32Array;
  mouthIndices: number[];
} {
  const segU = 76;
  const segV = 64;
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const mouthIndices: number[] = [];

  for (let iv = 0; iv <= segV; iv++) {
    const v = iv / segV;
    const phi = (1 - v) * Math.PI;
    const sinPhi = Math.sin(phi);
    const cosPhi = Math.cos(phi);

    for (let iu = 0; iu <= segU; iu++) {
      const u = iu / segU;
      const theta = (u - 0.5) * Math.PI * 2;
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);

      let rx = HEAD_RX;
      const ry = HEAD_RY;
      let rz = HEAD_RZ;

      // Full anatomical jaw narrowing gently toward rounded chin
      if (cosPhi < -0.18) {
        const lower = clamp01((-0.18 - cosPhi) / 0.82);
        rx *= 1 - lower * 0.16;
        rz *= 1 - lower * 0.11;
      }

      let x = rx * sinPhi * sinT;
      let y = ry * cosPhi;
      let z = rz * sinPhi * cosT;

      // Smooth human neck transitioning behind submental chin into subtle clavicle flare
      if (v < 0.2) {
        const neckT = Math.pow(1 - v / 0.2, 1.15);
        const shoulderFlare = v < 0.08 ? Math.pow(1 - v / 0.08, 1.6) * 0.16 : 0;
        const neckRx = 0.195 + neckT * 0.035 + shoulderFlare;
        const neckRz = 0.195 + neckT * 0.03 + shoulderFlare * 0.28;
        const nx = Math.sin(theta) * neckRx;
        const nz = Math.cos(theta) * neckRz - 0.068;
        const ny = -0.38 - neckT * 0.36;
        x = THREE.MathUtils.lerp(x, nx, neckT);
        y = THREE.MathUtils.lerp(y, ny, neckT);
        z = THREE.MathUtils.lerp(z, nz, neckT);
      }

      if (cosT > -0.1 && v > 0.16) {
        const frontBlend = clamp01((cosT + 0.1) / 0.48);
        const relief = evalHumanFaceRelief(x, y);
        z += relief.dz * frontBlend;
        x += relief.dx * frontBlend;
        y += relief.dy * frontBlend;

        if (Math.abs(x) < 0.095 && y < -0.145 && y > -0.29 && cosT > 0.35) {
          mouthIndices.push(positions.length / 3);
        }
      }

      positions.push(x, y, z);
      uvs.push(u, v);
    }
  }

  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = iv * (segU + 1) + iu;
      const b = a + 1;
      const c = a + (segU + 1);
      const d = c + 1;
      indices.push(a, b, c, b, d, c);
    }
  }

  const geometry = new THREE.BufferGeometry();
  const posArr = new Float32Array(positions);
  geometry.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(uvs), 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();

  return {
    geometry,
    basePositions: new Float32Array(posArr),
    mouthIndices,
  };
}

function buildHairCapGeometry(): THREE.BufferGeometry {
  // Soft crown hair volume tucked gently back from the upper forehead hairline
  const geo = new THREE.SphereGeometry(0.348, 36, 26, 0, Math.PI * 2, 0, Math.PI * 0.4);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);
    y = y * 1.1 + 0.165;
    if (z > 0.02) {
      const frontLift = clamp01((z - 0.02) / 0.25);
      const centerLift = Math.exp(-x * x * 12) * 0.065;
      y += frontLift * 0.125 + centerLift;
      z -= frontLift * 0.055;
    }
    pos.setXYZ(i, x * 0.96, y, z * 1.02 - 0.068);
  }
  geo.computeVertexNormals();
  return geo;
}

export function createAbstractFaceRig(maxAnisotropy = 4): AbstractFaceRig {
  const disposables: Array<{ dispose: () => void }> = [];
  const root = new THREE.Group();
  root.name = 'human-face-bust';

  const headGroup = new THREE.Group();
  root.add(headGroup);

  const { colorMap, bumpMap, roughnessMap } = createHumanFaceTextures(maxAnisotropy);
  const irisTex = createIrisTexture(maxAnisotropy);
  disposables.push(colorMap, bumpMap, roughnessMap, irisTex);

  const { geometry: headGeo, basePositions, mouthIndices } = buildHumanHeadGeometry();
  const hairGeo = buildHairCapGeometry();
  disposables.push(headGeo, hairGeo);

  const maskMaterial = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#dad0d2'),
    map: colorMap,
    bumpMap,
    bumpScale: 0.0024,
    roughnessMap,
    roughness: 0.56,
    metalness: 0.02,
    clearcoat: 0.14,
    clearcoatRoughness: 0.48,
    sheen: 0.45,
    sheenRoughness: 0.55,
    sheenColor: new THREE.Color('#d2b0c2'),
    transparent: true,
    opacity: 0.0,
    emissive: new THREE.Color('#1a1219'),
    emissiveIntensity: 0.14,
  });

  const faceLensUniform = { value: 0 };

  maskMaterial.onBeforeCompile = (shader) => {
    shader.uniforms.uHeatColor = { value: new THREE.Color('#d96b8a') };
    shader.uniforms.uProximity = { value: 0.0 };
    shader.uniforms.uLensMode = faceLensUniform;
    maskMaterial.userData.shader = shader;

    shader.vertexShader =
      'varying vec3 vFaceWorldPos;\nvarying vec3 vFaceNormalW;\n' +
      shader.vertexShader.replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>
         vFaceWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
         vFaceNormalW = normalize(mat3(modelMatrix) * objectNormal);`,
      );

    shader.fragmentShader =
      `uniform vec3 uHeatColor;
       uniform float uProximity;
       uniform float uLensMode;
       varying vec3 vFaceWorldPos;
       varying vec3 vFaceNormalW;\n` +
      shader.fragmentShader.replace(
        '#include <emissivemap_fragment>',
        `#include <emissivemap_fragment>
         vec3 viewD = normalize(cameraPosition - vFaceWorldPos);
         float fres = pow(1.0 - max(0.0, abs(dot(viewD, normalize(vFaceNormalW)))), 2.15);
         float glassContact = smoothstep(-0.42, 0.12, vFaceWorldPos.z);
         vec3 dermalWarmth = mix(uHeatColor, vec3(0.92, 0.44, 0.56), 0.35);
         totalEmissiveRadiance += dermalWarmth * (glassContact * uProximity * 0.28 + fres * uProximity * 0.24);
         if (uLensMode > 0.5 && uLensMode < 1.5) {
           diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.32, 0.68, 0.96), 0.72);
           totalEmissiveRadiance += vec3(0.2, 0.58, 0.92) * fres * 0.85;
         } else if (uLensMode >= 1.5 && uLensMode < 2.5) {
           float coreWarm = smoothstep(-0.38, 0.15, vFaceWorldPos.z);
           totalEmissiveRadiance = mix(vec3(0.4, 0.08, 0.58), vec3(1.0, 0.68, 0.22), coreWarm) * (0.62 + fres * 0.35);
         } else if (uLensMode >= 2.5) {
           totalEmissiveRadiance += vec3(0.56, 0.78, 1.0) * pow(1.0 - max(0.0, abs(dot(viewD, normalize(vFaceNormalW)))), 2.8);
         }`,
      ).replace(
        '#include <dithering_fragment>',
        `#include <dithering_fragment>
         float bustFade = smoothstep(-0.52, -0.22, vFaceWorldPos.y);
         gl_FragColor.a *= bustFade;`,
      );
  };
  disposables.push(maskMaterial);

  const maskMesh = new THREE.Mesh(headGeo, maskMaterial);
  maskMesh.castShadow = true;
  maskMesh.receiveShadow = true;
  headGroup.add(maskMesh);

  // Internal translucent cranial & jaw bone core for X-Ray / Hybrid lens modes
  const skullMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#e8f4ff'),
    emissive: new THREE.Color('#6db6f0'),
    emissiveIntensity: 0.68,
    roughness: 0.36,
    transparent: true,
    opacity: 0.85,
    visible: false,
  });
  const craniumGeo = new THREE.SphereGeometry(0.275, 22, 18);
  const jawGeo = new THREE.CylinderGeometry(0.16, 0.105, 0.26, 16);
  const orbitSocketGeo = new THREE.TorusGeometry(0.055, 0.015, 8, 18);
  disposables.push(skullMat, craniumGeo, jawGeo, orbitSocketGeo);

  const skullGroup = new THREE.Group();
  const craniumMesh = new THREE.Mesh(craniumGeo, skullMat);
  craniumMesh.scale.set(0.95, 1.12, 1.08);
  craniumMesh.position.set(0, 0.06, -0.02);
  skullGroup.add(craniumMesh);

  const jawBoneMesh = new THREE.Mesh(jawGeo, skullMat);
  jawBoneMesh.scale.set(1.02, 1.0, 0.88);
  jawBoneMesh.position.set(0, -0.155, 0.09);
  jawBoneMesh.rotation.x = 0.24;
  skullGroup.add(jawBoneMesh);

  for (const side of [-1, 1]) {
    const rim = new THREE.Mesh(orbitSocketGeo, skullMat);
    rim.position.set(side * 0.112, 0.042, 0.26);
    skullGroup.add(rim);
  }
  headGroup.add(skullGroup);

  // Soft Crown & Temple Hair Volume
  const hairMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#27202c'),
    roughness: 0.88,
    metalness: 0.03,
    bumpMap,
    bumpScale: 0.0035,
    transparent: true,
    opacity: 0,
  });
  disposables.push(hairMat);
  const hairMesh = new THREE.Mesh(hairGeo, hairMat);
  headGroup.add(hairMesh);

  // Left & Right 3D Human Eyes with Upper & Lower Eyelids framing almond eye apertures
  const eyeGeo = new THREE.SphereGeometry(0.04, 24, 18);
  const upperLidGeo = new THREE.SphereGeometry(0.043, 20, 12, 0, Math.PI * 2, 0, Math.PI * 0.5);
  const lowerLidGeo = new THREE.SphereGeometry(
    0.0425,
    20,
    10,
    0,
    Math.PI * 2,
    Math.PI * 0.54,
    Math.PI * 0.44,
  );
  const earGeo = new THREE.SphereGeometry(1, 16, 12);
  disposables.push(eyeGeo, upperLidGeo, lowerLidGeo, earGeo);

  const eyeMat = new THREE.MeshPhysicalMaterial({
    map: irisTex,
    roughness: 0.07,
    metalness: 0.0,
    clearcoat: 1.0,
    clearcoatRoughness: 0.05,
    transparent: true,
    opacity: 0,
  });
  const lidMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#c8b5b4'),
    roughness: 0.6,
    metalness: 0.02,
    transparent: true,
    opacity: 0,
  });
  disposables.push(eyeMat, lidMat);

  const leftEye = new THREE.Mesh(eyeGeo, eyeMat);
  leftEye.position.set(-0.115, 0.042, 0.3);
  leftEye.rotation.y = -Math.PI * 0.5;
  headGroup.add(leftEye);

  const rightEye = new THREE.Mesh(eyeGeo, eyeMat);
  rightEye.position.set(0.115, 0.042, 0.3);
  rightEye.rotation.y = -Math.PI * 0.5;
  headGroup.add(rightEye);

  const leftLid = new THREE.Mesh(upperLidGeo, lidMat);
  leftLid.position.copy(leftEye.position);
  leftLid.rotation.x = -0.58;
  headGroup.add(leftLid);

  const rightLid = new THREE.Mesh(upperLidGeo, lidMat);
  rightLid.position.copy(rightEye.position);
  rightLid.rotation.x = -0.58;
  headGroup.add(rightLid);

  const leftLowerLid = new THREE.Mesh(lowerLidGeo, lidMat);
  leftLowerLid.position.copy(leftEye.position);
  leftLowerLid.rotation.x = -0.22;
  headGroup.add(leftLowerLid);

  const rightLowerLid = new THREE.Mesh(lowerLidGeo, lidMat);
  rightLowerLid.position.copy(rightEye.position);
  rightLowerLid.rotation.x = -0.22;
  headGroup.add(rightLowerLid);

  for (const side of [-1, 1]) {
    const ear = new THREE.Mesh(earGeo, maskMaterial);
    ear.position.set(side * 0.328, 0.005, -0.02);
    ear.scale.set(0.03, 0.088, 0.055);
    ear.rotation.z = side * -0.12;
    ear.rotation.y = side * 0.22;
    headGroup.add(ear);
  }

  root.position.set(0, 0.16, -1.25);

  const update = (
    time: number,
    proximity: number,
    pointerX: number,
    pointerY: number,
    heatHex: string,
    liveFace?: Partial<FacePoseInput>,
    lensMode: MaterialLensMode = 'dermal',
  ) => {
    const targetZ = THREE.MathUtils.lerp(-1.25, -0.34, proximity);
    const targetY = 0.16 + Math.sin(time * 0.48) * 0.018 + pointerY * 0.04;
    const targetX = Math.sin(time * 0.33) * 0.025 + pointerX * 0.05;

    root.position.x += (targetX - root.position.x) * 0.12;
    root.position.y += (targetY - root.position.y) * 0.12;
    root.position.z += (targetZ - root.position.z) * 0.1;

    const targetYaw = liveFace?.yaw ?? Math.sin(time * 0.42) * 0.08 + pointerX * 0.18;
    const targetPitch = liveFace?.pitch ?? Math.cos(time * 0.35) * 0.04 - pointerY * 0.12;
    const targetRoll = liveFace?.roll ?? Math.sin(time * 0.28) * 0.03;

    headGroup.rotation.y += (targetYaw - headGroup.rotation.y) * 0.16;
    headGroup.rotation.x += (targetPitch - headGroup.rotation.x) * 0.16;
    headGroup.rotation.z += (targetRoll - headGroup.rotation.z) * 0.16;

    const visAlpha = THREE.MathUtils.smoothstep(proximity, 0.05, 0.72);
    root.visible = visAlpha > 0.01;
    faceLensUniform.value = lensMode === 'xray' ? 1 : lensMode === 'thermal' ? 2 : lensMode === 'hybrid' ? 3 : 0;

    const skinOpacityScale = lensMode === 'xray' ? 0.3 : lensMode === 'hybrid' ? 0.68 : 1.0;
    maskMaterial.opacity = visAlpha * skinOpacityScale;
    hairMat.opacity = visAlpha * (lensMode === 'xray' ? 0.25 : 1.0);
    eyeMat.opacity = visAlpha * (lensMode === 'xray' ? 0.35 : 1.0);
    lidMat.opacity = visAlpha * skinOpacityScale;
    skullMat.visible = root.visible && (lensMode === 'xray' || lensMode === 'hybrid');
    skullMat.opacity = visAlpha * (lensMode === 'xray' ? 0.92 : 0.42);

    if (maskMaterial.userData.shader) {
      maskMaterial.userData.shader.uniforms.uHeatColor.value.set(heatHex);
      maskMaterial.userData.shader.uniforms.uProximity.value = proximity;
    }

    if (root.visible) {
      const gx = liveFace?.gazeX ?? pointerX * 0.55;
      const gy = liveFace?.gazeY ?? pointerY * 0.45;
      leftEye.rotation.y = -Math.PI * 0.5 + gx * 0.22;
      rightEye.rotation.y = -Math.PI * 0.5 + gx * 0.22;
      leftEye.rotation.z = gy * 0.16;
      rightEye.rotation.z = gy * 0.16;

      const autoBlinkCycle = time % 4.1;
      const autoBlink = autoBlinkCycle < 0.14 ? Math.sin((autoBlinkCycle / 0.14) * Math.PI) : 0;
      const bL = liveFace?.blinkLeft ?? autoBlink;
      const bR = liveFace?.blinkRight ?? autoBlink;
      leftLid.rotation.x = THREE.MathUtils.lerp(-0.69, 0.34, bL);
      rightLid.rotation.x = THREE.MathUtils.lerp(-0.69, 0.34, bR);

      const jaw = liveFace?.jawOpen ?? Math.max(0, Math.sin(time * 1.45)) * 0.12 * proximity;
      const posAttr = headGeo.attributes.position as THREE.BufferAttribute;
      const arr = posAttr.array as Float32Array;
      for (let i = 0; i < mouthIndices.length; i++) {
        const idx = mouthIndices[i] * 3;
        arr[idx + 1] = basePositions[idx + 1] - jaw * 0.042;
        arr[idx + 2] = basePositions[idx + 2] - jaw * 0.014;
      }
      posAttr.needsUpdate = true;
    }
  };

  const getBreathWorldPos = (out: THREE.Vector3): THREE.Vector3 => {
    _mouthWorld.set(0, -0.14, 0.36).applyMatrix4(headGroup.matrixWorld);
    out.copy(_mouthWorld);
    return out;
  };

  const dispose = () => {
    for (let i = 0; i < disposables.length; i++) {
      disposables[i].dispose();
    }
  };

  return {
    root,
    headGroup,
    maskMesh,
    maskMaterial,
    update,
    getBreathWorldPos,
    dispose,
  };
}
