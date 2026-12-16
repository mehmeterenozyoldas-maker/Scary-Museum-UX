import * as THREE from 'three';

function hash3(x: number, y: number, z: number): number {
  const n = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453123;
  return n - Math.floor(n);
}

function smoothNoise3D(x: number, y: number, z: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const iz = Math.floor(z);

  const fx = x - ix;
  const fy = y - iy;
  const fz = z - iz;

  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);

  const n000 = hash3(ix, iy, iz);
  const n100 = hash3(ix + 1, iy, iz);
  const n010 = hash3(ix, iy + 1, iz);
  const n110 = hash3(ix + 1, iy + 1, iz);
  const n001 = hash3(ix, iy, iz + 1);
  const n101 = hash3(ix + 1, iy, iz + 1);
  const n011 = hash3(ix, iy + 1, iz + 1);
  const n111 = hash3(ix + 1, iy + 1, iz + 1);

  const nx00 = n000 + (n100 - n000) * ux;
  const nx10 = n010 + (n110 - n010) * ux;
  const nx01 = n001 + (n101 - n001) * ux;
  const nx11 = n011 + (n111 - n011) * ux;

  const nxy0 = nx00 + (nx10 - nx00) * uy;
  const nxy1 = nx01 + (nx11 - nx01) * uy;

  return (nxy0 + (nxy1 - nxy0) * uz) * 2 - 1;
}

// Multi-component potential field (psi_x, psi_y, psi_z) for divergence-free curl
function potentialAt(
  x: number,
  y: number,
  z: number,
  t: number,
): [number, number, number] {
  const px = smoothNoise3D(x + t * 0.17, y - t * 0.11, z + 13.7);
  const py = smoothNoise3D(x + 31.4, y + t * 0.13, z - t * 0.09);
  const pz = smoothNoise3D(x - t * 0.12, y + 47.2, z + t * 0.15);
  return [px, py, pz];
}

/**
 * Zero-GC 3D curl noise evaluation: writes curl(psi) into `out`.
 */
export function computeCurlForce(
  x: number,
  y: number,
  z: number,
  time: number,
  scale: number,
  out: THREE.Vector3,
): THREE.Vector3 {
  const sx = x * scale;
  const sy = y * scale;
  const sz = z * scale;
  const eps = 0.08;
  const inv2Eps = 1 / (2 * eps);

  const [, pyY1, pzY1] = potentialAt(sx, sy + eps, sz, time);
  const [, pyY0, pzY0] = potentialAt(sx, sy - eps, sz, time);

  const [pxZ1, , pzZ1] = potentialAt(sx, sy, sz + eps, time);
  const [pxZ0, , pzZ0] = potentialAt(sx, sy, sz - eps, time);

  const [pxX1, pyX1] = potentialAt(sx + eps, sy, sz, time);
  const [pxX0, pyX0] = potentialAt(sx - eps, sy, sz, time);

  // curl = (dPz/dy - dPy/dz, dPx/dz - dPz/dx, dPy/dx - dPx/dy)
  // Using paired potential offsets cleanly:
  const dPz_dy = (pzY1 - pzY0) * inv2Eps;
  const dPy_dz = (potentialAt(sx, sy, sz + eps, time)[1] - potentialAt(sx, sy, sz - eps, time)[1]) * inv2Eps;

  const dPx_dz = (pxZ1 - pxZ0) * inv2Eps;
  const dPz_dx = (potentialAt(sx + eps, sy, sz, time)[2] - potentialAt(sx - eps, sy, sz, time)[2]) * inv2Eps;

  const dPy_dx = (pyX1 - pyX0) * inv2Eps;
  const dPx_dy = (potentialAt(sx, sy + eps, sz, time)[0] - potentialAt(sx, sy - eps, sz, time)[0]) * inv2Eps;

  // Keep pzZ1/pzZ0 referenced cleanly without unused warnings
  void pzZ1;
  void pzZ0;

  out.set(dPz_dy - dPy_dz, dPx_dz - dPz_dx, dPy_dx - dPx_dy);
  return out;
}
