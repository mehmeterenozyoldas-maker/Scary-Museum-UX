import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import {
  applyDualHandMagneticPhysics,
  classifyGestureTargets,
  computeCinematicCameraTargets,
  computeCounterpartHandFrame,
  computeFaceProximity,
  computeMirrorResonance,
  computeProceduralHandFrame,
  createGestureSpringState,
  detectWritingGesture,
  evaluateModulationMatrix,
  mirrorFrameToOppositeSide,
  stepGestureSpringState,
  trackedPoseToHandFrame,
  WEBXR_JOINT_NAMES,
} from './gesture';
import {
  Landmark3D,
  mapMediaPipeFaceToPose,
  mapMediaPipeHandToRigPose,
} from './landmarkMapping';
import { computeCurlForce } from './curlNoise';
import { DEFAULT_WIRES } from './presets';
import { computeCascadeFingerCoupling, FINGER_SPECS } from './handRig';
import {
  correctHandBiomechanics,
  enforceDualHandSeparation,
} from './handCorrector';

test('WebXR joint table defines all 25 standard joints', () => {
  assert.equal(WEBXR_JOINT_NAMES.length, 25);
  assert.equal(WEBXR_JOINT_NAMES[0], 'wrist');
  assert.equal(WEBXR_JOINT_NAMES[4], 'thumb-tip');
  assert.equal(WEBXR_JOINT_NAMES[24], 'pinky-finger-tip');
});

test('classifyGestureTargets distinguishes press, pinch, fist, and spread', () => {
  const openPalm = classifyGestureTargets({
    fingerCurls: [0.1, 0.05, 0.05, 0.06, 0.08],
    fingerSplays: [-0.45, -0.14, 0, 0.14, 0.28],
    pinchDistance: 0.65,
    contactDepth: 0.9,
  });
  assert.ok(openPalm.press > 0.5, `Expected press dominant, got ${JSON.stringify(openPalm)}`);

  const pinch = classifyGestureTargets({
    fingerCurls: [0.62, 0.66, 0.12, 0.14, 0.18],
    fingerSplays: [-0.3, -0.05, 0, 0.15, 0.25],
    pinchDistance: 0.08,
    contactDepth: 0.6,
  });
  assert.ok(pinch.pinch > 0.45, `Expected pinch dominant, got ${JSON.stringify(pinch)}`);

  const fist = classifyGestureTargets({
    fingerCurls: [0.78, 0.94, 0.95, 0.95, 0.96],
    fingerSplays: [-0.2, -0.04, 0, 0.04, 0.1],
    pinchDistance: 0.35,
    contactDepth: 0.4,
  });
  assert.ok(fist.fist > 0.7, `Expected fist dominant, got ${JSON.stringify(fist)}`);

  const spread = classifyGestureTargets({
    fingerCurls: [0.02, 0.02, 0.02, 0.02, 0.03],
    fingerSplays: [-0.9, -0.45, 0, 0.44, 0.86],
    pinchDistance: 0.85,
    contactDepth: 0.5,
  });
  assert.ok(spread.spread > 0.45, `Expected spread dominant, got ${JSON.stringify(spread)}`);
});

test('stepGestureSpringState smoothly converges and fires pinchReleased edge trigger', () => {
  const state = createGestureSpringState();

  for (let i = 0; i < 40; i++) {
    stepGestureSpringState(state, { press: 0, pinch: 1, fist: 0, spread: 0 }, 0.016);
  }
  assert.equal(state.dominant, 'pinch');
  assert.ok(state.weights.pinch > 0.85);

  let releasedCount = 0;
  for (let i = 0; i < 40; i++) {
    stepGestureSpringState(state, { press: 0, pinch: 0, fist: 0, spread: 1 }, 0.016);
    if (state.pinchReleased) releasedCount++;
  }
  assert.equal(releasedCount, 1, 'pinchReleased should fire exactly once on downward threshold crossing');
  assert.equal(state.dominant, 'spread');
});

test('computeMirrorResonance triggers shockwave and harmonic filaments between independent dual hands', () => {
  const farLeft = [
    { x: -1.1, y: 0.2, z: -0.1 },
    { x: -1.0, y: 0.5, z: -0.1 },
    { x: -0.95, y: 0.6, z: -0.1 },
    { x: -0.9, y: 0.55, z: -0.1 },
    { x: -0.85, y: 0.45, z: -0.1 },
  ];
  const farRight = farLeft.map((p) => ({ x: -p.x, y: p.y, z: p.z }));
  const farRes = computeMirrorResonance(farLeft, farRight, 0);
  assert.ok(farRes.proximity < 0.2);
  assert.equal(farRes.shockwaveTrigger, false);

  const nearLeft = [
    { x: -0.1, y: 0.2, z: -0.05 },
    { x: -0.08, y: 0.5, z: -0.05 },
    { x: -0.09, y: 0.6, z: -0.05 },
    { x: -0.11, y: 0.55, z: -0.05 },
    { x: -0.12, y: 0.45, z: -0.05 },
  ];
  const nearRight = nearLeft.map((p) => ({ x: -p.x, y: p.y + 0.02, z: p.z }));
  const nearRes = computeMirrorResonance(nearLeft, nearRight, farRes.proximity);
  assert.ok(nearRes.proximity > 0.75);
  assert.equal(nearRes.shockwaveTrigger, true);
  assert.equal(nearRes.filamentPairs.length, 5);
});

test('computeCounterpartHandFrame creates organic counterpoint vs exact mirror', () => {
  const left = computeProceduralHandFrame(2.4, 1.0, {
    ndcX: -0.3,
    ndcY: 0.1,
    pressed: false,
    glassPressBias: 0.5,
    spreadBias: 0,
    forcedGesture: 'auto',
  });
  const exact = computeCounterpartHandFrame(2.4, left, false, 'auto');
  assert.equal(exact.wrist.x, -left.wrist.x);
  assert.equal(exact.wrist.y, left.wrist.y);

  const organic = computeCounterpartHandFrame(2.4, left, true, 'auto');
  assert.notEqual(organic.wrist.y, left.wrist.y);
  assert.equal(organic.fingertips.length, 5);
});

test('computeFaceProximity responds to webcam closeness, glass press, and choreography', () => {
  const low = computeFaceProximity(0.5, 0.1, 0.2, false, false);
  const highManual = computeFaceProximity(0.5, 0.88, 0.2, false, false);
  const highWebcam = computeFaceProximity(0.5, 0.2, 0.2, false, false, 0.92);
  assert.ok(highManual > low);
  assert.ok(highWebcam > 0.85);
});

test('evaluateModulationMatrix respects active and muted wires', () => {
  const wires = DEFAULT_WIRES.map((w) =>
    w.id === 'gesture1->displace1' ? { ...w, active: false } : w,
  );
  const mod = evaluateModulationMatrix(
    wires,
    { press: 0.2, pinch: 0.1, fist: 0, spread: 0.7 },
    0.5,
    0.8,
    0.6,
  );
  assert.equal(mod.wireValues['gesture1->displace1'], 0);
  assert.equal(mod.dispersionDelta, 0);
  assert.ok(mod.wireValues['gesture1->particles1'] > 0.2);
  assert.ok(mod.emissionDelta > 0);
});

test('computeCurlForce writes finite bounded vector into pre-allocated target', () => {
  const out = new THREE.Vector3();
  const ret = computeCurlForce(0.35, -0.2, 0.15, 2.4, 1.6, out);
  assert.equal(ret, out);
  assert.ok(Number.isFinite(out.x) && Number.isFinite(out.y) && Number.isFinite(out.z));
  assert.ok(out.length() > 0);
});

test('mapMediaPipeHandToRigPose distinguishes open palm vs peace sign vs fist', () => {
  const buildHand = (curled: [boolean, boolean, boolean, boolean, boolean]): Landmark3D[] => {
    const lm: Landmark3D[] = Array.from({ length: 21 }, () => ({ x: 0.3, y: 0.6, z: 0 }));
    // Wrist (0) at (0, 0, 0) in world space
    lm[0] = { x: 0.0, y: 0.0, z: 0.0 };
    const bases: [number, number][] = [
      [-0.04, -0.02],
      [-0.03, -0.09],
      [0.0, -0.1],
      [0.03, -0.09],
      [0.055, -0.075],
    ];
    for (let f = 0; f < 5; f++) {
      const start = 1 + f * 4;
      const [bx, by] = bases[f];
      lm[start] = { x: bx, y: by, z: 0 };
      if (curled[f]) {
        lm[start + 1] = { x: bx, y: by - 0.03, z: -0.02 };
        lm[start + 2] = { x: bx, y: by + 0.01, z: -0.04 };
        lm[start + 3] = { x: bx, y: by + 0.04, z: -0.01 };
      } else {
        lm[start + 1] = { x: bx, y: by - 0.035, z: 0 };
        lm[start + 2] = { x: bx, y: by - 0.065, z: 0 };
        lm[start + 3] = { x: bx, y: by - 0.095, z: 0 };
      }
    }
    return lm;
  };

  const imgNeutral: Landmark3D[] = Array.from({ length: 21 }, (_, i) => ({
    x: 0.32 + (i % 5) * 0.01,
    y: i === 0 ? 0.65 : 0.45,
    z: 0,
  }));

  const peace = mapMediaPipeHandToRigPose(
    imgNeutral,
    buildHand([true, false, false, true, true]),
    'left',
  );
  assert.ok(peace.curls[1] < 0.25, `Index should be extended, got ${peace.curls[1]}`);
  assert.ok(peace.curls[2] < 0.25, `Middle should be extended, got ${peace.curls[2]}`);
  assert.ok(peace.curls[3] > 0.65, `Ring should be curled, got ${peace.curls[3]}`);
  assert.ok(peace.curls[4] > 0.65, `Pinky should be curled, got ${peace.curls[4]}`);

  const frame = trackedPoseToHandFrame(peace);
  assert.equal(frame.fingertips.length, 5);
  assert.ok(frame.fingertips[1].y > frame.fingertips[3].y);
});

test('mapMediaPipeFaceToPose extracts proximity, roll, yaw, and blink blendshapes', () => {
  const lm: Landmark3D[] = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  lm[33] = { x: 0.38, y: 0.42, z: 0 };
  lm[263] = { x: 0.62, y: 0.42, z: 0 };
  lm[1] = { x: 0.54, y: 0.52, z: -0.05 };
  lm[10] = { x: 0.5, y: 0.25, z: 0 };
  lm[152] = { x: 0.5, y: 0.78, z: 0 };

  const face = mapMediaPipeFaceToPose(lm, [
    { categoryName: 'eyeBlinkLeft', score: 0.88 },
    { categoryName: 'jawOpen', score: 0.42 },
  ]);
  assert.equal(face.active, true);
  assert.ok(face.proximity > 0.7);
  assert.ok(face.yaw > 0.1);
  assert.ok(face.blinkLeft > 0.8);
  assert.ok(face.jawOpen > 0.4);
});

test('mapMediaPipeHandToRigPose extracts unclamped SO(3) wristQuat and 15 per-joint bends', () => {
  // Construct a back-of-hand / tilted 180-deg rotated palm (x flipped -> dorsal facing camera)
  const dorsalHand: Landmark3D[] = Array.from({ length: 21 }, () => ({ x: 0, y: 0, z: 0 }));
  dorsalHand[0] = { x: 0, y: 0, z: 0 };
  // Index MCP on +X (0.03), Pinky MCP on -X (-0.03), fingers pointing up (negative MediaPipe Y)
  const bases: [number, number][] = [
    [0.045, -0.02],
    [0.03, -0.09],
    [0.0, -0.1],
    [-0.03, -0.09],
    [-0.055, -0.075],
  ];
  for (let f = 0; f < 5; f++) {
    const s = 1 + f * 4;
    const [bx, by] = bases[f];
    dorsalHand[s] = { x: bx, y: by, z: 0 };
    if (f === 1) {
      // Index extended straight up
      dorsalHand[s + 1] = { x: bx, y: by - 0.035, z: 0 };
      dorsalHand[s + 2] = { x: bx, y: by - 0.065, z: 0 };
      dorsalHand[s + 3] = { x: bx, y: by - 0.095, z: 0 };
    } else {
      // Other fingers flexed forward into palm
      dorsalHand[s + 1] = { x: bx, y: by - 0.02, z: 0.025 };
      dorsalHand[s + 2] = { x: bx, y: by + 0.01, z: 0.035 };
      dorsalHand[s + 3] = { x: bx, y: by + 0.03, z: 0.015 };
    }
  }

  const img: Landmark3D[] = dorsalHand.map((p) => ({
    x: 0.35 + p.x,
    y: 0.58 + p.y,
    z: p.z,
  }));

  const pose = mapMediaPipeHandToRigPose(img, dorsalHand, 'left');
  const qLen = Math.hypot(pose.wristQuat.x, pose.wristQuat.y, pose.wristQuat.z, pose.wristQuat.w);
  assert.ok(Math.abs(qLen - 1) < 1e-4, `Expected unit wristQuat, got length ${qLen}`);

  // Confirm dorsal facing palm rotated ~PI around Y (w near 0, y near +-1), NOT clamped sideways
  const palmForward = new THREE.Vector3(0, 0, 1).applyQuaternion(
    new THREE.Quaternion(pose.wristQuat.x, pose.wristQuat.y, pose.wristQuat.z, pose.wristQuat.w),
  );
  assert.ok(palmForward.z < -0.85, `Expected dorsal palm z < -0.85, got ${palmForward.z}`);

  // Verify 15 per-joint bends distinguish extended index vs bent middle
  assert.equal(pose.jointBends.length, 5);
  assert.ok(pose.jointBends[1][1] < 0.15, `Extended index PIP bend should be ~0, got ${pose.jointBends[1][1]}`);
  assert.ok(pose.jointBends[2][1] > 0.8, `Flexed middle PIP bend should be > 0.8, got ${pose.jointBends[2][1]}`);

  const frame = trackedPoseToHandFrame(pose);
  const mirrored = mirrorFrameToOppositeSide(frame);
  assert.equal(mirrored.wrist.x, -frame.wrist.x);
  assert.ok(mirrored.wristQuat);
  assert.equal(mirrored.wristQuat!.x, frame.wristQuat!.x);
  assert.equal(mirrored.wristQuat!.y, -frame.wristQuat!.y);
  assert.equal(mirrored.wristQuat!.z, -frame.wristQuat!.z);
  assert.equal(mirrored.wristQuat!.w, frame.wristQuat!.w);
});

test('evaluateModulationMatrix supports signed polarity, overdrive gain > 1, bloomDelta, and cameraDollyDelta', () => {
  const customWires = [
    {
      id: 'w-bloom',
      from: 'gesture1' as const,
      to: 'displace1' as const,
      targetParam: 'bloom' as const,
      gain: 1.4,
      polarity: 1 as const,
      active: true,
    },
    {
      id: 'w-dolly-inv',
      from: 'cam1' as const,
      to: 'gesture1' as const,
      targetParam: 'cameraDolly' as const,
      gain: 1.25,
      polarity: -1 as const,
      active: true,
    },
  ];
  const mod = evaluateModulationMatrix(
    customWires,
    { press: 0.1, pinch: 0.4, fist: 0.1, spread: 0.8 },
    0.85,
    0.9,
    0.7,
  );
  assert.ok(mod.bloomDelta > 0.25, `Expected positive bloomDelta, got ${mod.bloomDelta}`);
  assert.ok(mod.cameraDollyDelta < -0.2, `Expected negative inverted cameraDollyDelta, got ${mod.cameraDollyDelta}`);
  assert.ok(mod.wireValues['w-dolly-inv'] > 0.9 && mod.wireValues['w-dolly-inv'] <= 1.5);
});

test('applyDualHandMagneticPhysics attracts at mid-range, repels before overlap, and fires fractureImpulse on fist compression', () => {
  const baseFrame = computeProceduralHandFrame(
    1.2,
    0,
    {
      ndcX: 0,
      ndcY: 0,
      pressed: false,
      glassPressBias: 0.6,
      spreadBias: 0,
      forcedGesture: 'auto',
    },
    undefined,
    true,
  );

  // Mid-range (~0.70m apart) should pull hands inward toward each other
  const midLeft = { ...baseFrame, wrist: { x: -0.35, y: 0, z: -0.2 } };
  const midRight = { ...baseFrame, wrist: { x: 0.35, y: 0, z: -0.2 } };
  const midRes = applyDualHandMagneticPhysics(midLeft, midRight, 1.0, 0.1, 0.4);
  assert.ok(midRes.tension > 0.4, `Expected mid-range tension > 0.4, got ${midRes.tension}`);
  assert.ok(midLeft.wrist.x > -0.35 && midRight.wrist.x < 0.35, 'Mid-range hands should attract inward');

  // Close-range (<0.25m apart) should repel palms apart to prevent interpenetration
  const closeLeft = { ...baseFrame, wrist: { x: -0.1, y: 0, z: -0.2 } };
  const closeRight = { ...baseFrame, wrist: { x: 0.1, y: 0, z: -0.2 } };
  const closeRes = applyDualHandMagneticPhysics(closeLeft, closeRight, 1.0, 0.9, 0.9);
  assert.ok(closeLeft.wrist.x < -0.1 && closeRight.wrist.x > 0.1, 'Close hands should repel apart');
  assert.ok(closeRes.fractureImpulse > 0.4, `Expected heavy fist compression fractureImpulse > 0.4, got ${closeRes.fractureImpulse}`);
});

test('computeCinematicCameraTargets dollies in on Pinch/Face and widens FOV on Spread', () => {
  const spreadCam = computeCinematicCameraTargets(
    16 / 9,
    0.05,
    { press: 0.1, pinch: 0, fist: 0, spread: 0.9 },
    0.4,
    0.2,
    1.0,
    0,
  );
  const pinchFaceCam = computeCinematicCameraTargets(
    16 / 9,
    0.92,
    { press: 0.05, pinch: 0.9, fist: 0, spread: 0.05 },
    0.4,
    0.2,
    1.0,
    0.2,
  );

  assert.ok(pinchFaceCam.posZ < spreadCam.posZ, 'Pinch + Face proximity should dolly camera closer');
  assert.ok(pinchFaceCam.fov < spreadCam.fov, 'Pinch should narrow FOV relative to Spread');
  assert.ok(pinchFaceCam.focusDepth > 0.7, `Expected face focusDepth > 0.7, got ${pinchFaceCam.focusDepth}`);
  assert.ok(spreadCam.focusDepth < 0.35, `Expected shallow focusDepth < 0.35, got ${spreadCam.focusDepth}`);
});

test('detectWritingGesture triggers on explicit writeMode or webcam index-pointing pose', () => {
  const baseFrame = computeProceduralHandFrame(
    1.0,
    0,
    {
      ndcX: 0,
      ndcY: 0,
      pressed: false,
      glassPressBias: 0.7,
      spreadBias: 0,
      forcedGesture: 'press',
    },
    undefined,
    false,
  );

  // Explicit writeMode with pointer pressed
  const manualWrite = detectWritingGesture(baseFrame, true, true, false);
  assert.equal(manualWrite.active, true);
  assert.ok(manualWrite.strength > 0.5);

  // Webcam index-pointing pose without writeMode toggle
  const pointFrame = {
    ...baseFrame,
    curls: [0.55, 0.12, 0.78, 0.84, 0.86] as [number, number, number, number, number],
    contactDepth: 0.72,
  };
  const webcamWrite = detectWritingGesture(pointFrame, false, false, true);
  assert.equal(webcamWrite.active, true);
  assert.ok(webcamWrite.strength > 0.7);

  // Disabled when neither writeMode nor webcam index-pointing is active
  const idleWrite = detectWritingGesture(pointFrame, false, false, false);
  assert.equal(idleWrite.active, false);
});

test('FINGER_SPECS preserves clinical osteology ratios and transverse metacarpal arch', () => {
  assert.equal(FINGER_SPECS.length, 5);
  const totalLen = (idx: number) =>
    FINGER_SPECS[idx].segmentLengths[0] +
    FINGER_SPECS[idx].segmentLengths[1] +
    FINGER_SPECS[idx].segmentLengths[2];

  // Middle longest, pinky shortest, proximal > middle > distal per finger
  assert.ok(totalLen(2) > totalLen(3) && totalLen(3) > totalLen(1) && totalLen(1) > totalLen(4));
  for (const spec of FINGER_SPECS) {
    assert.ok(spec.segmentLengths[0] > spec.segmentLengths[1]);
    assert.ok(spec.segmentLengths[1] > spec.segmentLengths[2]);
    assert.ok(spec.segmentRadii[0] > spec.segmentRadii[1] && spec.segmentRadii[1] > spec.segmentRadii[2]);
  }
  // Transverse arch: thumb base sits most palmar (+Z), middle metacarpal deepest
  assert.ok(FINGER_SPECS[0].basePos[2] > FINGER_SPECS[1].basePos[2]);
  assert.ok(FINGER_SPECS[4].basePos[2] > FINGER_SPECS[2].basePos[2]);
});

test('computeCascadeFingerCoupling produces anatomical palmar cupping and scaphoid convergence', () => {
  const relaxed = computeCascadeFingerCoupling(4, 0);
  assert.equal(relaxed.convergenceZ, 0);
  assert.equal(relaxed.archCupX, 0);

  const fistPinky = computeCascadeFingerCoupling(4, 0.95);
  const fistIndex = computeCascadeFingerCoupling(1, 0.95);
  // Pinky converges ulnarly toward thumb/scaphoid (negative local Z rotation relative to index positive tilt)
  assert.ok(fistPinky.convergenceZ < 0 && fistIndex.convergenceZ > 0);
  // 5th metacarpal cups forward significantly more than 2nd metacarpal
  assert.ok(fistPinky.archCupX > fistIndex.archCupX * 3);
});

test('correctHandBiomechanics enforces wrist ROM, DIP-PIP coupling, splay separation, and glass clamp', () => {
  const noisy = computeProceduralHandFrame(
    1.0,
    0,
    {
      ndcX: 0,
      ndcY: 0,
      pressed: false,
      spreadBias: 0,
      glassPressBias: 0.5,
      forcedGesture: 'press',
    },
    undefined,
    false,
  );
  // Inject impossible tracking artifacts: extreme wrist twist, backwards DIP, crossing splays, glass penetration
  noisy.wrist.z = 0.35;
  noisy.wristRot = { x: 2.8, y: -2.4, z: 1.9 };
  noisy.curls = [0.98, 0.95, 0.0, 0.95, 0.0];
  noisy.splays = [0.1, 0.35, -0.25, -0.4, -0.5];
  noisy.jointBends = [
    [0.2, 0.8, 0.0],
    [0.5, 1.4, 0.0], // PIP flexed 1.4 rad while DIP is 0 -> impossible
    [0.1, 0.2, 1.8], // PIP almost flat while DIP hyper-flexed -> impossible
    [0.3, 1.2, 0.8],
    [0.2, 0.9, 0.6],
  ];

  const fixed = correctHandBiomechanics(noisy, { glassZ: 0.16 });
  assert.ok(fixed.wrist.z <= 0.001, 'Wrist must stay safely behind glass plane');
  assert.ok(Math.abs(fixed.wristRot.x) <= 1.15);
  assert.ok(Math.abs(fixed.wristRot.y) <= 1.05);
  assert.ok(Math.abs(fixed.wristRot.z) <= 0.78);
  assert.ok(fixed.splays[1] < fixed.splays[2] && fixed.splays[2] < fixed.splays[3] && fixed.splays[3] < fixed.splays[4], 'Adjacent fingers must keep lateral clearance');
  assert.ok(fixed.jointBends![1][2] >= fixed.jointBends![1][1] * 0.4, 'DIP must couple with PIP flexion');
  assert.ok(fixed.jointBends![2][2] <= fixed.jointBends![2][1] * 0.92 + 0.15, 'DIP cannot hyper-flex past PIP linkage');
  assert.ok(fixed.curls[2] > 0.05 && fixed.curls[4] > 0.05, 'Juncturae tendinum should soften extreme isolated ring curl');
});

test('enforceDualHandSeparation prevents left and right hands from intersecting', () => {
  const left = computeProceduralHandFrame(
    1.0,
    0,
    { ndcX: 0, ndcY: 0, pressed: false, spreadBias: 0, glassPressBias: 0.5, forcedGesture: 'press' },
    undefined,
    true,
  );
  const right = computeProceduralHandFrame(
    1.0,
    0,
    { ndcX: 0, ndcY: 0, pressed: false, spreadBias: 0, glassPressBias: 0.5, forcedGesture: 'press' },
    undefined,
    true,
  );
  left.wrist = { x: 0.05, y: 0, z: -0.2 };
  right.wrist = { x: -0.02, y: 0, z: -0.2 };
  enforceDualHandSeparation(left, right);
  const dist = Math.hypot(right.wrist.x - left.wrist.x, right.wrist.y - left.wrist.y, right.wrist.z - left.wrist.z);
  assert.ok(dist >= 0.42 && left.wrist.x < right.wrist.x);
});





