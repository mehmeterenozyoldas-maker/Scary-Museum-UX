import test from 'node:test';
import assert from 'node:assert/strict';
import { createChamberPropsState, MAX_CHAMBER_PROPS, stepChamberProps } from './chamberProps';
import { computeCinematicCameraTargets } from './gesture';
import { decodePatchHash, encodePatchHash, sanitizeParamsPatch } from './patchStorage';
import { DEFAULT_PARAMS, DEFAULT_WIRES } from './presets';
import { stepCueSequencer } from './sequencer';
import { SequencerCue } from './types';

test('encodePatchHash and decodePatchHash round-trip params, preset, and wires safely', () => {
  const customParams = {
    ...DEFAULT_PARAMS,
    lensMode: 'xray' as const,
    cameraAngle: 'oblique' as const,
    crystalGrowthRate: 0.88,
    propDensity: 0.55,
    audioEnabled: true, // Should never auto-unmute on URL load
  };
  const customWires = DEFAULT_WIRES.map((w, idx) =>
    idx === 0 ? { ...w, gain: 1.32, polarity: -1 as const, active: false } : w,
  );

  const hash = encodePatchHash(customParams, customWires, 'solar_eclipse');
  assert.ok(hash.startsWith('#patch='));

  const decoded = decodePatchHash(hash);
  assert.ok(decoded !== null);
  assert.equal(decoded!.presetId, 'solar_eclipse');
  assert.equal(decoded!.params.lensMode, 'xray');
  assert.equal(decoded!.params.cameraAngle, 'oblique');
  assert.equal(decoded!.params.crystalGrowthRate, 0.88);
  assert.equal(decoded!.params.propDensity, 0.55);
  assert.equal('audioEnabled' in decoded!.params, false);
  assert.equal(decoded!.wires![0].gain, 1.32);
  assert.equal(decoded!.wires![0].polarity, -1);
  assert.equal(decoded!.wires![0].active, false);

  assert.equal(decodePatchHash(''), null);
  assert.equal(decodePatchHash('#patch=not_valid_base64_json!!!'), null);
});

test('sanitizeParamsPatch clamps out-of-range numbers and rejects invalid enums', () => {
  const sanitized = sanitizeParamsPatch({
    crystalGrowthRate: 9.5,
    buoyancy: -4.2,
    lensMode: 'invalid-lens',
    cameraAngle: 'macro',
    heatTint: '#ff4f6d',
    frostTint: 'not-a-color',
  });
  assert.equal(sanitized.crystalGrowthRate, 1);
  assert.equal(sanitized.buoyancy, -1);
  assert.equal(sanitized.lensMode, undefined);
  assert.equal(sanitized.cameraAngle, 'macro');
  assert.equal(sanitized.heatTint, '#ff4f6d');
  assert.equal(sanitized.frostTint, undefined);
});

test('stepChamberProps reacts to fingertip hits, bounds props behind glassZ, and cradles on pinch', () => {
  const props = createChamberPropsState();
  assert.equal(props.length, MAX_CHAMBER_PROPS);

  // Place fingertip right next to prop[0] to trigger push impulse & flash
  const target = props[0];
  const tipHit = [{ x: target.x + 0.02, y: target.y, z: target.z + 0.02 }];
  const hitRes = stepChamberProps(
    props,
    tipHit,
    { press: 0.8, pinch: 0.1, fist: 0.05, spread: 0.05 },
    0.1,
    null,
    1.0,
    0.8,
    0.016,
    1.0,
    1000,
    0.16,
  );
  assert.equal(hitRes.activeCount, MAX_CHAMBER_PROPS);
  assert.ok(hitRes.impactIntensity > 0.2, `Expected impact > 0.2, got ${hitRes.impactIntensity}`);
  assert.ok(props[0].impactFlash > 0.2);

  // Simulate forward velocity toward glass plane -> must bounce and stay <= glassZ
  props[1].z = 0.25;
  props[1].vz = 1.2;
  stepChamberProps(
    props,
    [],
    { press: 0.2, pinch: 0.9, fist: 0, spread: 0 },
    0.2,
    { x: 0.65, y: 0.4, z: -0.2 },
    1.0,
    0.7,
    0.016,
    2.0,
    2000,
    0.16,
  );
  assert.ok(props[1].z <= 0.16 - props[1].radius, 'Prop must not cross frosted glass plane');
  assert.ok(props[1].vz < 0, 'Prop hitting glass front wall should bounce inward');
});

test('computeCinematicCameraTargets produces distinct bounded positions across all 4 camera angles', () => {
  const w = { press: 0.6, pinch: 0.1, fist: 0.1, spread: 0.2 };
  const front = computeCinematicCameraTargets(16 / 9, 0.3, w, 0, 0, 0.7, 0, 'front');
  const macro = computeCinematicCameraTargets(16 / 9, 0.3, w, 0, 0, 0.7, 0, 'macro');
  const oblique = computeCinematicCameraTargets(16 / 9, 0.3, w, 0, 0, 0.7, 0, 'oblique');
  const overhead = computeCinematicCameraTargets(16 / 9, 0.3, w, 0, 0, 0.7, 0, 'overhead');

  assert.ok(macro.posZ < front.posZ && macro.fov < front.fov);
  assert.ok(oblique.posX > front.posX + 0.5);
  assert.ok(overhead.posY > front.posY + 0.5);
});

test('stepCueSequencer handles hold, fade ramp, cue transition, and looping', () => {
  const cues: SequencerCue[] = [
    {
      id: 'c1',
      label: 'One',
      presetId: 'bioluminescent_frost',
      lensMode: 'dermal',
      cameraAngle: 'front',
      gesture: 'press',
      durationSec: 4,
      fadeSec: 1,
    },
    {
      id: 'c2',
      label: 'Two',
      presetId: 'blood_quartz',
      lensMode: 'thermal',
      cameraAngle: 'macro',
      gesture: 'spread',
      durationSec: 4,
      fadeSec: 1,
    },
  ];

  // Hold phase: 1.5s into 4s cue -> fadeProgress 0
  const hold = stepCueSequencer(cues, 0, 1.0, 0.5, true);
  assert.equal(hold.activeIndex, 0);
  assert.equal(hold.cueChanged, false);
  assert.equal(hold.fadeProgress, 0);

  // Fade phase: 3.5s into 4s cue (last 1s fade) -> fadeProgress 0.5
  const fade = stepCueSequencer(cues, 0, 3.0, 0.5, true);
  assert.equal(fade.activeIndex, 0);
  assert.equal(fade.nextIndex, 1);
  assert.ok(Math.abs(fade.fadeProgress - 0.5) < 1e-6);

  // Transition into cue 1
  const next = stepCueSequencer(cues, 0, 3.8, 0.5, true);
  assert.equal(next.activeIndex, 1);
  assert.equal(next.cueChanged, true);

  // Looping back from final cue to 0 vs stopping when loop=false
  const wrap = stepCueSequencer(cues, 1, 3.8, 0.5, true);
  assert.equal(wrap.activeIndex, 0);
  assert.equal(wrap.cueChanged, true);
  assert.equal(wrap.finished, false);

  const stop = stepCueSequencer(cues, 1, 3.8, 0.5, false);
  assert.equal(stop.activeIndex, 1);
  assert.equal(stop.finished, true);
});
