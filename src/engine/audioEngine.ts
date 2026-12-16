import { GestureWeights } from './types';

// Harmonic chord voicings (Hz) for Gesture-Driven Chord Morphing
const CHORD_VOICINGS = {
  // Open Palm (Press): ethereal Lydian suspended chord (C3, G3, D4, F#4, B4)
  press: [130.81, 196.0, 293.66, 369.99, 493.88],
  // Pinch (Focus): crystalline pure fifths & octave resonance (D3, A3, E4, A4, E5)
  pinch: [146.83, 220.0, 329.63, 440.0, 659.25],
  // Fist (Compress): deep subterranean minor cluster (A2, E3, G3, C4, Eb4)
  fist: [110.0, 164.81, 196.0, 261.63, 311.13],
  // Spread (Bloom): luminous major-9th shimmer (F3, C4, G4, A4, E5)
  spread: [174.61, 261.63, 392.0, 440.0, 659.25],
} as const;

const CHIME_SCALE_HZ = [523.25, 587.33, 659.25, 783.99, 987.77, 1174.66, 1318.51];

/**
 * Procedural Spatial Convolution Audio Engine (`audio1` CHOP).
 * Zero external audio assets: generates its own glass-chamber impulse response,
 * stereo-pans with hand position, morphs harmonic pad voicings by gesture state,
 * and triggers crystalline bell chimes on glass contact or pinch release.
 */
export class SpatialGlassAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private dryGain: GainNode | null = null;
  private wetGain: GainNode | null = null;
  private convolver: ConvolverNode | null = null;
  private panner: StereoPannerNode | null = null;
  private padFilter: BiquadFilterNode | null = null;
  private padGain: GainNode | null = null;
  private oscillators: OscillatorNode[] = [];
  private currentFreqs: number[] = [...CHORD_VOICINGS.press];
  private enabled = false;
  private lastFingerTriggerMs = [0, 0, 0, 0, 0];
  private chimeCount = 0;

  async setEnabled(next: boolean): Promise<void> {
    this.enabled = next;
    if (next) {
      await this.ensureInitialized();
      if (this.ctx && this.ctx.state === 'suspended') {
        await this.ctx.resume();
      }
      if (this.masterGain && this.ctx) {
        this.masterGain.gain.setTargetAtTime(0.55, this.ctx.currentTime, 0.12);
      }
    } else if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(0.0, this.ctx.currentTime, 0.1);
    }
  }

  private async ensureInitialized(): Promise<void> {
    if (this.ctx) return;
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;

    const ctx = new AudioCtx();
    this.ctx = ctx;

    const masterGain = ctx.createGain();
    masterGain.gain.value = 0;
    masterGain.connect(ctx.destination);
    this.masterGain = masterGain;

    const panner = ctx.createStereoPanner();
    panner.pan.value = 0;
    this.panner = panner;

    const dryGain = ctx.createGain();
    dryGain.gain.value = 0.45;
    panner.connect(dryGain);
    dryGain.connect(masterGain);
    this.dryGain = dryGain;

    // Procedural Glass-Chamber Convolution Reverb
    const convolver = ctx.createConvolver();
    convolver.buffer = this.createGlassChamberImpulse(ctx, 2.7, 2.9);
    this.convolver = convolver;

    const wetGain = ctx.createGain();
    wetGain.gain.value = 0.58;
    panner.connect(convolver);
    convolver.connect(wetGain);
    wetGain.connect(masterGain);
    this.wetGain = wetGain;

    // Warm harmonic pad bank
    const padFilter = ctx.createBiquadFilter();
    padFilter.type = 'lowpass';
    padFilter.frequency.value = 620;
    padFilter.Q.value = 1.4;
    padFilter.connect(panner);
    this.padFilter = padFilter;

    const padGain = ctx.createGain();
    padGain.gain.value = 0.14;
    padGain.connect(padFilter);
    this.padGain = padGain;

    for (let i = 0; i < 5; i++) {
      const osc = ctx.createOscillator();
      osc.type = i % 2 === 0 ? 'sine' : 'triangle';
      osc.frequency.value = this.currentFreqs[i];

      const voiceGain = ctx.createGain();
      voiceGain.gain.value = i === 0 ? 0.28 : 0.16;
      osc.connect(voiceGain);
      voiceGain.connect(padGain);
      osc.start();
      this.oscillators.push(osc);
    }
  }

  private createGlassChamberImpulse(
    ctx: AudioContext,
    durationSec: number,
    decay: number,
  ): AudioBuffer {
    const rate = ctx.sampleRate;
    const length = Math.floor(rate * durationSec);
    const impulse = ctx.createBuffer(2, length, rate);

    for (let ch = 0; ch < 2; ch++) {
      const data = impulse.getChannelData(ch);
      // Deterministic pseudo-random sheen for crisp crystalline chamber reflections
      let seed = ch === 0 ? 1337 : 7331;
      for (let i = 0; i < length; i++) {
        seed = (seed * 16807) % 2147483647;
        const white = (seed / 2147483647) * 2 - 1;
        const t = i / length;
        // Early glass-plate slap reflections in first 60ms + silky decay tail
        const earlyTap =
          i === Math.floor(rate * 0.014) ||
          i === Math.floor(rate * 0.029) ||
          i === Math.floor(rate * 0.047)
            ? 0.65
            : 0;
        const env = Math.pow(1 - t, decay) * (0.28 + 0.12 * Math.sin(t * 22));
        data[i] = white * env + earlyTap * (ch === 0 ? 0.5 : -0.5);
      }
    }
    return impulse;
  }

  update(
    handX: number,
    contactStrength: number,
    weights: GestureWeights,
    gainLevel: number,
    reverbMix: number,
  ): void {
    if (!this.enabled || !this.ctx || !this.masterGain || !this.panner) return;
    const now = this.ctx.currentTime;

    // 3D stereo panning tracking horizontal hand position across scanner bed
    const pan = Math.max(-0.88, Math.min(0.88, handX * 0.72));
    this.panner.pan.setTargetAtTime(pan, now, 0.06);

    this.masterGain.gain.setTargetAtTime(gainLevel * 0.72, now, 0.08);
    if (this.wetGain && this.dryGain) {
      this.wetGain.gain.setTargetAtTime(reverbMix * 0.85, now, 0.08);
      this.dryGain.gain.setTargetAtTime(1.0 - reverbMix * 0.45, now, 0.08);
    }

    // Gesture-driven chord morphing across 5 harmonic voices
    for (let i = 0; i < 5; i++) {
      const targetFreq =
        CHORD_VOICINGS.press[i] * weights.press +
        CHORD_VOICINGS.pinch[i] * weights.pinch +
        CHORD_VOICINGS.fist[i] * weights.fist +
        CHORD_VOICINGS.spread[i] * weights.spread;

      const safeTarget = targetFreq > 40 ? targetFreq : CHORD_VOICINGS.press[i];
      this.currentFreqs[i] += (safeTarget - this.currentFreqs[i]) * 0.12;
      this.oscillators[i]?.frequency.setTargetAtTime(this.currentFreqs[i], now, 0.09);
    }

    // Filter opens on Spread & Glass Contact, deepens on Fist
    if (this.padFilter && this.padGain) {
      const cutoff =
        280 +
        contactStrength * 640 +
        weights.spread * 920 +
        weights.pinch * 420 -
        weights.fist * 160;
      this.padFilter.frequency.setTargetAtTime(Math.max(160, cutoff), now, 0.08);
      this.padGain.gain.setTargetAtTime(0.08 + contactStrength * 0.14, now, 0.08);
    }
  }

  /**
   * Triggers a delicate crystalline glass bell chime on fingertip contact or pinch release.
   */
  triggerContactChime(fingerIndex: number, intensity = 0.7, panX = 0): void {
    const nowMs = performance.now();
    const slot = Math.max(0, Math.min(4, fingerIndex));
    if (nowMs - this.lastFingerTriggerMs[slot] < 240) return;
    this.lastFingerTriggerMs[slot] = nowMs;
    this.chimeCount++;

    if (!this.enabled || !this.ctx || !this.panner) return;
    const now = this.ctx.currentTime;

    const baseHz = CHIME_SCALE_HZ[(slot + this.chimeCount) % CHIME_SCALE_HZ.length];
    const osc = this.ctx.createOscillator();
    const overtone = this.ctx.createOscillator();
    const env = this.ctx.createGain();
    const localPan = this.ctx.createStereoPanner();

    osc.type = 'sine';
    osc.frequency.setValueAtTime(baseHz, now);

    overtone.type = 'sine';
    overtone.frequency.setValueAtTime(baseHz * 2.756, now); // glassy inharmonic partial

    const overtoneGain = this.ctx.createGain();
    overtoneGain.gain.setValueAtTime(0.22 * intensity, now);
    overtoneGain.gain.exponentialRampToValueAtTime(0.001, now + 0.45);

    localPan.pan.setValueAtTime(Math.max(-0.9, Math.min(0.9, panX * 0.7)), now);

    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(0.11 * intensity, now + 0.012);
    env.gain.exponentialRampToValueAtTime(0.0001, now + 1.45);

    osc.connect(env);
    overtone.connect(overtoneGain);
    overtoneGain.connect(env);
    env.connect(localPan);

    if (this.convolver && this.wetGain && this.dryGain) {
      localPan.connect(this.convolver);
      localPan.connect(this.dryGain);
    } else {
      localPan.connect(this.panner);
    }

    osc.start(now);
    overtone.start(now);
    osc.stop(now + 1.5);
    overtone.stop(now + 1.5);
  }

  private lastFractureMs = 0;

  /**
   * Triggers a crisp crystalline micro-fracture ping when heavy compression stresses the glass.
   */
  triggerStressFracture(intensity = 0.7, panX = 0): void {
    const nowMs = performance.now();
    if (nowMs - this.lastFractureMs < 650) return;
    this.lastFractureMs = nowMs;

    if (!this.enabled || !this.ctx || !this.panner) return;
    const now = this.ctx.currentTime;

    const oscA = this.ctx.createOscillator();
    const oscB = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    const pan = this.ctx.createStereoPanner();

    oscA.type = 'triangle';
    oscA.frequency.setValueAtTime(1480, now);
    oscA.frequency.exponentialRampToValueAtTime(320, now + 0.14);

    oscB.type = 'sine';
    oscB.frequency.setValueAtTime(2890, now);
    oscB.frequency.exponentialRampToValueAtTime(1120, now + 0.18);

    pan.pan.setValueAtTime(Math.max(-0.85, Math.min(0.85, panX * 0.7)), now);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(0.12 * intensity, now + 0.004);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.24);

    oscA.connect(gain);
    oscB.connect(gain);
    gain.connect(pan);
    if (this.convolver && this.dryGain) {
      pan.connect(this.convolver);
      pan.connect(this.dryGain);
    } else {
      pan.connect(this.panner);
    }

    oscA.start(now);
    oscB.start(now);
    oscA.stop(now + 0.25);
    oscB.stop(now + 0.25);
  }

  getChimeCount(): number {
    return this.chimeCount;
  }

  dispose(): void {
    this.oscillators.forEach((osc) => {
      try {
        osc.stop();
        osc.disconnect();
      } catch {
        // Ignore already stopped oscillators
      }
    });
    this.oscillators = [];
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }
}
