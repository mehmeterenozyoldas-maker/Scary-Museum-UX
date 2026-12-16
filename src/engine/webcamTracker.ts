import * as THREE from 'three';
import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
} from '@mediapipe/tasks-vision';
import {
  mapMediaPipeFaceToPose,
  mapMediaPipeHandToRigPose,
  TrackedFacePose,
  TrackedHandPose,
} from './landmarkMapping';

export interface HandBlobEstimate {
  active: boolean;
  centroidX: number; // -1..1
  centroidY: number; // -1..1
  spread: number; // 0..1
  pinch: number; // 0..1
  pose?: TrackedHandPose;
}

export interface WebcamTrackFrame {
  active: boolean;
  trackingEngine: 'mediapipe' | 'optical-flow';
  leftHand: HandBlobEstimate;
  rightHand: HandBlobEstimate;
  faceProximity: number; // 0..1 when user moves close to camera
  facePose?: TrackedFacePose;
  motionEnergy: number; // 0..1
}

const _qPrev = new THREE.Quaternion();
const _qNext = new THREE.Quaternion();

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothHandPose(
  prev: TrackedHandPose | null,
  next: TrackedHandPose,
  baseAlpha = 0.36,
): TrackedHandPose {
  if (!prev || prev.side !== next.side) return { ...next };

  // Reject single-frame landmark teleportation spikes & adapt smoothing to deliberate hand speed
  const wristJump = Math.hypot(
    next.wrist.x - prev.wrist.x,
    next.wrist.y - prev.wrist.y,
    next.wrist.z - prev.wrist.z,
  );
  const alpha =
    wristJump > 0.38
      ? 0.14
      : wristJump < 0.015
        ? Math.min(baseAlpha, 0.24)
        : Math.min(0.52, baseAlpha + wristJump * 0.65);

  _qPrev.set(prev.wristQuat.x, prev.wristQuat.y, prev.wristQuat.z, prev.wristQuat.w);
  _qNext.set(next.wristQuat.x, next.wristQuat.y, next.wristQuat.z, next.wristQuat.w);
  if (_qPrev.dot(_qNext) < 0) {
    _qNext.set(-_qNext.x, -_qNext.y, -_qNext.z, -_qNext.w);
  }
  _qPrev.slerp(_qNext, alpha * 0.9);

  const curls: [number, number, number, number, number] = [
    lerp(prev.curls[0], next.curls[0], alpha),
    lerp(prev.curls[1], next.curls[1], alpha),
    lerp(prev.curls[2], next.curls[2], alpha),
    lerp(prev.curls[3], next.curls[3], alpha),
    lerp(prev.curls[4], next.curls[4], alpha),
  ];
  const splays: [number, number, number, number, number] = [
    lerp(prev.splays[0], next.splays[0], alpha),
    lerp(prev.splays[1], next.splays[1], alpha),
    lerp(prev.splays[2], next.splays[2], alpha),
    lerp(prev.splays[3], next.splays[3], alpha),
    lerp(prev.splays[4], next.splays[4], alpha),
  ];
  const jointBends = prev.jointBends.map((jb, f) => [
    lerp(jb[0], next.jointBends[f][0], alpha),
    lerp(jb[1], next.jointBends[f][1], alpha),
    lerp(jb[2], next.jointBends[f][2], alpha),
  ]) as TrackedHandPose['jointBends'];

  return {
    active: true,
    side: next.side,
    wrist: {
      x: lerp(prev.wrist.x, next.wrist.x, alpha * 0.95),
      y: lerp(prev.wrist.y, next.wrist.y, alpha * 0.95),
      z: lerp(prev.wrist.z, next.wrist.z, alpha * 0.85),
    },
    wristRot: {
      x: lerp(prev.wristRot.x, next.wristRot.x, alpha * 0.85),
      y: lerp(prev.wristRot.y, next.wristRot.y, alpha * 0.85),
      z: lerp(prev.wristRot.z, next.wristRot.z, alpha * 0.85),
    },
    wristQuat: { x: _qPrev.x, y: _qPrev.y, z: _qPrev.z, w: _qPrev.w },
    curls,
    jointBends,
    thumbOpposition: lerp(prev.thumbOpposition, next.thumbOpposition, alpha),
    splays,
    pinchDistance: lerp(prev.pinchDistance, next.pinchDistance, alpha),
    spread: lerp(prev.spread, next.spread, alpha),
    pinch: lerp(prev.pinch, next.pinch, alpha),
  };
}

/**
 * Self-contained real-time webcam tracker powered by locally hosted MediaPipe Tasks Vision
 * (21-point dual-hand landmarking + 478-point face landmarking with blendshapes),
 * with automatic optical-flow + skin-region fallback if WASM/GPU initialization is unavailable.
 */
export class WebcamHandTracker {
  private video: HTMLVideoElement | null = null;
  private stream: MediaStream | null = null;
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private flowCanvas: HTMLCanvasElement;
  private flowCtx: CanvasRenderingContext2D;
  private prevLuma: Float32Array;

  private readonly detectW = 320;
  private readonly detectH = 240;
  private readonly flowW = 80;
  private readonly flowH = 60;

  private handLandmarker: HandLandmarker | null = null;
  private faceLandmarker: FaceLandmarker | null = null;
  private mediapipeInitPromise: Promise<void> | null = null;
  private mediapipeReady = false;
  private lastVideoTime = -1;
  private lastDetectTs = 0;

  private smoothLeftPose: TrackedHandPose | null = null;
  private smoothRightPose: TrackedHandPose | null = null;
  private smoothFacePose: TrackedFacePose | null = null;
  private singleHandSide: 'left' | 'right' | null = null;
  private singleSideFlipStreak = 0;
  private lastLeftSeenMs = 0;
  private lastRightSeenMs = 0;
  private lastFaceSeenMs = 0;

  private smoothL = { x: -0.45, y: -0.15, spread: 0.2, pinch: 0 };
  private smoothR = { x: 0.45, y: -0.15, spread: 0.2, pinch: 0 };
  private smoothFaceProx = 0;
  private smoothMotion = 0;
  private running = false;

  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.detectW;
    this.canvas.height = this.detectH;
    const context = this.canvas.getContext('2d');
    if (!context) {
      throw new Error('Could not initialize 2D context for webcam tracker');
    }
    this.ctx = context;

    this.flowCanvas = document.createElement('canvas');
    this.flowCanvas.width = this.flowW;
    this.flowCanvas.height = this.flowH;
    const fCtx = this.flowCanvas.getContext('2d', { willReadFrequently: true });
    if (!fCtx) {
      throw new Error('Could not initialize optical flow context');
    }
    this.flowCtx = fCtx;
    this.prevLuma = new Float32Array(this.flowW * this.flowH);
  }

  private async ensureMediaPipeLoaded(): Promise<void> {
    if (this.mediapipeReady) return;
    if (this.mediapipeInitPromise) return this.mediapipeInitPromise;

    this.mediapipeInitPromise = (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks('/mediapipe/wasm');

        const createHand = async (delegate: 'GPU' | 'CPU') =>
          HandLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/mediapipe/models/hand_landmarker.task',
              delegate,
            },
            runningMode: 'VIDEO',
            numHands: 2,
            minHandDetectionConfidence: 0.42,
            minHandPresenceConfidence: 0.42,
            minTrackingConfidence: 0.42,
          });

        const createFace = async (delegate: 'GPU' | 'CPU') =>
          FaceLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: '/mediapipe/models/face_landmarker.task',
              delegate,
            },
            runningMode: 'VIDEO',
            numFaces: 1,
            outputFaceBlendshapes: true,
            minFaceDetectionConfidence: 0.42,
            minFacePresenceConfidence: 0.42,
            minTrackingConfidence: 0.42,
          });

        try {
          this.handLandmarker = await createHand('GPU');
        } catch {
          this.handLandmarker = await createHand('CPU');
        }

        try {
          this.faceLandmarker = await createFace('GPU');
        } catch {
          this.faceLandmarker = await createFace('CPU');
        }

        this.mediapipeReady = Boolean(this.handLandmarker);
      } catch {
        // Fallback gracefully to optical-flow skin tracking
        this.mediapipeReady = false;
      }
    })();

    return this.mediapipeInitPromise;
  }

  async start(): Promise<void> {
    if (this.running) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Webcam API unavailable in this browser environment');
    }

    this.stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 640 },
        height: { ideal: 480 },
        facingMode: 'user',
      },
      audio: false,
    });

    const video = document.createElement('video');
    video.playsInline = true;
    video.muted = true;
    video.srcObject = this.stream;
    await video.play();

    this.video = video;
    this.running = true;

    // Warm up MediaPipe hand + face models in background
    void this.ensureMediaPipeLoaded();
  }

  stop(): void {
    this.running = false;
    this.smoothLeftPose = null;
    this.smoothRightPose = null;
    this.smoothFacePose = null;
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.video) {
      this.video.srcObject = null;
      this.video = null;
    }
  }

  isRunning(): boolean {
    return this.running;
  }

  sample(): WebcamTrackFrame {
    if (!this.running || !this.video || this.video.readyState < 2) {
      return {
        active: false,
        trackingEngine: this.mediapipeReady ? 'mediapipe' : 'optical-flow',
        leftHand: {
          active: false,
          centroidX: this.smoothL.x,
          centroidY: this.smoothL.y,
          spread: this.smoothL.spread,
          pinch: this.smoothL.pinch,
        },
        rightHand: {
          active: false,
          centroidX: this.smoothR.x,
          centroidY: this.smoothR.y,
          spread: this.smoothR.spread,
          pinch: this.smoothR.pinch,
        },
        faceProximity: 0,
        motionEnergy: 0,
      };
    }

    const nowMs = performance.now();
    const isNewFrame = this.video.currentTime !== this.lastVideoTime;
    if (isNewFrame) {
      this.lastVideoTime = this.video.currentTime;

      // Mirror horizontally onto offscreen canvas for natural mirror-glass alignment
      this.ctx.save();
      this.ctx.translate(this.detectW, 0);
      this.ctx.scale(-1, 1);
      this.ctx.drawImage(this.video, 0, 0, this.detectW, this.detectH);
      this.ctx.restore();

      // Optical flow motion energy
      this.flowCtx.drawImage(this.canvas, 0, 0, this.flowW, this.flowH);
      const img = this.flowCtx.getImageData(0, 0, this.flowW, this.flowH).data;
      let motionTotal = 0;
      for (let i = 0; i < this.flowW * this.flowH; i++) {
        const p = i * 4;
        const luma = (img[p] * 0.299 + img[p + 1] * 0.587 + img[p + 2] * 0.114) / 255;
        motionTotal += Math.abs(luma - this.prevLuma[i]);
        this.prevLuma[i] = luma;
      }
      const rawMotion = Math.min(1, motionTotal / (this.flowW * this.flowH * 0.08));
      this.smoothMotion += (rawMotion - this.smoothMotion) * 0.28;

      if (this.mediapipeReady && this.handLandmarker) {
        const ts = Math.max(this.lastDetectTs + 1, Math.round(nowMs));
        this.lastDetectTs = ts;

        const handResult = this.handLandmarker.detectForVideo(this.canvas, ts);
        const rawHands = handResult.landmarks ?? [];
        const worldHands = handResult.worldLandmarks ?? [];
        const handednessList = handResult.handedness ?? [];

        let detectedLeft: TrackedHandPose | null = null;
        let detectedRight: TrackedHandPose | null = null;

        if (rawHands.length === 1) {
          const lm = rawHands[0];
          const wl = worldHands[0];
          const hCat = handednessList[0]?.[0]?.categoryName;
          const hScore = handednessList[0]?.[0]?.score ?? 0;
          // Because the webcam canvas is horizontally mirrored, MediaPipe 'Left' corresponds to user's right hand on screen-right
          const candidateSide: 'left' | 'right' =
            hScore > 0.65 && (hCat === 'Left' || hCat === 'Right')
              ? hCat === 'Left'
                ? 'right'
                : 'left'
              : lm[0].x < 0.5
                ? 'left'
                : 'right';

          if (!this.singleHandSide || nowMs - Math.max(this.lastLeftSeenMs, this.lastRightSeenMs) > 650) {
            this.singleHandSide = candidateSide;
            this.singleSideFlipStreak = 0;
          } else if (candidateSide !== this.singleHandSide) {
            this.singleSideFlipStreak++;
            if (this.singleSideFlipStreak >= 5) {
              this.singleHandSide = candidateSide;
              this.singleSideFlipStreak = 0;
            }
          } else {
            this.singleSideFlipStreak = 0;
          }

          const side = this.singleHandSide;
          const mapped = mapMediaPipeHandToRigPose(lm, wl, side);
          if (side === 'left') detectedLeft = mapped;
          else detectedRight = mapped;
        } else if (rawHands.length >= 2) {
          this.singleHandSide = null;
          this.singleSideFlipStreak = 0;
          // Sort horizontally on mirrored canvas: leftmost -> leftRig, rightmost -> rightRig
          const pair = rawHands.map((lm, idx) => ({
            lm,
            wl: worldHands[idx],
            x: lm[0].x,
          }));
          pair.sort((a, b) => a.x - b.x);
          detectedLeft = mapMediaPipeHandToRigPose(pair[0].lm, pair[0].wl, 'left');
          detectedRight = mapMediaPipeHandToRigPose(pair[1].lm, pair[1].wl, 'right');
        }

        if (detectedLeft) {
          this.smoothLeftPose = smoothHandPose(this.smoothLeftPose, detectedLeft);
          this.lastLeftSeenMs = nowMs;
        }
        if (detectedRight) {
          this.smoothRightPose = smoothHandPose(this.smoothRightPose, detectedRight);
          this.lastRightSeenMs = nowMs;
        }

        if (this.faceLandmarker) {
          const faceResult = this.faceLandmarker.detectForVideo(this.canvas, ts);
          if (faceResult.faceLandmarks && faceResult.faceLandmarks.length > 0) {
            const blend = faceResult.faceBlendshapes?.[0]?.categories;
            const mappedFace = mapMediaPipeFaceToPose(faceResult.faceLandmarks[0], blend);
            if (mappedFace.active) {
              this.smoothFacePose = this.smoothFacePose
                ? {
                    active: true,
                    proximity: lerp(this.smoothFacePose.proximity, mappedFace.proximity, 0.25),
                    yaw: lerp(this.smoothFacePose.yaw, mappedFace.yaw, 0.3),
                    pitch: lerp(this.smoothFacePose.pitch, mappedFace.pitch, 0.3),
                    roll: lerp(this.smoothFacePose.roll, mappedFace.roll, 0.3),
                    blinkLeft: lerp(this.smoothFacePose.blinkLeft, mappedFace.blinkLeft, 0.6),
                    blinkRight: lerp(this.smoothFacePose.blinkRight, mappedFace.blinkRight, 0.6),
                    jawOpen: lerp(this.smoothFacePose.jawOpen, mappedFace.jawOpen, 0.45),
                    gazeX: lerp(this.smoothFacePose.gazeX, mappedFace.gazeX, 0.35),
                    gazeY: lerp(this.smoothFacePose.gazeY, mappedFace.gazeY, 0.35),
                  }
                : mappedFace;
              this.lastFaceSeenMs = nowMs;
              this.smoothFaceProx = this.smoothFacePose.proximity;
            }
          }
        }
      } else {
        this.runSkinBlobFallback(img);
      }
    }

    const leftAlive = Boolean(this.smoothLeftPose && nowMs - this.lastLeftSeenMs < 260);
    const rightAlive = Boolean(this.smoothRightPose && nowMs - this.lastRightSeenMs < 260);
    const faceAlive = Boolean(this.smoothFacePose && nowMs - this.lastFaceSeenMs < 350);

    if (this.mediapipeReady) {
      return {
        active: true,
        trackingEngine: 'mediapipe',
        leftHand: leftAlive && this.smoothLeftPose
          ? {
              active: true,
              centroidX: this.smoothLeftPose.wrist.x,
              centroidY: this.smoothLeftPose.wrist.y,
              spread: this.smoothLeftPose.spread,
              pinch: this.smoothLeftPose.pinch,
              pose: this.smoothLeftPose,
            }
          : {
              active: false,
              centroidX: this.smoothL.x,
              centroidY: this.smoothL.y,
              spread: this.smoothL.spread,
              pinch: this.smoothL.pinch,
            },
        rightHand: rightAlive && this.smoothRightPose
          ? {
              active: true,
              centroidX: this.smoothRightPose.wrist.x,
              centroidY: this.smoothRightPose.wrist.y,
              spread: this.smoothRightPose.spread,
              pinch: this.smoothRightPose.pinch,
              pose: this.smoothRightPose,
            }
          : {
              active: false,
              centroidX: this.smoothR.x,
              centroidY: this.smoothR.y,
              spread: this.smoothR.spread,
              pinch: this.smoothR.pinch,
            },
        faceProximity: faceAlive && this.smoothFacePose ? this.smoothFacePose.proximity : 0,
        facePose: faceAlive && this.smoothFacePose ? this.smoothFacePose : undefined,
        motionEnergy: this.smoothMotion,
      };
    }

    return {
      active: true,
      trackingEngine: 'optical-flow',
      leftHand: {
        active: nowMs - this.lastLeftSeenMs < 240,
        centroidX: this.smoothL.x,
        centroidY: this.smoothL.y,
        spread: this.smoothL.spread,
        pinch: this.smoothL.pinch,
      },
      rightHand: {
        active: nowMs - this.lastRightSeenMs < 240,
        centroidX: this.smoothR.x,
        centroidY: this.smoothR.y,
        spread: this.smoothR.spread,
        pinch: this.smoothR.pinch,
      },
      faceProximity: this.smoothFaceProx,
      motionEnergy: this.smoothMotion,
    };
  }

  private runSkinBlobFallback(img: Uint8ClampedArray): void {
    const halfW = this.flowW >> 1;
    let sumXL = 0, sumYL = 0, wL = 0, minXL = halfW, maxXL = 0, minYL = this.flowH, maxYL = 0;
    let sumXR = 0, sumYR = 0, wR = 0, minXR = this.flowW, maxXR = halfW, minYR = this.flowH, maxYR = 0;
    let centerFaceWeight = 0;
    const nowMs = performance.now();

    for (let y = 0; y < this.flowH; y++) {
      for (let x = 0; x < this.flowW; x++) {
        const p = (y * this.flowW + x) * 4;
        const r = img[p];
        const g = img[p + 1];
        const b = img[p + 2];
        const isSkin =
          r > 68 && g > 36 && b > 18 && r > g && r > b && Math.abs(r - g) > 10 && r - b > 16;
        if (!isSkin) continue;

        if (x > this.flowW * 0.28 && x < this.flowW * 0.72 && y < this.flowH * 0.62) {
          centerFaceWeight += 1;
        }
        if (x < halfW) {
          sumXL += x;
          sumYL += y;
          wL += 1;
          if (x < minXL) minXL = x;
          if (x > maxXL) maxXL = x;
          if (y < minYL) minYL = y;
          if (y > maxYL) maxYL = y;
        } else {
          sumXR += x;
          sumYR += y;
          wR += 1;
          if (x < minXR) minXR = x;
          if (x > maxXR) maxXR = x;
          if (y < minYR) minYR = y;
          if (y > maxYR) maxYR = y;
        }
      }
    }

    if (wL > 10) {
      this.lastLeftSeenMs = nowMs;
      const nx = (sumXL / wL / this.flowW) * 2 - 1;
      const ny = -((sumYL / wL / this.flowH) * 2 - 1);
      const span = (maxXL - minXL) / halfW + (maxYL - minYL) / this.flowH;
      const areaRatio = Math.min(1, wL / (halfW * this.flowH * 0.34));
      const spreadEst = Math.min(1, Math.max(0, span * 0.68 - areaRatio * 0.35));
      const pinchEst = Math.min(1, Math.max(0, 1 - spreadEst * 1.4));
      this.smoothL.x = lerp(this.smoothL.x, nx, 0.25);
      this.smoothL.y = lerp(this.smoothL.y, ny, 0.25);
      this.smoothL.spread = lerp(this.smoothL.spread, spreadEst, 0.16);
      this.smoothL.pinch = lerp(this.smoothL.pinch, pinchEst, 0.14);
    }
    if (wR > 10) {
      this.lastRightSeenMs = nowMs;
      const nx = (sumXR / wR / this.flowW) * 2 - 1;
      const ny = -((sumYR / wR / this.flowH) * 2 - 1);
      const span = (maxXR - minXR) / halfW + (maxYR - minYR) / this.flowH;
      const areaRatio = Math.min(1, wR / (halfW * this.flowH * 0.34));
      const spreadEst = Math.min(1, Math.max(0, span * 0.68 - areaRatio * 0.35));
      const pinchEst = Math.min(1, Math.max(0, 1 - spreadEst * 1.4));
      this.smoothR.x = lerp(this.smoothR.x, nx, 0.25);
      this.smoothR.y = lerp(this.smoothR.y, ny, 0.25);
      this.smoothR.spread = lerp(this.smoothR.spread, spreadEst, 0.16);
      this.smoothR.pinch = lerp(this.smoothR.pinch, pinchEst, 0.14);
    }

    const upperCenterArea = this.flowW * 0.44 * (this.flowH * 0.62);
    const rawFaceProx = Math.min(1, Math.max(0, (centerFaceWeight / upperCenterArea - 0.16) / 0.45));
    this.smoothFaceProx = lerp(this.smoothFaceProx, rawFaceProx, 0.14);
  }
}
