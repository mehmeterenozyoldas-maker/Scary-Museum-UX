import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  applyPoseToHandRig,
  createArticulatedHandRig,
  disposeHandRig,
  HandRigInstance,
  readRigFingertipsWorld,
  setHandRigLensMode,
} from './handRig';
import { AbstractFaceRig, createAbstractFaceRig } from './faceRig';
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
  GestureSpringState,
  mirrorFrameToOppositeSide,
  ProceduralHandFrame,
  stepGestureSpringState,
  trackedPoseToHandFrame,
} from './gesture';
import {
  correctHandBiomechanics,
  enforceDualHandSeparation,
} from './handCorrector';
import { computeCurlForce } from './curlNoise';
import {
  BLOOM_BLUR_FRAGMENT_SHADER,
  BLOOM_THRESHOLD_FRAGMENT_SHADER,
  FEEDBACK_FRAGMENT_SHADER,
  FROSTED_GLASS_FRAGMENT_SHADER,
  FULLSCREEN_VERTEX_SHADER,
} from './shaders';
import { SpatialGlassAudioEngine } from './audioEngine';
import { WebcamHandTracker } from './webcamTracker';
import {
  ChamberPropBody,
  createChamberPropsState,
  MAX_CHAMBER_PROPS,
  stepChamberProps,
} from './chamberProps';
import {
  InputSourceMode,
  InstallationParams,
  JointPose3D,
  LiveTelemetry,
  MaterialLensMode,
  WireConnection,
} from './types';

function lensModeToUniform(mode: MaterialLensMode): number {
  switch (mode) {
    case 'xray':
      return 1;
    case 'thermal':
      return 2;
    case 'hybrid':
      return 3;
    default:
      return 0;
  }
}

const MAX_PARTICLES = 3000;
const MINI_RES = 48;
const FILAMENT_SEGMENTS_PER_PAIR = 16;
const TOTAL_FILAMENT_VERTS = 5 * FILAMENT_SEGMENTS_PER_PAIR * 2;
const CAUSTIC_RIBBON_COUNT = 5;

// Pre-allocated zero-GC scratch helpers
const _curlVec = new THREE.Vector3();
const _projVec = new THREE.Vector3();
const _breathVec = new THREE.Vector3();
const _dummy = new THREE.Object3D();
const _colorA = new THREE.Color();
const _colorB = new THREE.Color();
const _colorMix = new THREE.Color();
const _heatColor = new THREE.Color();
const _frostColor = new THREE.Color();
const _bgColor = new THREE.Color();
const _handColor = new THREE.Color();

function detectSoftwareWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) ?? '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

interface ParticleSlot {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  life: number;
  maxLife: number;
  size: number;
  colorMix: number;
}

interface ShockwaveSlot {
  x: number;
  y: number;
  radius: number;
  strength: number;
}

export interface EngineCallbacks {
  onTelemetry: (telemetry: LiveTelemetry) => void;
  onContextLost: (lost: boolean) => void;
  onRecordingChange: (recording: boolean) => void;
}

export class FrostedGlassEngine {
  private mountEl: HTMLElement;
  private miniCanvas: HTMLCanvasElement | null = null;
  private callbacks: EngineCallbacks;

  private isSoftwareGl: boolean;
  private prefersReducedMotion: boolean;
  private fbRes: number;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private orthoCam: THREE.OrthographicCamera;
  private keyLight!: THREE.DirectionalLight;
  private rimLightLeft!: THREE.DirectionalLight;
  private rimLightRight!: THREE.DirectionalLight;

  // Render targets
  private sceneRT: THREE.WebGLRenderTarget;
  private fbA: THREE.WebGLRenderTarget;
  private fbB: THREE.WebGLRenderTarget;
  private bloomRT_A: THREE.WebGLRenderTarget;
  private bloomRT_B: THREE.WebGLRenderTarget;
  private fbPing = 0;
  private miniRT: THREE.WebGLRenderTarget;
  private miniPixels = new Uint8Array(MINI_RES * MINI_RES * 4);
  private miniImageData: ImageData | null = null;

  // Screen, Bloom & Feedback passes
  private quadGeo: THREE.PlaneGeometry;
  private fbScene: THREE.Scene;
  private fbMaterial: THREE.ShaderMaterial;
  private bloomThresholdScene: THREE.Scene;
  private bloomThresholdMat: THREE.ShaderMaterial;
  private bloomBlurScene: THREE.Scene;
  private bloomBlurMat: THREE.ShaderMaterial;
  private compositeScene: THREE.Scene;
  private compositeMaterial: THREE.ShaderMaterial;
  private miniBlitScene: THREE.Scene;
  private miniBlitMat: THREE.MeshBasicMaterial;

  // Sub-glass actors, face veil & particles
  private leftRig: HandRigInstance;
  private rightRig: HandRigInstance;
  private faceRig: AbstractFaceRig;
  private particlesMesh: THREE.InstancedMesh;
  private particleSlots: ParticleSlot[] = [];
  private filamentGeometry: THREE.BufferGeometry;
  private filamentLine: THREE.LineSegments;
  private filamentPositions: Float32Array;
  private sparkNodes: THREE.InstancedMesh;
  private causticRibbons: THREE.Mesh[] = [];
  private causticRibbonMats: THREE.MeshBasicMaterial[] = [];
  private chamberGrid: THREE.LineSegments;
  private backGlowPlane: THREE.Mesh;
  private propBodies: ChamberPropBody[] = createChamberPropsState();
  private propMeshes: THREE.Mesh[] = [];
  private propMaterials: THREE.MeshPhysicalMaterial[] = [];
  private propGeometries: THREE.BufferGeometry[] = [];
  private allTipsForProps: JointPose3D[] = Array.from({ length: 10 }, () => ({ x: 0, y: 0, z: -9 }));
  private pinchCenterScratch: JointPose3D = { x: 0, y: 0, z: 0 };
  private lastPropChimeMs = 0;

  // Audio & Webcam
  private audio = new SpatialGlassAudioEngine();
  private webcam = new WebcamHandTracker();

  // Mutable state
  private params: InstallationParams;
  private wires: WireConnection[];
  private inputMode: InputSourceMode = 'pointer';
  private pointerX = 0;
  private pointerY = 0;
  private pointerDown = false;
  private glassPressBias = 0.55;
  private spreadBias = 0.0;
  private lastInteractionMs = performance.now();

  private gestureState: GestureSpringState = createGestureSpringState();
  private leftTipsWorld: THREE.Vector3[] = Array.from({ length: 5 }, () => new THREE.Vector3());
  private rightTipsWorld: THREE.Vector3[] = Array.from({ length: 5 }, () => new THREE.Vector3());
  private prevLeftTipsWorld: THREE.Vector3[] = Array.from({ length: 5 }, () => new THREE.Vector3());
  private prevContactFlags = [false, false, false, false, false];
  private prevMirrorProximity = 0;
  private smoothFaceProximity = 0;
  private smoothFocusDepth = 0.25;
  private camLookX = 0;
  private camLookY = 0.1;
  private prevWriteUv = new THREE.Vector2(0.5, 0.5);
  private curWriteUv = new THREE.Vector2(0.5, 0.5);
  private hasPrevWriteUv = false;
  private fractureEnergy = 0;
  private fractureUv = new THREE.Vector2(0.5, 0.5);
  private lastFractureTriggerMs = 0;
  private shockwaves: ShockwaveSlot[] = [
    { x: 0.5, y: 0.5, radius: 0, strength: 0 },
    { x: 0.5, y: 0.5, radius: 0, strength: 0 },
    { x: 0.5, y: 0.5, radius: 0, strength: 0 },
  ];
  private nextShockwaveSlot = 0;
  private particleCursor = 0;

  // Timing & lifecycle
  private frameId = 0;
  private disposed = false;
  private contextLost = false;
  private simTime = 0;
  private lastFrameMs = performance.now();
  private lastTelemetryMs = 0;
  private lastMiniUpdateMs = 0;
  private fpsAccum = 0;
  private fpsFrames = 0;
  private currentFps = 60;
  private webcamError: string | null = null;
  private envRT: THREE.WebGLRenderTarget | null = null;

  // Recording
  private mediaRecorder: MediaRecorder | null = null;
  private recordedChunks: Blob[] = [];

  constructor(
    mountEl: HTMLElement,
    initialParams: InstallationParams,
    initialWires: WireConnection[],
    callbacks: EngineCallbacks,
  ) {
    this.mountEl = mountEl;
    this.params = { ...initialParams };
    this.wires = initialWires.map((w) => ({ ...w }));
    this.callbacks = callbacks;

    this.isSoftwareGl = detectSoftwareWebGL();
    this.prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    this.fbRes = this.isSoftwareGl ? 256 : 512;

    const width = Math.max(320, mountEl.clientWidth || window.innerWidth);
    const height = Math.max(240, mountEl.clientHeight || window.innerHeight);

    this.renderer = new THREE.WebGLRenderer({
      antialias: !this.isSoftwareGl,
      powerPreference: 'high-performance',
      alpha: false,
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    this.renderer.setPixelRatio(
      this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2),
    );
    this.renderer.setSize(width, height);
    this.renderer.shadowMap.enabled = !this.isSoftwareGl;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const canvas = this.renderer.domElement;
    canvas.style.display = 'block';
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    canvas.setAttribute('data-testid', 'frosted-glass-canvas');
    this.mountEl.appendChild(canvas);

    this.scene = new THREE.Scene();
    _bgColor.set(this.params.bgTint);
    this.scene.background = _bgColor.clone();
    this.scene.fog = new THREE.FogExp2(_bgColor.getHex(), 0.22);

    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 30);
    const initAspect = width / height;
    const initPortraitBoost = initAspect < 1 ? 1 / Math.max(0.55, initAspect) : 1;
    this.camera.position.set(0, 0.12, 2.65 * Math.min(1.65, initPortraitBoost));
    this.camera.lookAt(0, 0.1, 0);

    this.orthoCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    // Mandatory studio environment map via RoomEnvironment
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const roomEnv = new RoomEnvironment();
    this.envRT = pmrem.fromScene(roomEnv, 0.04);
    this.scene.environment = this.envRT.texture;
    roomEnv.dispose();
    pmrem.dispose();

    // Reactive 3-point + dual-rim sculptural lighting rig for anatomical relief
    const hemi = new THREE.HemisphereLight('#9fb4e4', '#16111e', 0.52);
    this.scene.add(hemi);

    this.keyLight = new THREE.DirectionalLight('#ffebd8', 1.24);
    this.keyLight.position.set(2.7, 2.9, 1.35);
    this.keyLight.castShadow = !this.isSoftwareGl;
    this.keyLight.shadow.mapSize.set(1024, 1024);
    this.keyLight.shadow.camera.near = 0.5;
    this.keyLight.shadow.camera.far = 8;
    this.keyLight.shadow.camera.left = -2.2;
    this.keyLight.shadow.camera.right = 2.2;
    this.keyLight.shadow.camera.top = 2.2;
    this.keyLight.shadow.camera.bottom = -2.2;
    this.keyLight.shadow.bias = -0.0005;
    this.keyLight.shadow.normalBias = 0.015;
    this.scene.add(this.keyLight);

    this.rimLightLeft = new THREE.DirectionalLight('#b4a8cf', 0.96);
    this.rimLightLeft.position.set(-2.2, 1.2, -1.6);
    this.scene.add(this.rimLightLeft);

    this.rimLightRight = new THREE.DirectionalLight('#8ad0eb', 0.58);
    this.rimLightRight.position.set(2.1, 0.9, -1.7);
    this.scene.add(this.rimLightRight);

    this.backGlowPlane = this.createBackdropGlow();
    this.scene.add(this.backGlowPlane);

    this.chamberGrid = this.createChamberGrid();
    this.scene.add(this.chamberGrid);

    this.createCausticRibbons();

    // Sculpted 25-bone WebXR Left + Right Hand Rigs (always two hands by default)
    const maxAniso = this.renderer.capabilities.getMaxAnisotropy();
    this.leftRig = createArticulatedHandRig('left', maxAniso);
    this.rightRig = createArticulatedHandRig('right', maxAniso);
    this.rightRig.root.visible = this.params.mirrorHand;
    this.scene.add(this.leftRig.root);
    this.scene.add(this.rightRig.root);

    // Realistic Sculpted 3D Human Face Bust (with eyes, eyelids, nose, lips & SSS)
    this.faceRig = createAbstractFaceRig(maxAniso);
    this.scene.add(this.faceRig.root);

    // Sub-glass caustic particle field (`particles1` SOP)
    this.particlesMesh = this.createParticleField();
    this.scene.add(this.particlesMesh);

    // Tactile floating optical glass props (spheres, crystal prisms, shards)
    this.createChamberProps();

    // Dual-hand opposing fingertip harmonic filaments + midpoint spark crystals
    this.filamentPositions = new Float32Array(TOTAL_FILAMENT_VERTS * 3);
    this.filamentGeometry = new THREE.BufferGeometry();
    this.filamentGeometry.setAttribute(
      'position',
      new THREE.BufferAttribute(this.filamentPositions, 3),
    );
    const filamentMat = new THREE.LineBasicMaterial({
      color: '#d4c9f2',
      transparent: true,
      opacity: 0.8,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.filamentLine = new THREE.LineSegments(this.filamentGeometry, filamentMat);
    this.filamentLine.frustumCulled = false;
    this.filamentLine.visible = false;
    this.scene.add(this.filamentLine);

    const sparkGeo = new THREE.OctahedronGeometry(0.022, 0);
    const sparkMat = new THREE.MeshBasicMaterial({
      color: '#e5dcff',
      transparent: true,
      opacity: 0.9,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.sparkNodes = new THREE.InstancedMesh(sparkGeo, sparkMat, 5);
    this.sparkNodes.frustumCulled = false;
    this.sparkNodes.visible = false;
    this.scene.add(this.sparkNodes);

    // Render targets
    const dpr = this.renderer.getPixelRatio();
    this.sceneRT = new THREE.WebGLRenderTarget(
      Math.max(1, Math.floor(width * dpr)),
      Math.max(1, Math.floor(height * dpr)),
      {
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        format: THREE.RGBAFormat,
        type: THREE.UnsignedByteType,
      },
    );

    const fbOpts: THREE.RenderTargetOptions = {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      depthBuffer: false,
      stencilBuffer: false,
    };
    this.fbA = new THREE.WebGLRenderTarget(this.fbRes, this.fbRes, fbOpts);
    this.fbB = new THREE.WebGLRenderTarget(this.fbRes, this.fbRes, fbOpts);
    this.miniRT = new THREE.WebGLRenderTarget(MINI_RES, MINI_RES, fbOpts);

    const bloomW = Math.max(128, Math.floor((width * dpr) / 2));
    const bloomH = Math.max(128, Math.floor((height * dpr) / 2));
    this.bloomRT_A = new THREE.WebGLRenderTarget(bloomW, bloomH, fbOpts);
    this.bloomRT_B = new THREE.WebGLRenderTarget(bloomW, bloomH, fbOpts);

    // Fullscreen quad & shader materials
    this.quadGeo = new THREE.PlaneGeometry(2, 2);

    const tipUniforms = Array.from({ length: 10 }, () => new THREE.Vector4(0.5, 0.5, 0, 0));
    const swUniforms = Array.from({ length: 3 }, () => new THREE.Vector4(0.5, 0.5, 0, 0));

    this.fbMaterial = new THREE.ShaderMaterial({
      uniforms: {
        uPrevTex: { value: this.fbA.texture },
        uTexelSize: { value: new THREE.Vector2(1 / this.fbRes, 1 / this.fbRes) },
        uPersistence: { value: this.params.trailPersistence },
        uDiffusion: { value: this.params.diffusionSpread },
        uEvaporation: { value: this.params.evaporationRate },
        uDropletIntensity: { value: this.params.dropletIntensity },
        uDt: { value: 0.016 },
        uTime: { value: 0 },
        uAspect: { value: width / height },
        uFingertips: { value: tipUniforms },
        uPalm: { value: new THREE.Vector4(0.5, 0.5, 0, 0) },
        uFaceBreath: { value: new THREE.Vector4(0.5, 0.5, 0, 0) },
        uShockwaves: { value: swUniforms },
        uWriteA: { value: new THREE.Vector2(0.5, 0.5) },
        uWriteB: { value: new THREE.Vector2(0.5, 0.5) },
        uWriteActive: { value: 0 },
        uFracture: { value: new THREE.Vector3(0.5, 0.5, 0) },
        uCrystalGrowth: { value: this.params.crystalGrowthRate },
      },
      vertexShader: FULLSCREEN_VERTEX_SHADER,
      fragmentShader: FEEDBACK_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
    });
    this.fbScene = new THREE.Scene();
    this.fbScene.add(new THREE.Mesh(this.quadGeo, this.fbMaterial));

    this.bloomThresholdMat = new THREE.ShaderMaterial({
      uniforms: {
        uSceneTex: { value: this.sceneRT.texture },
        uFeedbackTex: { value: this.fbB.texture },
        uHeatTint: { value: new THREE.Color(this.params.heatTint) },
        uThreshold: { value: 0.68 },
      },
      vertexShader: FULLSCREEN_VERTEX_SHADER,
      fragmentShader: BLOOM_THRESHOLD_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
    });
    this.bloomThresholdScene = new THREE.Scene();
    this.bloomThresholdScene.add(new THREE.Mesh(this.quadGeo, this.bloomThresholdMat));

    this.bloomBlurMat = new THREE.ShaderMaterial({
      uniforms: {
        uSourceTex: { value: this.bloomRT_A.texture },
        uDirection: { value: new THREE.Vector2(1 / bloomW, 0) },
      },
      vertexShader: FULLSCREEN_VERTEX_SHADER,
      fragmentShader: BLOOM_BLUR_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
    });
    this.bloomBlurScene = new THREE.Scene();
    this.bloomBlurScene.add(new THREE.Mesh(this.quadGeo, this.bloomBlurMat));

    this.compositeMaterial = new THREE.ShaderMaterial({
      uniforms: {
        uSceneTex: { value: this.sceneRT.texture },
        uFeedbackTex: { value: this.fbB.texture },
        uBloomTex: { value: this.bloomRT_A.texture },
        uResolution: { value: new THREE.Vector2(width * dpr, height * dpr) },
        uTime: { value: 0 },
        uFrostDensity: { value: this.params.frostDensity },
        uRefraction: { value: this.params.refractionStrength },
        uDispersion: { value: this.params.chromaticDispersion },
        uIridescence: { value: this.params.iridescenceStrength },
        uBloomStrength: { value: this.params.bloomStrength },
        uDofStrength: { value: this.params.dofStrength },
        uFocusDepth: { value: 0.25 },
        uFrostTint: { value: new THREE.Color(this.params.frostTint) },
        uHeatTint: { value: new THREE.Color(this.params.heatTint) },
        uPalm: { value: new THREE.Vector4(0.5, 0.5, 0, 0) },
        uPressWeight: { value: 0.7 },
        uPinchWeight: { value: 0.05 },
        uFistWeight: { value: 0.05 },
        uSpreadWeight: { value: 0.2 },
        uCrystalGrowth: { value: this.params.crystalGrowthRate },
        uLensMode: { value: lensModeToUniform(this.params.lensMode) },
        uLowCost: { value: this.isSoftwareGl || this.params.qualityTier === 'balanced' ? 1.0 : 0.0 },
      },
      vertexShader: FULLSCREEN_VERTEX_SHADER,
      fragmentShader: FROSTED_GLASS_FRAGMENT_SHADER,
      depthTest: false,
      depthWrite: false,
    });
    this.compositeScene = new THREE.Scene();
    this.compositeScene.add(new THREE.Mesh(this.quadGeo, this.compositeMaterial));

    this.miniBlitMat = new THREE.MeshBasicMaterial({ map: this.fbB.texture });
    this.miniBlitScene = new THREE.Scene();
    this.miniBlitScene.add(new THREE.Mesh(this.quadGeo, this.miniBlitMat));

    this.updateParams(this.params);

    if (!this.isSoftwareGl) {
      this.renderer.compile(this.scene, this.camera);
    }

    this.attachEvents();
    this.startLoop();
  }

  private createBackdropGlow(): THREE.Mesh {
    const c = document.createElement('canvas');
    c.width = 256;
    c.height = 256;
    const ctx = c.getContext('2d')!;
    const grad = ctx.createRadialGradient(128, 128, 12, 128, 128, 128);
    grad.addColorStop(0, 'rgba(168, 159, 189, 0.22)');
    grad.addColorStop(0.5, 'rgba(72, 64, 96, 0.08)');
    grad.addColorStop(1, 'rgba(7, 7, 9, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 256, 256);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.MeshBasicMaterial({
      map: tex,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const geo = new THREE.PlaneGeometry(5.2, 3.6);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(0, 0.1, -1.9);
    return mesh;
  }

  private createCausticRibbons(): void {
    const c = document.createElement('canvas');
    c.width = 128;
    c.height = 256;
    const ctx = c.getContext('2d')!;
    const grad = ctx.createLinearGradient(0, 0, 128, 0);
    grad.addColorStop(0, 'rgba(0,0,0,0)');
    grad.addColorStop(0.35, 'rgba(180,170,220,0.08)');
    grad.addColorStop(0.5, 'rgba(230,220,255,0.16)');
    grad.addColorStop(0.65, 'rgba(180,170,220,0.08)');
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 256);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;

    const geo = new THREE.PlaneGeometry(0.95, 3.4);
    for (let i = 0; i < CAUSTIC_RIBBON_COUNT; i++) {
      const mat = new THREE.MeshBasicMaterial({
        map: tex,
        color: this.params.sporeColorA,
        transparent: true,
        opacity: 0.35,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set((i - 2) * 0.72, 0.1, -1.35 - (i % 2) * 0.25);
      mesh.rotation.z = (i - 2) * 0.16;
      this.scene.add(mesh);
      this.causticRibbons.push(mesh);
      this.causticRibbonMats.push(mat);
    }
  }

  private createChamberGrid(): THREE.LineSegments {
    const verts: number[] = [];
    const extent = 3.2;
    const step = 0.4;
    const zPlane = -1.45;
    for (let x = -extent; x <= extent + 0.001; x += step) {
      verts.push(x, -2.0, zPlane, x, 2.0, zPlane);
    }
    for (let y = -2.0; y <= 2.0 + 0.001; y += step) {
      verts.push(-extent, y, zPlane, extent, y, zPlane);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    const mat = new THREE.LineBasicMaterial({
      color: '#2a2735',
      transparent: true,
      opacity: 0.34,
    });
    return new THREE.LineSegments(geo, mat);
  }

  private createChamberProps(): void {
    const sphereGeo = new THREE.SphereGeometry(1, 24, 18);
    const prismGeo = new THREE.OctahedronGeometry(1.12, 0);
    const shardGeo = new THREE.CylinderGeometry(0.18, 0.72, 2.35, 6);
    this.propGeometries.push(sphereGeo, prismGeo, shardGeo);

    for (let i = 0; i < MAX_CHAMBER_PROPS && i < this.propBodies.length; i++) {
      const body = this.propBodies[i];
      const geo =
        body.kind === 'sphere' ? sphereGeo : body.kind === 'prism' ? prismGeo : shardGeo;
      const baseHex = i % 2 === 0 ? this.params.sporeColorA : this.params.sporeColorB;
      const mat = new THREE.MeshPhysicalMaterial({
        color: baseHex,
        emissive: baseHex,
        emissiveIntensity: 0.24,
        roughness: 0.08,
        metalness: 0.14,
        iridescence: 0.95,
        iridescenceIOR: 1.35,
        clearcoat: 1.0,
        clearcoatRoughness: 0.06,
        envMapIntensity: 1.75,
        transparent: true,
        opacity: 0.82,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(body.x, body.y, body.z);
      mesh.rotation.set(body.rx, body.ry, body.rz);
      mesh.scale.setScalar(body.radius);
      mesh.castShadow = !this.isSoftwareGl;
      this.scene.add(mesh);
      this.propMeshes.push(mesh);
      this.propMaterials.push(mat);
    }
  }

  private createParticleField(): THREE.InstancedMesh {
    const geo = new THREE.OctahedronGeometry(0.0068, 0);
    const mat = new THREE.MeshBasicMaterial({
      color: '#ffffff',
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const mesh = new THREE.InstancedMesh(geo, mat, MAX_PARTICLES);
    mesh.frustumCulled = false;

    for (let i = 0; i < MAX_PARTICLES; i++) {
      const slot: ParticleSlot = {
        x: (Math.random() - 0.5) * 3.4,
        y: (Math.random() - 0.5) * 2.2,
        z: -1.25 + Math.random() * 0.85,
        vx: (Math.random() - 0.5) * 0.04,
        vy: (Math.random() - 0.5) * 0.04,
        vz: (Math.random() - 0.5) * 0.02,
        life: Math.random() * 4,
        maxLife: 2.5 + Math.random() * 3.5,
        size: 0.45 + Math.random() * 1.15,
        colorMix: Math.random(),
      };
      this.particleSlots.push(slot);

      _dummy.position.set(slot.x, slot.y, slot.z);
      _dummy.scale.setScalar(slot.size);
      _dummy.updateMatrix();
      mesh.setMatrixAt(i, _dummy.matrix);
      mesh.setColorAt(i, _colorMix.set(this.params.sporeColorA));
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    return mesh;
  }

  private spawnFingertipSpores(tip: THREE.Vector3, count: number, burstSpeed: number): void {
    const activeMax = Math.round(1500 + this.params.particleDensity * 1500);
    for (let k = 0; k < count; k++) {
      const idx = this.particleCursor % activeMax;
      this.particleCursor++;
      const slot = this.particleSlots[idx];
      const theta = Math.random() * Math.PI * 2;
      const phi = (Math.random() - 0.5) * Math.PI;
      const speed = (0.14 + Math.random() * 0.38) * burstSpeed;
      slot.x = tip.x + (Math.random() - 0.5) * 0.04;
      slot.y = tip.y + (Math.random() - 0.5) * 0.04;
      slot.z = tip.z - 0.03 + (Math.random() - 0.5) * 0.04;
      slot.vx = Math.cos(theta) * Math.cos(phi) * speed;
      slot.vy = Math.sin(theta) * Math.cos(phi) * speed + 0.06;
      slot.vz = Math.sin(phi) * speed * 0.45 - 0.06;
      slot.life = 0;
      slot.maxLife = 1.8 + Math.random() * 2.4;
      slot.size = 0.7 + Math.random() * 1.25;
      slot.colorMix = Math.random();
    }
  }

  private triggerShockwave(worldX: number, worldY: number, strength = 0.9): void {
    _projVec.set(worldX, worldY, 0).project(this.camera);
    const uvX = _projVec.x * 0.5 + 0.5;
    const uvY = _projVec.y * 0.5 + 0.5;
    const slot = this.shockwaves[this.nextShockwaveSlot % 3];
    this.nextShockwaveSlot++;
    slot.x = uvX;
    slot.y = uvY;
    slot.radius = 0.015;
    slot.strength = strength;
  }

  private attachEvents(): void {
    const canvas = this.renderer.domElement;

    canvas.addEventListener('pointermove', this.handlePointerMove);
    canvas.addEventListener('pointerdown', this.handlePointerDown);
    window.addEventListener('pointerup', this.handlePointerUp);
    canvas.addEventListener('wheel', this.handleWheel, { passive: true });
    canvas.addEventListener('webglcontextlost', this.handleContextLost);
    canvas.addEventListener('webglcontextrestored', this.handleContextRestored);
    window.addEventListener('resize', this.handleResize);
  }

  private handlePointerMove = (e: PointerEvent): void => {
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    this.pointerX = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerY = -(((e.clientY - rect.top) / rect.height) * 2 - 1);
    this.lastInteractionMs = performance.now();
  };

  private handlePointerDown = (e: PointerEvent): void => {
    if (e.button !== 0) return;
    this.pointerDown = true;
    this.lastInteractionMs = performance.now();
  };

  private handlePointerUp = (): void => {
    this.pointerDown = false;
  };

  private handleWheel = (e: WheelEvent): void => {
    this.lastInteractionMs = performance.now();
    this.glassPressBias = Math.max(0, Math.min(1, this.glassPressBias - e.deltaY * 0.0008));
    this.spreadBias = Math.max(0, Math.min(1, this.spreadBias + (e.deltaX !== 0 ? e.deltaX * 0.001 : 0)));
  };

  private handleContextLost = (e: Event): void => {
    e.preventDefault();
    this.contextLost = true;
    this.callbacks.onContextLost(true);
  };

  private handleContextRestored = (): void => {
    this.contextLost = false;
    this.callbacks.onContextLost(false);
    this.startLoop();
  };

  private handleResize = (): void => {
    const width = Math.max(320, this.mountEl.clientWidth || window.innerWidth);
    const height = Math.max(240, this.mountEl.clientHeight || window.innerHeight);
    const dpr = this.renderer.getPixelRatio();
    const aspect = width / height;
    const portraitBoost = aspect < 1 ? 1 / Math.max(0.55, aspect) : 1;

    this.camera.aspect = aspect;
    this.camera.position.z = 2.65 * Math.min(1.65, portraitBoost);
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    this.sceneRT.setSize(Math.floor(width * dpr), Math.floor(height * dpr));
    const bloomW = Math.max(128, Math.floor((width * dpr) / 2));
    const bloomH = Math.max(128, Math.floor((height * dpr) / 2));
    this.bloomRT_A.setSize(bloomW, bloomH);
    this.bloomRT_B.setSize(bloomW, bloomH);
    this.fbMaterial.uniforms.uAspect.value = aspect;
    this.compositeMaterial.uniforms.uResolution.value.set(width * dpr, height * dpr);
  };

  setMiniPreviewCanvas(canvas: HTMLCanvasElement | null): void {
    this.miniCanvas = canvas;
    this.miniImageData = null;
  }

  updateParams(next: InstallationParams): void {
    const prevAudio = this.params.audioEnabled;
    this.params = { ...next };

    _bgColor.set(next.bgTint);
    this.scene.background = _bgColor.clone();
    if (this.scene.fog instanceof THREE.FogExp2) {
      this.scene.fog.color.copy(_bgColor);
    }

    _handColor.set(next.handTint).multiplyScalar(0.74);
    this.leftRig.skinMaterial.color.copy(_handColor);
    this.rightRig.skinMaterial.color.copy(_handColor);
    this.leftRig.jointMaterial.color.copy(_handColor).multiplyScalar(0.88);
    this.rightRig.jointMaterial.color.copy(_handColor).multiplyScalar(0.88);

    _heatColor.set(next.heatTint);
    _frostColor.set(next.frostTint);
    if (this.leftRig.skinMaterial.userData.shader) {
      this.leftRig.skinMaterial.userData.shader.uniforms.uHeatColor.value.copy(_heatColor);
    }
    if (this.rightRig.skinMaterial.userData.shader) {
      this.rightRig.skinMaterial.userData.shader.uniforms.uHeatColor.value.copy(_heatColor);
    }

    this.rightRig.root.visible = next.mirrorHand;
    setHandRigLensMode(this.leftRig, next.lensMode);
    setHandRigLensMode(this.rightRig, next.lensMode);

    this.fbMaterial.uniforms.uCrystalGrowth.value = next.crystalGrowthRate;
    this.compositeMaterial.uniforms.uFrostTint.value.copy(_frostColor);
    this.compositeMaterial.uniforms.uHeatTint.value.copy(_heatColor);
    this.compositeMaterial.uniforms.uIridescence.value = next.iridescenceStrength;
    this.compositeMaterial.uniforms.uCrystalGrowth.value = next.crystalGrowthRate;
    this.compositeMaterial.uniforms.uLensMode.value = lensModeToUniform(next.lensMode);
    this.compositeMaterial.uniforms.uLowCost.value =
      this.isSoftwareGl || next.qualityTier === 'balanced' ? 1.0 : 0.0;
    this.bloomThresholdMat.uniforms.uHeatTint.value.copy(_heatColor);

    for (let i = 0; i < this.causticRibbonMats.length; i++) {
      this.causticRibbonMats[i].color.set(i % 2 === 0 ? next.sporeColorA : next.sporeColorB);
    }
    for (let i = 0; i < this.propMaterials.length; i++) {
      const hex = i % 2 === 0 ? next.sporeColorA : next.sporeColorB;
      this.propMaterials[i].color.set(hex);
      this.propMaterials[i].emissive.set(hex);
    }

    if (prevAudio !== next.audioEnabled) {
      void this.audio.setEnabled(next.audioEnabled);
    }
  }

  updateWires(nextWires: WireConnection[]): void {
    this.wires = nextWires.map((w) => ({ ...w }));
  }

  async setInputMode(mode: InputSourceMode): Promise<void> {
    this.inputMode = mode;
    this.lastInteractionMs = performance.now();
    if (mode === 'webcam') {
      try {
        this.webcamError = null;
        await this.webcam.start();
      } catch (err) {
        this.webcamError = err instanceof Error ? err.message : 'Camera access denied';
        this.inputMode = 'pointer';
      }
    } else {
      this.webcam.stop();
      this.webcamError = null;
    }
  }

  clearCondensation(): void {
    const prevTarget = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.fbA);
    this.renderer.clearColor();
    this.renderer.setRenderTarget(this.fbB);
    this.renderer.clearColor();
    this.renderer.setRenderTarget(prevTarget);
  }

  captureSnapshot(): string {
    this.renderPasses(0.016);
    return this.renderer.domElement.toDataURL('image/png');
  }

  toggleRecording(): void {
    if (this.mediaRecorder && this.mediaRecorder.state === 'recording') {
      this.mediaRecorder.stop();
      return;
    }

    const canvas = this.renderer.domElement;
    if (typeof canvas.captureStream !== 'function' || typeof MediaRecorder === 'undefined') {
      return;
    }

    const stream = canvas.captureStream(30);
    const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
      ? 'video/webm;codecs=vp9'
      : 'video/webm';

    this.recordedChunks = [];
    const recorder = new MediaRecorder(stream, { mimeType: mime });
    recorder.ondataavailable = (ev) => {
      if (ev.data.size > 0) this.recordedChunks.push(ev.data);
    };
    recorder.onstop = () => {
      const blob = new Blob(this.recordedChunks, { type: 'video/webm' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `frosted-hand-${Date.now()}.webm`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      this.callbacks.onRecordingChange(false);
    };

    recorder.start(200);
    this.mediaRecorder = recorder;
    this.callbacks.onRecordingChange(true);
  }

  private startLoop(): void {
    const tick = () => {
      if (this.disposed || this.contextLost) return;
      const now = performance.now();
      const dt = Math.min(0.05, Math.max(0.001, (now - this.lastFrameMs) / 1000));
      this.lastFrameMs = now;
      this.simTime += dt;

      this.fpsAccum += dt;
      this.fpsFrames++;
      if (this.fpsAccum >= 0.5) {
        this.currentFps = Math.round(this.fpsFrames / this.fpsAccum);
        this.fpsAccum = 0;
        this.fpsFrames = 0;
      }

      this.stepSimulation(dt, now);
      this.renderPasses(dt);

      if (this.isSoftwareGl) {
        this.afterDraw(tick);
      } else {
        this.frameId = requestAnimationFrame(tick);
      }
    };

    if (this.isSoftwareGl) {
      this.afterDraw(tick);
    } else {
      this.frameId = requestAnimationFrame(tick);
    }
  }

  private afterDraw(cb: () => void): void {
    try {
      const gl = this.renderer.getContext() as WebGL2RenderingContext;
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (this.disposed || this.contextLost) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const state = sync ? gl.getSyncParameter(sync, gl.SYNC_STATUS) : gl.SIGNALED;
        if (state === gl.UNSIGNALED) {
          this.frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          this.frameId = window.setTimeout(cb, 80);
        }
      };
      this.frameId = window.setTimeout(poll, 5);
    } catch {
      this.frameId = window.setTimeout(cb, 80);
    }
  }

  private stepSimulation(dt: number, nowMs: number): void {
    const idleSec = (nowMs - this.lastInteractionMs) / 1000;
    const choreographyActive =
      this.inputMode === 'choreography' ||
      (this.params.idleChoreography &&
        this.inputMode === 'pointer' &&
        !this.pointerDown &&
        idleSec >= 10.0);

    const choreoBlend = choreographyActive ? 1.0 : 0.0;
    const webcamSample = this.webcam.isRunning() ? this.webcam.sample() : undefined;
    const useLivePoses = Boolean(webcamSample?.active && this.params.forcedGesture === 'auto');
    const liveLeftPose = useLivePoses ? webcamSample?.leftHand.pose : undefined;
    const liveRightPose = useLivePoses ? webcamSample?.rightHand.pose : undefined;

    let leftFrame: ProceduralHandFrame;
    if (liveLeftPose) {
      leftFrame = trackedPoseToHandFrame(liveLeftPose);
    } else if (liveRightPose && !liveLeftPose) {
      // Single right-hand detected on webcam -> mirror onto left rig if dual hands active, keeping clean lateral separation
      const rf = trackedPoseToHandFrame(liveRightPose);
      if (this.params.mirrorHand) {
        leftFrame = mirrorFrameToOppositeSide(rf);
        const minSpan = 0.34;
        if (Math.abs(leftFrame.wrist.x - rf.wrist.x) < minSpan * 2) {
          leftFrame.wrist.x = rf.wrist.x >= 0 ? Math.min(-minSpan, -Math.abs(rf.wrist.x)) : Math.max(minSpan, Math.abs(rf.wrist.x));
        }
      } else {
        leftFrame = rf;
      }
    } else {
      leftFrame = computeProceduralHandFrame(
        this.simTime,
        choreoBlend,
        {
          ndcX: this.pointerX,
          ndcY: this.pointerY,
          pressed: this.pointerDown,
          glassPressBias: this.glassPressBias,
          spreadBias: this.spreadBias,
          forcedGesture: this.params.forcedGesture,
        },
        webcamSample?.leftHand.active
          ? {
              x: webcamSample.leftHand.centroidX,
              y: webcamSample.leftHand.centroidY,
              spread: webcamSample.leftHand.spread,
              pinch: webcamSample.leftHand.pinch,
              active: true,
            }
          : undefined,
        this.params.mirrorHand,
      );
    }

    let rightFrame: ProceduralHandFrame | null = null;
    if (this.params.mirrorHand) {
      this.rightRig.root.visible = true;
      if (liveRightPose) {
        rightFrame = trackedPoseToHandFrame(liveRightPose);
      } else if (liveLeftPose) {
        rightFrame = mirrorFrameToOppositeSide(leftFrame);
        const minSpan = 0.34;
        if (Math.abs(rightFrame.wrist.x - leftFrame.wrist.x) < minSpan * 2) {
          rightFrame.wrist.x =
            leftFrame.wrist.x <= 0
              ? Math.max(minSpan, Math.abs(leftFrame.wrist.x))
              : Math.min(-minSpan, -Math.abs(leftFrame.wrist.x));
        }
      } else {
        rightFrame = computeCounterpartHandFrame(
          this.simTime,
          leftFrame,
          this.params.dualCounterpoint,
          this.params.forcedGesture,
          webcamSample?.rightHand.active
            ? {
                x: webcamSample.rightHand.centroidX,
                y: webcamSample.rightHand.centroidY,
                spread: webcamSample.rightHand.spread,
                pinch: webcamSample.rightHand.pinch,
                active: true,
              }
            : undefined,
        );
      }
    } else {
      this.rightRig.root.visible = false;
    }

    // Apply Dual-Hand Magnetic Attraction/Repulsion & Stress Fracture Physics
    let dualPhysics = { tension: 0, fractureImpulse: 0 };
    if (rightFrame) {
      dualPhysics = applyDualHandMagneticPhysics(
        leftFrame,
        rightFrame,
        this.params.dualPhysicsTension,
        this.gestureState.weights.fist,
        leftFrame.contactDepth,
      );
    } else {
      const singleComp = this.gestureState.weights.fist * leftFrame.contactDepth;
      dualPhysics.fractureImpulse = singleComp > 0.56 ? Math.min(1, (singleComp - 0.56) / 0.38) : 0;
    }

    // Automatic biomechanical self-correction + dual-hand anti-collision before skeleton retargeting
    leftFrame = correctHandBiomechanics(leftFrame);
    if (rightFrame) {
      rightFrame = correctHandBiomechanics(rightFrame);
      enforceDualHandSeparation(leftFrame, rightFrame);
    }

    applyPoseToHandRig(this.leftRig, leftFrame);
    readRigFingertipsWorld(this.leftRig, this.leftTipsWorld);

    if (rightFrame) {
      applyPoseToHandRig(this.rightRig, rightFrame);
      readRigFingertipsWorld(this.rightRig, this.rightTipsWorld);
    }

    // Proximity-Reactive 3D Human Face (driven by webcam FaceLandmarker or pointer/choreo)
    const targetFaceProx = computeFaceProximity(
      this.simTime,
      this.params.faceProximityBias,
      this.glassPressBias,
      this.pointerDown,
      choreographyActive,
      webcamSample?.active ? webcamSample.faceProximity : undefined,
    );
    this.smoothFaceProximity += (targetFaceProx - this.smoothFaceProximity) * Math.min(1, dt * 3.5);
    this.faceRig.update(
      this.simTime,
      this.smoothFaceProximity,
      this.pointerX,
      this.pointerY,
      this.params.heatTint,
      webcamSample?.facePose,
      this.params.lensMode,
    );

    // Stamp warm breath fog onto FBO when face approaches close
    this.faceRig.getBreathWorldPos(_breathVec);
    _projVec.copy(_breathVec).project(this.camera);
    const breathPulse = Math.max(0, Math.sin(this.simTime * 1.45));
    this.fbMaterial.uniforms.uFaceBreath.value.set(
      _projVec.x * 0.5 + 0.5,
      _projVec.y * 0.5 + 0.5,
      breathPulse,
      this.smoothFaceProximity,
    );

    // Animate volumetric caustic light ribbons behind the glass
    for (let i = 0; i < this.causticRibbons.length; i++) {
      const m = this.causticRibbons[i];
      const mat = this.causticRibbonMats[i];
      m.position.x = (i - 2) * 0.72 + Math.sin(this.simTime * 0.35 + i * 1.1) * 0.16;
      m.rotation.z = (i - 2) * 0.16 + Math.cos(this.simTime * 0.25 + i) * 0.08;
      mat.opacity = 0.18 + this.params.iridescenceStrength * 0.22 + this.smoothFaceProximity * 0.12;
    }

    // Gesture classification + second-order spring damping
    const targets = classifyGestureTargets(
      {
        fingerCurls: leftFrame.curls,
        fingerSplays: leftFrame.splays,
        pinchDistance: leftFrame.pinchDistance,
        contactDepth: leftFrame.contactDepth,
      },
      this.params.forcedGesture,
    );
    stepGestureSpringState(this.gestureState, targets, dt);

    // Measure fingertip velocities & glass-contact triggers
    let totalSpeed = 0;
    let maxContact = 0;
    const tipUniforms = this.fbMaterial.uniforms.uFingertips.value as THREE.Vector4[];

    for (let i = 0; i < 5; i++) {
      const cur = this.leftTipsWorld[i];
      const prev = this.prevLeftTipsWorld[i];
      const speed = cur.distanceTo(prev) / Math.max(0.001, dt);
      prev.copy(cur);
      totalSpeed += speed;

      const contact = THREE.MathUtils.clamp((cur.z + 0.36) / 0.44, 0, 1);
      if (contact > maxContact) maxContact = contact;

      const inContact = contact > 0.56;
      if (inContact && !this.prevContactFlags[i]) {
        this.audio.triggerContactChime(i, 0.45 + contact * 0.5, cur.x);
        this.spawnFingertipSpores(cur, 8, 0.75);
      }
      this.prevContactFlags[i] = inContact;

      if (speed > 1.25 && this.params.fingertipEmission > 0.05) {
        const emitCount = Math.max(1, Math.round(this.params.fingertipEmission * 4));
        this.spawnFingertipSpores(cur, emitCount, Math.min(2.0, speed * 0.65));
      }

      _projVec.copy(cur).project(this.camera);
      tipUniforms[i].set(
        _projVec.x * 0.5 + 0.5,
        _projVec.y * 0.5 + 0.5,
        contact,
        Math.min(1, speed * 0.45),
      );

      if (this.params.mirrorHand) {
        const rTip = this.rightTipsWorld[i];
        const rContact = THREE.MathUtils.clamp((rTip.z + 0.36) / 0.44, 0, 1);
        _projVec.copy(rTip).project(this.camera);
        tipUniforms[i + 5].set(
          _projVec.x * 0.5 + 0.5,
          _projVec.y * 0.5 + 0.5,
          rContact,
          Math.min(1, speed * 0.45),
        );
        if (speed > 1.35 && this.params.fingertipEmission > 0.15) {
          this.spawnFingertipSpores(rTip, 2, 0.9);
        }
      } else {
        tipUniforms[i + 5].set(0.5, 0.5, 0, 0);
      }
    }

    const avgSpeed = Math.min(2.5, totalSpeed / 5);

    if (this.gestureState.pinchReleased) {
      const idxTip = this.leftTipsWorld[1];
      this.spawnFingertipSpores(idxTip, Math.round(24 + this.params.fingertipEmission * 36), 1.45);
      this.triggerShockwave(idxTip.x, idxTip.y, 0.75);
      this.audio.triggerContactChime(1, 0.9, idxTip.x);
    }

    _projVec.set(leftFrame.wrist.x, leftFrame.wrist.y + 0.25, leftFrame.wrist.z).project(this.camera);
    const palmUvX = _projVec.x * 0.5 + 0.5;
    const palmUvY = _projVec.y * 0.5 + 0.5;
    this.fbMaterial.uniforms.uPalm.value.set(
      palmUvX,
      palmUvY,
      leftFrame.contactDepth,
      Math.min(1, avgSpeed),
    );
    this.compositeMaterial.uniforms.uPalm.value.set(
      palmUvX,
      palmUvY,
      leftFrame.contactDepth,
      Math.min(1, avgSpeed),
    );

    // Continuous Glass Finger-Writing stroke capsule tracking
    const writeState = detectWritingGesture(
      leftFrame,
      this.params.writeMode,
      this.pointerDown,
      this.webcam.isRunning(),
    );
    if (writeState.active) {
      if (this.params.writeMode && !this.webcam.isRunning()) {
        // Direct crisp cursor UV when writing with pointer in Write Mode
        this.curWriteUv.set(this.pointerX * 0.5 + 0.5, this.pointerY * 0.5 + 0.5);
      } else {
        _projVec.copy(this.leftTipsWorld[1]).project(this.camera);
        this.curWriteUv.set(_projVec.x * 0.5 + 0.5, _projVec.y * 0.5 + 0.5);
      }
      if (!this.hasPrevWriteUv) {
        this.prevWriteUv.copy(this.curWriteUv);
        this.hasPrevWriteUv = true;
      }
      this.fbMaterial.uniforms.uWriteA.value.copy(this.prevWriteUv);
      this.fbMaterial.uniforms.uWriteB.value.copy(this.curWriteUv);
      this.fbMaterial.uniforms.uWriteActive.value = writeState.strength;
      this.prevWriteUv.copy(this.curWriteUv);
    } else {
      this.hasPrevWriteUv = false;
      this.fbMaterial.uniforms.uWriteActive.value = 0;
    }

    // Stress Micro-Fracture triggering under heavy fist/dual-hand compression
    this.fractureEnergy *= Math.exp(-dt * 1.15);
    if (dualPhysics.fractureImpulse > 0.25 && nowMs - this.lastFractureTriggerMs > 1100) {
      this.lastFractureTriggerMs = nowMs;
      this.fractureEnergy = Math.min(1, Math.max(this.fractureEnergy, dualPhysics.fractureImpulse));
      this.fractureUv.set(palmUvX, palmUvY);
      this.audio.triggerStressFracture(dualPhysics.fractureImpulse, leftFrame.wrist.x);
      this.spawnFingertipSpores(this.leftTipsWorld[2], 18, 1.35);
    }
    this.fbMaterial.uniforms.uFracture.value.set(
      this.fractureUv.x,
      this.fractureUv.y,
      this.fractureEnergy,
    );

    // Dual-hand Resonance: harmonic filaments & midpoint plasma crystal sparks
    let mirrorProximity = 0;
    if (this.params.mirrorHand) {
      const leftObjs: JointPose3D[] = this.leftTipsWorld.map((v) => ({ x: v.x, y: v.y, z: v.z }));
      const rightObjs: JointPose3D[] = this.rightTipsWorld.map((v) => ({ x: v.x, y: v.y, z: v.z }));
      const res = computeMirrorResonance(leftObjs, rightObjs, this.prevMirrorProximity);
      mirrorProximity = res.proximity;
      this.prevMirrorProximity = res.proximity;

      if (res.shockwaveTrigger) {
        const midX = (this.leftTipsWorld[2].x + this.rightTipsWorld[2].x) * 0.5;
        const midY = (this.leftTipsWorld[2].y + this.rightTipsWorld[2].y) * 0.5;
        this.triggerShockwave(midX, midY, 1.0);
        this.audio.triggerContactChime(2, 1.0, midX);
      }

      if (res.filamentPairs.length > 0) {
        this.filamentLine.visible = true;
        this.sparkNodes.visible = true;
        let ptr = 0;
        for (let p = 0; p < 5; p++) {
          const tipA = this.leftTipsWorld[p];
          const tipB = this.rightTipsWorld[p];
          const pair = res.filamentPairs[p];
          const amp = pair ? pair.strength * 0.085 : 0.01;
          for (let s = 0; s < FILAMENT_SEGMENTS_PER_PAIR; s++) {
            const t0 = s / FILAMENT_SEGMENTS_PER_PAIR;
            const t1 = (s + 1) / FILAMENT_SEGMENTS_PER_PAIR;
            const arc0 =
              Math.sin(t0 * Math.PI) * amp * Math.sin(this.simTime * 5.6 + p + t0 * 6.0);
            const arc1 =
              Math.sin(t1 * Math.PI) * amp * Math.sin(this.simTime * 5.6 + p + t1 * 6.0);

            this.filamentPositions[ptr++] = THREE.MathUtils.lerp(tipA.x, tipB.x, t0);
            this.filamentPositions[ptr++] = THREE.MathUtils.lerp(tipA.y, tipB.y, t0) + arc0;
            this.filamentPositions[ptr++] = THREE.MathUtils.lerp(tipA.z, tipB.z, t0);

            this.filamentPositions[ptr++] = THREE.MathUtils.lerp(tipA.x, tipB.x, t1);
            this.filamentPositions[ptr++] = THREE.MathUtils.lerp(tipA.y, tipB.y, t1) + arc1;
            this.filamentPositions[ptr++] = THREE.MathUtils.lerp(tipA.z, tipB.z, t1);
          }

          _dummy.position.set(
            (tipA.x + tipB.x) * 0.5,
            (tipA.y + tipB.y) * 0.5,
            (tipA.z + tipB.z) * 0.5,
          );
          const sparkScale = pair ? 0.35 + pair.strength * 1.15 : 0.01;
          _dummy.scale.setScalar(sparkScale);
          _dummy.rotation.set(this.simTime * 2.2 + p, this.simTime * 1.7, 0);
          _dummy.updateMatrix();
          this.sparkNodes.setMatrixAt(p, _dummy.matrix);
        }
        this.filamentGeometry.attributes.position.needsUpdate = true;
        this.sparkNodes.instanceMatrix.needsUpdate = true;
        (this.filamentLine.material as THREE.LineBasicMaterial).opacity =
          0.24 + mirrorProximity * 0.72;
      } else {
        this.filamentLine.visible = false;
        this.sparkNodes.visible = false;
      }
    } else {
      this.filamentLine.visible = false;
      this.sparkNodes.visible = false;
      this.prevMirrorProximity = 0;
    }

    // Advance shockwaves
    const swUniforms = this.fbMaterial.uniforms.uShockwaves.value as THREE.Vector4[];
    for (let j = 0; j < 3; j++) {
      const sw = this.shockwaves[j];
      if (sw.strength > 0.01) {
        sw.radius += dt * 0.45;
        sw.strength *= Math.exp(-dt * 2.4);
      } else {
        sw.strength = 0;
      }
      swUniforms[j].set(sw.x, sw.y, sw.radius, sw.strength);
    }

    // Evaluate TouchDesigner live analog wire matrix (gain + polarity + target)
    const feedbackEnergy = Math.min(1, maxContact * 0.6 + avgSpeed * 0.35 + mirrorProximity * 0.4);
    const mod = evaluateModulationMatrix(
      this.wires,
      this.gestureState.weights,
      avgSpeed,
      maxContact,
      feedbackEnergy,
    );

    // Step floating tactile physical props inside the glass chamber
    for (let i = 0; i < 5; i++) {
      const lt = this.leftTipsWorld[i];
      this.allTipsForProps[i].x = lt.x;
      this.allTipsForProps[i].y = lt.y;
      this.allTipsForProps[i].z = lt.z;
      if (this.params.mirrorHand) {
        const rt = this.rightTipsWorld[i];
        this.allTipsForProps[i + 5].x = rt.x;
        this.allTipsForProps[i + 5].y = rt.y;
        this.allTipsForProps[i + 5].z = rt.z;
      } else {
        this.allTipsForProps[i + 5].x = 0;
        this.allTipsForProps[i + 5].y = 0;
        this.allTipsForProps[i + 5].z = -9;
      }
    }

    let pinchCenter: JointPose3D | null = null;
    if (this.gestureState.weights.pinch > 0.45) {
      this.pinchCenterScratch.x = (this.leftTipsWorld[0].x + this.leftTipsWorld[1].x) * 0.5;
      this.pinchCenterScratch.y = (this.leftTipsWorld[0].y + this.leftTipsWorld[1].y) * 0.5;
      this.pinchCenterScratch.z = (this.leftTipsWorld[0].z + this.leftTipsWorld[1].z) * 0.5;
      pinchCenter = this.pinchCenterScratch;
    }

    const propRes = stepChamberProps(
      this.propBodies,
      this.allTipsForProps,
      this.gestureState.weights,
      mirrorProximity,
      pinchCenter,
      this.params.propDensity,
      this.params.propBounciness,
      dt,
      this.simTime,
      nowMs,
    );

    for (let i = 0; i < this.propMeshes.length; i++) {
      const mesh = this.propMeshes[i];
      const body = this.propBodies[i];
      const active = i < propRes.activeCount;
      mesh.visible = active;
      if (!active) continue;
      mesh.position.set(body.x, body.y, body.z);
      mesh.rotation.set(body.rx, body.ry, body.rz);
      const mat = this.propMaterials[i];
      mat.emissiveIntensity =
        (this.params.lensMode === 'xray' ? 0.42 : 0.24) + body.impactFlash * 1.45;
    }

    if (propRes.impactIntensity > 0.2 && nowMs - this.lastPropChimeMs > 125) {
      this.lastPropChimeMs = nowMs;
      this.audio.triggerContactChime(
        Math.max(0, propRes.impactPropIndex) % 5,
        propRes.impactIntensity * 0.85,
        propRes.impactX,
      );
      _projVec.set(propRes.impactX, propRes.impactY, -0.18);
      this.spawnFingertipSpores(_projVec, 6, 0.8);
    }

    // Reactive Cinematography: Spring Dolly, Parallax Sway, Camera Angle Presets, Focus Rack & Dual Rim Lighting
    const handCenterX = rightFrame ? (leftFrame.wrist.x + rightFrame.wrist.x) * 0.5 : leftFrame.wrist.x;
    const handCenterY = rightFrame ? (leftFrame.wrist.y + rightFrame.wrist.y) * 0.5 : leftFrame.wrist.y;
    const motionScale = this.prefersReducedMotion ? 0.25 : 1.0;
    const camTargets = computeCinematicCameraTargets(
      this.camera.aspect,
      this.smoothFaceProximity,
      this.gestureState.weights,
      handCenterX,
      handCenterY,
      this.params.cinematicRigIntensity * motionScale,
      mod.cameraDollyDelta,
      this.params.cameraAngle,
    );
    const camLerp = Math.min(1, dt * 3.8);
    this.camera.position.x += (camTargets.posX - this.camera.position.x) * camLerp;
    this.camera.position.y += (camTargets.posY - this.camera.position.y) * camLerp;
    this.camera.position.z += (camTargets.posZ - this.camera.position.z) * camLerp;
    this.camera.fov += (camTargets.fov - this.camera.fov) * camLerp;
    this.camera.updateProjectionMatrix();
    this.camLookX += (camTargets.lookX - this.camLookX) * camLerp;
    this.camLookY += (camTargets.lookY - this.camLookY) * camLerp;
    this.camera.lookAt(this.camLookX, this.camLookY, 0);
    this.smoothFocusDepth += (camTargets.focusDepth - this.smoothFocusDepth) * camLerp;

    // Reactive key & dual rim spotlights follow active hand contact and resonance
    this.keyLight.position.x = 1.6 + handCenterX * 0.65;
    this.keyLight.position.y = 2.3 + handCenterY * 0.45;
    this.rimLightLeft.intensity = 0.88 + mirrorProximity * 0.45 + this.smoothFaceProximity * 0.28;
    this.rimLightRight.intensity = 0.52 + this.gestureState.weights.spread * 0.52 + maxContact * 0.25;
    this.rimLightLeft.position.y = 1.1 + Math.sin(this.simTime * 0.45) * 0.22;

    // Step 3D curl-noise sub-glass particles (`particles1` SOP)
    const activeParticles = Math.round(1500 + this.params.particleDensity * 1500);
    this.particlesMesh.count = activeParticles;
    const effTurbulence = THREE.MathUtils.clamp(this.params.turbulence + mod.turbulenceDelta, 0, 1.4);
    const palmX = leftFrame.wrist.x;
    const palmY = leftFrame.wrist.y + 0.32;
    const palmZ = leftFrame.wrist.z;

    _colorA.set(this.params.sporeColorA);
    _colorB.set(this.params.sporeColorB);

    for (let i = 0; i < activeParticles; i++) {
      const p = this.particleSlots[i];
      p.life += dt;
      if (p.life >= p.maxLife) {
        p.life = 0;
        p.maxLife = 2.4 + Math.random() * 3.2;
        p.x = (Math.random() - 0.5) * 3.2;
        p.y = -1.1 + Math.random() * 2.2;
        p.z = -1.15 + Math.random() * 0.85;
        p.vx = 0;
        p.vy = 0;
        p.vz = 0;
      }

      computeCurlForce(p.x, p.y, p.z, this.simTime * 0.85, 1.35, _curlVec);

      const dx = p.x - palmX;
      const dy = p.y - palmY;
      const dz = p.z - palmZ;
      const distSq = dx * dx + dy * dy + dz * dz + 0.04;
      const repel = Math.min(0.65, 0.08 / distSq);

      p.vx += (_curlVec.x * effTurbulence * 0.45 + dx * repel) * dt;
      p.vy += (_curlVec.y * effTurbulence * 0.45 + this.params.buoyancy * 0.18 + dy * repel) * dt;
      p.vz += (_curlVec.z * effTurbulence * 0.3 + dz * repel * 0.5) * dt;

      const drag = Math.exp(-dt * 1.75);
      p.vx *= drag;
      p.vy *= drag;
      p.vz *= drag;

      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z = THREE.MathUtils.clamp(p.z + p.vz * dt, -1.28, -0.18);

      const lifeFrac = p.life / p.maxLife;
      const fade = Math.sin(lifeFrac * Math.PI);
      _dummy.position.set(p.x, p.y, p.z);
      _dummy.scale.setScalar(p.size * (0.35 + fade * 0.95));
      _dummy.rotation.set(p.life * 1.2, p.life * 0.8, 0);
      _dummy.updateMatrix();
      this.particlesMesh.setMatrixAt(i, _dummy.matrix);

      _colorMix.copy(_colorA).lerp(_colorB, p.colorMix);
      this.particlesMesh.setColorAt(i, _colorMix);
    }
    this.particlesMesh.instanceMatrix.needsUpdate = true;
    if (this.particlesMesh.instanceColor) {
      this.particlesMesh.instanceColor.needsUpdate = true;
    }

    this.fbMaterial.uniforms.uPersistence.value = THREE.MathUtils.clamp(
      this.params.trailPersistence + mod.persistenceDelta,
      0.1,
      0.99,
    );
    this.fbMaterial.uniforms.uDiffusion.value = this.params.diffusionSpread;
    this.fbMaterial.uniforms.uEvaporation.value = this.params.evaporationRate;
    this.fbMaterial.uniforms.uDropletIntensity.value = this.params.dropletIntensity;
    this.fbMaterial.uniforms.uCrystalGrowth.value = this.params.crystalGrowthRate;
    this.fbMaterial.uniforms.uDt.value = dt;
    this.fbMaterial.uniforms.uTime.value = this.simTime;

    this.compositeMaterial.uniforms.uTime.value = this.simTime;
    this.compositeMaterial.uniforms.uFrostDensity.value = this.params.frostDensity;
    this.compositeMaterial.uniforms.uRefraction.value = THREE.MathUtils.clamp(
      this.params.refractionStrength + mod.refractionDelta,
      0,
      1.35,
    );
    this.compositeMaterial.uniforms.uDispersion.value = THREE.MathUtils.clamp(
      this.params.chromaticDispersion + mod.dispersionDelta,
      0,
      1.4,
    );
    this.compositeMaterial.uniforms.uBloomStrength.value = THREE.MathUtils.clamp(
      this.params.bloomStrength + mod.bloomDelta,
      0,
      1.5,
    );
    this.compositeMaterial.uniforms.uDofStrength.value = this.params.dofStrength;
    this.compositeMaterial.uniforms.uFocusDepth.value = this.smoothFocusDepth;
    this.compositeMaterial.uniforms.uIridescence.value = this.params.iridescenceStrength;
    this.compositeMaterial.uniforms.uCrystalGrowth.value = this.params.crystalGrowthRate;
    this.compositeMaterial.uniforms.uLensMode.value = lensModeToUniform(this.params.lensMode);
    this.compositeMaterial.uniforms.uPressWeight.value = this.gestureState.weights.press;
    this.compositeMaterial.uniforms.uPinchWeight.value = this.gestureState.weights.pinch;
    this.compositeMaterial.uniforms.uFistWeight.value = this.gestureState.weights.fist;
    this.compositeMaterial.uniforms.uSpreadWeight.value = this.gestureState.weights.spread;

    this.audio.update(
      leftFrame.wrist.x,
      maxContact,
      this.gestureState.weights,
      this.params.audioGain,
      THREE.MathUtils.clamp(this.params.reverbMix + mod.reverbMixDelta, 0, 1),
    );

    if (nowMs - this.lastTelemetryMs >= 85) {
      this.lastTelemetryMs = nowMs;
      this.callbacks.onTelemetry({
        gestureWeights: { ...this.gestureState.weights },
        dominantGesture: this.gestureState.dominant,
        handSpeed: avgSpeed,
        contactStrength: maxContact,
        mirrorProximity,
        faceProximity: this.smoothFaceProximity,
        activeParticles,
        activeDropletEnergy: Math.min(1, maxContact * this.params.dropletIntensity + (writeState.active ? 0.35 : 0)),
        fractureIntensity: this.fractureEnergy,
        cameraFocusDepth: this.smoothFocusDepth,
        writeActive: writeState.active,
        propEnergy: propRes.totalEnergy,
        crystalCoverage: Math.min(1, (this.smoothFaceProximity * 0.72 + 0.24) * this.params.crystalGrowthRate),
        activeLens: this.params.lensMode,
        activeCameraAngle: this.params.cameraAngle,
        wireValues: mod.wireValues,
        fps: this.currentFps,
        choreographyActive,
        webcamActive: this.webcam.isRunning(),
        trackingStatus: this.webcam.isRunning()
          ? webcamSample?.trackingEngine ?? 'optical-flow'
          : 'pointer',
        webcamError: this.webcamError,
        chimeCount: this.audio.getChimeCount(),
      });
    }
  }

  private renderPasses(_dt: number): void {
    const readFB = this.fbPing === 0 ? this.fbA : this.fbB;
    const writeFB = this.fbPing === 0 ? this.fbB : this.fbA;

    // 1. Ping-pong thermal, droplet, writing & stress fracture simulation pass
    this.fbMaterial.uniforms.uPrevTex.value = readFB.texture;
    this.renderer.setRenderTarget(writeFB);
    this.renderer.render(this.fbScene, this.orthoCam);
    this.fbPing = 1 - this.fbPing;

    // 2. Main 3D sub-glass scene render
    this.renderer.setRenderTarget(this.sceneRT);
    this.renderer.render(this.scene, this.camera);

    // 3. Multi-pass Selective HDR Bloom (Threshold + Separable Horizontal/Vertical Blur)
    const bloomTexelX = 1 / Math.max(1, this.bloomRT_A.width);
    const bloomTexelY = 1 / Math.max(1, this.bloomRT_A.height);

    this.bloomThresholdMat.uniforms.uSceneTex.value = this.sceneRT.texture;
    this.bloomThresholdMat.uniforms.uFeedbackTex.value = writeFB.texture;
    this.renderer.setRenderTarget(this.bloomRT_A);
    this.renderer.render(this.bloomThresholdScene, this.orthoCam);

    const blurRounds = this.isSoftwareGl || this.params.qualityTier === 'balanced' ? 1 : 2;
    for (let r = 0; r < blurRounds; r++) {
      const spread = r === 0 ? 1.4 : 2.6;
      this.bloomBlurMat.uniforms.uSourceTex.value = this.bloomRT_A.texture;
      this.bloomBlurMat.uniforms.uDirection.value.set(bloomTexelX * spread, 0);
      this.renderer.setRenderTarget(this.bloomRT_B);
      this.renderer.render(this.bloomBlurScene, this.orthoCam);

      this.bloomBlurMat.uniforms.uSourceTex.value = this.bloomRT_B.texture;
      this.bloomBlurMat.uniforms.uDirection.value.set(0, bloomTexelY * spread);
      this.renderer.setRenderTarget(this.bloomRT_A);
      this.renderer.render(this.bloomBlurScene, this.orthoCam);
    }

    // 4. Master Frosted Optical Composite + ACES Filmic Tone Mapping
    this.compositeMaterial.uniforms.uSceneTex.value = this.sceneRT.texture;
    this.compositeMaterial.uniforms.uFeedbackTex.value = writeFB.texture;
    this.compositeMaterial.uniforms.uBloomTex.value = this.bloomRT_A.texture;
    this.renderer.setRenderTarget(null);
    this.renderer.render(this.compositeScene, this.orthoCam);

    const now = performance.now();
    const miniIntervalMs = this.isSoftwareGl ? 380 : 140;
    if (this.miniCanvas && now - this.lastMiniUpdateMs > miniIntervalMs) {
      this.lastMiniUpdateMs = now;
      this.updateMiniFeedbackPreview(writeFB.texture);
    }
  }

  private updateMiniFeedbackPreview(fbTexture: THREE.Texture): void {
    if (!this.miniCanvas) return;
    const ctx = this.miniCanvas.getContext('2d');
    if (!ctx) return;

    this.miniBlitMat.map = fbTexture;
    this.renderer.setRenderTarget(this.miniRT);
    this.renderer.render(this.miniBlitScene, this.orthoCam);
    this.renderer.readRenderTargetPixels(
      this.miniRT,
      0,
      0,
      MINI_RES,
      MINI_RES,
      this.miniPixels,
    );
    this.renderer.setRenderTarget(null);

    if (!this.miniImageData) {
      this.miniImageData = ctx.createImageData(MINI_RES, MINI_RES);
    }
    const out = this.miniImageData.data;
    _heatColor.set(this.params.heatTint);

    const hr = _heatColor.r * 255;
    const hg = _heatColor.g * 255;
    const hb = _heatColor.b * 255;

    for (let y = 0; y < MINI_RES; y++) {
      const srcY = MINI_RES - 1 - y;
      for (let x = 0; x < MINI_RES; x++) {
        const srcIdx = (srcY * MINI_RES + x) * 4;
        const dstIdx = (y * MINI_RES + x) * 4;
        const cond = this.miniPixels[srcIdx] / 255;
        const heat = this.miniPixels[srcIdx + 1] / 255;
        const wave = this.miniPixels[srcIdx + 2] / 255;

        out[dstIdx] = Math.min(255, Math.round(14 + cond * 135 + heat * hr + wave * 120));
        out[dstIdx + 1] = Math.min(255, Math.round(14 + cond * 128 + heat * hg + wave * 110));
        out[dstIdx + 2] = Math.min(255, Math.round(18 + cond * 165 + heat * hb + wave * 195));
        out[dstIdx + 3] = 255;
      }
    }
    ctx.putImageData(this.miniImageData, 0, 0);
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.frameId);
    clearTimeout(this.frameId);

    const canvas = this.renderer.domElement;
    canvas.removeEventListener('pointermove', this.handlePointerMove);
    canvas.removeEventListener('pointerdown', this.handlePointerDown);
    window.removeEventListener('pointerup', this.handlePointerUp);
    canvas.removeEventListener('wheel', this.handleWheel);
    canvas.removeEventListener('webglcontextlost', this.handleContextLost);
    canvas.removeEventListener('webglcontextrestored', this.handleContextRestored);
    window.removeEventListener('resize', this.handleResize);

    if (this.mediaRecorder && this.mediaRecorder.state === 'recording') {
      this.mediaRecorder.stop();
    }
    this.webcam.stop();
    this.audio.dispose();

    disposeHandRig(this.leftRig);
    disposeHandRig(this.rightRig);
    this.faceRig.dispose();

    this.particlesMesh.geometry.dispose();
    (this.particlesMesh.material as THREE.Material).dispose();
    this.filamentGeometry.dispose();
    (this.filamentLine.material as THREE.Material).dispose();
    this.sparkNodes.geometry.dispose();
    (this.sparkNodes.material as THREE.Material).dispose();
    if (this.causticRibbons.length > 0) {
      this.causticRibbons[0].geometry.dispose();
      this.causticRibbonMats[0]?.map?.dispose();
    }
    for (const m of this.causticRibbonMats) m.dispose();
    for (const g of this.propGeometries) g.dispose();
    for (const m of this.propMaterials) m.dispose();
    this.chamberGrid.geometry.dispose();
    (this.chamberGrid.material as THREE.Material).dispose();
    this.backGlowPlane.geometry.dispose();
    const bgMat = this.backGlowPlane.material as THREE.MeshBasicMaterial;
    bgMat.map?.dispose();
    bgMat.dispose();

    this.quadGeo.dispose();
    this.fbMaterial.dispose();
    this.bloomThresholdMat.dispose();
    this.bloomBlurMat.dispose();
    this.compositeMaterial.dispose();
    this.miniBlitMat.dispose();

    this.sceneRT.dispose();
    this.fbA.dispose();
    this.fbB.dispose();
    this.bloomRT_A.dispose();
    this.bloomRT_B.dispose();
    this.miniRT.dispose();
    this.envRT?.dispose();

    this.renderer.dispose();
    if (canvas.parentElement === this.mountEl) {
      this.mountEl.removeChild(canvas);
    }
  }
}
