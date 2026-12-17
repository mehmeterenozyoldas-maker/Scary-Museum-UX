export const FULLSCREEN_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

/**
 * Ping-pong condensation, droplet runoff, finger-writing & stress micro-fracture shader (`feedback1` TOP).
 * R = Condensation moisture + downward weeping droplet beads
 * G = Arterial thermal heat bloom + persistent written trail warmth
 * B = Refractive velocity streaks, shockwaves & self-healing stress micro-fractures
 * A = Melted contact clear-window & continuous capsule finger-writing stroke mask
 */
export const FEEDBACK_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform sampler2D uPrevTex;
  uniform vec2 uTexelSize;
  uniform float uPersistence;
  uniform float uDiffusion;
  uniform float uEvaporation;
  uniform float uDropletIntensity;
  uniform float uCrystalGrowth;
  uniform float uDt;
  uniform float uTime;
  uniform float uAspect;

  // Up to 10 fingertips: xy = UV (0..1), z = contact intensity (0..1), w = speed
  uniform vec4 uFingertips[10];
  uniform vec4 uPalm; // xy = UV, z = proximity/press, w = velocity
  // Face breath condensation: xy = mouth UV, z = breath pulse (0..1), w = face proximity (0..1)
  uniform vec4 uFaceBreath;
  // Up to 3 shockwave rings: xy = center UV, z = radius, w = strength
  uniform vec4 uShockwaves[3];
  // Continuous capsule finger-writing stroke segment
  uniform vec2 uWriteA;
  uniform vec2 uWriteB;
  uniform float uWriteActive; // 0..1
  // Stress micro-fracture trigger: xy = center UV, z = intensity (0..1)
  uniform vec3 uFracture;

  varying vec2 vUv;

  float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  // Procedural radial crystalline crack line pattern
  float crackPattern(vec2 uv, vec2 center) {
    vec2 d = (uv - center) * vec2(uAspect, 1.0);
    float r = length(d);
    if (r > 0.34) return 0.0;
    float ang = atan(d.y, d.x);
    float rays = abs(sin(ang * 7.0 + sin(r * 42.0) * 1.4));
    float subRays = abs(cos(ang * 13.0 - r * 26.0));
    float branch = smoothstep(0.92, 0.995, rays) + smoothstep(0.95, 0.998, subRays) * 0.65;
    float radialFade = (1.0 - smoothstep(0.02, 0.34, r)) * smoothstep(0.008, 0.03, r);
    return clamp(branch * radialFade, 0.0, 1.0);
  }

  void main() {
    // Subtle upward thermal convection + anisotropic gravity droplet runoff
    vec2 driftUv = vUv - vec2(0.0, uTexelSize.y * 0.42);
    vec2 d = uTexelSize * (1.0 + uDiffusion * 2.5);

    vec4 c0 = texture2D(uPrevTex, driftUv);
    vec4 cL = texture2D(uPrevTex, driftUv - vec2(d.x, 0.0));
    vec4 cR = texture2D(uPrevTex, driftUv + vec2(d.x, 0.0));
    vec4 cU = texture2D(uPrevTex, driftUv + vec2(0.0, d.y));
    vec4 cD = texture2D(uPrevTex, driftUv - vec2(0.0, d.y));

    vec4 diffused = mix(c0, (c0 * 2.0 + cL + cR + cU + cD) / 6.0, 0.24 + uDiffusion * 0.52);

    // Gravity droplet advection: dense moisture beads slowly weep downward along cleared glass
    vec2 dropSampleUv = clamp(vUv + vec2(0.0, uTexelSize.y * (1.4 + uDropletIntensity * 3.2)), 0.001, 0.999);
    float aboveMoisture = texture2D(uPrevTex, dropSampleUv).r;
    float beadNoise = hash12(floor(vUv * vec2(120.0, 80.0)) + vec2(floor(uTime * 1.5), 0.0));
    float dropletPull = smoothstep(0.46, 0.88, aboveMoisture) * uDropletIntensity * (0.28 + 0.42 * beadNoise);
    diffused.r = max(diffused.r, aboveMoisture * dropletPull * 0.92);

    // Anisotropic dendritic frost crystal growth along cooling moisture rims
    float maxNeighborR = max(max(cL.r, cR.r), max(cU.r, cD.r));
    float crystalMask = smoothstep(0.08, 0.55, maxNeighborR) * (1.0 - smoothstep(0.18, 0.72, c0.g));
    float crystalNoise = hash12(floor(vUv * vec2(210.0, 160.0)) + vec2(floor(uTime * 0.6), 3.0));
    float crystalAdvance = maxNeighborR * crystalMask * uCrystalGrowth * (0.045 + 0.085 * crystalNoise) * (uDt * 60.0);
    diffused.r = clamp(max(diffused.r, diffused.r + crystalAdvance * 0.22), 0.0, 1.0);
    diffused.b = clamp(diffused.b + crystalAdvance * 0.46, 0.0, 1.0);

    // Organic evaporation & slower trail decay when written
    float decayBase = mix(0.948, 0.994, uPersistence);
    float evapFactor = clamp(decayBase - uEvaporation * 0.021 * (uDt * 60.0), 0.85, 0.996);
    float heatDecay = clamp(evapFactor - 0.006, 0.82, 0.993);
    float waveDecay = clamp(evapFactor - 0.024, 0.74, 0.978);
    // Written strokes evaporate ~2.5x slower so words remain legible
    float writeMaskDecay = clamp(mix(evapFactor, 0.9955, clamp(diffused.a * 1.15, 0.0, 1.0)), 0.88, 0.9965);

    vec4 state = vec4(
      diffused.r * evapFactor,
      diffused.g * heatDecay,
      diffused.b * waveDecay,
      diffused.a * writeMaskDecay
    );

    float grain = (hash12(vUv * 412.0 + fract(uTime * 0.37)) - 0.5) * 0.004;
    state.rgb = max(vec3(0.0), state.rgb + grain);

    // Stamp 10 fingertips (Left + Right hands)
    vec2 aspectScale = vec2(uAspect, 1.0);
    for (int i = 0; i < 10; i++) {
      vec4 tip = uFingertips[i];
      if (tip.z > 0.01) {
        vec2 delta = (vUv - tip.xy) * aspectScale;
        float dist = length(delta);
        float contactSpot = exp(-dist * dist * 1350.0) * tip.z;
        float softMist = exp(-dist * dist * 210.0) * tip.z * 0.25;

        state.r = max(state.r, clamp(state.r + (contactSpot * 0.48 + softMist), 0.0, 1.0));
        state.g = clamp(state.g + contactSpot * 0.54 + softMist * 0.34, 0.0, 1.0);
        state.b = clamp(state.b + (contactSpot * tip.w * 0.65 + softMist * tip.w * 0.42), 0.0, 1.0);
        state.a = max(state.a, contactSpot);
      }
    }

    // Continuous capsule SDF stroke for crisp Glass Finger-Writing
    if (uWriteActive > 0.02) {
      vec2 pa = (vUv - uWriteA) * aspectScale;
      vec2 ba = (uWriteB - uWriteA) * aspectScale;
      float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
      float segDist = length(pa - ba * h);
      float inkCore = exp(-segDist * segDist * 3400.0) * uWriteActive;
      float inkHalo = exp(-segDist * segDist * 480.0) * uWriteActive * 0.35;

      state.a = max(state.a, clamp(inkCore * 1.15, 0.0, 1.0));
      state.r = clamp(state.r + inkCore * 0.62 + inkHalo * 0.4, 0.0, 1.0);
      state.g = clamp(state.g + inkCore * 0.72 + inkHalo * 0.35, 0.0, 1.0);
      state.b = clamp(state.b + inkCore * 0.45, 0.0, 1.0);
    }

    // Soft palm condensation breath
    if (uPalm.z > 0.02) {
      vec2 pDelta = (vUv - uPalm.xy) * aspectScale;
      float pDist = length(pDelta);
      float palmMist = exp(-pDist * pDist * 68.0) * uPalm.z * 0.16;
      state.r = clamp(state.r + palmMist * 0.24, 0.0, 1.0);
      state.g = clamp(state.g + palmMist * 0.28, 0.0, 1.0);
    }

    // Approaching human face warm breath fog bloom + cool rim crystal nucleation
    if (uFaceBreath.w > 0.22 && uFaceBreath.z > 0.04) {
      vec2 fDelta = (vUv - uFaceBreath.xy) * vec2(uAspect * 0.85, 0.92);
      float fDist = length(fDelta);
      float breathCloud = exp(-fDist * fDist * 32.0) * uFaceBreath.z * uFaceBreath.w * 0.21;
      float outerCrystalRim = exp(-pow(fDist - 0.14, 2.0) * 140.0) * uFaceBreath.w * uCrystalGrowth * 0.26;
      state.r = clamp(state.r + breathCloud + outerCrystalRim * 0.45, 0.0, 1.0);
      state.g = clamp(state.g + breathCloud * 0.58, 0.0, 1.0);
      state.b = clamp(state.b + outerCrystalRim, 0.0, 1.0);
    }

    // Expanding dual-hand refractive shockwaves
    for (int j = 0; j < 3; j++) {
      vec4 sw = uShockwaves[j];
      if (sw.w > 0.01) {
        vec2 sDelta = (vUv - sw.xy) * aspectScale;
        float sDist = length(sDelta);
        float ring = exp(-pow(sDist - sw.z, 2.0) * 1400.0) * sw.w;
        state.b = clamp(state.b + ring * 0.92, 0.0, 1.0);
        state.r = clamp(state.r + ring * 0.36, 0.0, 1.0);
      }
    }

    // Crystalline stress micro-fractures on heavy compression
    if (uFracture.z > 0.05) {
      float crack = crackPattern(vUv, uFracture.xy) * uFracture.z;
      state.b = clamp(state.b + crack * 0.88, 0.0, 1.0);
      state.r = clamp(state.r + crack * 0.25, 0.0, 1.0);
    }

    gl_FragColor = clamp(state, 0.0, 1.0);
  }
`;

/**
 * Selective HDR Bloom Threshold Pass: isolates emissive highlights, arterial embers,
 * shockwaves, and luminous finger-writing without washing out midtone skin.
 */
export const BLOOM_THRESHOLD_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform sampler2D uSceneTex;
  uniform sampler2D uFeedbackTex;
  uniform vec3 uHeatTint;
  uniform float uThreshold;

  varying vec2 vUv;

  void main() {
    vec3 col = texture2D(uSceneTex, vUv).rgb;
    vec4 fb = texture2D(uFeedbackTex, vUv);

    float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float softKnee = smoothstep(uThreshold * 0.86, uThreshold + 0.46, luma);
    vec3 sceneBloom = col * softKnee;

    // Feedback energy glow (thermal blush, shockwave rings, luminous carved strokes)
    vec3 fbGlow = uHeatTint * (fb.g * 0.26 + fb.a * 0.15) + vec3(0.72, 0.82, 1.0) * (fb.b * 0.34);

    gl_FragColor = vec4(sceneBloom + fbGlow, 1.0);
  }
`;

/**
 * Separable 9-tap Gaussian Blur Pass for velvety multi-radius HDR bloom.
 */
export const BLOOM_BLUR_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform sampler2D uSourceTex;
  uniform vec2 uDirection; // texelSize * radius * axis

  varying vec2 vUv;

  void main() {
    vec3 sum = texture2D(uSourceTex, vUv).rgb * 0.227027;
    sum += texture2D(uSourceTex, clamp(vUv + uDirection * 1.384615, 0.001, 0.999)).rgb * 0.316216;
    sum += texture2D(uSourceTex, clamp(vUv - uDirection * 1.384615, 0.001, 0.999)).rgb * 0.316216;
    sum += texture2D(uSourceTex, clamp(vUv + uDirection * 3.230769, 0.001, 0.999)).rgb * 0.070270;
    sum += texture2D(uSourceTex, clamp(vUv - uDirection * 3.230769, 0.001, 0.999)).rgb * 0.070270;
    gl_FragColor = vec4(sum, 1.0);
  }
`;

/**
 * Optical Frosted Glass Master Composite Shader (`displace1` MAT).
 * Combines elastic lens pressure bending, depth-parallax refraction, water droplet beads,
 * dynamic DOF focus rack, physical frosted bokeh, edge prism glow, and selective HDR bloom.
 */
export const FROSTED_GLASS_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform sampler2D uSceneTex;
  uniform sampler2D uFeedbackTex;
  uniform sampler2D uBloomTex;
  uniform vec2 uResolution;
  uniform float uTime;

  uniform float uFrostDensity;
  uniform float uRefraction;
  uniform float uDispersion;
  uniform float uIridescence;
  uniform float uBloomStrength;
  uniform float uDofStrength;
  uniform float uFocusDepth; // 0 (glass surface) .. 1 (human face behind frost)
  uniform vec3 uFrostTint;
  uniform vec3 uHeatTint;
  uniform vec4 uPalm; // xy = UV, z = press depth

  // Gesture weights (0..1)
  uniform float uPressWeight;
  uniform float uPinchWeight;
  uniform float uFistWeight;
  uniform float uSpreadWeight;
  uniform float uCrystalGrowth;
  uniform float uLensMode; // 0 = dermal, 1 = xray, 2 = thermal, 3 = hybrid
  uniform float uLowCost;

  varying vec2 vUv;

  float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  float valueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }

  vec3 thinFilmSpectrum(float phase) {
    return 0.5 + 0.5 * cos(phase + vec3(0.0, 2.094395, 4.18879));
  }

  vec3 acesFilm(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
  }

  vec3 thermalRamp(float t) {
    vec3 c0 = vec3(0.05, 0.04, 0.16);
    vec3 c1 = vec3(0.38, 0.09, 0.52);
    vec3 c2 = vec3(0.88, 0.24, 0.34);
    vec3 c3 = vec3(0.98, 0.72, 0.22);
    vec3 c4 = vec3(0.99, 0.97, 0.88);
    if (t < 0.28) return mix(c0, c1, t / 0.28);
    if (t < 0.56) return mix(c1, c2, (t - 0.28) / 0.28);
    if (t < 0.82) return mix(c2, c3, (t - 0.56) / 0.26);
    return mix(c3, c4, (t - 0.82) / 0.18);
  }

  void main() {
    vec4 fb = texture2D(uFeedbackTex, vUv);
    float condensation = fb.r;
    float heat = fb.g;
    float shockOrCrack = fb.b;
    float directContact = fb.a;

    // Dual-scale crystalline frost facets + etched frost veins
    vec2 aspect = vec2(uResolution.x / max(1.0, uResolution.y), 1.0);
    vec2 frostCoord = vUv * aspect * 225.0;
    float microA = valueNoise(frostCoord);
    float microB = valueNoise(frostCoord * 2.35 + vec2(17.1, 9.4));
    float veinBase = valueNoise(vUv * aspect * 18.0 + vec2(uTime * 0.014, -uTime * 0.01));
    float veinRidge = pow(1.0 - abs(veinBase * 2.0 - 1.0), 3.0);

    vec2 microNormal = vec2(microA - 0.5, microB - 0.5) + vec2(veinBase - 0.5) * 0.36;

    // Feedback condensation, droplet beads & crack gradients
    vec2 texel = 1.0 / max(uResolution, vec2(1.0));
    vec4 fbL = texture2D(uFeedbackTex, vUv - vec2(texel.x * 4.0, 0.0));
    vec4 fbR = texture2D(uFeedbackTex, vUv + vec2(texel.x * 4.0, 0.0));
    vec4 fbD = texture2D(uFeedbackTex, vUv - vec2(0.0, texel.y * 4.0));
    vec4 fbU = texture2D(uFeedbackTex, vUv + vec2(0.0, texel.y * 4.0));
    vec2 fbGrad = vec2(fbL.r - fbR.r, fbD.r - fbU.r);
    vec2 waveGrad = vec2(fbL.b - fbR.b, fbD.b - fbU.b);

    // Droplet bead lens curvature where moisture coalesces above 0.45
    float dropletBead = smoothstep(0.45, 0.85, condensation) * (1.0 - directContact * 0.6);

    // Elastic Glass Pressure Bending: subtle radial dimple beneath heavy palm/fist compression
    vec2 palmVec = (vUv - uPalm.xy) * aspect;
    float palmDist = length(palmVec);
    float bendForce = exp(-palmDist * palmDist * 14.0) * (uPalm.z * 0.7 + uFistWeight * 0.45) * uRefraction;
    vec2 pressureBend = -normalize(palmVec + vec2(0.0001)) * bendForce * 0.016;

    // Optical glass bevel refraction around perimeter
    vec2 edgeDist = min(vUv, 1.0 - vUv);
    float bevelBand = 1.0 - smoothstep(0.0, 0.035, min(edgeDist.x, edgeDist.y));
    vec2 bevelOffset = normalize(vUv - 0.5 + vec2(0.0001)) * bevelBand * 0.012;

    // Pinch & Finger-Writing clear sharp viewing windows through the frost
    float focusSharpness = 1.0 - uPinchWeight * 0.5 - directContact * 0.72;
    float effFrost = clamp(uFrostDensity * focusSharpness * (1.0 - heat * 0.28), 0.04, 1.0);

    vec2 baseDisplace = microNormal * (0.008 * uRefraction * effFrost)
      + fbGrad * (0.042 * (0.45 + uRefraction + dropletBead * 0.75))
      + waveGrad * (0.022 * (0.5 + uRefraction))
      + pressureBend
      + bevelOffset;

    // Chromatic prism dispersion attenuated on direct skin contact, amplified at melt/crack rims
    float haloEdge = length(fbGrad) * 2.4 + length(waveGrad) * 1.8;
    float dispAmount = (uDispersion * 0.0044 + uSpreadWeight * 0.005 + shockOrCrack * 0.0085 + haloEdge * 0.0035)
      * (0.35 + effFrost)
      * (1.0 - directContact * 0.74);
    vec2 dispDir = normalize(vUv - 0.5 + vec2(0.0001)) + fbGrad * 2.2 + waveGrad * 1.5;

    // Dynamic DOF rack + frosted bokeh gather
    float radialBlurBoost = length(vUv - 0.5) * uDofStrength * 0.007 * (0.35 + uFocusDepth * 0.85);
    float blurRadius = (0.0026 + effFrost * 0.012 + radialBlurBoost) * (1.0 - directContact * 0.7);
    vec3 accum = vec3(0.0);
    const int MAX_TAPS = 16;
    int taps = uLowCost > 0.5 ? 6 : 16;

    for (int i = 0; i < MAX_TAPS; i++) {
      if (i >= taps) break;
      float fi = float(i);
      float angle = fi * 2.3999632 + microA * 6.2831;
      float rad = sqrt((fi + 0.5) / float(taps)) * blurRadius;
      vec2 offset = vec2(cos(angle), sin(angle)) * rad + baseDisplace;

      float r = texture2D(uSceneTex, clamp(vUv + offset + dispDir * dispAmount, 0.002, 0.998)).r;
      float g = texture2D(uSceneTex, clamp(vUv + offset, 0.002, 0.998)).g;
      float b = texture2D(uSceneTex, clamp(vUv + offset - dispDir * dispAmount, 0.002, 0.998)).b;
      accum += vec3(r, g, b);
    }
    vec3 refracted = accum / float(taps);

    // Crystalline frost sheen + frost vein highlight + dendritic breath ice needles
    float coolingMask = clamp(condensation * (1.0 - heat * 0.65), 0.0, 1.0);
    float crystalNeedles = pow(abs(sin(frostCoord.x * 0.24 + veinBase * 6.5) * cos(frostCoord.y * 0.24 - microB * 5.2)), 4.0)
      * coolingMask * uCrystalGrowth;
    float frostSheen = (0.035 + effFrost * 0.13) * (0.62 + veinRidge * 0.38) * (1.0 - directContact * 0.65);
    vec3 frostColor = mix(refracted, uFrostTint * (0.12 + refracted * 0.56), frostSheen);
    frostColor += uFrostTint * (veinRidge * effFrost * 0.042 + crystalNeedles * 0.24) * (1.0 - directContact * 0.55);

    // Water droplet specular glints
    float dropHighlight = pow(max(0.0, dot(normalize(vec2(fbGrad.x, fbGrad.y + 0.015)), normalize(vec2(0.45, 0.85)))), 8.0);
    frostColor += vec3(0.88, 0.94, 1.0) * dropHighlight * dropletBead * 0.18;

    // Edge Prism Glow along melted contours, shockwaves & stress cracks
    vec3 irid = thinFilmSpectrum(veinRidge * 5.2 + haloEdge * 2.8 + shockOrCrack * 4.5 + uTime * 0.55 + vUv.x * 2.4);
    float prismMask = haloEdge * 0.095 + veinRidge * effFrost * 0.05 + shockOrCrack * 0.18 + crystalNeedles * 0.12;
    frostColor += irid * prismMask * uIridescence;
    frostColor += uFrostTint * (condensation * 0.075 + haloEdge * 0.08);
    frostColor += uHeatTint * (heat * 0.15 + directContact * 0.1);

    // Selective HDR Bloom composite
    vec3 hdrBloom = texture2D(uBloomTex, vUv).rgb;
    frostColor += hdrBloom * (uBloomStrength * 0.56);

    // Material Lens Post-Grading (X-Ray Radiograph / Thermal Infrared / Hybrid Rim)
    if (uLensMode > 0.5 && uLensMode < 1.5) {
      float xrayLuma = dot(frostColor, vec3(0.3, 0.52, 0.18));
      vec3 radiograph = mix(vec3(0.03, 0.06, 0.11), vec3(0.76, 0.93, 1.0), pow(clamp(xrayLuma * 1.18, 0.0, 1.0), 0.92));
      frostColor = mix(frostColor, radiograph, 0.72);
    } else if (uLensMode >= 1.5 && uLensMode < 2.5) {
      float sceneHeat = dot(refracted, vec3(0.34, 0.44, 0.22));
      float thermVal = clamp(sceneHeat * 0.85 + heat * 0.58 + directContact * 0.24 - condensation * 0.14, 0.0, 1.0);
      vec3 flir = thermalRamp(thermVal);
      frostColor = mix(frostColor, flir + hdrBloom * 0.22, 0.84);
    } else if (uLensMode >= 2.5) {
      frostColor += vec3(0.18, 0.24, 0.34) * (haloEdge * 0.35 + crystalNeedles * 0.2);
    }

    // Fist gesture deepens core shadow & cinematic vignette
    vec2 vigUv = vUv - 0.5;
    float vigDist = dot(vigUv, vigUv);
    float vignette = 1.0 - vigDist * (0.62 + uFistWeight * 0.72 + uDofStrength * 0.18);
    frostColor *= clamp(vignette, 0.16, 0.98);

    // ACES Filmic tone mapping + crisp scanner glass perimeter bevel highlight
    frostColor = acesFilm(frostColor);
    frostColor += uFrostTint * bevelBand * 0.14;

    gl_FragColor = vec4(frostColor, 1.0);
  }
`;
