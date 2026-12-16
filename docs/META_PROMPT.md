# Meta-Prompt: Visceral Frosted Glass — Dual-Hand Realism, Abstract Face Emergence & Optical VFX

## Creative & Technical Direction
Evolve the **Visceral Frosted Glass Hand** TouchDesigner + WebGL installation into a dual-hand, anatomically grounded, multi-layered optical sculpture where **two distinct articulated hands** and a **proximity-reactive abstract face** emerge from behind an etched, condensation-responsive glass pane.

## Core Architectural Pillars

### 1. Anatomical 3D Realism & Subsurface Translucency
- **Sculpted Multi-Part Hand Rig (`handRig.ts`)**: Upgrade the 25-bone WebXR hierarchy with thenar and hypothenar palm musculature, dorsal tendon contours, tapered lofted forearms (`LatheGeometry`), condyle-flared finger phalanges (24 radial segments), and keratin fingernail plates.
- **Procedural Dermal Micro-Relief**: Generate seamless `512x512` `CanvasTexture` bump and roughness maps with fine skin grain and dermal ridges (`anisotropy = maxAnisotropy`).
- **True Wrapped Subsurface Scattering (SSS)**: Inject view-dependent backlit arterial translucency and wrapped diffuse lighting via `MeshPhysicalMaterial.onBeforeCompile` so rim light bleeds warm crimson/lilac through finger silhouettes and glass-contact zones.

### 2. Dual-Hand Choreography & Independent Counterpoint
- **Always-Active Two Hands**: Render both `left` and `right` rigs simultaneously by default (`mirrorHand: true`), with selectable **Counterpoint** (organic phase offset, asymmetric gesture interplay, and opposing reach) vs. **Symmetry Lock** modes.
- **Webcam Dual-Region Tracking**: Partition webcam foreground silhouettes across left/right halves to track two real hands independently when Webcam mode is active.
- **Harmonic Bridge VFX**: Connect opposing fingertips with multi-harmonic standing-wave filaments and luminous midpoint plasma nodes as hands converge.

### 3. Proximity-Reactive Abstract Face Emergence (`faceRig.ts`)
- **Close-Range Trigger**: Estimate user proximity (`0..1`) via webcam upper-frame head/face area expansion, pointer scroll/hold glass-approach depth, Idle Choreography dramatic close-ups, or direct operator slider control.
- **Sculptural Relief + Orbital Constellation**: Construct a mathematical 3D facial relief mask (brow ridge, orbital hollows, nasal bridge, cheekbones, parted lips) paired with a 320-node luminous landmark constellation that glides forward toward the frosted pane (`z: -1.15 -> -0.22`) as proximity rises.
- **Warm Breath Condensation**: Periodically exhale soft thermal vapor blooms onto `feedback1` at mouth/nose UV coordinates when the face presses close to the cold glass.

### 4. Advanced Optical Frosted Glass & Caustic VFX (`shaders.ts`, `FrostedGlassEngine.ts`)
- **Dual-Scale Crystalline Frost**: Combine fine frosted micro-facets with organic cellular frost veins, thin-film spectral iridescence along condensation gradients, and perimeter optical bevel refraction.
- **Volumetric Sub-Glass Caustics**: Layer drifting additive caustic light ribbons behind the hands and face, inheriting full depth blur and RGB dispersion from the glass composite pass.
- **Zero-GC & Software-WebGL Fidelity**: Keep all per-frame math zero-allocation, maintain `isSoftwareGl` `afterDraw()` pacing, and ensure zero external asset 404s.
