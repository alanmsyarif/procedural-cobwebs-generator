# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Primary audience: Blender 3D environment artists, VFX artists, and lookdev technical directors using Blender 5.2+ LTS.

Situation and job: They arrive at `docs/index.html` to evaluate whether Arachne's procedural spider webs hold up under close Cycles scrutiny (both grazing backlight and directional front-light, wide attic shots and 5 cm or 1:1 macro) and to learn how to install the extension, drive its generators, run the GPU tearing solver, and bake webs for final render or Alembic/USD export.

## Product Purpose

Arachne is an open-source Blender 5.2+ LTS extension that generates physically plausible Chaotic Cobwebs (*Theridiidae* 3D tangles), anatomical Orb Webs (*Araneidae* radial and spiral webs), and animated Web Shot volleys, simulates them on a native GPU XPBD tearing solver, and renders micron-scale spider silk via the Strandify Geometry Nodes modifier and energy-conserving Cycles/EEVEE shaders.

Success means an artist can inspect the real renders, confirm the material and dynamic weight hold up without procedural tells, install the extension with zero external Python setup, and produce production-ready cobwebs in minutes.

## Positioning

Arachne runs completely inside Blender 5.2+ LTS with zero third-party Python dependencies and native OpenGL and Vulkan compute shaders (all 10 GLSL kernels within the 8-image and 8-`vec4` push-constant hardware budget). It solves static Force Density equilibrium, heterogeneous BVH-settled dust mass loading (up to 7.5x vertex inertia), divergence-free 3D curl wind, viscoelastic tearing, and micron-scale Bezier cusp / dust / glue-pearl geometry purely procedurally without external texture libraries or card proxies.

## Operating Context

- Software environment: Blender 5.2+ LTS (Cycles AgX and EEVEE, OpenGL and Vulkan compute backends, Geometry Nodes, Alembic/USD export).
- Workflow in Blender: 3D View Sidebar (N) -> Arachne panel -> Generate Web -> Add GPU Solver -> Add Strandify -> preview live playback -> Bake Web for Render before final frame rendering or cache export.
- Documentation context: `docs/index.html` is a standalone, offline-capable static documentation and render gallery page bundled in the repository (`docs/`) for GitHub Pages and local inspection, excluded from the distributed Blender extension zip (`dist/arachne-4.6.3.zip`).

## Capabilities and Constraints

- Non-negotiable technical constraints:
  - Zero external Python dependencies (pure Blender Python API + bundled NumPy only).
  - Blender 5.2+ LTS native OpenGL and Vulkan compute shader parity.
- Confirmed functional scope (v4.6.3):
  - Three generators: Chaotic Cobweb (structural bridge cables, Gumfoot trap lines, taut micro-lacework, up to 5 FDM-relaxed tulle-lace sheet pockets, localized anchor-detachment drape), Orb Web (3-zone anatomy, eccentric upper hub, concave FDM outer frame, radial-cusped capture spirals with polydisperse glue pearls), and Web Shot (multi-burst animated projectiles with depsgraph tracking and two-way rigid-body pull).
  - Physics: Edge-colored Gauss-Seidel XPBD, unilateral tension-only silk, plastic creep, viscoelastic recoil hysteresis, heterogeneous dust mass-loading, 3D curl wind, sphere and baked 3D Mesh SDF collisions, and render-thread-safe loose-vertex cache baking.
  - Rendering: Strandify Geometry Nodes modifier (v35) with `BEZIER AUTO/VECTOR` junction cusps, camera-distance sub-pixel coverage clamping, angular frosted dust motes, junction micro-clots, and strictly energy-conserving Silk (v21), Dust (v18), Glue (v6), and Dew (v4) shaders (zero `AddShader`).
- Distribution: Licensed under `SPDX:GPL-3.0-or-later`; extension archive excludes `docs/`, `images/`, `PRODUCT.md`, `.impeccable/`, and test scripts.

## Brand Commitments

- Product name: Arachne (maintainer: Amsy).
- Voice: Direct, technically grounded, evidence-first engineering and lookdev tone; cite real measured metrics and unedited Cycles renders rather than marketing superlatives.
- Attribution: Credit Chang & Luoh (Pixar, SIGGRAPH Talks 2019) and Thomas Kole where physics heritage is noted.

## Evidence on Hand

- Seven unedited Blender 5.2 LTS Cycles (AgX) renders in `docs/images/`:
  - `docs/images/photo_attic_backlight.png` (grazing backlit timber rafters cobweb)
  - `docs/images/photo_attic_frontlight.png` (directional daylight front-lit cobweb)
  - `docs/images/photo_macro_garland.png` (5 cm macro silk and frosted micro-dust)
  - `docs/images/photo_macro_pocket.png` (5 cm macro FDM-relaxed tulle-lace sheet pocket)
  - `docs/images/photo_orb_backlight.png` (full-frame backlit Orb Web)
  - `docs/images/photo_orb_macro.png` (1:1 macro Orb Web capture spiral and glue pearls)
  - `docs/images/photo_weight_motion_strip.png` (2x3 GPU XPBD dynamic weight comparison across frames 1, 12, and 24)
- Automated verification suites in the repo root: `test_shot.py`, `test_cobweb.py`, and `test_photoreal.py`, plus raw EXR White-Furnace linear energy check (`max = 1.0039`, `p99.5 = 1.0000`) and Blender 5.2 OpenGL/Vulkan UI verification.
- Absences that future work must not fabricate: no user testimonials, no third-party studio logos, no benchmark comparisons against competing commercial add-ons, and no pricing tiers (free open-source extension).

## Product Principles

1. **Visual proof before prose**: Show unedited Cycles plates across both grazing backlight and front-light, wide and macro, so lookdev artists can judge material truth immediately.
2. **Physical mechanisms over decorative claims**: Explain parameters in terms of real force balance, mass loading, and optical behavior rather than vague adjectives.
3. **Zero-friction Blender-native delivery**: Preserve zero external Python dependencies and clean OpenGL/Vulkan parity; never inflate the installable extension zip with documentation or sample assets.
4. **Honest verification boundaries**: Report real measured test outputs and known Blender workflow constraints (such as baking before final render and solver lock while live simulation is active).
