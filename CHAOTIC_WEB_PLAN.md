# Chaotic Cobweb Realism — Improvement Plan

> **Scope principle: deeper, not bigger.** No new web modes, no UI bloat, no unrelated particle or creature systems. Every change deepens the coupled **topology → pre-stress equilibrium → silk constitutive mechanics → low-Re aerodynamics** pipeline of `CHAOS` mode while keeping Orb Web, Web Shot, and saved `.blend` files 100% backward-compatible.

---

## Diagnosis & Design Foundations

### Current Limitations
The current Chaotic Cobweb implementation in [`generator.py`](generator.py#L651-L978) and [`gpu_native.py`](gpu_native.py#L121-L253) adapts two secondary CG summaries (Chang & Luoh's *Toy Story 4* SIGGRAPH Talk and Thomas Kole's Geometry Nodes cobwebs):

1. **Decoupled geometry and equilibrium:** `_build_cobweb` splits straight lines in place and hangs an independent `sin(pi * t) * droop` bow on each sub-segment. Real 3D tangle webs (*Theridiidae*) are pre-stressed tension networks whose resting geometry satisfies vector force equilibrium ($\sum \mathbf{T}_i = \mathbf{0}$) at every interior Y-junction.
2. **Homogeneous linear silk:** Every edge uses the same `rest_slack`, the same unweighted Jacobi relaxation (`acc / float(alive) * p3.w`), unit vertex mass, and one global `tear_threshold`. Real cobwebs rely on mechanical heterogeneity — stiff load-bearing scaffolding cables, compliant hyper-extensible tangle fill with ~60–70% viscoelastic unloading hysteresis, and weakly anchored vertical *gumfoot* trap lines that pop off the substrate before the frame fails.
3. **Wrong aerodynamic regime:** Micro-filaments operate at low Reynolds number ($Re \ll 1$), where anisotropic slender-body Stokes drag ($c_\perp \approx 2 c_\parallel$) dominates inertia. `_INTEGRATE` currently uses isotropic damping plus per-vertex white-noise hash turbulence (`n1(P, t, seed)`), injecting spatially uncorrelated jitter instead of coherent, divergence-free draughts.
4. **Discretization-coupled stiffness:** Unweighted valence-averaged Jacobi PBD makes high-valence junctions artificially soft and couples effective stiffness to `cobweb_detail`, `iterations`, and `substeps`.

### Primary Reference Foundations
- **3D tangle-web micro-CT graph reconstructions** (Su, Qin & Buehler, *J. R. Soc. Interface* 2018 / *Nature Communications* 2021): vertex-degree distributions dominated by degree-3 Y-junctions, heavy-tailed span lengths, and vertical zone stratification.
- **Spider silk nonlinear tensile & hysteresis curves** (Cranford, Tarakanova, Pugno & Buehler, *Nature* 2012): 4-regime J-curve (initial stiffness → yield softening plateau → strain stiffening → fracture), ~65% cyclic hysteresis, and sacrificial attachment-disc failure.
- **Primary numerical formulations:** Schek (1974) **Force Density Method (FDM)** for static cable-net form-finding; Macklin et al. (*MIG* 2016) **XPBD** for discretization-invariant compliance; and **slender-body Stokes drag** in a 3D divergence-free curl-noise velocity field.

---

## Hard Technical Constraints

- **GLSL Compute Budgets ([`gpu_native.py`](gpu_native.py)):**
  - Strict **≤ 8 × `vec4` (128-byte)** push-constant limit per kernel (Vulkan minimum + OpenGL `_push_names` filtering).
  - Strict **≤ 8 image bindings** per compute shader (OpenGL 4.3 `GL_MAX_COMPUTE_IMAGE_UNIFORMS` guaranteed minimum).
- **Zero External Dependencies:** Pure Python + NumPy + Blender native `gpu` module (no SciPy or third-party packages).
- **Full Backward Compatibility:** All new mesh attributes are optional `swf_*` attributes written by Chaotic Cobweb; Orb Web, Web Shot, and legacy `.blend` files fall back cleanly to existing defaults.

---

## Architecture Overview

```mermaid
flowchart LR
    A["generator.py\n(_build_cobweb_core + _solve_fdm)"] -->|"3-zone topology + FDM equilibrium\n+ optional swf_* material attrs"| B["gpu_native.py\n(GLSL Compute Kernels)"]
    B -->|"_INTEGRATE: 3D curl-noise + low-Re exp drag\n_SOLVE_EDGE + _SOLVE_VERT: scaled-Jacobi XPBD\n_BREAK_PINS + _TEAR: sacrificial release + yield"| C["strandify.py\n(swf_rad_scale coupling)"]
    A -->|"swf_rad_scale"| C
    A & B --> D["test_cobweb.py\n(6 Quantitative Benchmarks + Blender Headless)"]
```

---

## Phase 1 — Shared Attributes & Metadata

**Files:** [`constants.py`](constants.py), [`__init__.py`](__init__.py), [`blender_manifest.toml`](blender_manifest.toml)

Add optional `swf_*` mesh attributes written by Chaotic Cobweb:

| Constant | Attribute | Domain / Type | Purpose |
|---|---|---|---|
| `A_SILK_CLASS` | `swf_silk_class` | `EDGE` / `INT` | `0` = Frame/Dragline, `1` = Tangle Fill, `2` = Gumfoot Trap |
| `A_COMPLIANCE` | `swf_compliance` | `EDGE` / `FLOAT` | Per-unit-length compliance $1/(EA)$; multiplied by sub-edge $L_0$ in solver for `cobweb_detail` invariance |
| `A_TEAR_SCALE` | `swf_tear_scale` | `EDGE` / `FLOAT` | Excess-strain tear multiplier: tears at $1 + (\text{tear\_threshold} - 1) \cdot s$ |
| `A_YIELD_STRAIN` | `swf_yield_strain` | `EDGE` / `FLOAT` | Onset strain $\varepsilon_y$ for silk J-curve softening + plastic creep |
| `A_HYSTERESIS` | `swf_hysteresis` | `EDGE` / `FLOAT` | Longitudinal viscoelastic unloading damping in `[0, 1]` |
| `A_PIN_BREAK` | `swf_pin_break` | `POINT` / `FLOAT` | Dimensionless, scale-invariant anchor breakaway tension (`0` = permanent) |
| `A_RAD_SCALE` | `swf_rad_scale` | `POINT` / `FLOAT` | Structural thickness multiplier consumed by `strandify.py` |
| `A_DRAG_SCALE` | `swf_drag_scale` | `POINT` / `FLOAT` | Low-$Re$ slender-body drag weight (scales inversely with radius) |

Bump version cleanly across `constants.py` (`BUILD`), `__init__.py` (`bl_info["version"]`), and `blender_manifest.toml` (`version`), and exclude `/test_cobweb.py` from the build zip.

---

## Phase 2 — Coupled Form-Finding & 3-Zone Topology

**Files:** [`generator.py`](generator.py#L651-L978), [`ui.py`](ui.py#L204-L217)

Factor cobweb construction into pure-NumPy/Python module-scope functions (`_solve_fdm`, `_build_cobweb_core`) accepting a `raycast` callback so `test_cobweb.py` can execute the exact production builder without `bpy`.

### 2.1 Lean Parameter Additions
Add two high-leverage controls under `CHAOS` mode:
- `cobweb_gumfoot` (`0.0..1.0`, default `0.35`): Density of vertical breakaway trap lines to substrate surfaces below.
- `cobweb_age` (`0.0..1.0`, default `0.25`): Continuous axis from fresh, taut *Theridiidae* cobweb (`0.0`) to aged, dusty attic drapes (`1.0`).

### 2.2 O(1) Crevice-Biased & Stratified Anchoring
- Draw a fixed candidate pool (`max(cobweb_initial * 6, 96)` area-weighted surface samples — O(1) regardless of scene triangle count).
- Cast 5 short hemisphere probe rays (`span * 0.65`) per candidate to score local concavity/crevice enclosure (`0..1`).
- Weight local/corner anchors by `0.18 + 2.8 * crevice` plus a mild upper-Z preference so scaffolding naturally nests in corners/eaves while preserving `cobweb_bridge` gap spanning.

### 2.3 3-Zone Functional Graph + Spider Edge-Walking
- **Zone 0 — Frame / Scaffolding (`SILK_FRAME`):** `cobweb_initial` primary corner and bridge cables; permanent pins (`pin_break = 0.0`), high force density ($q_0 \approx 3.2$), low compliance, strong tear scale (`1.45`), thick radius (`1.38`).
- **Zone 1 — Valence-Capped Tangle Mesh (`SILK_TANGLE`):**
  - Track vertex degree `deg` on the coarse graph.
  - **Spider edge-walking:** After landing on and splitting a target segment (creating a degree-3 Y-junction), the spider walks a random fraction `u ~ U(0.2, 0.8)` along an incident half-edge ~85% of the time before launching its next thread, leaving the landing node at degree 3 instead of immediately bumping it to degree 4. Never launch from or snap onto interior nodes with `deg >= 4`.
  - Lower force density ($q_1 \approx 0.85$), ~10× higher compliance, hyper-extensible tear scale (`2.15`), high hysteresis (`0.72`), fine radius (`0.58`), high air drag.
- **Zone 2 — Gumfoot Vertical Trap Lines (`SILK_GUMFOOT`):**
  - Sample lower-zone tangle spans (bottom 65% of web height), split a Y-junction, and cast downward rays within a $\pm 14^\circ$ gravity cone.
  - Surface hits create pre-tensioned vertical trap threads ($q_2 \approx 1.65$) with weak breakaway bottom pins (`pin_break ≈ 0.09`, scale-invariant) that pop off the substrate when brushed.

### 2.4 Force Density Method (FDM) Static Equilibrium (`_solve_fdm`)
- Before subdividing by `cobweb_detail`, solve the sparse SPD linear system on the coarse junction graph using Jacobi-preconditioned Conjugate Gradient in pure NumPy:

$$(L_q)\mathbf{x}_{\text{free}} = \mathbf{f}_{\text{grav}} - (L_{q,\text{fp}})\mathbf{x}_{\text{pin}}$$

- Every free junction settles into 3D tension equilibrium ($\sum q_{ij}(\mathbf{x}_j - \mathbf{x}_i) + \mathbf{f}_i = \mathbf{0}$), curving primary frames subtly under tangle load and eliminating the frame-1 collapse pop.
- Guard relaxed interior points against surface penetration via `_buried`.

### 2.5 Tension-Coupled Parabolic Catenary Subdivision
- Replace arbitrary `sin(pi * t) * droop` with small-sag parabolic interpolation $4 t (1 - t) d$ where sag $d$ scales by class (`frame: 0.18`, `gumfoot: 0.06`, `tangle: 1.0`), horizontal projection $\sqrt{1 - (\Delta z / L)^2}$ (vertical gumfoot lines stay straight), and `cobweb_age`.
- Propagate edge/point attributes across subdivided spans, reinforcing junction `rad_scale` from the max of incident classes.

---

## Phase 3 — Physically Grounded Silk & Aerodynamics Solver

**File:** [`gpu_native.py`](gpu_native.py)

### 3.1 Texture Layout (Strictly ≤ 8 Image Bindings & ≤ 8 × `vec4` Push Constants)
- Upgrade `incOff` from `RG32F` to `RGBA32F`: `(start, count, inv_mass, drag_scale)`.
  - Compute `inv_mass` from incident half-edge lengths $\times$ `rad_scale²` so total strand mass is invariant to `cobweb_detail` and heavy draglines carry realistic inertia.
- Add `edgeMat` (`RGBA32F`, `M_EDGES`): `(compliance_len, tear_mult, yield_strain, hysteresis)` where `compliance_len = compliance * rest_len` (series-spring subdivision invariance: $\sum \alpha_k = L / EA$).
- Add `edgeLam` (`RG32F`, `M_EDGES`): `(lambda, dlambda)` per-substep XPBD Lagrange multipliers (zeroed each substep).
- Add `pinBreak` (`R32F`, `N_POINTS`): per-point anchor breakaway threshold (`0.0` = permanent).

| Kernel | Image Bindings (Limit: 8) | Push Constants (Limit: 8) |
|---|---|---|
| `_INTEGRATE` | `posA, prevI, edges, incOff, incLst` (**5**) | `p1..p3` (**3**) |
| `_SOLVE_EDGE` | `posIn, prevI, edges, edgeMat, edgeLam, incOff` (**6**) | `p1, p3, p6` (**3**) |
| `_SOLVE_VERT` | `posIn, posOut, prevI, edges, edgeLam, incOff, incLst, sdf` (**8**) | `p1..p8` (**8**) |
| `_BREAK_PINS` | `posA, edges, edgeMat, incOff, incLst, pinBreak` (**6**) | `p5` (**1**) |
| `_TEAR` | `posA, edges, edgeMat` (**3**) | `p5` (**1**) |

### 3.2 Scaled-Jacobi XPBD + Silk J-Curve + Viscoelastic Hysteresis (`_SOLVE_EDGE` + `_SOLVE_VERT`)
- **Two-pass race-free XPBD:**
  - `_SOLVE_EDGE` computes scaled-Jacobi $\Delta\lambda_e = \omega_e \frac{-C_e - \tilde{\alpha}_{\text{eff}} \lambda_e - \gamma_e v_{\text{rel}} \Delta t}{(1 + \gamma_e)(w_a + w_b) + \tilde{\alpha}_{\text{eff}}}$ with $\omega_e = \frac{1}{\max(d_a, d_b)}$ (Gershgorin-stable for arbitrary valence), clamping $\lambda_e \le 0$ for unilateral silk (unclamped if `resist_compression`).
  - **Nonlinear J-curve:** Below $\varepsilon_y$: stiff initial modulus ($\alpha_e$); yield plateau ($\varepsilon_y \to 2.5\varepsilon_y$): soft compliance ($4\alpha_e$); strain hardening ($> 2.5\varepsilon_y$): stiffened ($0.35\alpha_e$).
  - **Unloading hysteresis:** When unloading ($v_{\text{rel}} < 0$ while stretched), soften restoring stiffness by $(1 - 0.65 h)$ and apply longitudinal Rayleigh damping along $\hat{\mathbf{d}}$, dissipating $> 60\%$ strain energy so torn threads arrest cleanly without ringing.
  - `_SOLVE_VERT` gathers $\sum_{e \ni i} w_i \Delta\lambda_e \hat{\mathbf{n}}_{i,e}$ (fixed point $-C_e = \tilde{\alpha}_{\text{eff}} \lambda_e$, invariant to `iterations` and `cobweb_detail`) and resolves sphere/SDF collision + stickiness.
  - **Legacy fast path:** When `compliance == 0` and `hysteresis == 0` (Orb Web, Web Shot, legacy `.blend`), behavior preserves the existing unilateral projection.

### 3.3 Plastic Yield Creep & Sacrificial Anchor Release (`_BREAK_PINS` + `_TEAR`)
- `_BREAK_PINS` sums dimensionless strain-weighted pull $\|\sum k_e \max(\varepsilon_e, 0)\hat{\mathbf{d}}_e\|$ at pinned vertices with `pinBreak > 0`. Exceeding `pinBreak` demotes `posA.w` from `1.0` to `0.0`, releasing gumfoot/secondary anchors cleanly so the strand recoils upward.
- `_TEAR` applies per-edge ultimate strain `1.0 + (tear_threshold - 1.0) * tear_mult` and mild permanent rest-length creep when strain exceeds `yield_strain` (plastic energy absorption, capped to prevent runaway elongation).

### 3.4 Coherent 3D Curl-Noise Wind & Exponential Low-Re Slender-Body Drag (`_INTEGRATE`)
- Replace per-vertex white-noise `n1(P, t, seed)` with a smooth $C^1$ quintic-interpolated 3D value-noise **curl field** $\mathbf{u}_{\text{turb}} = \nabla \times \boldsymbol{\psi}(\mathbf{x}, t)$ so gusts are divergence-free and sweep across the web in coherent travelling waves.
- When `drag_scale > 0` (Chaotic Cobweb), estimate local tangent $\hat{\mathbf{t}}_i$ from incident intact edges and apply unconditionally stable exponential slender-body Stokes drag on $\mathbf{v}_{\text{rel}} = \mathbf{v} - \mathbf{u}_{\text{air}}$:

$$\mathbf{v}_{\text{new}} = \mathbf{u}_{\text{air}} + \mathbf{v}_\parallel e^{-k_\parallel \Delta t} + \mathbf{v}_\perp e^{-k_\perp \Delta t}, \qquad k_\perp = 2 k_\parallel$$

### 3.5 Topology-Aware Deterioration
- When `g.deteriorate > 0` on a Chaotic Cobweb (`A_SILK_CLASS` present), sever whole non-frame spans (at mid-span or by releasing secondary pins) instead of deleting random isolated micro-edges — producing hanging severed filaments that drape naturally during pre-warm rather than floating stubs.

---

## Phase 4 — Mechanical-to-Visual Coupling

**File:** [`strandify.py`](strandify.py)

- Read optional `swf_rad_scale` (`POINT` float) in `_build_group()`, defaulting to `1.0` when absent (guarded via `> 0.001` switch because Blender returns `0.0` for missing named float attributes).
- Multiply it into the curve radius chain alongside `Radius Variation` and `Radius Taper`, bumping `STRANDIFY_VERSION` (`12 → 13`).
- Structural frame draglines visibly read thicker than fine interior tangle mesh, matching their simulated mass and drag.

---

## Phase 5 — Quantitative Verification & Documentation

**Files:** `test_cobweb.py`, [`README.md`](README.md), [`CHANGELOG.md`](CHANGELOG.md)

### Objective Pass Criteria (`test_cobweb.py`)
1. **Graph Topology:** $\ge 75\%$ degree-3 interior Y-junctions, max interior valence $\le 5$, heavy-tailed span ratio, non-zero gumfoot lines on a corner+floor fixture.
2. **Static Equilibrium:** FDM force-balance residual $< 0.02$ at build; minimal still-air frame-0→10 RMS drift with zero collapse pop.
3. **Discretization Invariance:** Mid-span sag and anchor reaction force drift $< 8\%$ across `cobweb_detail = 2` vs `5` and `iterations = 12` vs `32`.
4. **Snap-Recoil Hysteresis:** Severed pre-tensioned strand dissipates $> 60\%$ tip kinetic energy in cycle 1 and arrests within $\le 2$ half-cycles.
5. **Cranford Localized-Damage Robustness:** Probe sphere swept through 15% of web volume releases gumfoot/tangle elements locally while $\ge 70\%$ of primary frame anchors survive.
6. **Aerodynamic Coherence & Anisotropy:** Spatial velocity autocorrelation $R(r) > 0.7$ within one eddy scale (vs. $\approx 0$ for white-noise `n1`), and transverse velocity damps $\sim 2\times$ faster than tangential velocity.
7. **GLSL & Regression Checks:** Audit every compute shader for $\le 8$ image bindings and $\le 8$ push constants via `_push_names`; run existing [`test_shot.py`](test_shot.py); run Blender 5.2+ headless integration test (`blender --background --python`) verifying addon registration, Chaotic/Orb/Shot generation, attributes, and Strandify evaluation.
