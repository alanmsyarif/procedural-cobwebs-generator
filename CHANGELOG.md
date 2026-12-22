# Changelog

## 4.6.3

**FDM-relaxed tulle-lace cobweb sheets, junction-trapped dust clots & illustrated documentation site.**

- **Localized gossamer tulle-lace sheet pockets (`generator.py` Pass 5d).** Generates up to 5 well-separated irregular warp+weft spider-loom pockets on aged cobwebs (`age >= 0.18`), welded directly onto parent bounding spans, decayed with natural tear holes, and relaxed via local randomized-tension FDM so interior cells form organic taut gossamer membranes (`short_dev_max = 0.0014 m`, emergent drape `+0.130 m`, `300,641` evaluated attic polys).
- **Junction-trapped micro-clots & pinprick-free matte dust (`strandify.py` v35, `materials.py` Silk v21 / Dust v18).** Adds pyriform junction flare (`Radius Taper = 0.52`), welds matte dust micro-clots and dark organic detritus directly into aged interior junctions (`swf_junc AND NOT swf_pin AND dust > 0.42`, zero jitter), lowers along-strand dust crumb scale and muted attic-dust albedo `(0.26..0.52)` to eliminate wide-shot white pinprick sparkles, and tunes translucent dusty-veil coverage (`White-Furnace max = 1.0039`, zero `AddShader`).
- **Illustrated documentation page (`docs/index.html`, `docs/images/`, `README.md`).** Adds a self-contained darkfield documentation site with click-to-zoom Cycles render galleries, parameter reference tables, GPU physics breakdown, and verification metrics (excluded from the extension zip via `blender_manifest.toml`).

## 4.6.2

**Authentic tensioned spiderweb behavior & emergent gravity drape.** Eliminates hair-like loose strands and uniform per-edge procedural sag in Chaotic Cobweb while preserving Orb Web's photographic fidelity.

- **Interconnected tensioned lacework & emergent weighted FDM drape (`generator.py`).**
  - Removes parallel companion hair ribbons, loose hanging hair-tassel curtains, horizontal hair sway, and per-edge procedural parabola sag blasts (`short_dev_max = 0.0009 m` on spans `< 0.12 m`).
  - Restores a rich interconnected spider-spun skeleton (`48%` of `cobweb_steps`, steep rank FDM hierarchy `q = 4.2 -> 0.18`) layered with localized 3-wave taut micro-lacework (`0.012..0.22 m` straight interconnected polygon cells) concentrated in 2-3 corner pockets and draped hammock zones.
  - Extends `_solve_fdm` with per-vertex physical dust weights (`vertex_weights`) and localized aging secondary-anchor detachment so aged cobweb sheets slump downward together as unified tensioned hammocks (`+12.9 cm` emergent gravity drape, BVH settling `r = 0.492`) with integrated bundled hammock rims and sparse broken anchor tips.
  - Softens Orb Web capture spiral sag (`0.60` vertical) with subtle organic radial progression (`0.65..1.15x`).
- **Crisp tensioned silk & angular frosted micro-dust (`strandify.py` v34, `materials.py` Silk v19 / Dust v17).**
  - Cuts strand `kink_disp` to `0.18 mm` strictly on slack/broken tips and reduces `tip_curl` to `6 mm` so tensioned silk stays razor-crisp.
  - Fixes floating dust motes near sharp corners by gating tangent jitter (`+/-1.4 mm`) to zero near `swf_junc` vertices (`JuncF > 0.05`).
  - Replaces hairy lint fibers with compact, flat-shaded angular frosted dust grains (`Length = 3.4 mm`, `qbez = 1`, `217k` evaluated attic polys) paired with Voronoi F1 + Noise (`Scale 520/340`) micro-powder silk bump (`Strength = 0.42`) and cool-to-warm macro diffraction (`White-Furnace max = 1.0046`, zero `AddShader`).
- **Updated Gate 8 (`test_photoreal.py`).** Verifies taut short cells (`< 8 mm` chord deviation), emergent macro aged hammock drape, and sparse dusty broken anchor tips. Audited across all 7 real-photo-referenced plates (**9.0/10 mean, SHIP**).

## 4.6.1

**Reference-grounded hyper-realism & real-weight pass for Chaotic Cobweb and Orb Web.** Grounded directly against real unedited attic/macro cobweb and orb-web photographs plus Pixar *Toy Story 4* (SIGGRAPH 2019, Chang & Luoh), pushing every wide, frontlight, macro, and dynamic-motion lookdev plate above 9.0/10 (**9.17/10 mean**, zero proxy tubes, zero coiled spirals, zero sprite cards).

- **Coalesced veil-ribbons, point-loaded gravity bellies & hanging dust tassels (`generator.py`, `constants.py`).**
  - Cuts welded coarse scaffolding to 16% of `cobweb_steps` with ~32x hierarchical FDM tension (`deg3 = 97.8%`, `FDM_res = 2.06e-06`) to eliminate residual 120-deg Voronoi hexagons, reallocating density to ultra-fine non-welded gossamer cheesecloth lacework (`rad_scale = 0.12..0.20`, anti-blob corner density clamping).
  - Weaves multi-filament coalesced border ribbons (`3-5` tight braided strands flaring into `18-55 mm` V-splits toward beam anchors), off-center point-loaded asymmetric V/teardrop catenary sag bellies, limp open-ended weighted hanging dust-tassel curtains (`0.12..0.38 m`, `tip_dust = 0.943`), and sparse clean taut fresh repair strands (`10.8%` fresh / `37.4%` aged dusty slump).
  - Physical BVH 4-ray upward-clearance settling dust (`r(sky*horiz, dust) = 0.462`) plus sheltered-corner ambient dust floor and per-vertex slack (`swf_slack`).
- **Real physical weight & frayed curtain deterioration (`gpu_native.py`).** Couples `swf_dust_load` up to **7.5x** per-vertex XPBD inertial mass (`1 + 6.5 * dust_load`, `1.65x` deeper static sag, 3x slower transverse oscillation) and +65% aerodynamic drag, with coherent lower-hammock curtain tear clustering in `_deteriorate_cobweb`.
- **Orb Web photographic refinement (`generator.py`, `strandify.py` v32).**
  - Replaces the symmetric 6-spoke center hub with organic asymmetric inner hub lacework, subdivides outer frame/radial arcs cleanly, and uses C2-smooth downward catenary capture spirals (`upward_bad = 0/555`, 15-frame live GPU `broken = 0`).
  - Switches Strandify spline smoothing to `BEZIER` with `AUTO` interior handles and `VECTOR` handles on degree >= 3 junctions (`swf_junc`), producing razor-crisp gravity-true `U U U U` catenary scallops at every radial spoke with zero Catmull-Rom overshoot ripples.
  - Polydisperse noise-clustered gravity-eccentric Plateau-Rayleigh glue pearls (`2.2x..8.8x` Strand Radius, spindle-to-plump meniscus aspect, `-0.22 * r` downward hang, continuous right up to radial junctions with zero stencil gaps).
- **Hairline gossamer gauge, powdery dust crust & curled cotton-wool fuzz (`strandify.py` v32, `materials.py` Silk v17 / Dust v15 / Glue v6 / Dew v4).**
  - `32 um` base `Strand Radius` (`11.6 um` median cobweb diameter, `r_min = d_cam * 0.00009`), subtle high-frequency 2-octave powdery varicose dust crust (`Scale 190/680`, max `1.42x` swell), tamed slack micro-kinking (`0.95 mm`), and 4-variant tightly curled `Resolution=6` cotton-wool wisps + strand-core micro-powder motes + dark matte organic micro-detritus wafers deformed by world-space `Scale=620` crinkle warp and `-Z` gravity droop (anti-periodicity FFT `3.99x` vs `245.5x` uniform baseline).
  - Energy-conserving silk/dust/lens optics (`White-Furnace max = 1.0028`, zero `AddShader`): 2-scale mottled matte attic-dust albedo (`Specular = 0.0`, `Roughness = 0.96..0.98`) with smoky `0.26` backlit translucency, clean-silk cool-blue to warm-amber birefringent diffraction, and Fresnel-balanced TIR crystal glass droplets.
- **Permanent 8-gate photoreal physics suite (`test_photoreal.py`).** Adds Gate 5 (hairline gauge & two-gen palimpsest), Gate 6 (BVH settling exposure), Gate 7 (FFT anti-periodicity), and Gate 8 (coalesced ribbons & hanging dust tassels). Verified on Blender 5.2 LTS OpenGL & Vulkan.

## 4.6.0

**Hyper-realistic spider silk optics, micro-geometry, and physical weight for both Orb Web and Chaotic Cobweb.** Deepens the biomechanics, micro-scale Strandify geometry, and Cycles/EEVEE fiber shading without adding extra web modes or UI bloat.

- **Unified Orb Web biomechanics & 3-zone Araneidae anatomy.** Orb Web now runs through the same Force Density Method (FDM) form-finding and edge-colored XPBD pipeline as Chaotic Cobweb: eccentric upper hub, delicate open inner hub lacework, a distinct radial-only free zone, concave tensioned outer frame cables, >15x radial-vs-spiral stiffness contrast, 4.7x frame-to-spiral thickness hierarchy, and strictly downward (`-Z`) catenary capture spirals.
- **Heterogeneous dust mass-loading (real physical weight).** Both Orb Web (driven gently by Damage) and Chaotic Cobweb (driven by Age / Weathering, spatial clump attractors, catenary bellies, and tangle knots) populate `swf_dust_load`. The GPU XPBD solver couples `swf_dust_load` directly into per-vertex inertial mass (`1 + 4.5 * dust_load`, up to 5.5x heavier) and aerodynamic drag (`+45%`), so dusty drapes visibly hang heavier and oscillate more slowly than clean draglines.
- **Micro-geometry & camera-aware sub-pixel coverage (Strandify v19).**
  - Physical micron-scale defaults (`Strand Radius = 0.000095 m`, `Smooth Segments = 8`) with active-camera distance clamping (`r_min = d_cam * 0.00024`) and `swf_coverage` optical energy conservation across `0.5 m` to `6 m`+.
  - **Plateau-Rayleigh Glue Beads** on Orb Web capture spirals (`swf_glue_zone > 0.5`): rhythmic primary + secondary satellite refractive glass droplets (`IOR = 1.40`) keeping dry radials and frame cables droplet-free.
  - **Tangled Fibrous Dust Floccules** on heavy cobweb drapes: irregular curled micro-fiber tufts + jagged lint flakes gated by 3D spatial patches and anchored cleanly to the strand tangent, plus tapered wispy broken tips (`swf_free_tip`) and subtle piriform **Anchor Pads**.
  - Optional **Render as Curves** toggle (defaults to smooth-shaded dielectric tubes so Cycles renders `MESH` objects reliably out of the box).
- **Strictly energy-conserving dielectric silk shader (Silk v7, Dust v4, Glue v4, Dew v2).** Eliminates `AddShader`; blends `Principled Hair BSDF` (Chiang, `IOR = 1.54`, for Curves) and dielectric forward-scattering refraction/translucency + Fresnel specular (for smooth Mesh tubes) with `swf_dust_load`, `swf_coverage`, and soft `Is Shadow Ray` shadows. Verified via headless Blender 5.2 Cycles White-Furnace (`max = 1.0007`) and Backlight/Front-light contrast (`71.71x`) gates.
- **Topology-aware cobweb deterioration & permanent photoreal physics suite.** Severs long flexible `SILK_TANGLE` spans at their lower junction so broken filaments hang cleanly downward without rigid whisker stubs; adds `test_photoreal.py` covering Orb biomechanics, dust mass-loading, dust clustering, and still-air Orb stability.

## 4.5.0

**Chaotic Cobweb biomechanics and physics.** Deepens `CHAOS` mode across
topology, static equilibrium, silk constitutive mechanics, and low-Reynolds-number
aerodynamics without changing Orb Web, Web Shot, or legacy `.blend` files.

- **3-zone *Theridiidae* topology & spider edge-walking.** Crevice-biased
  scaffolding draglines (Zone 0), valence-capped tangle fill where spiders walk
  along landed threads before launching so >90% of interior junctions form
  natural degree-3 Y-junctions (Zone 1), and vertical pre-tensioned **Gumfoot
  Lines** with weak breakaway basal anchors (Zone 2).
- **Force Density Method (FDM) form-finding.** Relaxes the coarse junction
  graph into 3D tension equilibrium via pure-NumPy preconditioned Conjugate
  Gradient before parabolic catenary subdivision, eliminating angular
  straight-line splits and frame-1 collapse pop.
- **Age / Weathering control.** Single axis spanning fresh taut house cobwebs
  to aged dusty attic drapes.
- **Edge-colored Gauss-Seidel Small-Steps XPBD solver.** Per-edge compliance,
  mass weighting, nonlinear silk J-curve yield + plastic creep, longitudinal
  viscoelastic hysteresis (snapped threads arrest without elastic ringing),
  and sacrificial pin breakaway — all within the 8-image / 8-`vec4` GLSL
  compute budget with OpenGL and Vulkan parity.
- **Coherent 3D curl-noise wind & low-Re slender-body drag.** Replaces
  uncorrelated per-vertex white-noise turbulence with an exact divergence-free
  analytic 3D curl wind field and exponentially integrated 2:1 anisotropic
  Stokes drag.
- **Topology-aware deterioration & Strandify thickness coupling.** Deteriorate
  severs whole non-frame spans into hanging drapes rather than random micro-edge
  confetti, and Strandify (v13) scales tube thickness by structural class
  (`swf_rad_scale`) so primary draglines match their simulated mass and drag.

## 4.4.0

**Bake Web for Render.** The web sim can be stored in the .blend and played
back by Geometry Nodes alone. One feature, three reported bugs, one cause:
the solver only ever existed as frame-handler writes into the mesh, so
anything that does not fire frame-change handlers on the main thread with a
live GPU context saw nothing.

- **Renders no longer crash with the apply modifier in the stack.** During a
  render the frame handler runs on the render thread, rewrote mesh
  attributes and re-tagged the mesh while the render job was reading the
  same evaluated geometry. That only became a crash when something consumed
  those attributes — i.e. only with Arachne GPU Apply present, which is why
  removing it appeared to fix it and took the web with it. A baked web
  switches the solver off, so no handler touches the mesh during a render.
- **Alembic and USD export the animation.** Both step frames through their
  own loop and never fire frame-change handlers, so the solver never
  advanced and every frame got whatever pose was in the mesh when the export
  started — one static web that ignored its emitter. Geometry Nodes is
  evaluated by the depsgraph, which exporters do update, so a baked web
  animates through them.
- **A bake survives saving.** The previous "render-safe frame cache" was a
  Python dict in memory: never written to the .blend, gone on reload, and
  nothing in the add-on wrote the web to disk (Bake Dew for Render only ever
  covered the dew droplets). The bake is a real datablock.

Details:

- **Bake Web for Render / Free** in the GPU Solver panel. Baking plays the
  scene frame range once, writes positions and tension into a cache mesh of
  frames x vertices loose vertices, and points the apply modifier at
  **Arachne GPU Apply Bake**, which samples the row for the current frame.
  Loose vertices are not renderable geometry, so the cache costs nothing in
  a render. Held, not wrapped, outside the baked range.
- **Torn threads cost one number per edge, not one per edge per frame.** The
  tear kernel skips any edge already torn, so tearing is one-way: the frame
  each thread broke on (`swf_break_f`) is the whole story, and the baked
  group deletes an edge once the timeline passes it. A bake is about
  `frames x vertices x 16` bytes — 0.2 MB for a 1000-vertex web over 12
  frames.
- The panel warns when the scene frame range has moved outside the bake.
- The render-time console warning now fires only for a web still on the live
  solver, and points at the bake instead of at filling a viewport cache.


## 4.3.2

- **Solver no longer dies on the OpenGL backend.** The shared uniform push
  fed all eight push constants to every kernel, but only the main solve
  kernel reads all eight. Vulkan keeps the whole push-constant block, so
  the extra names resolve there and nothing shows. OpenGL compiles push
  constants to plain uniforms and the GLSL compiler drops any the kernel
  never reads, so the first unused one raised
  `ValueError: GPUShader.uniform_float: uniform p4 not found` and the
  backend disabled itself. Each kernel is now pushed only the constants it
  compiled with. Vertex positions are identical on both backends.

## 4.3.1

Install fix only, no behaviour changes.

- **Installs as a Blender extension.** Arachne was a legacy script add-on, so
  Blender took the Python module name from the zip's top-level folder.
  GitHub's source zip is named after the repo and tag, e.g.
  `procedural-cobwebs-generator-4.3.0`, which is not a valid module name, and
  installing it failed with
  `No module named 'procedural-cobwebs-generator-4'`. `blender_manifest.toml`
  pins the module name to `arachne`, so any zip installs.
- **Uninstall moved.** Extensions put it in the `v` menu at the right-hand
  end of the add-on's row, not on an inline button.
- **Handler cleanup matched too broadly.** As an extension `__package__` is
  `bl_ext.<repo>.arachne`, and only the first component was compared, so
  disabling Arachne could strip other extensions' frame handlers.

## 4.0.0

First release since 3.2.3. Web Shot is now the default mode and got most of
the work: a second silk material, two-way rigid body coupling, multi-target
aiming, and a run of tearing fixes.

Major, not minor: a public operator and two properties were removed, and
existing scenes need their Strandify modifier re-added. See **Upgrading**.

### Breaking

- **`arachne.full_setup` removed.** The "Create Web + Sim + Strands" button
  is gone; use Generate Web → Add GPU Solver → Add Strandify. Any keymap or
  script calling that operator will error.
- **`collider_mass` and `collider_grip` removed.** The web-pull feature now
  drives Blender's rigid body sim, so mass and friction come from the
  collider's Physics tab. Values saved in a .blend are silently dropped.
- **Strandify node group is at version 12.** Existing modifiers keep the old
  group, renamed `.old`. Delete and re-add the modifier to get dew shade
  smoothing and the Synth Web socket.
- **The Synth-Web material rebuilds itself in place** when its stored version
  is behind. Hand edits to that node tree are lost on upgrade. Done in place
  rather than aside so every object already pointing at it picks up the new
  look.

### Added

- **Synth Web material** synthetic web-fluid, shaded to the published
  chemistry: shear-thinning, virtually solid at rest and turned fluid only by
  being fired, knitting into a nylon-related fibre on contact with air.
  Adhesion fades as it sets, driven per point by how long a thread has been in
  the air (`swf_shot_t` against the current frame): fresh thread reads wet and
  tacky, then goes matte and opaque, then blooms with ester powder. Timed by a
  **Cure Frames** value node, 36 by default. Toggle **Synth Web** on the
  Strandify modifier.
- **Web Pulls Collider** two-way coupling. Threads stuck to the collider
  haul it around instead of only being held by it. The web's net pull on its
  stuck points is summed and fed into Blender's rigid body sim as a wind
  field, so mass, friction, gravity and tumble are Bullet's. Run **Set Up
  Rigid Body Pull** once; **Static** makes the body Passive; **Pull Strength**
  scales stretch into force.
- **Aim Collection** fire at several objects, one per burst in turn.
  Overrides the single Aim Target. Each volley reaches only its own target, so
  clustered targets give separate webs rather than cords strung between
  neighbours. Members no burst reaches are ignored entirely.
- **Advanced section** in the Web Shot panel, holding Arc, Whip, Slack and the
  three Splat controls.
- **Real solver error reporting.** A caught exception used to disable the GPU
  backend for the session and say only "GPU compute unavailable". The panel now
  names the actual exception, prints a traceback to the console, distinguishes
  a build without compute shaders from a session-only failure, and offers a
  **Clear Error** button.

### Changed

- **Tension goes to 2.0.** Above 1.0 it pre-tensions the silk — rest lengths
  shorter than built so the last of the gravity droop comes out. Tearing
  measures strain against rest, so this costs tear margin; the panel prints
  what is left.
- **Cross Threads cap 200 → 4000** (slider stops at 400, type for more). The
  nearest-neighbour search switched from a full sort to a partition, since only
  the three nearest are used.
- **Detail sizes the opened fan only** on a Web Shot. The travelling clot takes
  its point density from Clot Twist instead, at about eight points per turn
  it is a helix, and at the old shared density it read as a zigzag. Point
  counts are per unit of flight, so a fan segment is the same length whatever
  the Clot fraction.
- **The clot meanders instead of bowing.** Three wave components over a wider
  band at double the amplitude, so the cord kinks two or three times along its
  length rather than making one broad bend. This is what it does at Whip 0.
- **Live Update stands down while the solver is showing**, rather than
  restarting the simulation on every mouse move. Switch the Arachne GPU Apply
  modifier's viewport display off to tweak live with the solver's settings
  intact; switch it back on and the sim resumes next frame.
- **Dew is off by default** it is a simulated point cloud on every strand, so
  it is opt-in now rather than something to turn off.
- **Dew droplets are shade smooth.** A subdivision-2 icosphere read as a
  faceted rock at droplet scale.
- **Live Update is on by default.**
- **Range greys out when an aim target is set** the target sets the reach
  itself, so Range has nothing to say.
- Web Shot defaults reworked: mode is Web Shot, First Shot Frame 15, Shots 36,
  Shot Interval 0, Spread 0°, Clot Thickness 0.005, Clot Twist 4.0, Arc 0,
  Whip 0, Splat off, Cross Threads 200.
- Panel warns when a bounding-sphere collider will reach past the flat faces
  the web is stuck to, and when an Aim Collection holds more targets than
  Bursts.

### Fixed

- **Dew droplets jittered while sliding.** Two causes: the tangential gravity
  vector was never normalised, so slide speed swung with whichever tube facet
  a droplet sat on; and droplets were snapped exactly onto a six-sided tube,
  landing on facet boundaries where the nearest-face query flip-flopped frame
  to frame. Now normalised, faded out near the poles where the tangent is
  numerically meaningless, and relaxed toward the surface instead of snapped.
- **Web shots tore themselves apart.** The clot's own strand segments are
  short by design braid resolution and tearing measures strain against the
  segment, so any jostle snapped the rope along its length. Those segments are
  now flagged unbreakable at build time, the same treatment the binder threads
  already had.
- **Only the last burst's clot was protected from tearing.** The unbreakable
  edge list was rebuilt per volley, so with Bursts > 1 every earlier clot burst
  apart on its own.
- **Rigid body pull applied before the web arrived.** A Web Shot's impact
  anchors are pinned to the collider from frame 1, long before the flying tip
  reaches them, so the whole web hauled on the object while still visibly in
  the air. Gated on the same reveal rule the geometry uses. The pull field also
  kept its last strength through a reset or a scrub, so a replay started with
  the object already moving under a force nothing was exerting.
- **Cross threads could link a strand to itself.** The nearest-point pick took
  three indices unconditionally, so when nearly every candidate belonged to the
  source's own strand it could return one at infinite distance.
- **Live Update restarted the simulation on every collider drag.** Dragging an
  aim target or collider is a depsgraph tick per mouse move; each one rebuilt
  the mesh and dropped the solver state.
- Unused Aim Collection members no longer act as obstacles, and targets no
  longer catch shots aimed at each other.

### Upgrading

1. Reload scripts, or restart Blender. The panel should read
   `Build 4.0.0 multi-target`; an older number there means Blender is still
   running a cached copy.
2. On existing webs, delete and re-add the **Arachne Strandify** modifier
   the node group is at version 12 and old modifiers keep the previous one.
3. Regenerate any Web Shot. Strand point layout and the unbreakable-edge flags
   are baked at build time, so **Reset GPU Sim** is not enough.
4. If you used web pull with the old `collider_mass` / `collider_grip`, set
   mass and friction on the collider's Physics tab instead and run **Set Up
   Rigid Body Pull**.
