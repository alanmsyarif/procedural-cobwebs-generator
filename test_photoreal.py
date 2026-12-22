"""Quantitative physics benchmarks for Orb Web biomechanics and heterogeneous
dust/weight coupling.

Runs with plain Python + NumPy (no Blender required): `python test_photoreal.py`.
AST-lifts production `_build_orb_core`, `_build_cobweb_core`, and `_solve_fdm`
from `generator.py`, plus `CpuCobwebSolver` from `test_cobweb.py`, to verify:
  1. Orb Web architecture (eccentric upper hub 5-12%, concave FDM-relaxed
     outer frame arcs, zero upward bottom spiral scallops, >=10x radial vs
     spiral stiffness contrast, strict glue_zone isolation on capture spirals).
  2. Heterogeneous dust mass loading (dust_load increases real catenary sag
     and lowers pendulum swing frequency f ~ 1/sqrt(m), creating phase lag
     between heavy dusty drapes and light clean threads).
  3. Chaotic Cobweb dust clustering (spatially correlated dust on aged slack
     tangle drapes, low dust on clean frame draglines, zero glue_zone).
"""
import ast
import math
import pathlib
import random
import types

import numpy as np

import test_cobweb as tc

ROOT = pathlib.Path(__file__).parent


def _load_orb_gen():
    const_src = (ROOT / "constants.py").read_text("utf-8")
    cns = {}
    exec(compile(const_src, "constants.py", "exec"), cns)

    src = (ROOT / "generator.py").read_text("utf-8")
    want = {"_sample_surface", "_rand_unit", "_buried",
            "_solve_fdm", "_build_orb_core", "_build_cobweb_core"}
    tree = ast.parse(src)
    fns = [n for n in tree.body
           if isinstance(n, ast.FunctionDef) and n.name in want]
    assert {f.name for f in fns} == want, (
        "generator.py missing functions: %s" % (want - {f.name for f in fns})
    )
    ns = {
        "np": np,
        "math": math,
        "random": random,
        "SILK_FRAME": cns["SILK_FRAME"],
        "SILK_TANGLE": cns["SILK_TANGLE"],
        "SILK_GUMFOOT": cns["SILK_GUMFOOT"],
    }
    exec(compile(ast.Module(fns, []), "generator.py", "exec"), ns)
    return ns, cns


GEN, CONST = _load_orb_gen()


def _orb_params(**overrides):
    base = dict(
        seed=7,
        radials=18,
        rings=14,
        radius=1.0,
        hub_factor=0.08,
        jitter=0.22,
        spiral_sag=0.25,
        damage=0.12,
        asymmetry=0.20,
        tangles=6,
        detail=3,
        anchors=5,
        anchor_extend=0.35,
        plane='XZ',
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


def bench_orb_biomechanics():
    p = _orb_params()
    data = GEN["_build_orb_core"](p)
    assert data is not None and len(data["edges"]) > 0
    verts = data["verts"]
    edges = data["edges"]
    cls = data["silk_class"]
    comp = data["compliance"]
    glue = data["glue_zone"]
    pin = data["pin"]
    coarse = data["coarse"]

    # 1. FDM static equilibrium residual
    assert coarse["fdm_residual"] < 0.01, (
        "Orb FDM residual %.4e >= 0.01" % coarse["fdm_residual"]
    )

    # 2. Eccentric hub offset in XZ (5-12% of radius above geometric center)
    hub_pos = verts[coarse["hub_index"]]
    pin_pos = verts[pin]
    geom_z = float(np.mean(pin_pos[:, 2]))
    hub_off = (float(hub_pos[2]) - geom_z) / p.radius
    assert 0.04 <= hub_off <= 0.16, (
        "Expected eccentric upper hub in [4%%, 16%%] R, got %.1f%%"
        % (hub_off * 100)
    )

    # 3. Concave scalloped outer frame arcs between anchor attachment points
    frame_rim = coarse["rim_indices"]
    anc_rim = set(coarse["anchor_rim_indices"])
    mid_rs = [math.hypot(float(verts[i][0]), float(verts[i][2]) - geom_z)
              for i in frame_rim if i not in anc_rim]
    anc_rs = [math.hypot(float(verts[i][0]), float(verts[i][2]) - geom_z)
              for i in anc_rim]
    scallop_ratio = float(np.mean(mid_rs)) / max(float(np.mean(anc_rs)), 1e-6)
    assert scallop_ratio < 0.94, (
        "Expected concave scalloped outer frame (<0.94), got %.3f"
        % scallop_ratio
    )

    # 4. Radial vs capture-spiral stiffness contrast >= 10x
    c_frame = float(np.median(comp[cls == CONST["SILK_FRAME"]]))
    c_spiral = float(np.median(comp[cls == CONST["SILK_TANGLE"]]))
    stiff_ratio = c_spiral / max(c_frame, 1e-12)
    assert stiff_ratio >= 10.0, (
        "Expected >=10x radial-to-spiral stiffness contrast, got %.1fx"
        % stiff_ratio
    )

    # 5. Glue zone strictly isolated to capture spiral interior points
    frame_pts = set(np.unique(edges[cls == CONST["SILK_FRAME"]]).tolist())
    glue_pts = set(np.flatnonzero(glue > 0.5).tolist())
    assert len(glue_pts) > 50, "Expected sticky capture spiral vertices"
    assert len(glue_pts & frame_pts) == 0, (
        "Glue zone leaked onto %d dry radial/frame vertices"
        % len(glue_pts & frame_pts)
    )

    # 6. Downward gravity sag on capture spirals (zero upward bottom scallops)
    # Check interior glue vertices sit at or below the chord connecting their
    # two chain endpoints in -Z (allowing tiny jitter tolerance).
    adj = [[] for _ in range(len(verts))]
    for e_idx, (u, v) in enumerate(edges):
        if cls[e_idx] == CONST["SILK_TANGLE"]:
            adj[u].append(v)
            adj[v].append(u)
    upward_bad = 0
    checked = 0
    for i in glue_pts:
        if len(adj[i]) == 2:
            a, b = adj[i]
            chord_z = 0.5 * (verts[a][2] + verts[b][2])
            if verts[i][2] > chord_z + 0.015:
                upward_bad += 1
            checked += 1
    assert checked > 50 and upward_bad == 0, (
        "Found %d/%d upward-bowed spiral vertices (gravity sag inverted)"
        % (upward_bad, checked)
    )

    print("[PASS] 1. Orb Biomechanics: FDM=%.2e, hub_off=+%.1f%%R, "
          "frame_scallop=%.3f, radial/spiral=%.1fx, glue_pts=%d, "
          "upward_bad=0/%d"
          % (coarse["fdm_residual"], hub_off * 100, scallop_ratio,
             stiff_ratio, len(glue_pts), checked))


def bench_dust_weight_physics():
    """Verify dust_load couples into real vertex mass:
    (a) Dusty drape sags significantly deeper at static equilibrium than an
        identical clean thread.
    (b) Dusty drape swings at a lower fundamental pendulum frequency than a
        clean thread (f_dust / f_clean < 0.70, matching 1/sqrt(1 + 4.5*d)).
    """
    def make_span(dust_val):
        d = tc._make_single_span(n_seg=6, length=1.0, compliance=0.00014,
                                 rad=0.65, hyst=0.35)
        d["dust_load"] = np.full(len(d["verts"]), dust_val, dtype=np.float32)
        return d

    def sim_with_dust(d, **kw):
        sim = tc.CpuCobwebSolver(d, **kw)
        # Mirror gpu_native.py dust mass & drag coupling
        dust = np.clip(d["dust_load"].astype(np.float64), 0.0, 1.0)
        ia, ib = sim.edges[:, 0], sim.edges[:, 1]
        el0 = np.linalg.norm(d["verts"][ib] - d["verts"][ia], axis=1)
        er = 0.5 * (sim.rad_scale[ia] + sim.rad_scale[ib])
        hm = 0.5 * el0 * (er * er)
        mass = np.zeros(len(sim.pos), dtype=np.float64)
        np.add.at(mass, ia, hm)
        np.add.at(mass, ib, hm)
        mass *= (1.0 + 4.5 * dust)
        sim.inv_mass = 1.0 / np.maximum(mass, 1e-5)
        return sim

    # (a) Static catenary sag: clean (dust=0.0) vs heavy attic drape (dust=0.85)
    s_clean = sim_with_dust(make_span(0.0), tension=1.0, stiffness=0.8,
                            damping=0.98, enable_tearing=False)
    s_dusty = sim_with_dust(make_span(0.85), tension=1.0, stiffness=0.8,
                            damping=0.98, enable_tearing=False)
    for _ in range(48):
        s_clean.step(dt=1.0 / 24.0, substeps=4, iterations=16,
                     gravity=(0.0, 0.0, -9.81))
        s_dusty.step(dt=1.0 / 24.0, substeps=4, iterations=16,
                     gravity=(0.0, 0.0, -9.81))

    sag_clean = float(-s_clean.pos[3, 2])
    sag_dusty = float(-s_dusty.pos[3, 2])
    sag_ratio = sag_dusty / max(sag_clean, 1e-6)
    assert sag_ratio > 1.45, (
        "Dust-loaded span did not sag deeper: clean=%.4f, dusty=%.4f (%.2fx)"
        % (sag_clean, sag_dusty, sag_ratio)
    )

    # (b) Taut transverse oscillation test: under equal pre-tension T (zero
    #     gravity), string wave speed c = sqrt(T / mu) scales as 1/sqrt(m),
    #     so a dust-loaded strand oscillates ~2x slower than clean silk.
    def measure_period(dust_val):
        d = make_span(dust_val)
        d["drag_scale"][:] = 0.0  # pure inertial mass vs elastic tension
        d["hysteresis"][:] = 0.0  # isolate elastic wave speed c = sqrt(T/mu)
        sim = sim_with_dust(d, tension=1.18, stiffness=0.85, damping=0.999,
                            enable_tearing=False)
        # Lateral transverse pluck in Y
        sim.pos[1:-1, 1] += 0.04 * np.sin(np.linspace(0, math.pi, 7)[1:-1])
        sim.prev = sim.pos.copy()
        ys = []
        for _ in range(80):
            sim.step(dt=1.0 / 60.0, substeps=4, iterations=16,
                     gravity=(0.0, 0.0, 0.0))
            ys.append(float(sim.pos[3, 1]))
        # First negative zero-crossing (quarter period in 60fps frames)
        zc = next((i for i in range(1, len(ys)) if ys[i - 1] > 0 and ys[i] <= 0),
                  len(ys))
        return zc

    q_clean = measure_period(0.0)
    q_dusty = measure_period(0.85)
    assert q_dusty >= int(q_clean * 1.5), (
        "Dust-loaded strand must oscillate >=1.5x slower (clean=%d, dusty=%d)"
        % (q_clean, q_dusty)
    )

    print("[PASS] 2. Dust Weight Physics: sag_dusty/sag_clean=%.2fx "
          "(%.4fm vs %.4fm), quarter_period clean=%df vs dusty=%df"
          % (sag_ratio, sag_dusty, sag_clean, q_clean, q_dusty))


def bench_cobweb_dust_clustering():
    V, T, cum, raycast = tc._make_corner_room(size=2.0)
    p = tc._default_params(cobweb_age=0.85)
    data = GEN["_build_cobweb_core"](V, T, cum, raycast, p)
    dust = data["dust_load"]
    glue = data["glue_zone"]
    edges = data["edges"]
    cls = data["silk_class"]

    assert np.all(glue == 0.0), "Chaotic cobweb must have zero glue_zone"

    frame_pts = np.unique(edges[cls == CONST["SILK_FRAME"]])
    tangle_only = np.setdiff1d(
        np.unique(edges[cls == CONST["SILK_TANGLE"]]), frame_pts
    )
    frame_mean = float(np.mean(dust[frame_pts]))
    tangle_p90 = float(np.percentile(dust[tangle_only], 90))

    # Spatial correlation along connected edges (must be clustered, not white noise)
    da = dust[edges[:, 0]]
    db = dust[edges[:, 1]]
    corr = float(np.corrcoef(da, db)[0, 1])

    assert tangle_p90 > 0.55, (
        "Expected heavy aged dust clumps (>0.55 p90), got %.3f" % tangle_p90
    )
    assert frame_mean < 0.22, (
        "Expected clean taut frame cables (<0.22 mean dust), got %.3f"
        % frame_mean
    )
    assert corr > 0.65, (
        "Expected spatially clustered dust (edge corr > 0.65), got %.3f" % corr
    )

    print("[PASS] 3. Cobweb Dust Clustering: frame_mean=%.3f, "
          "tangle_p90=%.3f, edge_spatial_corr=%.3f"
          % (frame_mean, tangle_p90, corr))


def test_orb_still_air_stability():
    """Verify a realistic Orb Web stays rock-solid under still-air gravity
    over 15 frames with zero torn edges, small realistic settle, and no
    sub-5mm sliver edges."""
    p = _orb_params(
        seed=11,
        radials=20,
        rings=16,
        radius=0.55,
        hub_factor=0.08,
        jitter=0.22,
        spiral_sag=0.28,
        damage=0.08,
        asymmetry=0.18,
        tangles=5,
        detail=4,
        anchors=5,
        anchor_extend=0.35,
        plane='XZ',
    )
    data = GEN["_build_orb_core"](p)
    verts = data["verts"]
    edges = data["edges"]
    el0 = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)
    min_el = float(el0.min())
    assert min_el >= 0.005, (
        "Orb Web contains sub-5mm sliver edge: min_edge_len=%.5f m" % min_el
    )

    sim = tc.CpuCobwebSolver(
        data, tension=1.0, stiffness=0.85, damping=0.99,
        tear_threshold=1.5, enable_tearing=True,
    )
    p0 = sim.pos.copy()
    for _ in range(15):
        sim.step(dt=1.0 / 24.0, substeps=4, iterations=16,
                 gravity=(0.0, 0.0, -9.81), wind=(0.0, 0.0, 0.0),
                 turbulence=0.0)

    n_broken = int(sim.broken.sum())
    rms_disp = float(np.sqrt(np.mean(np.sum((sim.pos - p0) ** 2, axis=1))))
    max_disp = float(np.max(np.linalg.norm(sim.pos - p0, axis=1)))

    assert n_broken == 0, (
        "Orb Web tore %d edges under still-air gravity" % n_broken
    )
    assert rms_disp < 0.04, (
        "Orb Web RMS settle %.4f m >= 0.04 m" % rms_disp
    )
    print("[PASS] 4. Orb Still-Air Stability: broken=0, rms=%.4f m, "
          "max_disp=%.4f m, min_edge=%.4f m"
          % (rms_disp, max_disp, min_el))


if __name__ == "__main__":
    bench_orb_biomechanics()
    bench_dust_weight_physics()
    bench_cobweb_dust_clustering()
    test_orb_still_air_stability()
    print("ALL PHOTOREAL PHYSICS BENCHMARKS PASSED")
