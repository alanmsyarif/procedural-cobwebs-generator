# Strandify: turns the (simulated, possibly torn) edge mesh into renderable
# silk geometry, curves with noisy radius swept into tubes — plus dew
# droplets with their own physics, simulated in a nested Simulation Zone:
#
#   * droplets cling to the silk tubes (nearest-surface snap each frame,
#     so they ride the deforming web)
#   * tangential gravity slides them around the tube to its underside and
#     along the strand toward low points — they visibly hang and pool
#   * condensation makes them grow; once weight beats their per-droplet
#     surface-tension threshold they detach and free-fall (verlet)
#   * droplets whose strand tears away are flung off
#   * a drop that has fallen "Drip Distance" below its birth spot respawns
#     there as a tiny bead, so the web keeps dripping
#
# Add this modifier AFTER the tearing solver so torn strands render too.

import bpy
from bpy.types import Operator

from .constants import (
    GROUP_STRANDIFY, A_SHOT, A_RAD_SCALE, A_DUST_LOAD, A_GLUE_ZONE,
    A_COVERAGE, A_PIN, MAT_DUST, MAT_GLUE,
    A_DEW_HOME, A_DEW_SIZE, A_DEW_FALL, A_DEW_PREV, A_DEW_RAND,
    A_DEW_NPOS, A_DEW_RESP, A_DEW_DET,
)
from .nodeutils import H, sock_in, minmax_sockets, set_modifier_input
from . import materials as _materials
from .materials import (ensure_silk_material, ensure_dew_material,
                        ensure_tension_material, ensure_synth_material)


def _rv_value(rv):
    """Enabled Value output socket of a Random Value node."""
    return next(s for s in rv.outputs if s.enabled and s.name == "Value")


def _build_group():
    nt = bpy.data.node_groups.new(GROUP_STRANDIFY, "GeometryNodeTree")
    iface = nt.interface
    h = H(nt)

    iface.new_socket(name="Geometry", in_out='INPUT',
                     socket_type='NodeSocketGeometry')
    sock_in(iface, "Strand Radius",      'NodeSocketFloat', 0.000095,
            0.00001, 0.005)
    sock_in(iface, "Radius Variation",   'NodeSocketFloat', 0.4, 0.0, 1.0)
    sock_in(iface, "Radius Taper",       'NodeSocketFloat', 0.45, 0.0, 0.95)
    sock_in(iface, "Render as Curves",   'NodeSocketBool',  False)
    sock_in(iface, "Profile Resolution", 'NodeSocketInt',   6, 3, 16)
    sock_in(iface, "Smooth Segments",    'NodeSocketInt',   8, 1, 12)
    sock_in(iface, "Silk Material",      'NodeSocketMaterial')
    sock_in(iface, "Synth Web",          'NodeSocketBool',  False)
    sock_in(iface, "Synth Material",     'NodeSocketMaterial')
    sock_in(iface, "Show Tension",       'NodeSocketBool',  False)
    sock_in(iface, "Tension Material",   'NodeSocketMaterial')
    sock_in(iface, "Glue Beads",         'NodeSocketBool',  True)
    sock_in(iface, "Glue Material",      'NodeSocketMaterial')
    sock_in(iface, "Dust Floccules",     'NodeSocketBool',  True)
    sock_in(iface, "Dust Material",      'NodeSocketMaterial')
    sock_in(iface, "Anchor Pads",        'NodeSocketBool',  True)
    # off by default: dew is a simulated point cloud that costs frames on
    # every strand, so it is opt-in rather than something you turn off
    sock_in(iface, "Enable Dew",         'NodeSocketBool',  False)
    sock_in(iface, "Dew Per Span",       'NodeSocketFloat', 0.3, 0.0, 3.0)
    sock_in(iface, "Dew Amount",         'NodeSocketFloat', 0.25, 0.0, 1.0)
    sock_in(iface, "Dew Size",           'NodeSocketFloat', 0.004,
            0.0005, 0.05)
    sock_in(iface, "Dew Physics",        'NodeSocketBool',  True)
    sock_in(iface, "Dew Growth",         'NodeSocketFloat', 0.15, 0.0, 2.0)
    sock_in(iface, "Dew Slide",          'NodeSocketFloat', 0.3, 0.0, 1.0)
    sock_in(iface, "Drip Distance",      'NodeSocketFloat', 3.0, 0.1, 100.0)
    sock_in(iface, "Dew Material",       'NodeSocketMaterial')
    sock_in(iface, "Seed",               'NodeSocketInt',   0, 0, 100000)
    sock_in(iface, "Shot Reveal",        'NodeSocketBool',  False)
    iface.new_socket(name="Geometry", in_out='OUTPUT',
                     socket_type='NodeSocketGeometry')

    gi = h.n("NodeGroupInput", -1700, 0)
    go = h.n("NodeGroupOutput", 6350, 0)
    g = gi.outputs

    # ---- shot reveal -------------------------------------------------------
    # Web Shot strands carry the frame their flying tip reaches each point
    # (swf_shot_t). Points still in the future are deleted, so a strand
    # grows from the muzzle out to its impact point at Shot Speed. Webs
    # without the attribute read 0 and are never culled, so this is inert
    # on orb webs and cobwebs even if the switch is left on.
    stime = h.n("GeometryNodeInputSceneTime", -1500, -180)
    shot_t = h.named('FLOAT', A_SHOT, -1500, -320)
    unborn = h.cmp('FLOAT', 'GREATER_THAN', -1300, -250,
                   shot_t.outputs["Attribute"], stime.outputs["Frame"],
                   label="not fired yet")
    cull = h.bmath('AND', -1150, -250, g["Shot Reveal"],
                   unborn.outputs["Result"])
    reveal = h.n("GeometryNodeDeleteGeometry", -1150, 100,
                 label="shot reveal", domain='POINT', mode='ALL')
    h.lk(g["Geometry"], reveal.inputs["Geometry"])
    h.lk(cull.outputs["Boolean"], reveal.inputs["Selection"])

    # ---- free open tip detection (unpinned dead-end vertices) --------------
    # Vertices with valence == 1 and swf_pin == False are severed/hanging
    # cobweb tails; store swf_free_tip = 1.0 so they taper to a fine point
    # instead of ending in a blunt cut wire.
    eov = h.n("GeometryNodeEdgesOfVertex", -1150, 260, label="vertex degree")
    deg1 = h.cmp('INT', 'EQUAL', -1000, 260, eov.outputs["Total"], 1,
                 label="open tip")
    pin_tip = h.named('BOOLEAN', A_PIN, -1150, 380)
    not_pin_tip = h.bmath('NOT', -1000, 380, pin_tip.outputs["Attribute"])
    is_free_tip = h.bmath('AND', -860, 320, deg1.outputs["Result"],
                          not_pin_tip.outputs["Boolean"])
    st_tip = h.store('FLOAT', 'POINT', "swf_free_tip", -1020, 100,
                     geo=reveal.outputs["Geometry"],
                     value=is_free_tip.outputs["Boolean"])

    # ---- strands -----------------------------------------------------------
    m2c = h.n("GeometryNodeMeshToCurve", -860, 100)
    h.lk(st_tip.outputs["Geometry"], m2c.inputs["Mesh"])

    # Catmull-Rom interpolation smooths through the simulated points;
    # Smooth Segments = evaluated points per span (1 = angular/off)
    ctype = h.n("GeometryNodeCurveSplineType", -800, 100,
                label="smooth", spline_type='CATMULL_ROM')
    h.lk(m2c.outputs["Curve"], ctype.inputs["Curve"])
    cres = h.n("GeometryNodeSetSplineResolution", -680, 100)
    h.lk(ctype.outputs["Curve"], cres.inputs["Geometry"])
    h.lk(g["Smooth Segments"], cres.inputs["Resolution"])

    # Gentle organic curl strictly on unpinned free open tips (swf_free_tip)
    # so dangling broken cobweb tails curve softly instead of hanging as
    # arrow-straight vertical needles (inert on Orb Web where free_tip == 0).
    tip_pos = h.n("GeometryNodeInputPosition", -860, 480)
    tip_noise = h.n("ShaderNodeTexNoise", -700, 480, label="tip curl noise")
    h.lk(tip_pos.outputs["Position"], tip_noise.inputs["Vector"])
    tip_noise.inputs["Scale"].default_value = 10.0
    tip_noise.inputs["Detail"].default_value = 2.0
    tip_c0 = h.vm('SUBTRACT', -540, 480, tip_noise.outputs["Color"],
                  (0.5, 0.5, 0.5))
    tip_c1 = h.vscale(-400, 480, tip_c0.outputs["Vector"], 0.022)
    tip_w = h.named('FLOAT', "swf_free_tip", -540, 360)
    tip_off = h.vscale(-260, 480, tip_c1.outputs["Vector"],
                       tip_w.outputs["Attribute"])
    tip_curl = h.n("GeometryNodeSetPosition", -600, 100, label="tip wind curl")
    h.lk(cres.outputs["Geometry"], tip_curl.inputs["Geometry"])
    h.lk(tip_off.outputs["Vector"], tip_curl.inputs["Offset"])

    pos = h.n("GeometryNodeInputPosition", -900, -300)
    noise = h.n("ShaderNodeTexNoise", -700, -300, label="radius noise")
    h.lk(pos.outputs["Position"], noise.inputs["Vector"])
    # ~8 undulates along a strand; 25 was per-point speckle that averaged
    # out to a visually uniform tube
    noise.inputs["Scale"].default_value = 8.0

    # Fac is gaussian around 0.5 (roughly 0.3..0.7), not a full 0..1 sweep,
    # so the old gain of 2.0 delivered about a fifth of the asked-for
    # variation. 6.0 makes Radius Variation read roughly as a fraction.
    # Tune this if strands look too lumpy or too even.
    cen = h.ma('SUBTRACT', -500, -300, noise.outputs["Fac"], 0.5)
    cen2 = h.ma('MULTIPLY', -350, -300, cen.outputs["Value"], 6.0)
    varied = h.ma('MULTIPLY', -200, -300,
                  cen2.outputs["Value"], g["Radius Variation"])
    # per-point curve radius carries only the noise variation (mean 1.0);
    # the actual strand thickness is the profile circle's radius, driven
    # by the Strand Radius group input
    plus1 = h.ma('ADD', -50, -300, varied.outputs["Value"], 1.0,
                 label="radius variation")

    # taper: fat where the strand meets a junction, thin at mid-span — the
    # shape real silk takes between two anchors. Symmetric on the spline
    # parameter so it does not depend on which end the spline starts at;
    # a torn strand's new end tapers too, which is what we want.
    sparam = h.n("GeometryNodeSplineParameter", -900, -600)
    tc0 = h.ma('MULTIPLY', -700, -600, sparam.outputs["Factor"], 2.0)
    tc1 = h.ma('SUBTRACT', -550, -600, tc0.outputs["Value"], 1.0)
    tc2 = h.ma('ABSOLUTE', -400, -600, tc1.outputs["Value"])
    mid = h.ma('SUBTRACT', -250, -600, 1.0, tc2.outputs["Value"],
               label="mid-span weight")
    # ease it so the fat part hugs the junction instead of ramping linearly
    mid2 = h.ma('POWER', -100, -600, mid.outputs["Value"], 0.6)
    tdrop = h.ma('MULTIPLY', 50, -600, mid2.outputs["Value"],
                 g["Radius Taper"])
    taper = h.ma('SUBTRACT', 200, -600, 1.0, tdrop.outputs["Value"],
                 label="taper")

    tapered = h.ma('MULTIPLY', 250, -300, plus1.outputs["Value"],
                   taper.outputs["Value"])

    # structural thickness coupling (Chaotic Cobweb): frame draglines read
    # visibly thicker than fine interior tangle threads; absent on Orb Web,
    # Web Shot and legacy meshes, where the >0.001 guard falls back to 1.0.
    rad_attr = h.named('FLOAT', A_RAD_SCALE, 100, -480)
    has_rad = h.cmp('FLOAT', 'GREATER_THAN', 250, -480,
                    rad_attr.outputs["Attribute"], 0.001,
                    label="has rad scale")
    rad_sw = h.n("GeometryNodeSwitch", 380, -480,
                 input_type='FLOAT', label="structural radius")
    h.lk(has_rad.outputs["Result"], rad_sw.inputs["Switch"])
    rad_sw.inputs["False"].default_value = 1.0
    h.lk(rad_attr.outputs["Attribute"], rad_sw.inputs["True"])
    scaled = h.ma('MULTIPLY', 380, -300, tapered.outputs["Value"],
                  rad_sw.outputs["Output"], label="structural scale")

    # dust thickening: dusty cobweb segments swell up to +135% in radius so
    # aged attic garlands visually read as weighted lint-laden ropes
    dust_r_attr = h.named('FLOAT', A_DUST_LOAD, 250, -640)
    dust_r_pos = h.ma('MAXIMUM', 380, -640, dust_r_attr.outputs["Attribute"],
                      0.0)
    dust_r_gain = h.ma('MULTIPLY', 520, -640, dust_r_pos.outputs["Value"],
                       1.35)
    dust_r_mult = h.ma('ADD', 660, -640, dust_r_gain.outputs["Value"], 1.0,
                       label="dust thickness")
    dusted = h.ma('MULTIPLY', 520, -300, scaled.outputs["Value"],
                  dust_r_mult.outputs["Value"])

    # floor physical multiplier at 0.05 so a strand never pinches or inverts,
    # then convert to world-metre physical radius r_phys and feather open
    # severed cobweb tails down to 0.15x at the free tip
    r_fac = h.ma('MAXIMUM', 660, -300, dusted.outputs["Value"], 0.05)
    r_phys0 = h.ma('MULTIPLY', 780, -300, r_fac.outputs["Value"],
                   g["Strand Radius"])
    tip_attr = h.named('FLOAT', "swf_free_tip", 520, -480)
    tip_drop = h.ma('MULTIPLY', 660, -480, tip_attr.outputs["Attribute"], 0.85)
    tip_scale = h.ma('SUBTRACT', 780, -480, 1.0, tip_drop.outputs["Value"],
                     label="free tip taper")
    r_phys = h.ma('MULTIPLY', 900, -300, r_phys0.outputs["Value"],
                  tip_scale.outputs["Value"], label="r_phys")

    # camera-distance sub-pixel width clamping + optical coverage:
    # clamp rendered curve radius to d_cam * 0.00024 to prevent aliasing/
    # dropout at distance without bloating macro strands into thick rods,
    # while storing swf_coverage = clamp(r_phys / r_render) for shader energy.
    act_cam = h.n("GeometryNodeInputActiveCamera", 100, -820)
    cam_info = h.n("GeometryNodeObjectInfo", 280, -820,
                   transform_space='RELATIVE', label="active camera")
    h.lk(act_cam.outputs["Active Camera"], cam_info.inputs["Object"])
    d_cam = h.vm('DISTANCE', 480, -820, pos.outputs["Position"],
                 cam_info.outputs["Location"], label="d_cam")
    cam_slen = h.vm('LENGTH', 480, -960, cam_info.outputs["Scale"])
    has_cam = h.cmp('FLOAT', 'GREATER_THAN', 660, -960,
                    cam_slen.outputs["Value"], 0.0001, label="has camera")
    cam_far = h.cmp('FLOAT', 'GREATER_EQUAL', 660, -820,
                    d_cam.outputs["Value"], 0.001, label="d_cam >= 1mm")
    use_rmin = h.bmath('AND', 820, -880, has_cam.outputs["Result"],
                       cam_far.outputs["Result"])
    r_min_raw = h.ma('MULTIPLY', 820, -740, d_cam.outputs["Value"], 0.00024,
                     label="r_min raw")
    r_min_sw = h.n("GeometryNodeSwitch", 980, -780, input_type='FLOAT',
                   label="r_min")
    h.lk(use_rmin.outputs["Boolean"], r_min_sw.inputs["Switch"])
    r_min_sw.inputs["False"].default_value = 0.0
    h.lk(r_min_raw.outputs["Value"], r_min_sw.inputs["True"])

    r_render = h.ma('MAXIMUM', 1040, -300, r_phys.outputs["Value"],
                    r_min_sw.outputs["Output"], label="r_render")
    r_denom = h.ma('MAXIMUM', 1040, -480, r_render.outputs["Value"], 1.0e-7)
    cov_raw = h.ma('DIVIDE', 1180, -480, r_phys.outputs["Value"],
                   r_denom.outputs["Value"])
    cov_clamp = h.n("ShaderNodeClamp", 1320, -480, label="swf_coverage")
    h.lk(cov_raw.outputs["Value"], cov_clamp.inputs["Value"])
    cov_clamp.inputs["Min"].default_value = 0.05
    cov_clamp.inputs["Max"].default_value = 1.0

    # store optical coverage on the curve points, capture both physical and
    # rendered radii for downstream micro-structures, and set curve radius
    st_cov = h.store('FLOAT', 'POINT', A_COVERAGE, -520, 100,
                     geo=tip_curl.outputs["Geometry"],
                     value=cov_clamp.outputs["Result"])

    cap_r = h.n("GeometryNodeCaptureAttribute", -360, 100,
                domain='POINT', label="capture radii")
    cap_r.capture_items.new('FLOAT', name="r_phys")
    cap_r.capture_items.new('FLOAT', name="r_render")
    h.lk(st_cov.outputs["Geometry"], cap_r.inputs["Geometry"])
    h.lk(r_phys.outputs["Value"], cap_r.inputs["r_phys"])
    h.lk(r_render.outputs["Value"], cap_r.inputs["r_render"])

    setrad = h.n("GeometryNodeSetCurveRadius", -200, 100)
    h.lk(cap_r.outputs["Geometry"], setrad.inputs["Curve"])
    h.lk(r_render.outputs["Value"], setrad.inputs["Radius"])

    # unit-radius profile circle scaled by curve radius (r_render in world m);
    # used for mesh-export fallback and internally by Dew physics proximity
    circle = h.n("GeometryNodeCurvePrimitiveCircle", -200, -100,
                 label="unit profile")
    h.lk(g["Profile Resolution"], circle.inputs["Resolution"])
    circle.inputs["Radius"].default_value = 1.0

    c2m = h.n("GeometryNodeCurveToMesh", 0, 100)
    h.lk(setrad.outputs["Curve"], c2m.inputs["Curve"])
    h.lk(circle.outputs["Curve"], c2m.inputs["Profile Curve"])
    # 4.3+ requires explicit Scale on CurveToMesh; reading the curve's stored
    # Radius attribute (r_render) avoids re-evaluating the field graph and
    # produces exact world-metre tubes in both 4.2 and 4.3-5.2
    if "Scale" in c2m.inputs:
        crad_in = h.n("GeometryNodeInputRadius", -160, 0)
        h.lk(crad_in.outputs["Radius"], c2m.inputs["Scale"])

    c2m_smooth = h.n("GeometryNodeSetShadeSmooth", 180, 100,
                     label="smooth mesh")
    h.lk(c2m.outputs["Mesh"], c2m_smooth.inputs["Geometry"])
    c2m_smooth.inputs["Shade Smooth"].default_value = True

    render_sw = h.n("GeometryNodeSwitch", 360, 100,
                    input_type='GEOMETRY', label="render as curves")
    h.lk(g["Render as Curves"], render_sw.inputs["Switch"])
    h.lk(c2m_smooth.outputs["Geometry"], render_sw.inputs["False"])
    h.lk(setrad.outputs["Curve"], render_sw.inputs["True"])

    # natural silk -> synthetic web-fluid; the tension heatmap is a debug
    # view, so it overrides whichever of the two is selected
    web_sw = h.n("GeometryNodeSwitch", 120, -100,
                 input_type='MATERIAL', label="synth web")
    h.lk(g["Synth Web"], web_sw.inputs["Switch"])
    h.lk(g["Silk Material"], web_sw.inputs["False"])
    h.lk(g["Synth Material"], web_sw.inputs["True"])

    mat_sw = h.n("GeometryNodeSwitch", 300, -100,
                 input_type='MATERIAL', label="tension view")
    h.lk(g["Show Tension"], mat_sw.inputs["Switch"])
    h.lk(web_sw.outputs["Output"], mat_sw.inputs["False"])
    h.lk(g["Tension Material"], mat_sw.inputs["True"])

    silk = h.n("GeometryNodeSetMaterial", 540, 100, label="silk material")
    h.lk(render_sw.outputs["Output"], silk.inputs["Geometry"])
    h.lk(mat_sw.outputs["Output"], silk.inputs["Material"])

    # ---- micro-structure 1: Plateau-Rayleigh viscid glue pearls ------------
    # Appears strictly on Orb Web capture spirals (swf_glue_zone > 0.5).
    # Continuous 1.6mm pearl-necklace cadence driven directly from Strand Radius
    # (independent of taper/rad_scale) so mid-span beads never shrink away.
    c2p_glue = h.n("GeometryNodeCurveToPoints", 900, 700, mode='LENGTH',
                   label="glue sample")
    h.lk(setrad.outputs["Curve"], c2p_glue.inputs["Curve"])
    c2p_glue.inputs["Length"].default_value = 0.0016

    cap_gtan = h.n("GeometryNodeCaptureAttribute", 1100, 700,
                   domain='POINT', label="glue tangent")
    cap_gtan.capture_items.new('VECTOR', name="Tangent")
    h.lk(c2p_glue.outputs["Points"], cap_gtan.inputs["Geometry"])
    h.lk(c2p_glue.outputs["Tangent"], cap_gtan.inputs["Tangent"])

    glue_attr = h.named('FLOAT', A_GLUE_ZONE, 1100, 520)
    not_glue = h.cmp('FLOAT', 'LESS_EQUAL', 1300, 520,
                     glue_attr.outputs["Attribute"], 0.5, label="not glue")
    glue_pts = h.n("GeometryNodeDeleteGeometry", 1300, 700, domain='POINT',
                   label="keep glue zone")
    h.lk(cap_gtan.outputs["Geometry"], glue_pts.inputs["Geometry"])
    h.lk(not_glue.outputs["Result"], glue_pts.inputs["Selection"])

    glue_ico = h.n("GeometryNodeMeshIcoSphere", 1300, 940, label="glue bead")
    glue_ico.inputs["Radius"].default_value = 1.0
    glue_ico.inputs["Subdivisions"].default_value = 2
    glue_smooth = h.n("GeometryNodeSetShadeSmooth", 1480, 940)
    h.lk(glue_ico.outputs["Mesh"], glue_smooth.inputs["Geometry"])
    glue_smooth.inputs["Shade Smooth"].default_value = True

    glue_rot = h.n("FunctionNodeAlignRotationToVector", 1500, 520,
                   axis='Z', label="align tangent")
    h.lk(cap_gtan.outputs["Tangent"], glue_rot.inputs["Vector"])

    # Primary (even: 2.5x Strand Radius) / satellite (odd: 1.15x Strand Radius)
    # alternation modulated by subtle organic jitter (0.88..1.12)
    g_idx = h.n("GeometryNodeInputIndex", 1140, 220)
    g_mod = h.ma('MODULO', 1300, 220, g_idx.outputs["Index"], 2.0,
                 label="primary/satellite")
    g_alt = h.n("ShaderNodeMapRange", 1480, 220, label="pearl radius mult")
    g_alt.clamp = True
    g_alt.inputs["From Min"].default_value = 0.0
    g_alt.inputs["From Max"].default_value = 1.0
    g_alt.inputs["To Min"].default_value = 2.5
    g_alt.inputs["To Max"].default_value = 1.15
    h.lk(g_mod.outputs["Value"], g_alt.inputs["Value"])

    seed_g = h.ma('ADD', 1300, 360, g["Seed"], 11.0)
    rv_g = h.n("FunctionNodeRandomValue", 1480, 360, data_type='FLOAT',
               label="glue var")
    gmn, gmx = minmax_sockets(rv_g)
    gmn.default_value = 0.88
    gmx.default_value = 1.12
    h.lk(seed_g.outputs["Value"], rv_g.inputs["Seed"])
    g_mult = h.ma('MULTIPLY', 1660, 290, g_alt.outputs["Result"],
                  _rv_value(rv_g), label="bead size factor")

    g_r = h.ma('MULTIPLY', 1960, 440, g["Strand Radius"],
               g_mult.outputs["Value"], label="pearl radius")
    g_rz = h.ma('MULTIPLY', 2140, 440, g_r.outputs["Value"], 1.36)
    g_scale = h.n("ShaderNodeCombineXYZ", 2320, 440, label="glue scale")
    h.lk(g_r.outputs["Value"], g_scale.inputs["X"])
    h.lk(g_r.outputs["Value"], g_scale.inputs["Y"])
    h.lk(g_rz.outputs["Value"], g_scale.inputs["Z"])

    glue_iop = h.n("GeometryNodeInstanceOnPoints", 2540, 700,
                   label="instance glue")
    h.lk(glue_pts.outputs["Geometry"], glue_iop.inputs["Points"])
    h.lk(glue_smooth.outputs["Geometry"], glue_iop.inputs["Instance"])
    h.lk(glue_rot.outputs["Rotation"], glue_iop.inputs["Rotation"])
    h.lk(g_scale.outputs["Vector"], glue_iop.inputs["Scale"])

    glue_real = h.n("GeometryNodeRealizeInstances", 2720, 700)
    h.lk(glue_iop.outputs["Instances"], glue_real.inputs["Geometry"])
    glue_mat = h.n("GeometryNodeSetMaterial", 2900, 700, label="glue mat")
    h.lk(glue_real.outputs["Geometry"], glue_mat.inputs["Geometry"])
    h.lk(g["Glue Material"], glue_mat.inputs["Material"])

    glue_switch = h.n("GeometryNodeSwitch", 3080, 700,
                      input_type='GEOMETRY', label="glue beads on/off")
    h.lk(g["Glue Beads"], glue_switch.inputs["Switch"])
    h.lk(glue_mat.outputs["Geometry"], glue_switch.inputs["True"])

    # ---- micro-structure 2: tangled fibrous attic lint tufts ---------------
    # Amorphous curled cotton micro-fiber nests + jagged dust flakes, gated by
    # low-frequency 3D spatial noise patches and position-jittered so tufts
    # clump organically at sags/junctions with zero rosary-bead cadence.
    c2p_dust = h.n("GeometryNodeCurveToPoints", 900, 1500, mode='LENGTH',
                   label="dust sample")
    h.lk(setrad.outputs["Curve"], c2p_dust.inputs["Curve"])
    c2p_dust.inputs["Length"].default_value = 0.0055

    cap_dtan = h.n("GeometryNodeCaptureAttribute", 1100, 1500,
                   domain='POINT', label="dust tangent")
    cap_dtan.capture_items.new('VECTOR', name="Tangent")
    h.lk(c2p_dust.outputs["Points"], cap_dtan.inputs["Geometry"])
    h.lk(c2p_dust.outputs["Tangent"], cap_dtan.inputs["Tangent"])

    dust_f = h.named('FLOAT', A_DUST_LOAD, 1100, 1280)
    d_pos = h.ma('MAXIMUM', 1240, 1340, dust_f.outputs["Attribute"], 0.0)
    dust_low = h.cmp('FLOAT', 'LESS_THAN', 1400, 1360,
                     d_pos.outputs["Value"], 0.25, label="clean silk")

    # 3D spatial patch noise breaks uniform cadence into organic lint clumps
    d_wpos = h.n("GeometryNodeInputPosition", 900, 1140)
    d_patch_n = h.n("ShaderNodeTexNoise", 1060, 1140, label="lint patch noise")
    h.lk(d_wpos.outputs["Position"], d_patch_n.inputs["Vector"])
    d_patch_n.inputs["Scale"].default_value = 5.5
    d_patch_n.inputs["Detail"].default_value = 3.0
    d_patch_map = h.n("ShaderNodeMapRange", 1220, 1140, label="patch gate")
    d_patch_map.clamp = True
    d_patch_map.inputs["From Min"].default_value = 0.30
    d_patch_map.inputs["From Max"].default_value = 0.65
    d_patch_map.inputs["To Min"].default_value = 0.0
    d_patch_map.inputs["To Max"].default_value = 1.0
    h.lk(d_patch_n.outputs["Fac"], d_patch_map.inputs["Value"])

    dust_ppow = h.ma('POWER', 1280, 1240, d_pos.outputs["Value"], 1.5)
    dust_prob = h.ma('MULTIPLY', 1420, 1240, dust_ppow.outputs["Value"],
                     d_patch_map.outputs["Result"], label="clump probability")

    seed_dsel = h.ma('ADD', 1240, 1020, g["Seed"], 17.0)
    rv_dsel = h.n("FunctionNodeRandomValue", 1400, 1020, data_type='FLOAT',
                  label="dust keep")
    dsmn, dsmx = minmax_sockets(rv_dsel)
    dsmn.default_value = 0.0
    dsmx.default_value = 1.0
    h.lk(seed_dsel.outputs["Value"], rv_dsel.inputs["Seed"])
    dust_thin = h.cmp('FLOAT', 'GREATER_THAN', 1560, 1200,
                      _rv_value(rv_dsel), dust_prob.outputs["Value"])
    dust_del_sel = h.bmath('OR', 1700, 1280, dust_low.outputs["Result"],
                           dust_thin.outputs["Result"])

    dust_pts0 = h.n("GeometryNodeDeleteGeometry", 1700, 1500, domain='POINT',
                    label="keep dust patches")
    h.lk(cap_dtan.outputs["Geometry"], dust_pts0.inputs["Geometry"])
    h.lk(dust_del_sel.outputs["Boolean"], dust_pts0.inputs["Selection"])

    # Jitter kept dust points strictly ALONG the strand tangent so spacing is
    # irregular while every tuft stays physically anchored to the silk strand
    seed_djit = h.ma('ADD', 1700, 1660, g["Seed"], 41.0)
    rv_djit = h.n("FunctionNodeRandomValue", 1860, 1660,
                  data_type='FLOAT', label="dust tangent jitter")
    djmn, djmx = minmax_sockets(rv_djit)
    djmn.default_value = -0.0024
    djmx.default_value = 0.0024
    h.lk(seed_djit.outputs["Value"], rv_djit.inputs["Seed"])
    djit_vec = h.vscale(1900, 1660, cap_dtan.outputs["Tangent"],
                        _rv_value(rv_djit))
    dust_pts = h.n("GeometryNodeSetPosition", 1900, 1500,
                   label="jitter dust points")
    h.lk(dust_pts0.outputs["Geometry"], dust_pts.inputs["Geometry"])
    h.lk(djit_vec.outputs["Vector"], dust_pts.inputs["Offset"])

    # Tangled micro-fiber lint cluster: 6 angled curves resampled to 10 points,
    # curled strongly in 3D via rough noise, Catmull-Rom smoothed and swept
    # with an ultra-fine 4-sided 0.055-radius profile
    fiber_join = h.n("GeometryNodeJoinGeometry", 1120, 1980,
                     label="join 6 lint fibers")
    fiber_endpoints = (
        ((-1.10, -0.30, -0.50), (1.10,  0.40,  0.60)),
        (( 0.50, -1.00,  0.40), (-0.60, 1.10, -0.50)),
        ((-0.40,  0.50, -1.20), (0.50, -0.40,  1.20)),
        ((-0.90,  0.70,  0.30), (0.80, -0.60, -0.70)),
        (( 0.70,  0.60, -0.80), (-0.80, -0.70, 0.90)),
        ((-0.30, -0.90,  0.80), (0.40,  0.90, -0.70)),
    )
    for fi, (p0, p1) in enumerate(fiber_endpoints):
        fln = h.n("GeometryNodeCurvePrimitiveLine", 880, 1780 + fi * 90,
                  label="lint fiber %d" % (fi + 1))
        fln.inputs["Start"].default_value = p0
        fln.inputs["End"].default_value = p1
        h.lk(fln.outputs["Curve"], fiber_join.inputs["Geometry"])

    f_resamp = h.n("GeometryNodeResampleCurve", 1280, 1980,
                   label="resample fibers")
    h.lk(fiber_join.outputs["Geometry"], f_resamp.inputs["Curve"])
    f_resamp.inputs["Count"].default_value = 10

    f_pos = h.n("GeometryNodeInputPosition", 1120, 2240)
    f_noise = h.n("ShaderNodeTexNoise", 1280, 2240, label="curl noise")
    h.lk(f_pos.outputs["Position"], f_noise.inputs["Vector"])
    f_noise.inputs["Scale"].default_value = 2.2
    f_noise.inputs["Detail"].default_value = 5.0
    f_noise.inputs["Roughness"].default_value = 0.80
    f_off0 = h.vm('SUBTRACT', 1440, 2240, f_noise.outputs["Color"],
                  (0.5, 0.5, 0.5))
    f_off = h.vscale(1600, 2240, f_off0.outputs["Vector"], 1.4)

    f_disp = h.n("GeometryNodeSetPosition", 1460, 1980, label="curl fibers")
    h.lk(f_resamp.outputs["Curve"], f_disp.inputs["Geometry"])
    h.lk(f_off.outputs["Vector"], f_disp.inputs["Offset"])

    f_ctype = h.n("GeometryNodeCurveSplineType", 1620, 1980,
                  spline_type='CATMULL_ROM', label="smooth curl")
    h.lk(f_disp.outputs["Geometry"], f_ctype.inputs["Curve"])
    f_cres = h.n("GeometryNodeSetSplineResolution", 1780, 1980)
    h.lk(f_ctype.outputs["Curve"], f_cres.inputs["Geometry"])
    f_cres.inputs["Resolution"].default_value = 2

    f_prof = h.n("GeometryNodeCurvePrimitiveCircle", 1780, 2140,
                 label="fiber profile")
    f_prof.inputs["Resolution"].default_value = 4
    f_prof.inputs["Radius"].default_value = 0.055

    f_c2m = h.n("GeometryNodeCurveToMesh", 1940, 1980, label="sweep fibers")
    h.lk(f_cres.outputs["Geometry"], f_c2m.inputs["Curve"])
    h.lk(f_prof.outputs["Curve"], f_c2m.inputs["Profile Curve"])
    if "Scale" in f_c2m.inputs:
        f_c2m.inputs["Scale"].default_value = 1.0

    f_smooth = h.n("GeometryNodeSetShadeSmooth", 2100, 1980)
    h.lk(f_c2m.outputs["Mesh"], f_smooth.inputs["Geometry"])
    f_smooth.inputs["Shade Smooth"].default_value = True

    # 2 tiny heavily-jagged, flattened flaky dust chips nested off-center
    chip_ico = h.n("GeometryNodeMeshIcoSphere", 1280, 2460, label="dust flake")
    chip_ico.inputs["Radius"].default_value = 1.0
    chip_ico.inputs["Subdivisions"].default_value = 1
    chip_ppos = h.n("GeometryNodeInputPosition", 1280, 2600)
    chip_noise = h.n("ShaderNodeTexNoise", 1440, 2600, label="flake noise")
    h.lk(chip_ppos.outputs["Position"], chip_noise.inputs["Vector"])
    chip_noise.inputs["Scale"].default_value = 3.2
    chip_noise.inputs["Detail"].default_value = 5.0
    chip_noise.inputs["Roughness"].default_value = 0.85
    chip_off0 = h.vm('SUBTRACT', 1600, 2600, chip_noise.outputs["Color"],
                     (0.5, 0.5, 0.5))
    chip_off = h.vscale(1760, 2600, chip_off0.outputs["Vector"], 0.95)
    chip_disp = h.n("GeometryNodeSetPosition", 1600, 2460,
                    label="jagged flake")
    h.lk(chip_ico.outputs["Mesh"], chip_disp.inputs["Geometry"])
    h.lk(chip_off.outputs["Vector"], chip_disp.inputs["Offset"])

    chip1 = h.n("GeometryNodeTransform", 1800, 2420, label="flake A")
    h.lk(chip_disp.outputs["Geometry"], chip1.inputs["Geometry"])
    chip1.inputs["Translation"].default_value = (0.28, -0.18, 0.22)
    chip1.inputs["Rotation"].default_value = (0.70, -0.50, 1.10)
    chip1.inputs["Scale"].default_value = (0.55, 0.35, 0.18)

    chip2 = h.n("GeometryNodeTransform", 1800, 2560, label="flake B")
    h.lk(chip_disp.outputs["Geometry"], chip2.inputs["Geometry"])
    chip2.inputs["Translation"].default_value = (-0.25, 0.22, -0.26)
    chip2.inputs["Rotation"].default_value = (-0.90, 0.80, -0.40)
    chip2.inputs["Scale"].default_value = (0.55, 0.35, 0.18)

    tuft_join = h.n("GeometryNodeJoinGeometry", 2260, 2120,
                    label="join fibers + flakes")
    h.lk(f_smooth.outputs["Geometry"], tuft_join.inputs["Geometry"])
    h.lk(chip1.outputs["Geometry"], tuft_join.inputs["Geometry"])
    h.lk(chip2.outputs["Geometry"], tuft_join.inputs["Geometry"])

    # Small off-center snag (<= 0.25x tuft radius) so core always wraps silk
    dust_tuft = h.n("GeometryNodeTransform", 2420, 2120,
                    label="off-center snag")
    h.lk(tuft_join.outputs["Geometry"], dust_tuft.inputs["Geometry"])
    dust_tuft.inputs["Translation"].default_value = (0.14, 0.08, -0.14)

    # tangent-aligned base with generous 3D local jitter/roll
    dust_align = h.n("FunctionNodeAlignRotationToVector", 2060, 1340,
                     axis='Z', label="dust tangent align")
    h.lk(cap_dtan.outputs["Tangent"], dust_align.inputs["Vector"])
    seed_drot = h.ma('ADD', 1860, 1140, g["Seed"], 23.0)
    rv_drot = h.n("FunctionNodeRandomValue", 2040, 1140,
                  data_type='FLOAT_VECTOR', label="dust rand rot")
    drmn, drmx = minmax_sockets(rv_drot)
    drmn.default_value = (-0.95, -0.95, 0.0)
    drmx.default_value = (0.95, 0.95, 6.283185)
    h.lk(seed_drot.outputs["Value"], rv_drot.inputs["Seed"])
    dust_e2r = h.n("FunctionNodeEulerToRotation", 2220, 1140)
    h.lk(_rv_value(rv_drot), dust_e2r.inputs["Euler"])
    dust_rot = h.n("FunctionNodeRotateRotation", 2380, 1260,
                   rotation_space='LOCAL', label="dust rot")
    h.lk(dust_align.outputs["Rotation"], dust_rot.inputs["Rotation"])
    h.lk(dust_e2r.outputs["Rotation"], dust_rot.inputs["Rotate By"])

    # wide irregular organic scale variance with non-uniform axis multipliers
    d_pow = h.ma('POWER', 1800, 1820, d_pos.outputs["Value"], 1.20)
    d_ld0 = h.ma('MULTIPLY', 1940, 1820, d_pow.outputs["Value"], 2.6)
    d_ld1 = h.ma('ADD', 2080, 1820, d_ld0.outputs["Value"], 0.45)
    d_r0 = h.ma('MULTIPLY', 1980, 1700, cap_r.outputs["r_phys"], 4.0)
    d_r1 = h.ma('MULTIPLY', 2220, 1760, d_r0.outputs["Value"],
                d_ld1.outputs["Value"])
    seed_dsz = h.ma('ADD', 2080, 1940, g["Seed"], 29.0)
    rv_dsz = h.n("FunctionNodeRandomValue", 2240, 1940, data_type='FLOAT',
                 label="dust size var")
    dzmn, dzmx = minmax_sockets(rv_dsz)
    dzmn.default_value = 0.35
    dzmx.default_value = 1.85
    h.lk(seed_dsz.outputs["Value"], rv_dsz.inputs["Seed"])
    d_r = h.ma('MULTIPLY', 2400, 1760, d_r1.outputs["Value"],
               _rv_value(rv_dsz))
    d_rx = h.ma('MULTIPLY', 2560, 1840, d_r.outputs["Value"], 0.90)
    d_ry = h.ma('MULTIPLY', 2560, 1720, d_r.outputs["Value"], 1.10)
    d_rz = h.ma('MULTIPLY', 2560, 1600, d_r.outputs["Value"], 1.40)
    d_scale = h.n("ShaderNodeCombineXYZ", 2720, 1720, label="dust scale")
    h.lk(d_rx.outputs["Value"], d_scale.inputs["X"])
    h.lk(d_ry.outputs["Value"], d_scale.inputs["Y"])
    h.lk(d_rz.outputs["Value"], d_scale.inputs["Z"])

    dust_iop = h.n("GeometryNodeInstanceOnPoints", 2880, 1500,
                   label="instance dust")
    h.lk(dust_pts.outputs["Geometry"], dust_iop.inputs["Points"])
    h.lk(dust_tuft.outputs["Geometry"], dust_iop.inputs["Instance"])
    h.lk(dust_rot.outputs["Rotation"], dust_iop.inputs["Rotation"])
    h.lk(d_scale.outputs["Vector"], dust_iop.inputs["Scale"])

    dust_real = h.n("GeometryNodeRealizeInstances", 3020, 1500)
    h.lk(dust_iop.outputs["Instances"], dust_real.inputs["Geometry"])
    dust_mat = h.n("GeometryNodeSetMaterial", 3220, 1500, label="dust mat")
    h.lk(dust_real.outputs["Geometry"], dust_mat.inputs["Geometry"])
    h.lk(g["Dust Material"], dust_mat.inputs["Material"])

    dust_switch = h.n("GeometryNodeSwitch", 3420, 1500,
                      input_type='GEOMETRY', label="dust floccules on/off")
    h.lk(g["Dust Floccules"], dust_switch.inputs["Switch"])
    h.lk(dust_mat.outputs["Geometry"], dust_switch.inputs["True"])

    # ---- micro-structure 3: piriform anchor attachment pads ----------------
    # Flared silk attachment foot at every pinned anchor vertex (swf_pin).
    pin_attr = h.named('BOOLEAN', A_PIN, 900, 2240)
    pad_pts = h.n("GeometryNodeMeshToPoints", 1100, 2360, label="pin points")
    h.lk(reveal.outputs["Geometry"], pad_pts.inputs["Mesh"])
    h.lk(pin_attr.outputs["Attribute"], pad_pts.inputs["Selection"])

    pad_cone = h.n("GeometryNodeMeshCone", 1100, 2560, label="anchor pad")
    pad_cone.inputs["Vertices"].default_value = 7
    pad_cone.inputs["Radius Top"].default_value = 0.2
    pad_cone.inputs["Radius Bottom"].default_value = 1.0
    pad_cone.inputs["Depth"].default_value = 1.0
    pad_smooth = h.n("GeometryNodeSetShadeSmooth", 1300, 2560)
    h.lk(pad_cone.outputs["Mesh"], pad_smooth.inputs["Geometry"])
    pad_smooth.inputs["Shade Smooth"].default_value = True

    seed_p = h.ma('ADD', 1100, 2100, g["Seed"], 37.0)
    rv_prot = h.n("FunctionNodeRandomValue", 1280, 2100,
                  data_type='FLOAT_VECTOR', label="pad rot")
    pmn, pmx = minmax_sockets(rv_prot)
    pmn.default_value = (0.0, 0.0, 0.0)
    pmx.default_value = (6.283185, 6.283185, 6.283185)
    h.lk(seed_p.outputs["Value"], rv_prot.inputs["Seed"])
    pad_rot = h.n("FunctionNodeEulerToRotation", 1480, 2100)
    h.lk(_rv_value(rv_prot), pad_rot.inputs["Euler"])

    pad_r = h.ma('MULTIPLY', 1300, 2240, g["Strand Radius"], 3.8)
    pad_h = h.ma('MULTIPLY', 1300, 2380, g["Strand Radius"], 1.2)
    pad_scale = h.n("ShaderNodeCombineXYZ", 1500, 2300, label="pad scale")
    h.lk(pad_r.outputs["Value"], pad_scale.inputs["X"])
    h.lk(pad_r.outputs["Value"], pad_scale.inputs["Y"])
    h.lk(pad_h.outputs["Value"], pad_scale.inputs["Z"])

    pad_iop = h.n("GeometryNodeInstanceOnPoints", 1720, 2360,
                  label="instance pads")
    h.lk(pad_pts.outputs["Points"], pad_iop.inputs["Points"])
    h.lk(pad_smooth.outputs["Geometry"], pad_iop.inputs["Instance"])
    h.lk(pad_rot.outputs["Rotation"], pad_iop.inputs["Rotation"])
    h.lk(pad_scale.outputs["Vector"], pad_iop.inputs["Scale"])

    pad_real = h.n("GeometryNodeRealizeInstances", 1920, 2360)
    h.lk(pad_iop.outputs["Instances"], pad_real.inputs["Geometry"])
    pad_cov = h.store('FLOAT', 'POINT', A_COVERAGE, 2120, 2360,
                      geo=pad_real.outputs["Geometry"], value=1.0)
    pad_mat = h.n("GeometryNodeSetMaterial", 2320, 2360, label="pad mat")
    h.lk(pad_cov.outputs["Geometry"], pad_mat.inputs["Geometry"])
    h.lk(mat_sw.outputs["Output"], pad_mat.inputs["Material"])

    pad_switch = h.n("GeometryNodeSwitch", 2520, 2360,
                     input_type='GEOMETRY', label="anchor pads on/off")
    h.lk(g["Anchor Pads"], pad_switch.inputs["Switch"])
    h.lk(pad_mat.outputs["Geometry"], pad_switch.inputs["True"])

    # ---- dew: initial scatter (feeds the sim zone's frame-1 state) ---------
    # distribute by COUNT derived from control-point count (constant during
    # simulation) so droplet count never depends on deformed length
    slen = h.n("GeometryNodeSplineLength", -650, -700)
    spans = h.ma('SUBTRACT', -500, -700,
                 slen.outputs["Point Count"], 1.0)
    dcount = h.ma('MULTIPLY', -500, -900,
                  spans.outputs["Value"], g["Dew Per Span"])
    dround = h.ma('ROUND', -350, -900, dcount.outputs["Value"])
    dmax = h.ma('MAXIMUM', -350, -700, dround.outputs["Value"], 1.0)

    c2p = h.n("GeometryNodeCurveToPoints", -200, -700, mode='COUNT')
    h.lk(setrad.outputs["Curve"], c2p.inputs["Curve"])
    h.lk(dmax.outputs["Value"], c2p.inputs["Count"])

    rv = h.n("FunctionNodeRandomValue", -300, -1000, data_type='FLOAT')
    mn, mx = minmax_sockets(rv)
    mn.default_value = 0.0
    mx.default_value = 1.0
    h.lk(g["Seed"], rv.inputs["Seed"])

    drop = h.cmp('FLOAT', 'GREATER_THAN', -50, -1000,
                 rv.outputs["Value"], g["Dew Amount"], label="thin out")
    delete = h.n("GeometryNodeDeleteGeometry", 0, -700, domain='POINT')
    h.lk(c2p.outputs["Points"], delete.inputs["Geometry"])
    h.lk(drop.outputs["Result"], delete.inputs["Selection"])

    # per-droplet identity random in 0..1 — modulates growth rate, detach
    # threshold, and render size, and is re-hashed on every drip cycle
    seed2 = h.ma('ADD', -450, -1250, g["Seed"], 2.0)
    r_init = h.n("FunctionNodeRandomValue", -300, -1250, data_type='FLOAT')
    imn, imx = minmax_sockets(r_init)
    imn.default_value = 0.0
    imx.default_value = 1.0
    h.lk(seed2.outputs["Value"], r_init.inputs["Seed"])

    dpos0 = h.n("GeometryNodeInputPosition", 150, -1000)
    # birth size: decorrelated hash of the identity → 0.05..0.40
    sh0 = h.ma('MULTIPLY', 150, -1250, r_init.outputs["Value"], 3.77)
    sh1 = h.ma('ADD', 300, -1250, sh0.outputs["Value"], 0.211)
    sh2 = h.ma('FRACT', 450, -1250, sh1.outputs["Value"])
    sh3 = h.ma('MULTIPLY', 600, -1250, sh2.outputs["Value"], 0.35)
    size0 = h.ma('ADD', 750, -1250, sh3.outputs["Value"], 0.05)

    st_rand0 = h.store('FLOAT', 'POINT', A_DEW_RAND, 200, -700,
                       geo=delete.outputs["Geometry"],
                       value=r_init.outputs["Value"])
    st_home0 = h.store('FLOAT_VECTOR', 'POINT', A_DEW_HOME, 400, -700,
                       geo=st_rand0.outputs["Geometry"],
                       value=dpos0.outputs["Position"])
    st_size0 = h.store('FLOAT', 'POINT', A_DEW_SIZE, 600, -700,
                       geo=st_home0.outputs["Geometry"],
                       value=size0.outputs["Value"])
    st_fall0 = h.store('BOOLEAN', 'POINT', A_DEW_FALL, 800, -700,
                       geo=st_size0.outputs["Geometry"])  # starts attached
    st_dprev0 = h.store('FLOAT_VECTOR', 'POINT', A_DEW_PREV, 1000, -700,
                        geo=st_fall0.outputs["Geometry"],
                        value=dpos0.outputs["Position"])

    # ---- dew: droplet physics sim zone -------------------------------------
    dz_in, dz_out = h.sim_zone(1300, 4700, y=-700)
    h.lk(st_dprev0.outputs["Geometry"], dz_in.inputs["Geometry"])
    ddt = dz_in.outputs["Delta Time"]

    # state reads (evaluated per store node, ordering below keeps them "old")
    dpos = h.n("GeometryNodeInputPosition", 1500, -1100)
    dprev_a = h.named('FLOAT_VECTOR', A_DEW_PREV, 1500, -1250)
    dhome_a = h.named('FLOAT_VECTOR', A_DEW_HOME, 1500, -1400)
    dsize_a = h.named('FLOAT', A_DEW_SIZE, 1500, -1550)
    dfall_a = h.named('BOOLEAN', A_DEW_FALL, 1500, -1700)
    drand_a = h.named('FLOAT', A_DEW_RAND, 1500, -1850)

    # cling: snap to the nearest point on the silk tube surface (same
    # nearest-surface pattern the solver uses for collision), so attached
    # droplets ride the deforming web and survive topology changes
    tube_pos = h.n("GeometryNodeInputPosition", 1500, -2100)
    dsns_p = h.n("GeometryNodeSampleNearestSurface", 1750, -2000,
                 label="strand hit pos", data_type='FLOAT_VECTOR')
    h.lk(c2m.outputs["Mesh"], dsns_p.inputs["Mesh"])
    h.lk(tube_pos.outputs["Position"], dsns_p.inputs["Value"])
    h.lk(dpos.outputs["Position"], dsns_p.inputs["Sample Position"])

    tube_nrm = h.n("GeometryNodeInputNormal", 1500, -2400)
    dsns_n = h.n("GeometryNodeSampleNearestSurface", 1750, -2300,
                 label="strand hit normal", data_type='FLOAT_VECTOR')
    h.lk(c2m.outputs["Mesh"], dsns_n.inputs["Mesh"])
    h.lk(tube_nrm.outputs["Normal"], dsns_n.inputs["Value"])
    h.lk(dpos.outputs["Position"], dsns_n.inputs["Sample Position"])

    # strand torn away beneath the droplet? (nearest surface jumped far)
    hitd = h.vm('DISTANCE', 2050, -2000,
                dpos.outputs["Position"], dsns_p.outputs["Value"])
    lost = h.cmp('FLOAT', 'GREATER_THAN', 2250, -2000,
                 hitd.outputs["Value"], 0.15, label="strand lost")

    # tangential gravity  g_t = g - n(g.n)  slides the droplet around the
    # tube to its underside and along the strand toward low points
    gdn = h.vm('DOT_PRODUCT', 2050, -2300, (0.0, 0.0, -1.0),
               dsns_n.outputs["Value"])
    gnrm = h.vscale(2250, -2300, dsns_n.outputs["Value"],
                    gdn.outputs["Value"])
    gtan = h.vm('SUBTRACT', 2450, -2300, (0.0, 0.0, -1.0),
                gnrm.outputs["Vector"])
    # g - n(g.n) is |sin(angle to gravity)| long, not unit: the raw vector
    # slides a droplet at full speed on the tube's flank and stalls it near
    # the top and bottom, so speed swung with whichever facet it sat on.
    # Direction only — the speed below is the whole speed.
    gtann = h.vm('NORMALIZE', 2650, -2300, gtan.outputs["Vector"],
                 label="slide direction")
    # slide speed ~ 0.5 m/s * size * Dew Slide (heavy drops slide sooner)
    slide0 = h.ma('MULTIPLY', 2450, -2500, dsize_a.outputs["Attribute"],
                  g["Dew Slide"])
    slide1 = h.ma('MULTIPLY', 2650, -2500, slide0.outputs["Value"], 0.5)
    phys_gate = h.ma('MULTIPLY', 2650, -2700, slide1.outputs["Value"],
                     g["Dew Physics"], label="physics gate")
    slide2 = h.ma('MULTIPLY', 2850, -2500, phys_gate.outputs["Value"], ddt)

    # Normalizing costs stability where the tangent is short — directly on
    # top of the tube or right underneath it, g_t is nearly zero and its
    # direction is float noise, which NORMALIZE then blows up to unit
    # length. A droplet hanging under a strand would take a full-speed step
    # in a random direction every frame. Fade the speed out over the last
    # of the tangent's length instead: it recovers the old behaviour at the
    # poles (a drop underneath has nowhere to slide around to, so it hangs)
    # while keeping constant speed everywhere it actually travels.
    glen = h.vm('LENGTH', 2650, -2150, gtan.outputs["Vector"])
    fade = h.n("ShaderNodeMapRange", 2850, -2150, label="pole fade")
    fade.inputs["From Min"].default_value = 0.05
    fade.inputs["From Max"].default_value = 0.25
    h.lk(glen.outputs["Value"], fade.inputs["Value"])
    slide3 = h.ma('MULTIPLY', 3050, -2500, slide2.outputs["Value"],
                  fade.outputs["Result"])
    slide = h.vscale(3050, -2400, gtann.outputs["Vector"],
                     slide3.outputs["Value"], label="slide step")

    # Cling by relaxing toward the tube instead of snapping onto it. The
    # profile is a 6-gon, so Input Normal hands back flat facet normals: a
    # droplet parked exactly on the surface sits on a facet boundary, the
    # nearest-face query flip-flops between the two neighbours frame to
    # frame, and the tangent — - and so the slide — flips with it. Landing
    # part-way keeps it off the boundary and low-passes the facet pops that
    # remain, which is the jitter. Fast enough to still ride a deforming
    # web; `lost` above still measures the true surface distance.
    to_surf = h.vm('SUBTRACT', 2900, -2150, dsns_p.outputs["Value"],
                   dpos.outputs["Position"])
    pull = h.vscale(3050, -2150, to_surf.outputs["Vector"], 0.5,
                    label="cling")
    p_cling = h.vm('ADD', 3200, -2150, dpos.outputs["Position"],
                   pull.outputs["Vector"])
    p_att = h.vm('ADD', 3400, -2300, p_cling.outputs["Vector"],
                 slide.outputs["Vector"], label="attached pos")

    # free fall: verlet with slight drag
    velv = h.vm('SUBTRACT', 2050, -1250, dpos.outputs["Position"],
                dprev_a.outputs["Attribute"])
    veld = h.vscale(2250, -1250, velv.outputs["Vector"], 0.995)
    dt2d = h.ma('MULTIPLY', 2050, -1450, ddt, ddt)
    gz = h.ma('MULTIPLY', 2250, -1450, dt2d.outputs["Value"], -9.81)
    gvec = h.n("ShaderNodeCombineXYZ", 2450, -1450)
    h.lk(gz.outputs["Value"], gvec.inputs["Z"])
    pf0 = h.vm('ADD', 2450, -1250, dpos.outputs["Position"],
               veld.outputs["Vector"])
    p_fall = h.vm('ADD', 2650, -1250, pf0.outputs["Vector"],
                  gvec.outputs["Vector"], label="fall pos")

    # detach: weight beats surface tension (per-droplet threshold), or the
    # strand tore away — only while physics is on and still attached
    th0 = h.ma('MULTIPLY', 2050, -1700, drand_a.outputs["Attribute"], 0.6)
    thresh = h.ma('ADD', 2250, -1700, th0.outputs["Value"], 0.7,
                  label="detach threshold")
    heavy = h.cmp('FLOAT', 'GREATER_EQUAL', 2450, -1700,
                  dsize_a.outputs["Attribute"], thresh.outputs["Value"],
                  label="too heavy")
    hl = h.bmath('OR', 2650, -1750, heavy.outputs["Result"],
                 lost.outputs["Result"])
    nfall = h.bmath('NOT', 2450, -1900, dfall_a.outputs["Attribute"])
    det0 = h.bmath('AND', 2850, -1800, hl.outputs["Boolean"],
                   nfall.outputs["Boolean"])
    det = h.bmath('AND', 3050, -1800, det0.outputs["Boolean"],
                  g["Dew Physics"])

    # respawn: fallen Drip Distance below home, and home strand still there
    sep_h = h.n("ShaderNodeSeparateXYZ", 2050, -3000)
    h.lk(dhome_a.outputs["Attribute"], sep_h.inputs["Vector"])
    sep_p = h.n("ShaderNodeSeparateXYZ", 2050, -3150)
    h.lk(dpos.outputs["Position"], sep_p.inputs["Vector"])
    below = h.ma('SUBTRACT', 2250, -3050, sep_h.outputs["Z"],
                 sep_p.outputs["Z"], label="fall depth")
    fell = h.cmp('FLOAT', 'GREATER_THAN', 2450, -3050,
                 below.outputs["Value"], g["Drip Distance"])
    hsns = h.n("GeometryNodeSampleNearestSurface", 2050, -3350,
               label="home hit pos", data_type='FLOAT_VECTOR')
    h.lk(c2m.outputs["Mesh"], hsns.inputs["Mesh"])
    h.lk(tube_pos.outputs["Position"], hsns.inputs["Value"])
    h.lk(dhome_a.outputs["Attribute"], hsns.inputs["Sample Position"])
    hdist = h.vm('DISTANCE', 2350, -3350, dhome_a.outputs["Attribute"],
                 hsns.outputs["Value"])
    home_ok = h.cmp('FLOAT', 'LESS_THAN', 2550, -3350,
                    hdist.outputs["Value"], 0.15, label="home intact")
    resp0 = h.bmath('AND', 2750, -3150, dfall_a.outputs["Attribute"],
                    fell.outputs["Result"])
    resp = h.bmath('AND', 2950, -3150, resp0.outputs["Boolean"],
                   home_ok.outputs["Result"])

    # next position: respawn at home / keep falling / cling to strand
    sw_fall = h.n("GeometryNodeSwitch", 3450, -1500, input_type='VECTOR',
                  label="falling?")
    h.lk(dfall_a.outputs["Attribute"], sw_fall.inputs["Switch"])
    h.lk(p_att.outputs["Vector"], sw_fall.inputs["False"])
    h.lk(p_fall.outputs["Vector"], sw_fall.inputs["True"])
    sw_pos = h.n("GeometryNodeSwitch", 3650, -1500, input_type='VECTOR',
                 label="respawn?")
    h.lk(resp.outputs["Boolean"], sw_pos.inputs["Switch"])
    h.lk(sw_fall.outputs["Output"], sw_pos.inputs["False"])
    h.lk(dhome_a.outputs["Attribute"], sw_pos.inputs["True"])

    # ---- state update chain: every Store's field must read pre-update
    # values, so decisions are committed to scratch attrs first and each
    # attr is written only after its last "old" read
    st_npos = h.store('FLOAT_VECTOR', 'POINT', A_DEW_NPOS, 1700, -700,
                      geo=dz_in.outputs["Geometry"],
                      value=sw_pos.outputs["Output"])
    st_resp = h.store('BOOLEAN', 'POINT', A_DEW_RESP, 1900, -700,
                      geo=st_npos.outputs["Geometry"],
                      value=resp.outputs["Boolean"])
    st_det = h.store('BOOLEAN', 'POINT', A_DEW_DET, 2100, -700,
                     geo=st_resp.outputs["Geometry"],
                     value=det.outputs["Boolean"])

    dresp_a = h.named('BOOLEAN', A_DEW_RESP, 2300, -1100)
    ddet_a = h.named('BOOLEAN', A_DEW_DET, 2300, -1250)
    dnpos_a = h.named('FLOAT_VECTOR', A_DEW_NPOS, 2300, -1400)

    # prev: falling keeps verlet history; attaching/respawning resets it
    nresp = h.bmath('NOT', 3150, -3000, dresp_a.outputs["Attribute"])
    keepv = h.bmath('AND', 3350, -2950, dfall_a.outputs["Attribute"],
                    nresp.outputs["Boolean"])
    sw_prev = h.n("GeometryNodeSwitch", 3550, -2950, input_type='VECTOR',
                  label="prev pos")
    h.lk(keepv.outputs["Boolean"], sw_prev.inputs["Switch"])
    h.lk(dnpos_a.outputs["Attribute"], sw_prev.inputs["False"])
    h.lk(dpos.outputs["Position"], sw_prev.inputs["True"])
    st_dprev = h.store('FLOAT_VECTOR', 'POINT', A_DEW_PREV, 2300, -700,
                       geo=st_det.outputs["Geometry"],
                       value=sw_prev.outputs["Output"])

    # size: condensation growth while attached; reborn small on respawn
    gr0 = h.ma('MULTIPLY', 3150, -3550, drand_a.outputs["Attribute"], 5.19)
    gr1 = h.ma('ADD', 3300, -3550, gr0.outputs["Value"], 0.37)
    gr2 = h.ma('FRACT', 3450, -3550, gr1.outputs["Value"])
    gr3 = h.ma('MULTIPLY', 3600, -3550, gr2.outputs["Value"], 0.8)
    grate = h.ma('ADD', 3750, -3550, gr3.outputs["Value"], 0.6,
                 label="growth variance")
    gg0 = h.ma('MULTIPLY', 3150, -3750, g["Dew Growth"], g["Dew Physics"])
    gg1 = h.ma('MULTIPLY', 3300, -3750, gg0.outputs["Value"], ddt)
    gg2 = h.ma('MULTIPLY', 3450, -3750, gg1.outputs["Value"],
               grate.outputs["Value"])
    gact = h.ma('MULTIPLY', 3600, -3750, gg2.outputs["Value"],
                nfall.outputs["Boolean"], label="growth (attached)")
    grown = h.ma('ADD', 3750, -3750, dsize_a.outputs["Attribute"],
                 gact.outputs["Value"])
    rs0 = h.ma('MULTIPLY', 3600, -3950, drand_a.outputs["Attribute"], 3.77)
    rs1 = h.ma('ADD', 3750, -3950, rs0.outputs["Value"], 0.211)
    rs2 = h.ma('FRACT', 3900, -3950, rs1.outputs["Value"])
    rs3 = h.ma('MULTIPLY', 4050, -3950, rs2.outputs["Value"], 0.35)
    rsize = h.ma('ADD', 4200, -3950, rs3.outputs["Value"], 0.05,
                 label="reborn size")
    sw_size = h.n("GeometryNodeSwitch", 4200, -3750, input_type='FLOAT',
                  label="size")
    h.lk(dresp_a.outputs["Attribute"], sw_size.inputs["Switch"])
    h.lk(grown.outputs["Value"], sw_size.inputs["False"])
    h.lk(rsize.outputs["Value"], sw_size.inputs["True"])
    st_dsize = h.store('FLOAT', 'POINT', A_DEW_SIZE, 2500, -700,
                       geo=st_dprev.outputs["Geometry"],
                       value=sw_size.outputs["Output"])

    # falling flag
    fd = h.bmath('OR', 3350, -3250, dfall_a.outputs["Attribute"],
                 ddet_a.outputs["Attribute"])
    fnew = h.bmath('AND', 3550, -3250, fd.outputs["Boolean"],
                   nresp.outputs["Boolean"])
    st_dfall = h.store('BOOLEAN', 'POINT', A_DEW_FALL, 2700, -700,
                       geo=st_dsize.outputs["Geometry"],
                       value=fnew.outputs["Boolean"])

    # identity: re-hash each drip cycle so thresholds/sizes vary
    rh0 = h.ma('ADD', 3900, -3350, drand_a.outputs["Attribute"], 0.618034)
    rh1 = h.ma('FRACT', 4050, -3350, rh0.outputs["Value"])
    sw_rand = h.n("GeometryNodeSwitch", 4200, -3350, input_type='FLOAT',
                  label="identity")
    h.lk(dresp_a.outputs["Attribute"], sw_rand.inputs["Switch"])
    h.lk(drand_a.outputs["Attribute"], sw_rand.inputs["False"])
    h.lk(rh1.outputs["Value"], sw_rand.inputs["True"])
    st_drand = h.store('FLOAT', 'POINT', A_DEW_RAND, 2900, -700,
                       geo=st_dfall.outputs["Geometry"],
                       value=sw_rand.outputs["Output"])

    sp_dew = h.n("GeometryNodeSetPosition", 3100, -700, label="move droplets")
    h.lk(st_drand.outputs["Geometry"], sp_dew.inputs["Geometry"])
    h.lk(dnpos_a.outputs["Attribute"], sp_dew.inputs["Position"])
    h.lk(sp_dew.outputs["Geometry"], dz_out.inputs["Geometry"])

    # ---- dew: render --------------------------------------------------------
    # cull drops that fell past the recycle depth with no home to return to
    size_r = h.named('FLOAT', A_DEW_SIZE, 4900, -1100)
    rand_r = h.named('FLOAT', A_DEW_RAND, 4900, -1250)
    fall_r = h.named('BOOLEAN', A_DEW_FALL, 4900, -1400)
    home_r = h.named('FLOAT_VECTOR', A_DEW_HOME, 4900, -1550)
    pos_r = h.n("GeometryNodeInputPosition", 4900, -1700)
    csep_h = h.n("ShaderNodeSeparateXYZ", 5100, -1550)
    h.lk(home_r.outputs["Attribute"], csep_h.inputs["Vector"])
    csep_p = h.n("ShaderNodeSeparateXYZ", 5100, -1700)
    h.lk(pos_r.outputs["Position"], csep_p.inputs["Vector"])
    cbelow = h.ma('SUBTRACT', 5300, -1600, csep_h.outputs["Z"],
                  csep_p.outputs["Z"])
    cdepth = h.ma('MULTIPLY', 5300, -1800, g["Drip Distance"], 1.2)
    cpast = h.cmp('FLOAT', 'GREATER_THAN', 5500, -1650,
                  cbelow.outputs["Value"], cdepth.outputs["Value"])
    cull = h.bmath('AND', 5700, -1600, cpast.outputs["Result"],
                   fall_r.outputs["Attribute"])
    cdel = h.n("GeometryNodeDeleteGeometry", 5000, -700, domain='POINT',
               label="cull lost drops")
    h.lk(dz_out.outputs["Geometry"], cdel.inputs["Geometry"])
    h.lk(cull.outputs["Boolean"], cdel.inputs["Selection"])

    ico = h.n("GeometryNodeMeshIcoSphere", 5000, -1000, label="droplet")
    ico.inputs["Radius"].default_value = 1.0
    ico.inputs["Subdivisions"].default_value = 2

    # A subdiv-2 ico reads as a faceted rock at droplet scale. Smoothed on
    # the primitive rather than after Realize, so the flag is set on 80
    # faces once instead of on every droplet in the web. Plain shade smooth,
    # not Smooth by Angle: a sphere has no crease to preserve.
    smooth = h.n("GeometryNodeSetShadeSmooth", 5100, -1150)
    h.lk(ico.outputs["Mesh"], smooth.inputs["Geometry"])
    smooth.inputs["Shade Smooth"].default_value = True

    # render radius grows with simulated size; falling drops stretch into
    # a teardrop along world Z
    sb0 = h.ma('MULTIPLY', 5500, -1100, size_r.outputs["Attribute"], 1.5)
    sb1 = h.ma('ADD', 5650, -1100, sb0.outputs["Value"], 0.5)
    vb0 = h.ma('MULTIPLY', 5500, -1250, rand_r.outputs["Attribute"], 0.6)
    vb1 = h.ma('ADD', 5650, -1250, vb0.outputs["Value"], 0.7)
    sfac = h.ma('MULTIPLY', 5800, -1150, sb1.outputs["Value"],
                vb1.outputs["Value"])
    sbase = h.ma('MULTIPLY', 5950, -1150, sfac.outputs["Value"],
                 g["Dew Size"], label="droplet radius")
    sw_x = h.n("GeometryNodeSwitch", 5800, -1400, input_type='FLOAT',
               label="squash xy")
    h.lk(fall_r.outputs["Attribute"], sw_x.inputs["Switch"])
    sw_x.inputs["False"].default_value = 1.0
    sw_x.inputs["True"].default_value = 0.85
    sw_z = h.n("GeometryNodeSwitch", 5800, -1550, input_type='FLOAT',
               label="stretch z")
    h.lk(fall_r.outputs["Attribute"], sw_z.inputs["Switch"])
    sw_z.inputs["False"].default_value = 1.0
    sw_z.inputs["True"].default_value = 1.3
    sxy = h.ma('MULTIPLY', 6100, -1300, sbase.outputs["Value"],
               sw_x.outputs["Output"])
    sz = h.ma('MULTIPLY', 6100, -1500, sbase.outputs["Value"],
              sw_z.outputs["Output"])
    dscale = h.n("ShaderNodeCombineXYZ", 6250, -1400, label="drop scale")
    h.lk(sxy.outputs["Value"], dscale.inputs["X"])
    h.lk(sxy.outputs["Value"], dscale.inputs["Y"])
    h.lk(sz.outputs["Value"], dscale.inputs["Z"])

    iop = h.n("GeometryNodeInstanceOnPoints", 5250, -700)
    h.lk(cdel.outputs["Geometry"], iop.inputs["Points"])
    h.lk(smooth.outputs["Geometry"], iop.inputs["Instance"])
    h.lk(dscale.outputs["Vector"], iop.inputs["Scale"])

    real = h.n("GeometryNodeRealizeInstances", 5500, -700)
    h.lk(iop.outputs["Instances"], real.inputs["Geometry"])

    dewmat = h.n("GeometryNodeSetMaterial", 5700, -700)
    h.lk(real.outputs["Geometry"], dewmat.inputs["Geometry"])
    h.lk(g["Dew Material"], dewmat.inputs["Material"])

    dew_switch = h.n("GeometryNodeSwitch", 5900, -400,
                     input_type='GEOMETRY', label="dew on/off")
    h.lk(g["Enable Dew"], dew_switch.inputs["Switch"])
    h.lk(dewmat.outputs["Geometry"], dew_switch.inputs["True"])

    join = h.n("GeometryNodeJoinGeometry", 6100, 0)
    h.lk(dew_switch.outputs["Output"], join.inputs["Geometry"])
    h.lk(pad_switch.outputs["Output"], join.inputs["Geometry"])
    h.lk(dust_switch.outputs["Output"], join.inputs["Geometry"])
    h.lk(glue_switch.outputs["Output"], join.inputs["Geometry"])
    h.lk(silk.outputs["Geometry"], join.inputs["Geometry"])
    h.lk(join.outputs["Geometry"], go.inputs["Geometry"])
    return nt


STRANDIFY_VERSION = 19


def ensure_strandify_group():
    nt = bpy.data.node_groups.get(GROUP_STRANDIFY)
    if nt is not None:
        if nt.get("swf_version", 0) >= STRANDIFY_VERSION:
            return nt
        nt.name = GROUP_STRANDIFY + ".old"
    nt = _build_group()
    nt["swf_version"] = STRANDIFY_VERSION
    return nt


def strandify_modifier(obj):
    """Return the active Arachne Strandify modifier on obj, or None."""
    if obj is None or obj.type != 'MESH':
        return None
    for m in obj.modifiers:
        if (m.type == 'NODES' and m.node_group
                and m.node_group.name.startswith(GROUP_STRANDIFY)):
            return m
    return None


def apply_strandify(obj):
    """Add the strandify modifier with silk/dew materials pre-assigned.
    Reuses an existing Strandify modifier instead of stacking duplicates."""
    existing = strandify_modifier(obj)
    if existing is not None:
        return existing
    group = ensure_strandify_group()
    mod = obj.modifiers.new("Arachne Strandify", 'NODES')
    mod.node_group = group
    ensure_dust = getattr(_materials, "ensure_dust_material", None)
    ensure_glue = getattr(_materials, "ensure_glue_material", None)
    dust_mat = (ensure_dust() if ensure_dust is not None
                else bpy.data.materials.get(MAT_DUST))
    glue_mat = (ensure_glue() if ensure_glue is not None
                else bpy.data.materials.get(MAT_GLUE))
    mat_slots = [
        ("Silk Material", ensure_silk_material()),
        ("Dew Material", ensure_dew_material()),
        ("Tension Material", ensure_tension_material()),
        ("Synth Material", ensure_synth_material()),
    ]
    if dust_mat is not None:
        mat_slots.append(("Dust Material", dust_mat))
    if glue_mat is not None:
        mat_slots.append(("Glue Material", glue_mat))
    for sock_name, mat in mat_slots:
        set_modifier_input(mod, group, sock_name, mat)
    # a Web Shot mesh carries per-point arrival frames: switch the reveal
    # on for it so the strands fly instead of appearing all at once
    if obj.type == 'MESH' and obj.data.attributes.get(A_SHOT) is not None:
        set_modifier_input(mod, group, "Shot Reveal", True)
    return mod


class ARN_OT_bake_dew(Operator):
    """Bake the dew droplet simulation to disk so renders replay it
    exactly (the render depsgraph cannot reuse the viewport's live sim).
    Save the .blend file first because simulation bakes are stored beside it"""
    bl_idname = "arachne.bake_dew"
    bl_label = "Bake Dew for Render"

    @classmethod
    def poll(cls, context):
        return strandify_modifier(context.object) is not None

    def execute(self, context):
        if not bpy.data.is_saved:
            self.report({'ERROR'},
                        "Save the .blend file first; simulation bakes are "
                        "stored next to it.")
            return {'CANCELLED'}
        scene = context.scene
        frame = scene.frame_current
        try:
            bpy.ops.object.simulation_nodes_cache_bake(selected=False)
        except RuntimeError as ex:
            self.report({'ERROR'}, "Bake failed: %s" % ex)
            return {'CANCELLED'}
        finally:
            scene.frame_set(frame)
        self.report({'INFO'},
                    "Dew simulation baked; renders now replay it exactly.")
        return {'FINISHED'}


class ARN_OT_free_dew_bake(Operator):
    """Delete the baked dew simulation so it simulates live again
    (edit dew settings, then re-bake before rendering)"""
    bl_idname = "arachne.free_dew_bake"
    bl_label = "Free Dew Bake"

    @classmethod
    def poll(cls, context):
        return strandify_modifier(context.object) is not None

    def execute(self, context):
        try:
            bpy.ops.object.simulation_nodes_cache_delete(selected=False)
        except RuntimeError as ex:
            self.report({'ERROR'}, "Couldn't free bake: %s" % ex)
            return {'CANCELLED'}
        return {'FINISHED'}


class ARN_OT_add_strandify(Operator):
    """Add the strandify modifier (silk tubes + dew) to the active object"""
    bl_idname = "arachne.add_strandify"
    bl_label = "Add Strandify"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.object and context.object.type == 'MESH'

    def execute(self, context):
        obj = context.object
        if strandify_modifier(obj) is not None:
            self.report({'INFO'}, "Strandify modifier is already on this mesh.")
            return {'FINISHED'}
        apply_strandify(obj)
        return {'FINISHED'}


class ARN_OT_remove_strandify(Operator):
    """Remove the Arachne Strandify modifier from the active object"""
    bl_idname = "arachne.remove_strandify"
    bl_label = "Remove Strandify"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return strandify_modifier(context.object) is not None

    def execute(self, context):
        obj = context.object
        mod = strandify_modifier(obj)
        if mod is not None:
            obj.modifiers.remove(mod)
        return {'FINISHED'}


classes = (ARN_OT_add_strandify, ARN_OT_remove_strandify,
           ARN_OT_bake_dew, ARN_OT_free_dew_bake)


def _safe_register(cls):
    """Register defensively: if a class with this name survived a failed
    or partial previous enable, evict it first."""
    old = getattr(bpy.types, cls.__name__, None)
    if old is not None:
        try:
            bpy.utils.unregister_class(old)
        except RuntimeError:
            pass
    bpy.utils.register_class(cls)


def register():
    for c in classes:
        _safe_register(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
