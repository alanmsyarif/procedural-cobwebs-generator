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
    A_COVERAGE, A_PIN, A_SLACK, MAT_DUST, MAT_GLUE,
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
    sock_in(iface, "Strand Radius",      'NodeSocketFloat', 0.000032,
            0.00001, 0.005)
    sock_in(iface, "Radius Variation",   'NodeSocketFloat', 0.4, 0.0, 1.0)
    sock_in(iface, "Radius Taper",       'NodeSocketFloat', 0.52, 0.0, 0.95)
    sock_in(iface, "Render as Curves",   'NodeSocketBool',  False)
    sock_in(iface, "Profile Resolution", 'NodeSocketInt',   5, 3, 16)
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

    # Junction vertices (valence >= 3, e.g. Orb capture-spiral/radial crosses)
    # get sharp VECTOR Bezier handles so hanging spirals form crisp U U U cusps
    # instead of Catmull-Rom overshoot ripples, while degree-2 interior points
    # keep smooth AUTO cubic Bezier curves.
    is_junc = h.cmp('INT', 'GREATER_EQUAL', -860, 220,
                    eov.outputs["Total"], 3, label="junction vertex")
    st_junc = h.store('BOOLEAN', 'POINT', "swf_junc", -940, 100,
                      geo=st_tip.outputs["Geometry"],
                      value=is_junc.outputs["Result"])

    # ---- strands -----------------------------------------------------------
    m2c = h.n("GeometryNodeMeshToCurve", -860, 100)
    h.lk(st_junc.outputs["Geometry"], m2c.inputs["Mesh"])

    ctype = h.n("GeometryNodeCurveSplineType", -800, 100,
                label="bezier", spline_type='BEZIER')
    h.lk(m2c.outputs["Curve"], ctype.inputs["Curve"])
    h_auto = h.n("GeometryNodeCurveSetHandles", -740, 100,
                 label="smooth interior", handle_type='AUTO',
                 mode={'LEFT', 'RIGHT'})
    h.lk(ctype.outputs["Curve"], h_auto.inputs["Curve"])
    junc_attr = h.named('BOOLEAN', "swf_junc", -740, 240)
    h_vec = h.n("GeometryNodeCurveSetHandles", -680, 100,
                label="sharp junctions", handle_type='VECTOR',
                mode={'LEFT', 'RIGHT'})
    h.lk(h_auto.outputs["Curve"], h_vec.inputs["Curve"])
    h.lk(junc_attr.outputs["Attribute"], h_vec.inputs["Selection"])
    cres = h.n("GeometryNodeSetSplineResolution", -620, 100)
    h.lk(h_vec.outputs["Curve"], cres.inputs["Geometry"])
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
    tip_c1 = h.vscale(-400, 480, tip_c0.outputs["Vector"], 0.006)
    tip_w = h.named('FLOAT', "swf_free_tip", -540, 360)
    tip_off = h.vscale(-260, 480, tip_c1.outputs["Vector"],
                       tip_w.outputs["Attribute"])
    tip_curl = h.n("GeometryNodeSetPosition", -600, 100, label="tip wind curl")
    h.lk(cres.outputs["Geometry"], tip_curl.inputs["Geometry"])
    h.lk(tip_off.outputs["Vector"], tip_curl.inputs["Offset"])

    # Ultra-subtle micro-waviness strictly on very slack drapes (swf_slack >
    # 0.65) or free broken tips (zero on tensioned spiderweb silk & Orb Web).
    kink_slack = h.named('FLOAT', A_SLACK, -860, 660)
    kink_smap = h.n("ShaderNodeMapRange", -700, 660, label="very slack gate")
    kink_smap.clamp = True
    kink_smap.inputs["From Min"].default_value = 0.65
    kink_smap.inputs["From Max"].default_value = 1.0
    kink_smap.inputs["To Min"].default_value = 0.0
    kink_smap.inputs["To Max"].default_value = 1.0
    h.lk(kink_slack.outputs["Attribute"], kink_smap.inputs["Value"])
    kink_gate = h.ma('MAXIMUM', -560, 620, kink_smap.outputs["Result"],
                     tip_w.outputs["Attribute"])
    kink_pin = h.named('BOOLEAN', A_PIN, -860, 780)
    kink_npin = h.bmath('NOT', -700, 780, kink_pin.outputs["Attribute"])
    kink_w = h.ma('MULTIPLY', -420, 700, kink_gate.outputs["Value"],
                  kink_npin.outputs["Boolean"], label="kink weight")
    kink_pos = h.n("GeometryNodeInputPosition", -860, 920)
    kink_noise = h.n("ShaderNodeTexNoise", -700, 920,
                     label="slack micro-kink")
    h.lk(kink_pos.outputs["Position"], kink_noise.inputs["Vector"])
    kink_noise.inputs["Scale"].default_value = 75.0
    kink_noise.inputs["Detail"].default_value = 2.5
    kink_noise.inputs["Roughness"].default_value = 0.55
    kink_c0 = h.vm('SUBTRACT', -540, 920, kink_noise.outputs["Color"],
                   (0.5, 0.5, 0.5))
    kink_c1 = h.vscale(-400, 920, kink_c0.outputs["Vector"], 0.00018)
    kink_off = h.vscale(-260, 820, kink_c1.outputs["Vector"],
                        kink_w.outputs["Value"])
    kink_disp = h.n("GeometryNodeSetPosition", -560, 100,
                    label="slack micro-kink")
    h.lk(tip_curl.outputs["Geometry"], kink_disp.inputs["Geometry"])
    h.lk(kink_off.outputs["Vector"], kink_disp.inputs["Offset"])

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

    # Continuous 2-octave microscopic varicose powdery dust crust (0 extra polys):
    # clean silk stays 1.0x hairline, while heavy dusty bellies get subtle fine
    # powdery micro-grit swell (max ~1.42x, zero thick clay-noodle bloat).
    dust_r_attr = h.named('FLOAT', A_DUST_LOAD, 100, -640)
    dust_r_pos = h.ma('MAXIMUM', 240, -640, dust_r_attr.outputs["Attribute"],
                      0.0)
    dust_r_pow = h.ma('POWER', 380, -640, dust_r_pos.outputs["Value"], 1.35)
    dust_n1 = h.n("ShaderNodeTexNoise", 100, -780, label="varicose macro clot")
    h.lk(pos.outputs["Position"], dust_n1.inputs["Vector"])
    dust_n1.inputs["Scale"].default_value = 240.0
    dust_n1.inputs["Detail"].default_value = 3.0
    dust_n1.inputs["Roughness"].default_value = 0.55
    dust_n2 = h.n("ShaderNodeTexNoise", 100, -940, label="varicose micro grit")
    h.lk(pos.outputs["Position"], dust_n2.inputs["Vector"])
    dust_n2.inputs["Scale"].default_value = 780.0
    dust_n2.inputs["Detail"].default_value = 4.0
    dust_n2.inputs["Roughness"].default_value = 0.65
    dust_n1w = h.ma('MULTIPLY', 260, -780, dust_n1.outputs["Fac"], 0.65)
    dust_n2w = h.ma('MULTIPLY', 260, -940, dust_n2.outputs["Fac"], 0.35)
    dust_ncomb = h.ma('ADD', 400, -840, dust_n1w.outputs["Value"],
                      dust_n2w.outputs["Value"])
    dust_nmap = h.n("ShaderNodeMapRange", 540, -840, label="varicose profile")
    dust_nmap.clamp = True
    dust_nmap.inputs["From Min"].default_value = 0.25
    dust_nmap.inputs["From Max"].default_value = 0.78
    dust_nmap.inputs["To Min"].default_value = 0.15
    dust_nmap.inputs["To Max"].default_value = 1.0
    h.lk(dust_ncomb.outputs["Value"], dust_nmap.inputs["Value"])
    dust_r_var = h.ma('MULTIPLY', 520, -640, dust_r_pow.outputs["Value"],
                      dust_nmap.outputs["Result"])
    dust_r_gain = h.ma('MULTIPLY', 660, -640, dust_r_var.outputs["Value"],
                       0.35)
    dust_r_mult = h.ma('ADD', 780, -640, dust_r_gain.outputs["Value"], 1.0,
                       label="varicose dust thickness")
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
    r_min_raw = h.ma('MULTIPLY', 820, -740, d_cam.outputs["Value"], 0.000080,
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
    st_cov = h.store('FLOAT', 'POINT', A_COVERAGE, -480, 100,
                     geo=kink_disp.outputs["Geometry"],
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

    # ---- micro-structure 1: polydisperse gravity-eccentric glue pearls -----
    # Appears strictly on Orb Web capture spirals (swf_glue_zone > 0.06 so
    # pearls continue right up to radial junctions with zero stencil gap).
    # Noise-clustered polydisperse pearl sizes (2.2x..8.8x Strand Radius) with
    # tiny along-tangent jitter, size-coupled spindle-to-round aspect, gentle
    # gravity -Z hang beneath the thread, and zero distance bloat.
    c2p_glue = h.n("GeometryNodeCurveToPoints", 900, 700, mode='LENGTH',
                   label="glue sample")
    h.lk(setrad.outputs["Curve"], c2p_glue.inputs["Curve"])
    c2p_glue.inputs["Length"].default_value = 0.0012

    cap_gtan = h.n("GeometryNodeCaptureAttribute", 1100, 700,
                   domain='POINT', label="glue tangent")
    cap_gtan.capture_items.new('VECTOR', name="Tangent")
    h.lk(c2p_glue.outputs["Points"], cap_gtan.inputs["Geometry"])
    h.lk(c2p_glue.outputs["Tangent"], cap_gtan.inputs["Tangent"])

    glue_attr = h.named('FLOAT', A_GLUE_ZONE, 1100, 520)
    not_glue = h.cmp('FLOAT', 'LESS_EQUAL', 1300, 520,
                     glue_attr.outputs["Attribute"], 0.06, label="not glue")
    glue_pts0 = h.n("GeometryNodeDeleteGeometry", 1300, 700, domain='POINT',
                    label="keep glue zone")
    h.lk(cap_gtan.outputs["Geometry"], glue_pts0.inputs["Geometry"])
    h.lk(not_glue.outputs["Result"], glue_pts0.inputs["Selection"])

    # Tiny along-tangent jitter (+/-0.40mm) breaks robotic metronome spacing
    seed_gjit = h.ma('ADD', 1300, 820, g["Seed"], 13.0)
    rv_gjit = h.n("FunctionNodeRandomValue", 1460, 820, data_type='FLOAT',
                  label="glue tangent jitter")
    gjmn, gjmx = minmax_sockets(rv_gjit)
    gjmn.default_value = -0.00040
    gjmx.default_value = 0.00040
    h.lk(seed_gjit.outputs["Value"], rv_gjit.inputs["Seed"])
    gjit_vec = h.vscale(1620, 820, cap_gtan.outputs["Tangent"],
                        _rv_value(rv_gjit))
    glue_pts_j = h.n("GeometryNodeSetPosition", 1500, 700,
                     label="jitter glue points")
    h.lk(glue_pts0.outputs["Geometry"], glue_pts_j.inputs["Geometry"])
    h.lk(gjit_vec.outputs["Vector"], glue_pts_j.inputs["Offset"])

    glue_ico = h.n("GeometryNodeMeshIcoSphere", 1300, 960, label="glue bead")
    glue_ico.inputs["Radius"].default_value = 1.0
    glue_ico.inputs["Subdivisions"].default_value = 1
    glue_smooth = h.n("GeometryNodeSetShadeSmooth", 1480, 960)
    h.lk(glue_ico.outputs["Mesh"], glue_smooth.inputs["Geometry"])
    glue_smooth.inputs["Shade Smooth"].default_value = True

    glue_rot = h.n("FunctionNodeAlignRotationToVector", 1720, 520,
                   axis='Z', label="align tangent")
    h.lk(cap_gtan.outputs["Tangent"], glue_rot.inputs["Vector"])

    # Noise-clustered polydisperse size field: ~10% lush primary crystal drops
    # flanked by dense runs of fine satellite pearls (2.2x..8.8x Strand Radius)
    g_pos = h.n("GeometryNodeInputPosition", 940, 220)
    g_cl_n = h.n("ShaderNodeTexNoise", 1100, 220, label="glue cluster noise")
    h.lk(g_pos.outputs["Position"], g_cl_n.inputs["Vector"])
    g_cl_n.inputs["Scale"].default_value = 38.0
    g_cl_n.inputs["Detail"].default_value = 3.0
    g_cl_map = h.n("ShaderNodeMapRange", 1260, 220, label="cluster norm")
    g_cl_map.clamp = True
    g_cl_map.inputs["From Min"].default_value = 0.25
    g_cl_map.inputs["From Max"].default_value = 0.75
    g_cl_map.inputs["To Min"].default_value = 0.0
    g_cl_map.inputs["To Max"].default_value = 1.0
    h.lk(g_cl_n.outputs["Fac"], g_cl_map.inputs["Value"])

    seed_g = h.ma('ADD', 1100, 360, g["Seed"], 11.0)
    rv_g = h.n("FunctionNodeRandomValue", 1260, 360, data_type='FLOAT',
               label="glue rand")
    gmn, gmx = minmax_sockets(rv_g)
    gmn.default_value = 0.0
    gmx.default_value = 1.0
    h.lk(seed_g.outputs["Value"], rv_g.inputs["Seed"])

    g_cw = h.ma('MULTIPLY', 1420, 220, g_cl_map.outputs["Result"], 0.30)
    g_rw = h.ma('MULTIPLY', 1420, 360, _rv_value(rv_g), 0.70)
    g_blend = h.ma('ADD', 1560, 290, g_cw.outputs["Value"],
                   g_rw.outputs["Value"])
    g_norm = h.n("ShaderNodeMapRange", 1700, 290, label="polydisperse norm")
    g_norm.clamp = True
    g_norm.inputs["From Min"].default_value = 0.14
    g_norm.inputs["From Max"].default_value = 0.90
    g_norm.inputs["To Min"].default_value = 0.0
    g_norm.inputs["To Max"].default_value = 1.0
    h.lk(g_blend.outputs["Value"], g_norm.inputs["Value"])
    g_pow = h.ma('POWER', 1840, 290, g_norm.outputs["Result"], 3.0,
                 label="pearl coalescence curve")

    g_mult_map = h.n("ShaderNodeMapRange", 1980, 290, label="pearl radius mult")
    g_mult_map.clamp = True
    g_mult_map.inputs["From Min"].default_value = 0.0
    g_mult_map.inputs["From Max"].default_value = 1.0
    g_mult_map.inputs["To Min"].default_value = 2.2
    g_mult_map.inputs["To Max"].default_value = 8.8
    h.lk(g_pow.outputs["Value"], g_mult_map.inputs["Value"])

    g_r = h.ma('MULTIPLY', 2180, 360, g["Strand Radius"],
               g_mult_map.outputs["Result"], label="pearl radius")

    # Small beads: spindle meniscus 1.45x; jumbo drops: rounder 1.12x
    g_asp = h.n("ShaderNodeMapRange", 2120, 500, label="meniscus aspect")
    g_asp.clamp = True
    g_asp.inputs["From Min"].default_value = 0.0
    g_asp.inputs["From Max"].default_value = 1.0
    g_asp.inputs["To Min"].default_value = 1.45
    g_asp.inputs["To Max"].default_value = 1.12
    h.lk(g_pow.outputs["Value"], g_asp.inputs["Value"])
    g_rz = h.ma('MULTIPLY', 2420, 440, g_r.outputs["Value"],
                g_asp.outputs["Result"])
    g_scale = h.n("ShaderNodeCombineXYZ", 2560, 440, label="glue scale")
    h.lk(g_r.outputs["Value"], g_scale.inputs["X"])
    h.lk(g_r.outputs["Value"], g_scale.inputs["Y"])
    h.lk(g_rz.outputs["Value"], g_scale.inputs["Z"])

    # Capture scale & gravity -Z hang (-0.22 * g_r) before offsetting points
    g_drop_z = h.ma('MULTIPLY', 2420, 260, g_r.outputs["Value"], -0.22)
    cap_gdat = h.n("GeometryNodeCaptureAttribute", 1840, 700,
                   domain='POINT', label="capture glue data")
    cap_gdat.capture_items.new('VECTOR', name="Scale")
    cap_gdat.capture_items.new('FLOAT', name="DropZ")
    h.lk(glue_pts_j.outputs["Geometry"], cap_gdat.inputs["Geometry"])
    h.lk(g_scale.outputs["Vector"], cap_gdat.inputs["Scale"])
    h.lk(g_drop_z.outputs["Value"], cap_gdat.inputs["DropZ"])

    g_drop_vec = h.n("ShaderNodeCombineXYZ", 2040, 820, label="gravity hang")
    h.lk(cap_gdat.outputs["DropZ"], g_drop_vec.inputs["Z"])
    glue_pts = h.n("GeometryNodeSetPosition", 2240, 700,
                   label="eccentric gravity hang")
    h.lk(cap_gdat.outputs["Geometry"], glue_pts.inputs["Geometry"])
    h.lk(g_drop_vec.outputs["Vector"], glue_pts.inputs["Offset"])

    glue_iop = h.n("GeometryNodeInstanceOnPoints", 2540, 700,
                   label="instance glue")
    h.lk(glue_pts.outputs["Geometry"], glue_iop.inputs["Points"])
    h.lk(glue_smooth.outputs["Geometry"], glue_iop.inputs["Instance"])
    h.lk(glue_rot.outputs["Rotation"], glue_iop.inputs["Rotation"])
    h.lk(cap_gdat.outputs["Scale"], glue_iop.inputs["Scale"])

    glue_real = h.n("GeometryNodeRealizeInstances", 2720, 700)
    h.lk(glue_iop.outputs["Instances"], glue_real.inputs["Geometry"])
    glue_mat = h.n("GeometryNodeSetMaterial", 2900, 700, label="glue mat")
    h.lk(glue_real.outputs["Geometry"], glue_mat.inputs["Geometry"])
    h.lk(g["Glue Material"], glue_mat.inputs["Material"])

    glue_switch = h.n("GeometryNodeSwitch", 3080, 700,
                      input_type='GEOMETRY', label="glue beads on/off")
    h.lk(g["Glue Beads"], glue_switch.inputs["Switch"])
    h.lk(glue_mat.outputs["Geometry"], glue_switch.inputs["True"])

    # ---- micro-structure 2: continuous angular frosted micro-dust crust ----
    # Faceted chalky mineral/lint grit crumbs (Shade Smooth = False, never
    # smooth dewdrop pearls, zero hair bristles); tangent jitter gated to 0
    # near swf_junc corners so zero dust motes ever float off sharp bends.
    cap_cjunc = h.n("GeometryNodeCaptureAttribute", 740, 1460,
                    domain='POINT', label="capture junc float")
    cap_cjunc.capture_items.new('FLOAT', name="JuncF")
    cjunc_in = h.named('FLOAT', "swf_junc", 560, 1340)
    h.lk(setrad.outputs["Curve"], cap_cjunc.inputs["Geometry"])
    h.lk(cjunc_in.outputs["Attribute"], cap_cjunc.inputs["JuncF"])

    c2p_dust = h.n("GeometryNodeCurveToPoints", 900, 1460, mode='LENGTH',
                   label="micro-lint sample")
    h.lk(cap_cjunc.outputs["Geometry"], c2p_dust.inputs["Curve"])
    c2p_dust.inputs["Length"].default_value = 0.0034

    cap_dtan = h.n("GeometryNodeCaptureAttribute", 1100, 1460,
                   domain='POINT', label="dust tangent")
    cap_dtan.capture_items.new('VECTOR', name="Tangent")
    h.lk(c2p_dust.outputs["Points"], cap_dtan.inputs["Geometry"])
    h.lk(c2p_dust.outputs["Tangent"], cap_dtan.inputs["Tangent"])

    dust_f = h.named('FLOAT', A_DUST_LOAD, 1100, 1260)
    d_pos = h.ma('MAXIMUM', 1240, 1280, dust_f.outputs["Attribute"], 0.0)
    dust_low = h.cmp('FLOAT', 'LESS_THAN', 1420, 1340,
                     d_pos.outputs["Value"], 0.20, label="clean silk dust")

    # 3D spatial patch noise creates natural organic dust density variation
    d_wpos = h.n("GeometryNodeInputPosition", 900, 1120)
    d_patch_n = h.n("ShaderNodeTexNoise", 1060, 1120, label="dust patch noise")
    h.lk(d_wpos.outputs["Position"], d_patch_n.inputs["Vector"])
    d_patch_n.inputs["Scale"].default_value = 4.5
    d_patch_n.inputs["Detail"].default_value = 3.0
    d_patch_map = h.n("ShaderNodeMapRange", 1220, 1120, label="patch gate")
    d_patch_map.clamp = True
    d_patch_map.inputs["From Min"].default_value = 0.16
    d_patch_map.inputs["From Max"].default_value = 0.64
    d_patch_map.inputs["To Min"].default_value = 0.0
    d_patch_map.inputs["To Max"].default_value = 1.0
    h.lk(d_patch_n.outputs["Fac"], d_patch_map.inputs["Value"])

    d_sub0 = h.ma('SUBTRACT', 1360, 1220, d_pos.outputs["Value"], 0.14)
    d_sub = h.ma('MAXIMUM', 1500, 1220, d_sub0.outputs["Value"], 0.0)
    d_ppow = h.ma('POWER', 1640, 1220, d_sub.outputs["Value"], 1.15)
    d_prob0 = h.ma('MULTIPLY', 1780, 1220, d_ppow.outputs["Value"], 1.05)
    dust_prob = h.ma('MULTIPLY', 1920, 1180, d_prob0.outputs["Value"],
                     d_patch_map.outputs["Result"], label="dust probability")

    seed_dsel = h.ma('ADD', 1640, 1060, g["Seed"], 17.0)
    rv_dsel = h.n("FunctionNodeRandomValue", 1800, 1060, data_type='FLOAT',
                  label="dust keep")
    dsmn, dsmx = minmax_sockets(rv_dsel)
    dsmn.default_value = 0.0
    dsmx.default_value = 1.0
    h.lk(seed_dsel.outputs["Value"], rv_dsel.inputs["Seed"])
    dust_thin = h.cmp('FLOAT', 'GREATER_THAN', 2060, 1180,
                      _rv_value(rv_dsel), dust_prob.outputs["Value"])
    dust_del_sel = h.bmath('OR', 2200, 1280, dust_low.outputs["Result"],
                           dust_thin.outputs["Result"])

    dust_pts0 = h.n("GeometryNodeDeleteGeometry", 2200, 1460, domain='POINT',
                    label="keep dust points")
    h.lk(cap_dtan.outputs["Geometry"], dust_pts0.inputs["Geometry"])
    h.lk(dust_del_sel.outputs["Boolean"], dust_pts0.inputs["Selection"])

    # Tight along-tangent jitter (+/-1.4mm vs 3.4mm step) gated to 0 near any
    # swf_junc corner (interpolated JuncF > 0.05) so zero dust motes float!
    seed_djit = h.ma('ADD', 2080, 1620, g["Seed"], 41.0)
    rv_djit = h.n("FunctionNodeRandomValue", 2220, 1620, data_type='FLOAT',
                  label="dust tangent jitter")
    djmn, djmx = minmax_sockets(rv_djit)
    djmn.default_value = -0.0014
    djmx.default_value = 0.0014
    h.lk(seed_djit.outputs["Value"], rv_djit.inputs["Seed"])
    not_junc_pt = h.cmp('FLOAT', 'LESS_EQUAL', 2220, 1740,
                        cap_cjunc.outputs["JuncF"], 0.05,
                        label="away from corner")
    djit_safe = h.ma('MULTIPLY', 2380, 1660, _rv_value(rv_djit),
                     not_junc_pt.outputs["Result"], label="corner-safe jitter")
    djit_vec = h.vscale(2500, 1600, cap_dtan.outputs["Tangent"],
                        djit_safe.outputs["Value"])
    dust_pts = h.n("GeometryNodeSetPosition", 2560, 1460,
                   label="jitter dust points")
    h.lk(dust_pts0.outputs["Geometry"], dust_pts.inputs["Geometry"])
    h.lk(djit_vec.outputs["Vector"], dust_pts.inputs["Offset"])

    def _build_fiber_tuft(curves_spec, radius, y_base, offset, label_prefix):
        """Join ultra-tiny tucked micro-fuzz curl, sweep 3-sided tube,
        smooth shade, shift asymmetrically, tag swf_grit=0."""
        cjoin = h.n("GeometryNodeJoinGeometry", 1120, y_base,
                    label=f"join {label_prefix}")
        for idx, (st_pt, mid_pt, end_pt) in enumerate(curves_spec):
            bz = h.n("GeometryNodeCurveQuadraticBezier", 880,
                     y_base + idx * 120, label=f"{label_prefix} arc {idx}")
            bz.inputs["Resolution"].default_value = 4
            bz.inputs["Start"].default_value = st_pt
            bz.inputs["Middle"].default_value = mid_pt
            bz.inputs["End"].default_value = end_pt
            h.lk(bz.outputs["Curve"], cjoin.inputs["Geometry"])
        prof = h.n("GeometryNodeCurvePrimitiveCircle", 1120, y_base + 140)
        prof.inputs["Resolution"].default_value = 3
        prof.inputs["Radius"].default_value = radius
        fc2m = h.n("GeometryNodeCurveToMesh", 1300, y_base)
        h.lk(cjoin.outputs["Geometry"], fc2m.inputs["Curve"])
        h.lk(prof.outputs["Curve"], fc2m.inputs["Profile Curve"])
        if "Scale" in fc2m.inputs:
            fc2m.inputs["Scale"].default_value = 1.0
        geo_out = fc2m.outputs["Mesh"]
        if offset is not None:
            tf = h.n("GeometryNodeTransform", 1480, y_base,
                     label=f"shift {label_prefix}")
            h.lk(geo_out, tf.inputs["Geometry"])
            tf.inputs["Translation"].default_value = offset
            geo_out = tf.outputs["Geometry"]
        sm = h.n("GeometryNodeSetShadeSmooth", 1660, y_base)
        h.lk(geo_out, sm.inputs["Geometry"])
        sm.inputs["Shade Smooth"].default_value = True
        return h.store('FLOAT', 'POINT', "swf_grit", 1840, y_base,
                       geo=sm.outputs["Geometry"], value=0.0)

    # Lightweight faceted/angular noise-displaced 6-quad micro-dust base
    # (Shade Smooth = False so crumbs read as chalky mineral/lint grit, never
    # smooth glossy beads!) shared by frosted grains and v3 dark detritus.
    v0_pos = h.n("GeometryNodeInputPosition", 880, 3840)
    mote_cube = h.n("GeometryNodeMeshCube", 880, 3520, label="angular crumb")
    v3_n = h.n("ShaderNodeTexNoise", 1060, 3840, label="crumb noise")
    h.lk(v0_pos.outputs["Position"], v3_n.inputs["Vector"])
    v3_n.inputs["Scale"].default_value = 3.6
    v3_n.inputs["Detail"].default_value = 5.0
    v3_n.inputs["Roughness"].default_value = 0.88
    v3_o0 = h.vm('SUBTRACT', 1220, 3840, v3_n.outputs["Color"], (0.5, 0.5, 0.5))
    v3_off = h.vscale(1380, 3840, v3_o0.outputs["Vector"], 0.90)
    mote_disp = h.n("GeometryNodeSetPosition", 1360, 3520)
    h.lk(mote_cube.outputs["Mesh"], mote_disp.inputs["Geometry"])
    h.lk(v3_off.outputs["Vector"], mote_disp.inputs["Offset"])
    mote_sm = h.n("GeometryNodeSetShadeSmooth", 1520, 3520)
    h.lk(mote_disp.outputs["Geometry"], mote_sm.inputs["Geometry"])
    mote_sm.inputs["Shade Smooth"].default_value = False

    def _build_powder_motes(specs, y_base, label_prefix, grit_val=0.0):
        """Cluster tiny angular faceted matte dust grains around strand core."""
        mjoin = h.n("GeometryNodeJoinGeometry", 1840, y_base,
                    label=f"join {label_prefix}")
        for idx, (loc, rot, scl) in enumerate(specs):
            mtf = h.n("GeometryNodeTransform", 1680, y_base + idx * 80,
                      label=f"{label_prefix} {idx}")
            h.lk(mote_sm.outputs["Geometry"], mtf.inputs["Geometry"])
            mtf.inputs["Translation"].default_value = loc
            mtf.inputs["Rotation"].default_value = rot
            mtf.inputs["Scale"].default_value = scl
            h.lk(mtf.outputs["Geometry"], mjoin.inputs["Geometry"])
        return h.store('FLOAT', 'POINT', "swf_grit", 1980, y_base,
                       geo=mjoin.outputs["Geometry"], value=grit_val)

    # -- Variant 0: 3 tiny angular frosted grains hugging silk tightly --
    v0_g = _build_powder_motes([
        ((0.02, -0.01, 0.04), (0.40, 0.20, 0.70), (0.08, 0.06, 0.05)),
        ((-0.02, 0.02, -0.06), (1.10, -0.50, 0.30), (0.09, 0.07, 0.05)),
        ((0.01, 0.03, 0.11), (-0.70, 0.80, 1.20), (0.06, 0.05, 0.04)),
    ], 1920, "v0 grain")
    v0_inst = h.n("GeometryNodeGeometryToInstance", 2220, 1920, label="v0")
    h.lk(v0_g.outputs["Geometry"], v0_inst.inputs["Geometry"])

    # -- Variant 1: 4 ragged overlapping angular dust-crust grains --
    v1_g = _build_powder_motes([
        ((0.03, -0.02, 0.04), (0.30, 0.50, 0.20), (0.10, 0.08, 0.05)),
        ((-0.03, 0.03, -0.06), (1.10, -0.40, 0.80), (0.11, 0.08, 0.05)),
        ((0.02, 0.04, 0.13), (-0.60, 0.90, 0.40), (0.08, 0.06, 0.06)),
        ((-0.02, -0.03, -0.12), (0.85, 0.35, -0.90), (0.07, 0.06, 0.05)),
    ], 2240, "v1 crust")
    v1_inst = h.n("GeometryNodeGeometryToInstance", 2220, 2240, label="v1")
    h.lk(v1_g.outputs["Geometry"], v1_inst.inputs["Geometry"])

    # -- Variant 2: 5 asymmetric underside crust crumbs + 1 ultra-tiny curl --
    v2_fib = _build_fiber_tuft([
        ((-0.04, -0.03, -0.24), (0.20, 0.15, 0.02), (-0.03, -0.04, 0.22)),
    ], 0.0024, 2760, (0.03, 0.02, -0.01), "v2 micro-curl")
    v2_motes = _build_powder_motes([
        ((0.03, -0.03, 0.07), (0.80, 0.20, -0.50), (0.12, 0.09, 0.06)),
        ((-0.03, 0.03, -0.08), (-0.40, 1.20, 0.70), (0.10, 0.08, 0.06)),
        ((0.04, 0.02, -0.01), (0.50, -0.80, 1.30), (0.09, 0.07, 0.05)),
        ((0.01, -0.04, 0.14), (1.20, 0.40, 0.20), (0.08, 0.06, 0.05)),
        ((-0.04, -0.02, -0.14), (-0.90, 0.60, -0.40), (0.07, 0.06, 0.05)),
    ], 2940, "v2 clot")
    v2_all = h.n("GeometryNodeJoinGeometry", 2080, 2760,
                 label="v2 crust + curl")
    h.lk(v2_fib.outputs["Geometry"], v2_all.inputs["Geometry"])
    h.lk(v2_motes.outputs["Geometry"], v2_all.inputs["Geometry"])
    v2_inst = h.n("GeometryNodeGeometryToInstance", 2220, 2760, label="v2")
    h.lk(v2_all.outputs["Geometry"], v2_inst.inputs["Geometry"])

    # -- Variant 3: 2 dark angular organic detritus flakes + 2 pale grains --
    v3_motes = _build_powder_motes([
        ((0.02, -0.02, 0.05), (0.50, 0.30, 0.90), (0.09, 0.07, 0.05)),
        ((-0.03, 0.02, -0.06), (-0.70, 0.60, 0.20), (0.07, 0.06, 0.05)),
    ], 3380, "v3 pale grain", grit_val=0.0)
    v3_wg = _build_powder_motes([
        ((0.03, -0.02, 0.04), (0.35, 0.25, 0.40), (0.19, 0.11, 0.03)),
        ((-0.03, 0.03, -0.07), (0.70, -0.50, 1.10), (0.14, 0.09, 0.03)),
    ], 3620, "v3 dark flake", grit_val=1.0)

    v3_all = h.n("GeometryNodeJoinGeometry", 2060, 3440,
                 label="v3 grains + flakes")
    h.lk(v3_motes.outputs["Geometry"], v3_all.inputs["Geometry"])
    h.lk(v3_wg.outputs["Geometry"], v3_all.inputs["Geometry"])
    v3_inst = h.n("GeometryNodeGeometryToInstance", 2220, 3440, label="v3")
    h.lk(v3_all.outputs["Geometry"], v3_inst.inputs["Geometry"])

    dust_variants = h.n("GeometryNodeJoinGeometry", 2480, 2400,
                        label="4 angular frosted dust variants")
    h.lk(v0_inst.outputs["Instances"], dust_variants.inputs["Geometry"])
    h.lk(v1_inst.outputs["Instances"], dust_variants.inputs["Geometry"])
    h.lk(v2_inst.outputs["Instances"], dust_variants.inputs["Geometry"])
    h.lk(v3_inst.outputs["Instances"], dust_variants.inputs["Geometry"])

    # Random variant index 0..3, tight tangent-draped rotation (+/-11 deg X/Y,
    # full 0..2pi Z roll around strand axis), natural macro scale
    seed_vidx = h.ma('ADD', 2440, 1860, g["Seed"], 61.0)
    rv_vidx = h.n("FunctionNodeRandomValue", 2600, 1860, data_type='INT',
                  label="pick variant 0..3")
    vimn, vimx = minmax_sockets(rv_vidx)
    vimn.default_value = 0
    vimx.default_value = 3
    h.lk(seed_vidx.outputs["Value"], rv_vidx.inputs["Seed"])

    dust_align = h.n("FunctionNodeAlignRotationToVector", 2560, 1280,
                     axis='Z', label="dust tangent align")
    h.lk(cap_dtan.outputs["Tangent"], dust_align.inputs["Vector"])
    seed_drot = h.ma('ADD', 2380, 1120, g["Seed"], 23.0)
    rv_drot = h.n("FunctionNodeRandomValue", 2560, 1120,
                  data_type='FLOAT_VECTOR', label="dust rand rot")
    drmn, drmx = minmax_sockets(rv_drot)
    drmn.default_value = (-0.30, -0.30, 0.0)
    drmx.default_value = (0.30, 0.30, 6.283185)
    h.lk(seed_drot.outputs["Value"], rv_drot.inputs["Seed"])
    dust_e2r = h.n("FunctionNodeEulerToRotation", 2740, 1120)
    h.lk(_rv_value(rv_drot), dust_e2r.inputs["Euler"])
    dust_rot = h.n("FunctionNodeRotateRotation", 2900, 1220,
                   rotation_space='LOCAL', label="dust rot")
    h.lk(dust_align.outputs["Rotation"], dust_rot.inputs["Rotation"])
    h.lk(dust_e2r.outputs["Rotation"], dust_rot.inputs["Rotate By"])

    # Fine along-strand frosted crust scale (0.03..0.09 mm hugging silk):
    # Strand Radius * (10.0 + 28.0 * POWER(dust_load, 1.15)) * rand(0.35..1.65)
    d_pow = h.ma('POWER', 2380, 1740, d_pos.outputs["Value"], 1.15)
    d_ld0 = h.ma('MULTIPLY', 2520, 1740, d_pow.outputs["Value"], 28.0)
    d_ld1 = h.ma('ADD', 2660, 1740, d_ld0.outputs["Value"], 10.0)
    d_r1 = h.ma('MULTIPLY', 2800, 1740, g["Strand Radius"],
                d_ld1.outputs["Value"])
    seed_dsz = h.ma('ADD', 2600, 2000, g["Seed"], 29.0)
    rv_dsz = h.n("FunctionNodeRandomValue", 2760, 2000, data_type='FLOAT',
                 label="dust size var")
    dzmn, dzmx = minmax_sockets(rv_dsz)
    dzmn.default_value = 0.35
    dzmx.default_value = 1.65
    h.lk(seed_dsz.outputs["Value"], rv_dsz.inputs["Seed"])
    d_r = h.ma('MULTIPLY', 2940, 1760, d_r1.outputs["Value"],
               _rv_value(rv_dsz))
    d_rx = h.ma('MULTIPLY', 3080, 1860, d_r.outputs["Value"], 0.90)
    d_ry = h.ma('MULTIPLY', 3080, 1740, d_r.outputs["Value"], 0.90)
    d_rz = h.ma('MULTIPLY', 3080, 1620, d_r.outputs["Value"], 0.85)
    d_scale = h.n("ShaderNodeCombineXYZ", 3220, 1740, label="dust scale")
    h.lk(d_rx.outputs["Value"], d_scale.inputs["X"])
    h.lk(d_ry.outputs["Value"], d_scale.inputs["Y"])
    h.lk(d_rz.outputs["Value"], d_scale.inputs["Z"])

    dust_iop = h.n("GeometryNodeInstanceOnPoints", 3400, 1460,
                   label="instance 4-variant crust")
    h.lk(dust_pts.outputs["Geometry"], dust_iop.inputs["Points"])
    h.lk(dust_variants.outputs["Geometry"], dust_iop.inputs["Instance"])
    dust_iop.inputs["Pick Instance"].default_value = True
    h.lk(_rv_value(rv_vidx), dust_iop.inputs["Instance Index"])
    h.lk(dust_rot.outputs["Rotation"], dust_iop.inputs["Rotation"])
    h.lk(d_scale.outputs["Vector"], dust_iop.inputs["Scale"])

    dust_real = h.n("GeometryNodeRealizeInstances", 3580, 1460)
    h.lk(dust_iop.outputs["Instances"], dust_real.inputs["Geometry"])

    # ---- Junction-trapped dust micro-clots (interior dusty web crotches) ---
    # Strictly where swf_junc == True AND NOT swf_pin AND swf_dust_load > 0.42
    # (~35% random keep, zero tangent jitter so clots sit welded in junctions,
    # zero points on Orb Web). Reuses v2 & v3 angular clots/detritus.
    jc_junc = h.named('BOOLEAN', "swf_junc", 2380, 2780)
    jc_pin = h.named('BOOLEAN', A_PIN, 2380, 2900)
    jc_npin = h.bmath('NOT', 2540, 2900, jc_pin.outputs["Attribute"])
    jc_d = h.named('FLOAT', A_DUST_LOAD, 2380, 3040)
    jc_dpos = h.ma('MAXIMUM', 2540, 3040, jc_d.outputs["Attribute"], 0.0)
    jc_dusty = h.cmp('FLOAT', 'GREATER_THAN', 2700, 3040,
                     jc_dpos.outputs["Value"], 0.42, label="dusty junction")
    seed_jk = h.ma('ADD', 2380, 3180, g["Seed"], 73.0)
    rv_jkeep = h.n("FunctionNodeRandomValue", 2540, 3180, data_type='FLOAT',
                   label="junction clot keep")
    jkmn, jkmx = minmax_sockets(rv_jkeep)
    jkmn.default_value = 0.0
    jkmx.default_value = 1.0
    h.lk(seed_jk.outputs["Value"], rv_jkeep.inputs["Seed"])
    jc_keep = h.cmp('FLOAT', 'LESS_THAN', 2700, 3180,
                    _rv_value(rv_jkeep), 0.35)
    jc_sel0 = h.bmath('AND', 2700, 2840, jc_junc.outputs["Attribute"],
                      jc_npin.outputs["Boolean"])
    jc_sel1 = h.bmath('AND', 2860, 3100, jc_dusty.outputs["Result"],
                      jc_keep.outputs["Result"])
    jc_sel = h.bmath('AND', 3000, 2960, jc_sel0.outputs["Boolean"],
                     jc_sel1.outputs["Boolean"])

    jc_pts = h.n("GeometryNodeMeshToPoints", 3160, 2860,
                 label="junction clot points")
    h.lk(st_junc.outputs["Geometry"], jc_pts.inputs["Mesh"])
    h.lk(jc_sel.outputs["Boolean"], jc_pts.inputs["Selection"])

    jc_variants = h.n("GeometryNodeJoinGeometry", 2680, 2600,
                      label="v2 + v3 junction clots")
    h.lk(v2_inst.outputs["Instances"], jc_variants.inputs["Geometry"])
    h.lk(v3_inst.outputs["Instances"], jc_variants.inputs["Geometry"])

    seed_jv = h.ma('ADD', 2860, 2640, g["Seed"], 79.0)
    rv_jv = h.n("FunctionNodeRandomValue", 3020, 2640, data_type='INT',
                label="pick v2/v3 clot")
    jvmn, jvmx = minmax_sockets(rv_jv)
    jvmn.default_value = 0
    jvmx.default_value = 1
    h.lk(seed_jv.outputs["Value"], rv_jv.inputs["Seed"])

    seed_jr = h.ma('ADD', 2860, 3280, g["Seed"], 83.0)
    rv_jrot = h.n("FunctionNodeRandomValue", 3020, 3280,
                  data_type='FLOAT_VECTOR', label="clot rand rot")
    jrmn, jrmx = minmax_sockets(rv_jrot)
    jrmn.default_value = (0.0, 0.0, 0.0)
    jrmx.default_value = (6.283185, 6.283185, 6.283185)
    h.lk(seed_jr.outputs["Value"], rv_jrot.inputs["Seed"])
    jc_rot = h.n("FunctionNodeEulerToRotation", 3180, 3280)
    h.lk(_rv_value(rv_jrot), jc_rot.inputs["Euler"])

    # Organic junction clot scale (~0.12..0.38 mm trapped in junction crotch)
    jc_s0 = h.ma('MULTIPLY', 2860, 3440, jc_dpos.outputs["Value"], 36.0)
    jc_s1 = h.ma('ADD', 3000, 3440, jc_s0.outputs["Value"], 22.0)
    jc_s2 = h.ma('MULTIPLY', 3140, 3440, g["Strand Radius"],
                 jc_s1.outputs["Value"])
    seed_jsz = h.ma('ADD', 2860, 3580, g["Seed"], 89.0)
    rv_jsz = h.n("FunctionNodeRandomValue", 3020, 3580, data_type='FLOAT',
                 label="clot size var")
    jsmn, jsmx = minmax_sockets(rv_jsz)
    jsmn.default_value = 0.55
    jsmx.default_value = 1.45
    h.lk(seed_jsz.outputs["Value"], rv_jsz.inputs["Seed"])
    jc_sr = h.ma('MULTIPLY', 3280, 3480, jc_s2.outputs["Value"],
                 _rv_value(rv_jsz))
    jc_scale = h.n("ShaderNodeCombineXYZ", 3420, 3480, label="clot scale")
    h.lk(jc_sr.outputs["Value"], jc_scale.inputs["X"])
    h.lk(jc_sr.outputs["Value"], jc_scale.inputs["Y"])
    h.lk(jc_sr.outputs["Value"], jc_scale.inputs["Z"])

    jc_iop = h.n("GeometryNodeInstanceOnPoints", 3400, 2860,
                 label="instance junction clots")
    h.lk(jc_pts.outputs["Points"], jc_iop.inputs["Points"])
    h.lk(jc_variants.outputs["Geometry"], jc_iop.inputs["Instance"])
    jc_iop.inputs["Pick Instance"].default_value = True
    h.lk(_rv_value(rv_jv), jc_iop.inputs["Instance Index"])
    h.lk(jc_rot.outputs["Rotation"], jc_iop.inputs["Rotation"])
    h.lk(jc_scale.outputs["Vector"], jc_iop.inputs["Scale"])

    jc_real = h.n("GeometryNodeRealizeInstances", 3580, 2860)
    h.lk(jc_iop.outputs["Instances"], jc_real.inputs["Geometry"])

    dust_all = h.n("GeometryNodeJoinGeometry", 3720, 1600,
                   label="join strand crust + junction clots")
    h.lk(dust_real.outputs["Geometry"], dust_all.inputs["Geometry"])
    h.lk(jc_real.outputs["Geometry"], dust_all.inputs["Geometry"])

    # Post-realize world-space 3D noise warp (Scale=650 unique organic warp) +
    # subtle gravity-pull -Z droop (-0.00025 * dust_load modulated by noise).
    dw_pos = h.n("GeometryNodeInputPosition", 3520, 1860)
    dw_noise = h.n("ShaderNodeTexNoise", 3680, 1860,
                   label="world-space unique warp")
    h.lk(dw_pos.outputs["Position"], dw_noise.inputs["Vector"])
    dw_noise.inputs["Scale"].default_value = 650.0
    dw_noise.inputs["Detail"].default_value = 5.0
    dw_noise.inputs["Roughness"].default_value = 0.72
    dw_o0 = h.vm('SUBTRACT', 3840, 1860, dw_noise.outputs["Color"],
                 (0.5, 0.5, 0.5))
    dw_warp = h.vscale(4000, 1860, dw_o0.outputs["Vector"], 0.00022)

    dw_dload = h.named('FLOAT', A_DUST_LOAD, 3520, 2060)
    dw_dpos = h.ma('MAXIMUM', 3680, 2060, dw_dload.outputs["Attribute"], 0.0)
    dw_gm0 = h.ma('MULTIPLY', 3680, 2200, dw_noise.outputs["Fac"], 0.80)
    dw_gmod = h.ma('ADD', 3820, 2200, dw_gm0.outputs["Value"], 0.40)
    dw_g0 = h.ma('MULTIPLY', 3840, 2100, dw_dpos.outputs["Value"],
                 dw_gmod.outputs["Value"])
    dw_gz = h.ma('MULTIPLY', 3980, 2100, dw_g0.outputs["Value"], -0.00025)
    dw_gvec = h.n("ShaderNodeCombineXYZ", 4120, 2100, label="floss gravity")
    h.lk(dw_gz.outputs["Value"], dw_gvec.inputs["Z"])
    dw_off = h.vm('ADD', 4160, 1920, dw_warp.outputs["Vector"],
                  dw_gvec.outputs["Vector"], label="warp + gravity")

    dust_warp = h.n("GeometryNodeSetPosition", 3880, 1600,
                    label="unique world warp + droop")
    h.lk(dust_all.outputs["Geometry"], dust_warp.inputs["Geometry"])
    h.lk(dw_off.outputs["Vector"], dust_warp.inputs["Offset"])

    dust_mat = h.n("GeometryNodeSetMaterial", 4040, 1600, label="dust mat")
    h.lk(dust_warp.outputs["Geometry"], dust_mat.inputs["Geometry"])
    h.lk(g["Dust Material"], dust_mat.inputs["Material"])

    dust_switch = h.n("GeometryNodeSwitch", 4220, 1600,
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

    pad_r = h.ma('MULTIPLY', 1300, 2240, g["Strand Radius"], 5.0)
    pad_h = h.ma('MULTIPLY', 1300, 2380, g["Strand Radius"], 1.6)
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


STRANDIFY_VERSION = 35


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
