# Materials: photoreal spider silk (energy-conserving fiber shader with Chiang
# hair BSDF for native curves, Fresnel translucent/principled fallback for mesh
# tubes, localized dust layer, sub-pixel optical coverage and soft shadows),
# dew (water glass with transparent shadow pass), dust floccules, orb-web glue
# micro-beads, tension (solver heatmap) and synth-web (synthetic shear-thinning
# polymer fibre, see ensure_synth_material).

import bpy

from .constants import (
    MAT_SILK, MAT_DEW, MAT_TENSION, MAT_SYNTH, MAT_DUST, MAT_GLUE,
    A_TENSION, A_SHOT, A_DUST_LOAD, A_COVERAGE,
)

SILK_VERSION  = 7
DEW_VERSION   = 2
DUST_VERSION  = 4
GLUE_VERSION  = 4
SYNTH_VERSION = 2


def _first_input(node, *names):
    """First input socket present out of `names` (handles Blender 4.x/5.x
    socket renames such as Transmission -> Transmission Weight, and falls
    back to scanning disabled sockets when needed)."""
    for name in names:
        if name in node.inputs:
            return node.inputs[name]
    for name in names:
        for sock in node.inputs:
            if sock.name == name or sock.identifier == name:
                return sock
    return None


def _first_output(node, *names):
    """First output socket present out of `names` (handles Blender 4.x/5.x
    socket renames such as Fac -> Factor)."""
    for name in names:
        if name in node.outputs:
            return node.outputs[name]
    return None


def _mix_io(node):
    """(Factor, A, B, Result) of a Mix node for its current data_type.

    Mix carries one A/B/Result triple per data type and disables the ones
    it is not using, so a lookup by name would always land on the Float
    variant. Same enabled-socket trick nodeutils uses for Compare."""
    ins = [s for s in node.inputs if s.enabled]
    fac = next(s for s in ins if s.name in ("Factor", "Fac"))
    a, b = [s for s in ins if s.name in ("A", "B")][:2]
    res = next(s for s in node.outputs if s.enabled and s.name == "Result")
    return fac, a, b, res


def _set_input(node, value, *names):
    sock = _first_input(node, *names)
    if sock is None:
        return None
    try:
        sock.default_value = value
    except (TypeError, ValueError):
        # e.g. Sheen Tint went float -> color between versions
        return None
    return sock


def _prepare_material(name, version):
    """Return (mat, False) if already at `version`, or (mat, True) cleared
    and ready to rebuild in place so existing datablock users pick up upgrades."""
    mat = bpy.data.materials.get(name)
    if mat is not None and mat.get("swf_version", 0) >= version:
        return mat, False
    if mat is None:
        mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    if nt.animation_data is not None:
        nt.animation_data_clear()
    nt.nodes.clear()
    return mat, True


def _link_mix_shader(nt, x, y, fac, s1, s2, label=""):
    """Create a MixShader at (x, y) blending s1 -> s2 by fac (socket or float)."""
    m = nt.nodes.new("ShaderNodeMixShader")
    m.location = (x, y)
    if label:
        m.label = label
    fac_in = _first_input(m, "Factor", "Fac")
    if isinstance(fac, bpy.types.NodeSocket):
        nt.links.new(fac, fac_in)
    else:
        fac_in.default_value = fac
    nt.links.new(s1, m.inputs[1])
    nt.links.new(s2, m.inputs[2])
    return m.outputs["Shader"]


def _clamp_val(nt, x, y, src, lo, hi, label=""):
    c = nt.nodes.new("ShaderNodeClamp")
    c.location = (x, y)
    if label:
        c.label = label
    c.inputs["Min"].default_value = lo
    c.inputs["Max"].default_value = hi
    nt.links.new(src, c.inputs["Value"])
    return c.outputs["Result"]


def _math(nt, x, y, op, a, b=None, c=None, clamp=False, label=""):
    m = nt.nodes.new("ShaderNodeMath")
    m.location = (x, y)
    m.operation = op
    m.use_clamp = clamp
    if label:
        m.label = label
    for idx, val in ((0, a), (1, b), (2, c)):
        if val is None:
            continue
        if isinstance(val, bpy.types.NodeSocket):
            nt.links.new(val, m.inputs[idx])
        else:
            m.inputs[idx].default_value = val
    return m.outputs["Value"]


def ensure_silk_material():
    """Physically-based, strictly energy-conserving spider-silk fiber shader
    for Cycles and EEVEE.

    Uses Chiang Principled Hair BSDF on native curve strands (Is Strand == 1)
    and an energy-conserving Fresnel blend of Translucent + Principled BSDF on
    mesh-tube fallback geometry (Is Strand == 0). Layers localized dust/lint
    from `swf_dust_load`, sub-pixel optical coverage from `swf_coverage` with
    grazing-angle visibility, and whisper-soft shadow ray attenuation.
    """
    mat, rebuild = _prepare_material(MAT_SILK, SILK_VERSION)
    if not rebuild:
        return mat

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = 'DITHERED'
    if hasattr(mat, "use_transparent_shadow"):
        mat.use_transparent_shadow = True

    nt = mat.node_tree
    n, lk = nt.nodes.new, nt.links.new

    # ---- Shared geometry & view inputs ------------------------------------
    tcoord = n("ShaderNodeTexCoord"); tcoord.location = (-2100, 350)
    hair_info = n("ShaderNodeHairInfo"); hair_info.location = (-450, 750)
    lw = n("ShaderNodeLayerWeight"); lw.location = (-1850, 50)
    lw.inputs["Blend"].default_value = 0.35
    grazing = lw.outputs["Facing"]

    # ---- Fiber color: warm-ivory spidroin + subtle grazing diffraction ----
    base_noise = n("ShaderNodeTexNoise"); base_noise.location = (-1850, 620)
    base_noise.inputs["Scale"].default_value = 18.0
    base_noise.inputs["Detail"].default_value = 4.0
    base_noise.inputs["Roughness"].default_value = 0.5
    lk(tcoord.outputs["Object"], base_noise.inputs["Vector"])

    ivory_mix = n("ShaderNodeMix"); ivory_mix.location = (-1550, 620)
    ivory_mix.data_type = 'RGBA'
    ivory_mix.clamp_factor = True
    ivory_mix.clamp_result = True
    ivory_mix.label = "spidroin ivory"
    im_fac, im_a, im_b, im_res = _mix_io(ivory_mix)
    im_a.default_value = (0.87, 0.85, 0.80, 1.0)
    im_b.default_value = (0.93, 0.92, 0.89, 1.0)
    lk(_first_output(base_noise, "Factor", "Fac"), im_fac)

    # High-frequency position noise + grazing Facing drives a desaturated
    # cyan/amber optical micro-glint (strictly <= 0.93 RGB for energy safety).
    diff_noise = n("ShaderNodeTexNoise"); diff_noise.location = (-1850, 340)
    diff_noise.inputs["Scale"].default_value = 95.0
    diff_noise.inputs["Detail"].default_value = 3.0
    diff_noise.inputs["Roughness"].default_value = 0.4
    lk(tcoord.outputs["Object"], diff_noise.inputs["Vector"])

    diff_phase = n("ShaderNodeMix"); diff_phase.location = (-1550, 340)
    diff_phase.data_type = 'FLOAT'
    diff_phase.clamp_factor = True
    diff_phase.clamp_result = True
    diff_phase.label = "diffraction phase"
    dp_fac, dp_a, dp_b, dp_res = _mix_io(diff_phase)
    dp_fac.default_value = 0.55
    lk(grazing, dp_a)
    lk(_first_output(diff_noise, "Factor", "Fac"), dp_b)

    diff_ramp = n("ShaderNodeValToRGB"); diff_ramp.location = (-1300, 360)
    diff_ramp.label = "micro-diffraction sheen"
    cr = diff_ramp.color_ramp
    cr.interpolation = 'B_SPLINE'
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.84, 0.89, 0.92, 1.0)  # subtle cool silver-cyan
    mid = cr.elements.new(0.5)
    mid.color = (0.91, 0.90, 0.87, 1.0)             # warm ivory core
    cr.elements[-1].position = 1.0
    cr.elements[-1].color = (0.93, 0.88, 0.81, 1.0) # subtle warm amber glint
    lk(dp_res, _first_input(diff_ramp, "Fac", "Factor"))

    glint_fac = _math(nt, -1300, 140, 'MULTIPLY', grazing, 0.38,
                      clamp=True, label="grazing glint weight")

    silk_col = n("ShaderNodeMix"); silk_col.location = (-1000, 520)
    silk_col.data_type = 'RGBA'
    silk_col.clamp_factor = True
    silk_col.clamp_result = True
    silk_col.label = "fiber color"
    sc_fac, sc_a, sc_b, sc_res = _mix_io(silk_col)
    lk(glint_fac, sc_fac)
    lk(im_res, sc_a)
    lk(diff_ramp.outputs["Color"], sc_b)

    # ---- Clean Silk: Native Curves branch (Is Strand == 1) ----------------
    hair = n("ShaderNodeBsdfHairPrincipled"); hair.location = (-650, 560)
    hair.label = "clean silk (curves)"
    hair.model = 'CHIANG'
    hair.parametrization = 'COLOR'
    lk(sc_res, hair.inputs["Color"])
    _set_input(hair, 1.54, "IOR")
    _set_input(hair, 0.0, "Offset")
    _set_input(hair, 0.14, "Roughness")
    _set_input(hair, 0.22, "Radial Roughness")
    _set_input(hair, 0.30, "Coat")
    _set_input(hair, 1.0, "Reflection")
    _set_input(hair, 1.0, "Transmission")
    _set_input(hair, 0.70, "Secondary Reflection")

    # ---- Clean Silk: Smooth Dielectric Cylinder Mesh branch (Is Strand == 0)
    # Crisp forward-scattering dielectric fiber (zero chalky front-diffuse):
    # 78% Refraction (IOR=1.54, Roughness=0.09) + 22% Translucent mixed with
    # grazing Fresnel (IOR=1.54) Glossy specular so clean silk reads as glassy
    # translucent spidroin in macro and luminous silver-white in backlight.
    mesh_fresnel = n("ShaderNodeFresnel"); mesh_fresnel.location = (-980, 170)
    mesh_fresnel.inputs["IOR"].default_value = 1.54
    mesh_fresnel_clamped = _clamp_val(
        nt, -760, 170, _first_output(mesh_fresnel, "Factor", "Fac"),
        0.04, 0.78, label="dielectric fresnel")

    mesh_trans = n("ShaderNodeBsdfTranslucent"); mesh_trans.location = (-980, -10)
    mesh_trans.label = "backlit TT scatter"
    lk(sc_res, mesh_trans.inputs["Color"])

    mesh_refr = n("ShaderNodeBsdfRefraction"); mesh_refr.location = (-980, -160)
    mesh_refr.label = "dielectric TT refraction"
    lk(sc_res, mesh_refr.inputs["Color"])
    mesh_refr.inputs["Roughness"].default_value = 0.09
    mesh_refr.inputs["IOR"].default_value = 1.54

    mesh_interior = _link_mix_shader(
        nt, -720, -60, 0.22,
        mesh_refr.outputs["BSDF"], mesh_trans.outputs["BSDF"],
        label="forward transmission")

    mesh_gloss = n("ShaderNodeBsdfGlossy"); mesh_gloss.location = (-720, -240)
    mesh_gloss.label = "grazing R specular"
    lk(sc_res, mesh_gloss.inputs["Color"])
    mesh_gloss.inputs["Roughness"].default_value = 0.10

    mesh_silk = _link_mix_shader(
        nt, -420, 40, mesh_fresnel_clamped,
        mesh_interior, mesh_gloss.outputs["BSDF"],
        label="clean silk (mesh)")

    # Select curves vs mesh fallback via Hair Info -> Is Strand
    clean_silk = _link_mix_shader(
        nt, -140, 380, hair_info.outputs["Is Strand"],
        mesh_silk, hair.outputs["BSDF"],
        label="curve / mesh select")

    # ---- Localized Dust / Lint layer (swf_dust_load) ----------------------
    dust_attr = n("ShaderNodeAttribute"); dust_attr.location = (-1850, -420)
    dust_attr.attribute_name = A_DUST_LOAD
    dust_attr.attribute_type = 'GEOMETRY'
    dust_attr.label = "dust load"

    dust_noise = n("ShaderNodeTexNoise"); dust_noise.location = (-1850, -640)
    dust_noise.inputs["Scale"].default_value = 140.0
    dust_noise.inputs["Detail"].default_value = 6.0
    dust_noise.inputs["Roughness"].default_value = 0.65
    lk(tcoord.outputs["Object"], dust_noise.inputs["Vector"])

    # Break up dust edges into organic floccules while keeping 0.0 clean
    dust_mod = n("ShaderNodeMapRange"); dust_mod.location = (-1580, -560)
    dust_mod.clamp = True
    dust_mod.inputs["From Min"].default_value = 0.0
    dust_mod.inputs["From Max"].default_value = 1.0
    dust_mod.inputs["To Min"].default_value = 0.65
    dust_mod.inputs["To Max"].default_value = 1.35
    lk(_first_output(dust_noise, "Factor", "Fac"), dust_mod.inputs["Value"])

    dust_breakup = _math(
        nt, -1340, -450, 'MULTIPLY',
        _first_output(dust_attr, "Factor", "Fac"), dust_mod.outputs["Result"],
        label="floccule breakup")
    dust_scaled = _math(nt, -1120, -450, 'MULTIPLY', dust_breakup, 0.92,
                        label="dust weight")
    dust_eff = _clamp_val(nt, -900, -450, dust_scaled, 0.0, 0.95,
                          label="dust_eff")

    dust_bump = n("ShaderNodeBump"); dust_bump.location = (-1340, -760)
    dust_bump.inputs["Strength"].default_value = 0.08
    dust_bump.inputs["Distance"].default_value = 0.002
    lk(_first_output(dust_noise, "Factor", "Fac"), dust_bump.inputs["Height"])

    dust_pr = n("ShaderNodeBsdfPrincipled"); dust_pr.location = (-900, -720)
    dust_pr.label = "matte lint"
    dust_pr.inputs["Base Color"].default_value = (0.70, 0.67, 0.62, 1.0)
    dust_pr.inputs["Roughness"].default_value = 0.90
    _set_input(dust_pr, 0.65, "Sheen Weight", "Sheen")
    _set_input(dust_pr, 0.75, "Sheen Roughness")
    _set_input(dust_pr, 0.15, "Specular IOR Level", "Specular")
    lk(dust_bump.outputs["Normal"], dust_pr.inputs["Normal"])

    dust_trans = n("ShaderNodeBsdfTranslucent"); dust_trans.location = (-900, -1080)
    dust_trans.label = "backlit dust"
    dust_trans.inputs["Color"].default_value = (0.76, 0.73, 0.68, 1.0)
    lk(dust_bump.outputs["Normal"], dust_trans.inputs["Normal"])

    dust_bsdf = _link_mix_shader(
        nt, -560, -820, 0.36,
        dust_pr.outputs["BSDF"], dust_trans.outputs["BSDF"],
        label="dust BSDF")

    silk_or_dust = _link_mix_shader(
        nt, 160, 220, dust_eff,
        clean_silk, dust_bsdf,
        label="clean silk -> dust")

    # ---- Sub-pixel optical coverage & grazing-angle transparency ----------
    cov_attr = n("ShaderNodeAttribute"); cov_attr.location = (-1580, -110)
    cov_attr.attribute_name = A_COVERAGE
    cov_attr.attribute_type = 'GEOMETRY'
    cov_attr.label = "optical coverage"

    # Absent swf_coverage returns 0.0 on legacy meshes; default those to 1.0
    has_cov = _math(
        nt, -1340, -60, 'GREATER_THAN',
        _first_output(cov_attr, "Factor", "Fac"), 0.001,
        label="has coverage")

    cov_mix = n("ShaderNodeMix"); cov_mix.location = (-1120, -110)
    cov_mix.data_type = 'FLOAT'
    cov_mix.clamp_factor = True
    cov_mix.clamp_result = True
    cov_mix.label = "coverage (default 1.0)"
    cm_fac, cm_a, cm_b, cm_res = _mix_io(cov_mix)
    cm_a.default_value = 1.0
    lk(has_cov, cm_fac)
    lk(_first_output(cov_attr, "Factor", "Fac"), cm_b)

    cov_soft = _math(nt, -880, -110, 'POWER', cm_res, 0.85,
                     clamp=True, label="perceptual coverage")

    graz_pow = _math(nt, -1320, -280, 'POWER', grazing, 0.85,
                     clamp=True, label="grazing curve")
    clean_op_raw = _math(
        nt, -1120, -280, 'MULTIPLY_ADD', graz_pow, 0.76, 0.19,
        clamp=True, label="0.19 + 0.76 * grazing^0.85")
    clean_opacity = _clamp_val(
        nt, -920, -280, clean_op_raw, 0.0, 0.94, label="clean opacity")

    base_op_mix = n("ShaderNodeMix"); base_op_mix.location = (-660, -340)
    base_op_mix.data_type = 'FLOAT'
    base_op_mix.clamp_factor = True
    base_op_mix.clamp_result = True
    base_op_mix.label = "base opacity"
    bo_fac, bo_a, bo_b, bo_res = _mix_io(base_op_mix)
    bo_b.default_value = 0.96
    lk(dust_eff, bo_fac)
    lk(clean_opacity, bo_a)

    raw_opacity = _math(nt, -360, -220, 'MULTIPLY', cov_soft, bo_res,
                        label="coverage * base_opacity")
    final_opacity = _clamp_val(nt, -140, -220, raw_opacity, 0.06, 0.96,
                               label="final opacity")

    transp = n("ShaderNodeBsdfTransparent"); transp.location = (160, 420)
    transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    visible_shader = _link_mix_shader(
        nt, 440, 260, final_opacity,
        transp.outputs["BSDF"], silk_or_dust,
        label="optical coverage mix")

    # ---- Whisper-soft realistic shadows (Is Shadow Ray) -------------------
    lp = n("ShaderNodeLightPath"); lp.location = (440, 620)
    shadow_trans = _math(
        nt, 160, -140, 'MULTIPLY_ADD', final_opacity, -0.45, 1.0,
        clamp=True, label="1 - 0.45 * opacity")

    shadow_bsdf = n("ShaderNodeBsdfTransparent"); shadow_bsdf.location = (440, -60)
    shadow_bsdf.label = "whisper shadow"
    lk(shadow_trans, shadow_bsdf.inputs["Color"])

    final_shader = _link_mix_shader(
        nt, 740, 240, lp.outputs["Is Shadow Ray"],
        visible_shader, shadow_bsdf.outputs["BSDF"],
        label="shadow ray pass")

    out = n("ShaderNodeOutputMaterial"); out.location = (1000, 240)
    lk(final_shader, out.inputs["Surface"])

    mat["swf_version"] = SILK_VERSION
    return mat


def ensure_dew_material():
    """Clear water droplets (IOR 1.333) with a Fresnel-modulated transparent
    shadow pass so Cycles droplets sparkle cleanly without black caustic shadows."""
    mat, rebuild = _prepare_material(MAT_DEW, DEW_VERSION)
    if not rebuild:
        return mat

    if hasattr(mat, "use_transparent_shadow"):
        mat.use_transparent_shadow = True
    if hasattr(mat, "use_raytrace_refraction"):
        mat.use_raytrace_refraction = True

    nt = mat.node_tree
    n, lk = nt.nodes.new, nt.links.new

    glass = n("ShaderNodeBsdfGlass"); glass.location = (0, 140)
    glass.inputs["Color"].default_value = (0.985, 0.992, 1.0, 1.0)
    glass.inputs["IOR"].default_value = 1.333
    glass.inputs["Roughness"].default_value = 0.015

    # Transparent shadow pass with subtle Fresnel rim attenuation
    lp = n("ShaderNodeLightPath"); lp.location = (0, 420)
    fres = n("ShaderNodeFresnel"); fres.location = (-460, -160)
    fres.inputs["IOR"].default_value = 1.333

    smap = n("ShaderNodeMapRange"); smap.location = (-230, -160)
    smap.clamp = True
    smap.inputs["From Min"].default_value = 0.0
    smap.inputs["From Max"].default_value = 1.0
    smap.inputs["To Min"].default_value = 0.97
    smap.inputs["To Max"].default_value = 0.70
    lk(_first_output(fres, "Factor", "Fac"), smap.inputs["Value"])

    shadow_bsdf = n("ShaderNodeBsdfTransparent"); shadow_bsdf.location = (0, -160)
    shadow_bsdf.label = "water shadow pass"
    lk(smap.outputs["Result"], shadow_bsdf.inputs["Color"])

    final_shader = _link_mix_shader(
        nt, 300, 80, lp.outputs["Is Shadow Ray"],
        glass.outputs["BSDF"], shadow_bsdf.outputs["BSDF"],
        label="shadow ray pass")

    out = n("ShaderNodeOutputMaterial"); out.location = (560, 80)
    lk(final_shader, out.inputs["Surface"])

    mat["swf_version"] = DEW_VERSION
    return mat


def ensure_dust_material():
    """Warm-grey matte fibrous translucent lint material for instanced attic
    dust floccules. Strictly energy-conserving with feathered grazing edges
    and soft shadow transmission."""
    mat, rebuild = _prepare_material(MAT_DUST, DUST_VERSION)
    if not rebuild:
        return mat

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = 'DITHERED'
    if hasattr(mat, "use_transparent_shadow"):
        mat.use_transparent_shadow = True

    nt = mat.node_tree
    n, lk = nt.nodes.new, nt.links.new

    tcoord = n("ShaderNodeTexCoord"); tcoord.location = (-1200, 0)

    col_noise = n("ShaderNodeTexNoise"); col_noise.location = (-950, 260)
    col_noise.inputs["Scale"].default_value = 45.0
    col_noise.inputs["Detail"].default_value = 6.0
    col_noise.inputs["Roughness"].default_value = 0.70
    lk(tcoord.outputs["Object"], col_noise.inputs["Vector"])

    col_mix = n("ShaderNodeMix"); col_mix.location = (-680, 260)
    col_mix.data_type = 'RGBA'
    col_mix.clamp_factor = True
    col_mix.clamp_result = True
    cm_fac, cm_a, cm_b, cm_res = _mix_io(col_mix)
    cm_a.default_value = (0.26, 0.24, 0.21, 1.0)
    cm_b.default_value = (0.48, 0.45, 0.40, 1.0)
    lk(_first_output(col_noise, "Factor", "Fac"), cm_fac)

    fiber_noise = n("ShaderNodeTexNoise"); fiber_noise.location = (-950, -180)
    fiber_noise.inputs["Scale"].default_value = 200.0
    fiber_noise.inputs["Detail"].default_value = 8.0
    fiber_noise.inputs["Roughness"].default_value = 0.75
    lk(tcoord.outputs["Object"], fiber_noise.inputs["Vector"])

    bump = n("ShaderNodeBump"); bump.location = (-680, -180)
    bump.inputs["Strength"].default_value = 0.18
    bump.inputs["Distance"].default_value = 0.002
    lk(_first_output(fiber_noise, "Factor", "Fac"), bump.inputs["Height"])

    pr = n("ShaderNodeBsdfPrincipled"); pr.location = (-360, 180)
    pr.label = "fibrous lint"
    lk(cm_res, pr.inputs["Base Color"])
    pr.inputs["Roughness"].default_value = 0.96
    _set_input(pr, 0.04, "Specular IOR Level", "Specular")
    _set_input(pr, 0.90, "Sheen Weight", "Sheen")
    _set_input(pr, 0.85, "Sheen Roughness")
    _set_input(pr, (0.62, 0.59, 0.54, 1.0), "Sheen Tint")
    lk(bump.outputs["Normal"], pr.inputs["Normal"])

    trans = n("ShaderNodeBsdfTranslucent"); trans.location = (-360, -240)
    trans.label = "backlit lint"
    trans.inputs["Color"].default_value = (0.46, 0.43, 0.38, 1.0)
    lk(bump.outputs["Normal"], trans.inputs["Normal"])

    body = _link_mix_shader(
        nt, -40, 40, 0.38,
        pr.outputs["BSDF"], trans.outputs["BSDF"],
        label="lint body")

    # Soft feathered silhouette edges for muted hazy attic lint
    lw = n("ShaderNodeLayerWeight"); lw.location = (-680, 520)
    lw.inputs["Blend"].default_value = 0.55

    edge_map = n("ShaderNodeMapRange"); edge_map.location = (-440, 520)
    edge_map.clamp = True
    edge_map.inputs["From Min"].default_value = 0.0
    edge_map.inputs["From Max"].default_value = 1.0
    edge_map.inputs["To Min"].default_value = 0.76
    edge_map.inputs["To Max"].default_value = 0.14
    lk(lw.outputs["Facing"], edge_map.inputs["Value"])

    fuzz_map = n("ShaderNodeMapRange"); fuzz_map.location = (-440, -440)
    fuzz_map.clamp = True
    fuzz_map.inputs["From Min"].default_value = 0.0
    fuzz_map.inputs["From Max"].default_value = 1.0
    fuzz_map.inputs["To Min"].default_value = 0.55
    fuzz_map.inputs["To Max"].default_value = 1.0
    lk(_first_output(fiber_noise, "Factor", "Fac"), fuzz_map.inputs["Value"])

    edge_op = _clamp_val(
        nt, -120, 420,
        _math(nt, -240, 420, 'MULTIPLY',
              edge_map.outputs["Result"], fuzz_map.outputs["Result"]),
        0.14, 0.76, label="floccule opacity")

    transp = n("ShaderNodeBsdfTransparent"); transp.location = (-40, 260)
    transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    visible = _link_mix_shader(
        nt, 240, 140, edge_op,
        transp.outputs["BSDF"], body,
        label="feathered edge")

    # Soft shadow ray transmission
    lp = n("ShaderNodeLightPath"); lp.location = (240, 440)
    shadow_bsdf = n("ShaderNodeBsdfTransparent"); shadow_bsdf.location = (240, -120)
    shadow_bsdf.label = "soft dust shadow"
    shadow_bsdf.inputs["Color"].default_value = (0.76, 0.76, 0.76, 1.0)

    final_shader = _link_mix_shader(
        nt, 520, 140, lp.outputs["Is Shadow Ray"],
        visible, shadow_bsdf.outputs["BSDF"],
        label="shadow ray pass")

    out = n("ShaderNodeOutputMaterial"); out.location = (780, 140)
    lk(final_shader, out.inputs["Surface"])

    mat["swf_version"] = DUST_VERSION
    return mat


def ensure_glue_material():
    """Crystal-clear refractive glycoprotein liquid pearls (IOR 1.40) for
    Orb Web Plateau-Rayleigh capture spirals, paired with a Fresnel-modulated
    transparent shadow pass so beads sparkle cleanly without dark dots."""
    mat, rebuild = _prepare_material(MAT_GLUE, GLUE_VERSION)
    if not rebuild:
        return mat

    if hasattr(mat, "use_transparent_shadow"):
        mat.use_transparent_shadow = True
    if hasattr(mat, "use_raytrace_refraction"):
        mat.use_raytrace_refraction = True

    nt = mat.node_tree
    n, lk = nt.nodes.new, nt.links.new

    glass = n("ShaderNodeBsdfGlass"); glass.location = (0, 180)
    glass.label = "glycoprotein crystal pearl"
    glass.inputs["Color"].default_value = (0.99, 0.995, 1.0, 1.0)
    glass.inputs["IOR"].default_value = 1.40
    glass.inputs["Roughness"].default_value = 0.015

    # Transparent shadow pass so micro-pearls never cast opaque black dots
    lp = n("ShaderNodeLightPath"); lp.location = (0, 500)
    fres = n("ShaderNodeFresnel"); fres.location = (-460, -240)
    fres.inputs["IOR"].default_value = 1.40

    smap = n("ShaderNodeMapRange"); smap.location = (-230, -240)
    smap.clamp = True
    smap.inputs["From Min"].default_value = 0.0
    smap.inputs["From Max"].default_value = 1.0
    smap.inputs["To Min"].default_value = 0.98
    smap.inputs["To Max"].default_value = 0.78
    lk(_first_output(fres, "Factor", "Fac"), smap.inputs["Value"])

    shadow_bsdf = n("ShaderNodeBsdfTransparent"); shadow_bsdf.location = (0, -240)
    shadow_bsdf.label = "glue shadow pass"
    lk(smap.outputs["Result"], shadow_bsdf.inputs["Color"])

    final_shader = _link_mix_shader(
        nt, 320, 120, lp.outputs["Is Shadow Ray"],
        glass.outputs["BSDF"], shadow_bsdf.outputs["BSDF"],
        label="shadow ray pass")

    out = n("ShaderNodeOutputMaterial"); out.location = (580, 120)
    lk(final_shader, out.inputs["Surface"])

    mat["swf_version"] = GLUE_VERSION
    return mat


def ensure_tension_material():
    """Emissive heatmap driven by the solver's swf_tension attribute:
    deep blue at rest -> green -> yellow -> red just before tearing."""
    mat = bpy.data.materials.get(MAT_TENSION)
    if mat:
        return mat
    mat = bpy.data.materials.new(MAT_TENSION)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    n, lk = nt.nodes.new, nt.links.new

    out = n("ShaderNodeOutputMaterial"); out.location = (700, 0)

    attr = n("ShaderNodeAttribute"); attr.location = (-400, 0)
    attr.attribute_name = A_TENSION
    attr.attribute_type = 'GEOMETRY'

    ramp = n("ShaderNodeValToRGB"); ramp.location = (-150, 0)
    cr = ramp.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.02, 0.08, 0.45, 1.0)   # rest: deep blue
    e = cr.elements.new(0.45); e.color = (0.05, 0.75, 0.25, 1.0)  # green
    e = cr.elements.new(0.72); e.color = (0.95, 0.85, 0.05, 1.0)  # yellow
    cr.elements[-1].position = 1.0
    cr.elements[-1].color = (1.0, 0.03, 0.01, 1.0)   # about to tear: red

    emit = n("ShaderNodeEmission"); emit.location = (350, 0)
    lk(attr.outputs["Fac"], ramp.inputs["Fac"])
    lk(ramp.outputs["Color"], emit.inputs["Color"])

    # hotter strands glow brighter: strength = 1 + tension * 4
    boost = n("ShaderNodeMath"); boost.location = (100, -200)
    boost.operation = 'MULTIPLY_ADD'
    boost.inputs[1].default_value = 4.0
    boost.inputs[2].default_value = 1.0
    lk(attr.outputs["Fac"], boost.inputs[0])
    lk(boost.outputs["Value"], emit.inputs["Strength"])

    lk(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def ensure_synth_material():
    """Synthetic web-fluid, shaded to the published chemistry.

    The fluid is shear-thinning: virtually solid at rest in the cartridge,
    turned fluid only by the shearing force of being fired — which is why
    the shooter never clogs. On contact with air the long-chain polymer
    knits into a tough, flexible, nylon-related fibre.

    Two properties are time-dependent, and both are driven here by how long
    a thread has been in the air (`swf_shot_t` against the current frame,
    the same per-point fire time the shot reveal uses):

      * adhesion falls off rapidly once exposed. Fresh fibre still reads wet
        and tacky — glossy, a thicker cured skin, more light through it. As
        it sets it goes matte and opaque.
      * imbibed esters break the solid down into powder after an hour or
        two. That is far past any shot animation, so it lands here as a
        chalk bloom that only starts once the fibre has set, strongest at
        grazing angles where a dusting would catch the light.

    "Cure Frames" sets how long that takes on screen — 36 frames by
    default, which is a second and a half at 24fps. Comic-accurate would be
    hours; this is the readable version.

    Shader nodes have no scene-time input, so the current frame arrives
    through a driver on the "Arachne Frame" value node.
    """
    mat = bpy.data.materials.get(MAT_SYNTH)
    if mat is not None and mat.get("swf_version", 0) >= SYNTH_VERSION:
        return mat
    # Rebuilt in place rather than renamed aside: every object and modifier
    # socket already pointing at this datablock then picks up the new look,
    # where a ".old" rename would leave existing scenes on the previous
    # build. Hand edits to the node tree are lost on a version bump.
    if mat is None:
        mat = bpy.data.materials.new(MAT_SYNTH)
    mat.use_nodes = True
    nt = mat.node_tree
    if nt.animation_data is not None:
        nt.animation_data_clear()      # drop the previous build's driver
    nt.nodes.clear()
    n, lk = nt.nodes.new, nt.links.new

    def mixf(x, y, a, b, fac, label=""):
        """Float mix, accepting sockets or constants for A and B."""
        m = n("ShaderNodeMix"); m.location = (x, y); m.data_type = 'FLOAT'
        if label:
            m.label = label
        f, sa, sb, res = _mix_io(m)
        for sock, val in ((sa, a), (sb, b)):
            if isinstance(val, bpy.types.NodeSocket):
                lk(val, sock)
            else:
                sock.default_value = val
        lk(fac, f)
        return res

    out = n("ShaderNodeOutputMaterial"); out.location = (900, 0)
    pr = n("ShaderNodeBsdfPrincipled"); pr.location = (550, 0)

    # ---- time in air ------------------------------------------------------
    now = n("ShaderNodeValue"); now.location = (-1500, 400)
    now.name = "Arachne Frame"; now.label = "current frame"
    try:
        fcu = nt.driver_add('nodes["Arachne Frame"].outputs[0].default_value')
        # driver_add seeds a generator modifier that would ignore the
        # expression entirely
        for mod in list(fcu.modifiers):
            fcu.modifiers.remove(mod)
        fcu.driver.type = 'SCRIPTED'
        fcu.driver.expression = "frame"
    except Exception:
        # no driver: the whole web reads as fully cured, which is the
        # sensible fallback rather than a broken material
        now.outputs[0].default_value = 1e6

    shot = n("ShaderNodeAttribute"); shot.location = (-1500, 200)
    shot.attribute_name = A_SHOT
    shot.attribute_type = 'GEOMETRY'

    age = n("ShaderNodeMath"); age.location = (-1250, 300)
    age.operation = 'SUBTRACT'; age.label = "frames in air"
    lk(now.outputs[0], age.inputs[0])
    lk(shot.outputs["Fac"], age.inputs[1])

    cure = n("ShaderNodeValue"); cure.location = (-1250, 100)
    cure.name = "Cure Frames"; cure.label = "cure frames"
    cure.outputs[0].default_value = 36.0

    setf = n("ShaderNodeMapRange"); setf.location = (-1050, 250)
    setf.label = "0 = just fired, 1 = set"
    setf.inputs["From Min"].default_value = 0.0
    lk(cure.outputs[0], setf.inputs["From Max"])
    lk(age.outputs["Value"], setf.inputs["Value"])
    dry = setf.outputs["Result"]

    # ---- powder: only once set, and only at grazing angles ----------------
    lw = n("ShaderNodeLayerWeight"); lw.location = (-1050, 600)
    lw.inputs["Blend"].default_value = 0.35
    powder = n("ShaderNodeMath"); powder.location = (-800, 600)
    powder.operation = 'MULTIPLY'; powder.label = "ester bloom"
    lk(lw.outputs["Facing"], powder.inputs[0])
    lk(dry, powder.inputs[1])

    col = n("ShaderNodeMix"); col.location = (-350, 550)
    col.data_type = 'RGBA'
    cfac, ca, cb, cres = _mix_io(col)
    ca.default_value = (0.855, 0.885, 0.945, 1.0)   # knitted polymer
    cb.default_value = (0.970, 0.965, 0.945, 1.0)   # ester powder
    lk(powder.outputs["Value"], cfac)
    lk(cres, pr.inputs["Base Color"])

    # ---- roughness: wet and glossy -> set and matte -> powdered -----------
    rnoise = n("ShaderNodeTexNoise"); rnoise.location = (-1050, -100)
    rnoise.inputs["Scale"].default_value = 260.0
    rmap = n("ShaderNodeMapRange"); rmap.location = (-800, -100)
    rmap.inputs["To Min"].default_value = 0.14
    rmap.inputs["To Max"].default_value = 0.30
    lk(rnoise.outputs["Fac"], rmap.inputs["Value"])
    # tacky fibre is still wet, so it starts far glossier than it ends
    set_rough = mixf(-500, -100, 0.05, rmap.outputs["Result"], dry,
                     label="wet -> set")
    lk(mixf(-200, -100, set_rough, 0.62, powder.outputs["Value"],
            label="powdered"), pr.inputs["Roughness"])

    # ---- adhesion fading with exposure ------------------------------------
    # a tacky thread carries a wet skin and passes more light; a set one is
    # a dry opaque fibre
    coat = mixf(-500, 250, 0.85, 0.30, dry, label="wet skin")
    trans = mixf(-500, 100, 0.32, 0.08, dry, label="clouding over")
    sheen = mixf(-500, -300, 0.10, 0.35, dry, label="dry fuzz")

    # ---- micro-texture of the knitted filament bundle ---------------------
    bnoise = n("ShaderNodeTexNoise"); bnoise.location = (-1050, -500)
    bnoise.inputs["Scale"].default_value = 620.0
    bnoise.inputs["Detail"].default_value = 8.0
    bump = n("ShaderNodeBump"); bump.location = (-500, -500)
    bump.inputs["Strength"].default_value = 0.05
    lk(bnoise.outputs["Fac"], bump.inputs["Height"])
    lk(bump.outputs["Normal"], pr.inputs["Normal"])

    _set_input(pr, 1.53, "IOR")                       # nylon-related
    _set_input(pr, 0.15, "Subsurface Weight", "Subsurface")
    _set_input(pr, (0.004, 0.004, 0.006), "Subsurface Radius")
    _set_input(pr, 0.05, "Coat Roughness", "Clearcoat Roughness")
    _set_input(pr, 1.60, "Coat IOR")
    _set_input(pr, 0.30, "Sheen Roughness")
    _set_input(pr, 0.60, "Specular IOR Level", "Specular")
    for value, names in ((coat, ("Coat Weight", "Clearcoat")),
                         (trans, ("Transmission Weight", "Transmission")),
                         (sheen, ("Sheen Weight", "Sheen"))):
        sock = _first_input(pr, *names)
        if sock is not None:
            lk(value, sock)

    lk(pr.outputs["BSDF"], out.inputs["Surface"])
    mat["swf_version"] = SYNTH_VERSION
    return mat
