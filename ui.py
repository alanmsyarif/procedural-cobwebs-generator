# N-panel UI.
#
# Structured around Arachne's three-stage workflow:
#   1. Generate   - mode parameters, live anchor/target status, Live Update
#                   with one-click sim pause/resume when the solver is locked.
#   2. GPU Solver - core physics always visible, secondary sections folded
#                   (Forces & Wind, Collision, Tearing, Quality), Bake, Pins.
#   3. Render     - Strandify setup, inline quick look controls, Dew bake
#                   shown only when Dew is enabled.

import os

import bpy
from bpy.types import Operator, Panel

from .constants import (
    A_EMIT, A_PIN, A_PIN_BREAK, A_SHOT, A_SILK_CLASS, BUILD, P_EMITTER,
    SILK_FRAME, SILK_GUMFOOT, SILK_TANGLE,
)
from .generator import env_objects, live_ready
from .gpu_solver import (
    apply_modifier, backend_reason, bake_range, gpu_backend_available,
)
from .nodeutils import draw_modifier_input, get_modifier_input
from .strandify import strandify_modifier

_DISK = {"mtime": None, "build": BUILD}


def _wrap(text, width):
    """Break a message into panel-width lines. Blender clips a label at the
    region edge rather than wrapping it, so a raw exception string would
    lose its tail (the half that says what went wrong)."""
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        lines.append(line)
    return lines or [""]


def _pin_count(obj):
    """Fast count of pinned vertices in swf_pin on obj (safe for Panel.draw)."""
    if obj is None or obj.type != 'MESH':
        return 0
    me = obj.data
    n = len(me.vertices)
    if n == 0:
        return 0
    attr = me.attributes.get(A_PIN)
    if attr is None or attr.domain != 'POINT' or attr.data_type != 'BOOLEAN':
        return 0
    import numpy as np
    buf = np.empty(n, np.bool_)
    attr.data.foreach_get("value", buf)
    return int(buf.sum())


def disk_build():
    """The BUILD string sitting in constants.py on disk, which differs from
    the loaded copy if files were replaced without reloading scripts."""
    path = os.path.join(os.path.dirname(__file__), "constants.py")
    try:
        mtime = os.path.getmtime(path)
        if mtime != _DISK["mtime"]:
            _DISK["mtime"] = mtime
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("BUILD"):
                        _DISK["build"] = line.split("=", 1)[1].strip().strip(
                            '"').strip("'")
                        break
    except Exception:
        pass
    return _DISK["build"]


class ARN_OT_toggle_sim_preview(Operator):
    """Hide or show the Arachne GPU Apply modifier in the viewport so you
    can tweak Live Update parameters without removing the solver"""
    bl_idname = "arachne.toggle_sim_preview"
    bl_label = "Toggle Sim Preview"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        p = getattr(context.scene, "swf_web", None)
        obj = p.live_obj if p is not None else None
        return apply_modifier(obj) is not None

    def execute(self, context):
        p = context.scene.swf_web
        mod = apply_modifier(p.live_obj)
        if mod is None:
            return {'CANCELLED'}
        mod.show_viewport = not mod.show_viewport
        state = "resumed" if mod.show_viewport else "paused for live editing"
        self.report({'INFO'}, "GPU simulation %s." % state)
        return {'FINISHED'}


class ARN_OT_diagnose(Operator):
    """Write a diagnostic report on the active web (loaded build, solver
    binding, Chaotic Cobweb silk zones, Web Shot muzzles) into a text block
    in the Scripting workspace"""
    bl_idname = "arachne.diagnose"
    bl_label = "Diagnose Web"

    def execute(self, context):
        import sys
        import numpy as np
        from . import gpu_native, gpu_solver

        L = []
        obj = context.object
        L.append("Arachne build %s" % BUILD)
        L.append("module: %s" % sys.modules[__name__].__file__)
        L.append("scene frame: %d" % context.scene.frame_current)
        if obj is None or obj.type != 'MESH' or not obj.get("swf_web"):
            L.append("!! active object is not an Arachne web: select the "
                     "web object and run again")
        else:
            me = obj.data
            g = getattr(obj, "swf_gpu", None)
            L.append("web: %s  verts=%d  edges=%d  modifiers=%s"
                     % (obj.name, len(me.vertices), len(me.edges),
                        [m.name for m in obj.modifiers]))
            L.append("solver enabled: %s   stick_follow: %s   collider: %s"
                     % (getattr(g, "enabled", None),
                        getattr(g, "stick_follow", None),
                        getattr(getattr(g, "collider", None), "name", None)))

            # Chaotic Cobweb biomechanics breakdown (when present)
            cls_attr = me.attributes.get(A_SILK_CLASS)
            if cls_attr is not None and len(me.edges):
                cls = np.empty(len(me.edges), np.int32)
                cls_attr.data.foreach_get("value", cls)
                pb_attr = me.attributes.get(A_PIN_BREAK)
                weak_pins = 0
                if pb_attr is not None and len(me.vertices):
                    pb = np.empty(len(me.vertices), np.float32)
                    pb_attr.data.foreach_get("value", pb)
                    weak_pins = int((pb > 0.0).sum())
                L.append("cobweb zones: frame=%d  tangle=%d  gumfoot=%d  "
                         "breakaway_pins=%d"
                         % (int((cls == SILK_FRAME).sum()),
                            int((cls == SILK_TANGLE).sum()),
                            int((cls == SILK_GUMFOOT).sum()),
                            weak_pins))

            L.append("mesh binding: %s = %r   %s attribute: %s"
                     % (P_EMITTER, me.get(P_EMITTER), A_EMIT,
                        A_EMIT in me.attributes))
            st = gpu_solver._STATES.get(obj.name)
            if st is None:
                L.append("solver state: NONE (never stepped; play forward "
                         "from the start frame)")
            else:
                L.append("solver state: xpbd=%s  colors=%d  emitter=%s  "
                         "collider hosts=%s  follow=%s  latch=%s  "
                         "stepped_to=%s  n=%d"
                         % (getattr(st, "use_xpbd", False),
                            len(getattr(st, "color_ranges", ())),
                            getattr(st.emitter, "name", None),
                            [o.name for o in st.stick_objs],
                            st.follow, st.latch, st.last_frame, st.n))
                try:
                    w = gpu_native._read(st.posA, st.n, 4)[:, 3]
                    L.append("pin states: free=%d pinned=%d %s"
                             % (int((w < 0.5).sum()),
                                int(np.isclose(w, 1.0).sum()),
                                "  ".join(
                                    "ride[%s]=%d" % (o.name,
                                                     int(np.isclose(w, 2.0 + k)
                                                         .sum()))
                                    for k, o in enumerate(st.stick_objs))))
                except Exception as ex:
                    L.append("pin states unreadable: %s" % ex)
            emit = bpy.data.objects.get(me.get(P_EMITTER) or "")
            if A_EMIT in me.attributes and emit is not None:
                n = len(me.vertices)
                mz = np.zeros(n, bool)
                me.attributes[A_EMIT].data.foreach_get("value", mz)
                sh = np.zeros(n, np.float32)
                me.attributes[A_SHOT].data.foreach_get("value", sh)
                pos = np.empty(n * 3, np.float32)
                src = ("swf_gpu_pos" if "swf_gpu_pos" in me.attributes
                       else None)
                if src:
                    me.attributes[src].data.foreach_get("vector", pos)
                else:
                    me.vertices.foreach_get("co", pos)
                pos = pos.reshape(-1, 3)
                E = np.array(obj.matrix_world.inverted_safe()
                             @ emit.matrix_world.translation)
                L.append("muzzles: %d, distance to %s right now:"
                         % (int(mz.sum()), emit.name))
                for f in sorted(set(np.round(sh[mz]))):
                    i = int(np.flatnonzero(mz & (np.round(sh) == f))[0])
                    L.append("   fired frame %7.1f -> %.3f m"
                             % (f, float(np.linalg.norm(pos[i] - E))))

        text = "\n".join(L)
        print(text)
        name = "Arachne Diagnostic"
        txt = bpy.data.texts.get(name) or bpy.data.texts.new(name)
        txt.clear()
        txt.write(text)
        self.report({'INFO'},
                    "Written to Text block '%s' (Scripting workspace)" % name)
        return {'FINISHED'}


def _draw_shot_status(col, context, p):
    """Compact status readout for Web Shot emitter binding and solver state."""
    from . import gpu_solver

    box = col.box()
    box.scale_y = 0.85
    disk = disk_build()
    if disk != BUILD:
        box.label(text="Reload scripts: running %s, on disk %s"
                       % (BUILD, disk), icon='ERROR')

    ob = context.object
    if (ob is None or ob.type != 'MESH' or not ob.get("swf_web")
            or ob.data.attributes.get(A_SHOT) is None):
        box.label(text="Select a Web Shot object to inspect binding.",
                  icon='INFO')
        return

    me = ob.data
    bound = me.get(P_EMITTER)
    if p.shot_emitter is None:
        box.label(text="No emitter set (firing from 3D cursor).", icon='INFO')
    elif bound is None or A_EMIT not in me.attributes:
        box.label(text="Not bound: press Generate Web.", icon='ERROR')
    elif bound not in bpy.data.objects:
        box.label(text="Bound to '%s', which no longer exists." % bound,
                  icon='ERROR')
    else:
        box.label(text="Stuck to: %s" % bound, icon='CHECKMARK')

    g = getattr(ob, "swf_gpu", None)
    if g is None or not g.enabled:
        if p.shot_stick_emitter and p.shot_emitter is not None:
            box.label(text="GPU solver off: Stick To Emitter needs it.",
                      icon='ERROR')
    else:
        st = gpu_solver._STATES.get(ob.name)
        if st is None:
            box.label(text="Solver idle: play forward from frame 1.",
                      icon='INFO')
        else:
            box.label(text="Solver: frame %s, %s"
                           % (st.last_frame,
                              "anchored" if st.emitter is not None
                              else "no anchors bound"),
                      icon='PLAY' if st.emitter is not None else 'ERROR')


def _foldout(parent, data, prop_name, label, toggle_prop=None):
    """Draw a clean collapsible sub-box. Optionally places an enable checkbox
    directly in the header row so users can toggle a subsystem without opening
    it first."""
    box = parent.box()
    row = box.row(align=True)
    opened = bool(getattr(data, prop_name))
    icon = 'TRIA_DOWN' if opened else 'TRIA_RIGHT'
    if toggle_prop is not None:
        row.prop(data, prop_name, text="", emboss=False, icon=icon)
        row.prop(data, toggle_prop, text=label)
    else:
        row.prop(data, prop_name, text=label, emboss=False, icon=icon)
    return box if opened else None


class ARN_PT_main(Panel):
    bl_label = "Arachne"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Arachne"

    def draw(self, context):
        layout = self.layout
        p = context.scene.swf_web
        obj = context.object
        is_mesh = (obj is not None and obj.type == 'MESH')
        is_web = (is_mesh and bool(obj.get("swf_web")))

        # Script-cache mismatch warning at top if disk version drifted
        disk = disk_build()
        if disk != BUILD:
            warn = layout.box()
            warn.scale_y = 0.8
            warn.label(text="Reload scripts: %s on disk" % disk, icon='ERROR')

        # ====================================================================
        #  1. GENERATE
        # ====================================================================
        box = layout.box()
        box.label(text="Generate", icon='OUTLINER_OB_CURVES')
        col = box.column(align=True)
        col.prop(p, "mode", text="")
        col.separator()

        can_generate = True
        if p.mode == 'CHAOS':
            # Structure band
            col.prop(p, "cobweb_initial")
            col.prop(p, "cobweb_spiders")
            col.prop(p, "cobweb_steps")
            col.prop(p, "cobweb_jump")
            col.prop(p, "cobweb_spread")
            col.prop(p, "cobweb_clump")
            col.prop(p, "cobweb_bridge")
            col.prop(p, "radius", text="Anchor Span")

            # Realism & shape band
            col.separator()
            col.prop(p, "cobweb_gumfoot")
            col.prop(p, "cobweb_age")
            col.prop(p, "cobweb_sag")
            col.prop(p, "jitter")
            col.prop(p, "cobweb_detail")
            col.prop(p, "seed")

            # Live anchor selection feedback (Empty / Ready state)
            col.separator()
            sel_env = [o for o in context.selected_objects
                       if o.type == 'MESH' and not o.get("swf_web")]
            live_env = env_objects(p.live_obj) if p.live_obj else []
            if sel_env:
                n_env = len(sel_env)
                col.label(
                    text="Anchoring to %d selected %s."
                         % (n_env, "mesh" if n_env == 1 else "meshes"),
                    icon='CHECKMARK',
                )
            elif is_web and live_env and p.live:
                n_env = len(live_env)
                col.label(
                    text="Live anchored to %d %s."
                         % (n_env, "mesh" if n_env == 1 else "meshes"),
                    icon='CHECKMARK',
                )
                can_generate = False
            else:
                col.label(text="Select one or more meshes to anchor to.",
                          icon='INFO')
                can_generate = False

        elif p.mode == 'SHOT':
            col.prop(p, "shot_emitter")
            aimc = p.shot_aim_collection
            row = col.row()
            row.enabled = aimc is None
            row.prop(p, "shot_aim")
            col.prop(p, "shot_aim_collection")
            if aimc is not None:
                n = len([o for o in aimc.objects
                         if o is not p.shot_emitter and not o.get("swf_web")])
                if n == 0:
                    col.label(text="Aim Collection is empty.", icon='ERROR')
                elif n > p.shot_bursts:
                    col.label(
                        text="%d targets, %d %s: first %d used."
                             % (n, p.shot_bursts,
                                "burst" if p.shot_bursts == 1 else "bursts",
                                p.shot_bursts),
                        icon='ERROR',
                    )
                else:
                    col.label(text="%d targets, one per burst." % n,
                              icon='INFO')
            row = col.row()
            row.enabled = p.shot_emitter is not None
            row.prop(p, "shot_stick_emitter")

            col.separator()
            col.prop(p, "shot_count")
            col.prop(p, "shot_bursts")
            row = col.row()
            row.enabled = p.shot_bursts > 1
            row.prop(p, "shot_burst_gap")
            col.prop(p, "shot_start")
            col.prop(p, "shot_interval")
            col.prop(p, "shot_speed")
            row = col.row()
            row.enabled = p.shot_aim is None and aimc is None
            row.prop(p, "shot_range")
            col.prop(p, "shot_spread")

            col.separator()
            col.prop(p, "shot_clot")
            col.prop(p, "shot_clot_size")
            col.prop(p, "shot_clot_twist")
            row = col.row()
            row.enabled = p.shot_clot > 0.0
            row.prop(p, "shot_clot_smooth")

            col.separator()
            col.prop(p, "shot_tangle")
            col.prop(p, "jitter")
            col.prop(p, "detail")
            col.prop(p, "seed")

            col.separator()
            adv = _foldout(col, p, "shot_advanced", "Flight & Splat")
            if adv is not None:
                sub = adv.column(align=True)
                sub.prop(p, "shot_arc")
                sub.prop(p, "shot_whip")
                sub.prop(p, "shot_slack")
                sub.separator()
                sub.prop(p, "shot_splat")
                spl = sub.column(align=True)
                spl.enabled = p.shot_splat > 0
                spl.prop(p, "shot_splat_size")
                spl.prop(p, "shot_splat_web")

            has_sim_or_strands = (
                is_web
                and ((getattr(obj, "swf_gpu", None) and obj.swf_gpu.enabled)
                     or strandify_modifier(obj) is not None)
            )
            if not has_sim_or_strands:
                col.label(text="Select hit geometry; add solver or strands.",
                          icon='INFO')
            _draw_shot_status(col, context, p)

        else:
            col.prop(p, "radials")
            col.prop(p, "rings")
            col.prop(p, "radius")
            col.prop(p, "hub_factor")
            col.prop(p, "jitter")
            col.prop(p, "spiral_sag")
            col.prop(p, "damage")
            col.prop(p, "asymmetry")
            col.prop(p, "tangles")
            col.prop(p, "detail")
            col.separator()
            col.prop(p, "anchors")
            col.prop(p, "anchor_extend")
            col.prop(p, "seed")
            col.prop(p, "plane")

        col.separator()
        gen_row = col.row()
        gen_row.scale_y = 1.25
        gen_row.enabled = can_generate
        gen_row.operator("arachne.generate_web", icon='ADD')

        # Live Update + one-click Sim Pause / Resume when solver owns the mesh
        row = col.row(align=True)
        row.prop(p, "live", toggle=True, icon='MOD_TIME')
        live_mod = apply_modifier(p.live_obj) if p.live_obj else None
        if p.live:
            if p.live_obj is None:
                col.label(text="Generate a web to tweak parameters live.",
                          icon='INFO')
            elif live_ready(p):
                if live_mod is not None and not live_mod.show_viewport:
                    row.operator("arachne.toggle_sim_preview",
                                 text="Resume Sim", icon='PLAY')
                else:
                    row.label(text="", icon='CHECKMARK')
            else:
                row.operator("arachne.toggle_sim_preview",
                             text="Pause Sim", icon='PAUSE')
                col.label(text="Live Update paused while GPU solver plays.",
                          icon='LOCKED')

        # ====================================================================
        #  2. GPU SOLVER
        # ====================================================================
        box = layout.box()
        box.label(text="GPU Solver", icon='MEMORY')
        col = box.column(align=True)

        if not gpu_backend_available():
            warn = col.box()
            warn.scale_y = 0.75
            for i, line in enumerate(_wrap(backend_reason(), 36)):
                warn.label(text=line, icon='ERROR' if i == 0 else 'BLANK1')
            col.operator("arachne.reset_gpu", text="Clear Error",
                         icon='FILE_REFRESH')

        rng = bake_range(obj) if is_mesh else None
        solver_on = bool(is_mesh and obj.swf_gpu.enabled)

        if not is_mesh:
            col.label(text="Select a web mesh to simulate.", icon='INFO')
        elif not solver_on and rng is None:
            add_row = col.row()
            add_row.scale_y = 1.25
            add_row.operator("arachne.add_gpu_solver", icon='PLAY')
            others = [o for o in context.selected_objects
                      if o is not obj and o.type == 'MESH']
            if others:
                col.label(text="Auto-collider: %s" % others[0].name,
                          icon='INFO')
        elif solver_on:
            g = obj.swf_gpu

            # Core physics (always visible)
            col.prop(g, "tension")
            col.prop(g, "stiffness")
            col.prop(g, "damping")
            col.prop(g, "deteriorate")
            col.prop(g, "pre_warm")

            col.separator()
            # Forces & Wind foldout
            fbox = _foldout(col, g, "ui_forces", "Forces & Wind")
            if fbox is not None:
                fcol = fbox.column(align=True)
                fcol.prop(g, "gravity")
                fcol.prop(g, "wind")
                fcol.prop(g, "turbulence")

            # Collision foldout (checkbox in header)
            cbox = _foldout(col, g, "ui_collision", "Collision",
                            toggle_prop="enable_collision")
            if cbox is not None:
                ccol = cbox.column(align=True)
                ccol.enabled = g.enable_collision
                ccol.prop(g, "collision_shape", text="")
                if g.collision_shape == 'MESH_SDF' or g.collider_collection:
                    ccol.prop(g, "sdf_resolution")
                ccol.prop(g, "collider")
                if (g.collider is not None and g.collision_shape == 'SPHERE'
                        and not g.collider_collection):
                    warn = ccol.box()
                    warn.scale_y = 0.75
                    warn.label(text="Bounding sphere extends past flat faces.",
                               icon='ERROR')
                    warn.label(text="Use Mesh (SDF) for flat surfaces.")
                ccol.prop(g, "collider_collection")
                ccol.prop(g, "collision_offset")
                ccol.prop(g, "friction")
                ccol.prop(g, "stickiness")
                ccol.prop(g, "stick_follow")

                ccol.separator()
                ccol.prop(g, "pull_collider")
                if g.pull_collider:
                    single = (g.collider is not None
                              and not g.collider_collection)
                    rb = (getattr(g.collider, "rigid_body", None)
                          if single else None)
                    sub = ccol.column(align=True)
                    sub.enabled = single
                    sub.prop(g, "collider_static")
                    sub.prop(g, "pull_strength")
                    if rb is not None:
                        mov = sub.column(align=True)
                        mov.enabled = not g.collider_static
                        mov.prop(rb, "mass")
                        mov.prop(rb, "friction")
                        mov.prop(rb, "linear_damping", text="Drag")
                    ccol.operator("arachne.setup_pull", icon='PHYSICS')
                    if not single:
                        ccol.label(text="Needs a single Collider object.",
                                   icon='ERROR')
                    elif rb is None:
                        ccol.label(text="Run Set Up Rigid Body Pull.",
                                   icon='ERROR')
                    elif not g.stick_follow:
                        ccol.label(text="Turn on Stuck Follows Collider.",
                                   icon='ERROR')

            # Tearing foldout (checkbox in header)
            tbox = _foldout(col, g, "ui_tearing", "Tearing",
                            toggle_prop="enable_tearing")
            if tbox is not None:
                tcol = tbox.column(align=True)
                tcol.enabled = g.enable_tearing
                tcol.prop(g, "tear_threshold")
                if g.enable_tearing:
                    from .gpu_native import rest_slack
                    slack = rest_slack(g.tension)
                    start = 1.0 / max(slack, 1e-6)
                    if start > 1.0:
                        margin = g.tear_threshold / start
                        warn = tcol.box()
                        warn.scale_y = 0.75
                        warn.label(
                            text="Pre-tension starts at %.2fx stretch." % start,
                            icon='INFO' if margin > 1.5 else 'ERROR',
                        )
                        warn.label(
                            text="Effective tear: %.2fx built (not %.2fx)."
                                 % (g.tear_threshold * slack,
                                    g.tear_threshold),
                        )
                        if margin <= 1.0:
                            rate = 1.0 - rest_slack(2.0)
                            warn.label(text="Every thread tears on frame 1.",
                                       icon='ERROR')
                            warn.label(
                                text="Lower Tension < %.2f or Tear > %.2f."
                                     % (1.0 + (1.0 - 1.0
                                               / g.tear_threshold) / rate,
                                        start),
                            )

            # Solver Quality foldout
            qbox = _foldout(col, g, "ui_quality", "Solver Quality")
            if qbox is not None:
                qcol = qbox.column(align=True)
                qcol.prop(g, "substeps")
                qcol.prop(g, "iterations")
                qcol.prop(g, "resist_compression")
                qcol.prop(g, "seed")

            col.separator()
            row = col.row(align=True)
            row.operator("arachne.reset_gpu", text="Reset Sim",
                         icon='FILE_REFRESH')
            row.operator("arachne.remove_gpu_solver", text="Remove", icon='X')

        # Bake Web for Render (shown when solver is live OR already baked)
        if rng is not None or solver_on:
            scene = context.scene
            col.separator()
            if rng is None:
                brow = col.row()
                brow.scale_y = 1.15
                brow.operator("arachne.bake_web", icon='RENDER_ANIMATION')
                col.label(text="Bake before rendering or exporting.",
                          icon='INFO')
            else:
                col.label(text="Baked frames %d-%d (cache playback)." % rng,
                          icon='CHECKMARK')
                row = col.row(align=True)
                row.operator("arachne.bake_web", text="Re-bake",
                             icon='FILE_REFRESH')
                row.operator("arachne.free_web_bake", text="Free", icon='X')
                if scene.frame_start < rng[0] or scene.frame_end > rng[1]:
                    warn = col.box()
                    warn.scale_y = 0.8
                    warn.label(
                        text="Scene range %d-%d exceeds bake."
                             % (scene.frame_start, scene.frame_end),
                        icon='ERROR',
                    )
                    warn.label(text="Re-bake to cover all frames.",
                               icon='BLANK1')

        # Context-aware Anchors (Pinning)
        if is_mesh:
            col.separator()
            in_edit = (obj.mode == 'EDIT')
            n_pins = _pin_count(obj)
            col.label(text="Anchors (%d pinned)" % n_pins, icon='PINNED')
            if in_edit:
                row = col.row(align=True)
                row.operator("arachne.pin_vertices", text="Pin").action = 'PIN'
                row.operator("arachne.pin_vertices",
                             text="Unpin").action = 'UNPIN'
                if n_pins > 0:
                    col.operator("arachne.pin_vertices",
                                 text="Clear All Pins").action = 'CLEAR'
            else:
                col.label(text="Enter Edit Mode to pin or unpin vertices.",
                          icon='INFO')
                if n_pins > 0:
                    col.operator("arachne.pin_vertices",
                                 text="Clear All Pins").action = 'CLEAR'

        # ====================================================================
        #  3. RENDER (STRANDIFY & DEW)
        # ====================================================================
        box = layout.box()
        box.label(text="Render", icon='CURVES')
        col = box.column(align=True)

        smod = strandify_modifier(obj) if is_mesh else None
        if not is_mesh:
            col.label(text="Select a web mesh to add strands.", icon='INFO')
        elif smod is None:
            srow = col.row()
            srow.scale_y = 1.25
            srow.operator("arachne.add_strandify", icon='MOD_SKIN')
        else:
            sgrp = smod.node_group
            draw_modifier_input(col, smod, sgrp, "Strand Radius")
            draw_modifier_input(col, smod, sgrp, "Render as Curves")
            col.separator()
            draw_modifier_input(col, smod, sgrp, "Glue Beads")
            draw_modifier_input(col, smod, sgrp, "Dust Floccules")
            col.separator()
            draw_modifier_input(col, smod, sgrp, "Synth Web")
            draw_modifier_input(col, smod, sgrp, "Show Tension")
            draw_modifier_input(col, smod, sgrp, "Enable Dew")

            dew_on = bool(get_modifier_input(smod, sgrp, "Enable Dew", False))
            if dew_on:
                col.separator()
                if not bpy.data.is_saved:
                    col.label(text="Save .blend before baking dew.",
                              icon='ERROR')
                row = col.row(align=True)
                row.enabled = bpy.data.is_saved
                row.operator("arachne.bake_dew", text="Bake Dew",
                             icon='RENDER_ANIMATION')
                row.operator("arachne.free_dew_bake", text="Free", icon='X')

            col.separator()
            col.operator("arachne.remove_strandify", text="Remove Strandify",
                         icon='X')

        # ====================================================================
        #  FOOTER STATUS & DIAGNOSTICS
        # ====================================================================
        col = layout.column(align=True)
        if solver_on:
            col.label(text="Play from frame 1 to simulate.", icon='INFO')
        elif rng is not None:
            col.label(text="Playing baked web animation.", icon='CHECKMARK')
        row = col.row(align=True)
        row.label(text="Build %s" % BUILD)
        row.operator("arachne.diagnose", text="", icon='CONSOLE')


classes = (ARN_OT_toggle_sim_preview, ARN_OT_diagnose, ARN_PT_main)


def _safe_register(cls):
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
