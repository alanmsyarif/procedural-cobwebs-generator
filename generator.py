# Procedural orb-web generator — "natural" edition.
#
# Matches the look of real aged webs:
#   * spiral threads sag into scallops between radials
#   * uneven spacing between spiral turns
#   * damage: randomly missing spiral segments (and a few radial spans)
#   * asymmetry: web radius varies smoothly around the circle
#   * wavy radials via per-ring angular drift
#   * a spiral-free zone around the hub (real orb webs have one)
#   * slack tangle threads drooping across the structure
#
# Anchor thread endpoints are written into the `swf_pin` attribute that the
# tearing solver binds automatically. No bmesh operators are used, so vertex
# references stay valid throughout.

import bisect
import json
import math
import random

import numpy as np

import bpy
import bmesh
from mathutils.bvhtree import BVHTree
from bpy.props import (
    IntProperty, FloatProperty, EnumProperty, BoolProperty,
    PointerProperty,
)
from bpy.types import Operator, PropertyGroup

from .constants import (
    A_PIN, A_SHOT, A_NOTEAR, A_EMIT, P_EMITTER, P_EMIT_AT,
    A_SILK_CLASS, A_COMPLIANCE, A_TEAR_SCALE, A_YIELD_STRAIN,
    A_HYSTERESIS, A_PIN_BREAK, A_RAD_SCALE, A_DRAG_SCALE,
    A_DUST_LOAD, A_GLUE_ZONE, A_SLACK,
    SILK_FRAME, SILK_TANGLE, SILK_GUMFOOT,
)


# A property `update` callback runs in a restricted context where editing
# bpy.data (creating meshes, swapping obj.data) is unsafe, so the rebuild
# is deferred to a one-shot timer. The pending flag also coalesces the
# flurry of updates from dragging a slider into a single regeneration.
_LIVE_PENDING = False


def live_ready(p):
    """Whether a live rebuild may run right now.

    A running GPU sim owns the mesh it was built from: regenerating swaps
    in fresh data, `invalidate_state` drops the solver state and the sim
    restarts from scratch. Dragging the emitter, the aim target or a
    collider is a depsgraph tick per mouse move, so left ungated the web
    restarts continuously while you drag.

    The escape hatch is the Arachne GPU Apply modifier's viewport toggle.
    That modifier is what puts simulated positions on screen; with it off
    you are looking at the built mesh, so a rebuild is both safe and
    visible and there is no reason to refuse one. Switching it off beats
    tearing the solver down and losing its settings, and switching it back
    on resumes the sim on the next frame."""
    if p is None or not p.live or p.live_obj is None:
        return False
    obj = p.live_obj
    g = getattr(obj, "swf_gpu", None)
    if g is None or not g.enabled:
        return True
    from .gpu_solver import apply_modifier
    mod = apply_modifier(obj)
    return mod is None or not mod.show_viewport


def _live_update(self, context):
    """Property update hook: schedule a live rebuild if Live Update is on
    and a generated web is being tracked."""
    global _LIVE_PENDING
    if _LIVE_PENDING:
        return
    if not live_ready(getattr(context.scene, "swf_web", None)):
        return
    _LIVE_PENDING = True
    bpy.app.timers.register(_live_timer, first_interval=0.0)


def schedule_live_update():
    """Ask for a live rebuild from outside a property callback, moving the
    emitter or the aim target changes the web just as much as any slider
    does. Coalesced through the same one-shot timer. Returns True if a
    rebuild was queued, so callers can fall back to carrying anchors when
    the solver is running and the rebuild is off the table."""
    global _LIVE_PENDING
    if _LIVE_PENDING:
        return True
    if not live_ready(getattr(bpy.context.scene, "swf_web", None)):
        return False
    _LIVE_PENDING = True
    bpy.app.timers.register(_live_timer, first_interval=0.0)
    return True


def _live_timer():
    """Runs just after a parameter change, in a context where rebuilding
    the mesh is safe. Returns None so it fires only once."""
    global _LIVE_PENDING
    _LIVE_PENDING = False
    context = bpy.context
    p = getattr(context.scene, "swf_web", None)
    # re-checked here: the solver can be switched on between the schedule
    # and this firing
    if not live_ready(p):
        return None
    try:
        regenerate_live(context, p)
    except Exception as ex:                     # never break the UI
        print("Arachne live update failed:", ex)
    return None


class ARN_WebProps(PropertyGroup):
    mode: EnumProperty(
        name="Mode",
        items=[('ORB', "Orb Web", "Classic radial/spiral orb web"),
               ('CHAOS', "Chaotic Cobweb",
                "Spider-spun 3D cobweb anchored to selected meshes with "
                "tension-balanced junctions and breakaway gumfoot lines"),
               ('SHOT', "Web Shot",
                "Strands fired from an emitter over time, sticking where "
                "they hit the selected geometry")],
        default='SHOT', update=_live_update)
    cobweb_initial: IntProperty(
        name="Initial Lines", default=36, min=2, max=200,
        description="Anchor threads cast between the selected surfaces "
                    "before spinning starts", update=_live_update)
    cobweb_spiders: IntProperty(
        name="Spiders", default=12, min=1, max=32,
        description="Concurrent spinners weaving through the web volume "
                    "(higher spreads activity across more regions at once)",
        update=_live_update)
    cobweb_steps: IntProperty(
        name="Spin Steps", default=900, min=10, max=3000,
        description="Total interior tangle threads spun between the initial "
                    "scaffolding lines",
        update=_live_update)
    cobweb_spread: FloatProperty(
        name="Spread", default=0.9, min=0.0, max=1.0,
        description="0 = spiders knit dense local clumps, 1 = spinning "
                    "distributes uniformly across the whole volume "
                    "(spiders relocate often and take long bridging jumps)",
        update=_live_update)
    cobweb_jump: FloatProperty(
        name="Jump Distance", default=0.4, min=0.01, max=10.0,
        subtype='DISTANCE',
        description="Max distance a spider jumps per step, larger is "
                    "more chaotic, smaller is denser", update=_live_update)
    cobweb_bridge: FloatProperty(
        name="Bridge Bias", default=0.45, min=0.0, max=1.0,
        description="How much the anchor threads commit to spanning "
                    "gaps: 0 = local/corner webbing hugging each surface, "
                    "1 = long cables strung between separate pieces of "
                    "geometry (a bridge). Raise it when the web should "
                    "hang between floating objects",
        update=_live_update)
    cobweb_clump: FloatProperty(
        name="Clumping", default=1.0, min=0.0, max=1.0,
        description="Random clumping: spiders are drawn toward a few "
                    "random attractor spots, knitting dense knots there "
                    "with sparser spans between the uneven density of "
                    "real cobwebs (0 = even, 1 = strong clumps)",
        update=_live_update)
    # Sag and detail are per-mode: a cobweb's threads hang far straighter
    # than an orb web's capture spiral and want finer subdivision, so these
    # shadow spiral_sag / detail rather than sharing (and shifting) them.
    cobweb_sag: FloatProperty(
        name="Thread Sag", default=0.1, min=0.0, max=1.0,
        description="How much each spun thread droops between its two ends",
        update=_live_update)
    cobweb_detail: IntProperty(
        name="Detail", default=4, min=1, max=5,
        description="Sub-points per thread span (sag resolution for the "
                    "solver).",
        update=_live_update)
    cobweb_gumfoot: FloatProperty(
        name="Gumfoot Lines", default=0.35, min=0.0, max=1.0,
        description="Vertical pre-tensioned trap threads running down to "
                    "substrate surfaces with weak breakaway basal anchors "
                    "(Theridiidae cobweb architecture)",
        update=_live_update)
    cobweb_age: FloatProperty(
        name="Age / Weathering", default=0.25, min=0.0, max=1.0,
        description="0 = fresh taut house cobweb, 1 = aged dusty attic "
                    "cobweb (heavier drapes, softer compliance, weaker "
                    "secondary anchors)",
        update=_live_update)
    # ---- web shot ---------------------------------------------------------
    shot_emitter: PointerProperty(
        name="Emitter", type=bpy.types.Object,
        description="Object the strands are fired from (a hand bone's "
                    "empty, for instance). Animate it and every volley is "
                    "read at the frame it goes off (both location and aim "
                    "direction), so a moving emitter leaves each strand "
                    "anchored where it fired. Keyframes, parenting to a rig "
                    "or bone, constraints and drivers all count. Unset = 3D "
                    "cursor",
        update=_live_update)
    shot_aim: PointerProperty(
        name="Aim Target", type=bpy.types.Object,
        description="Fire toward this object, read at each volley's frame "
                    "so an animated target is hit where it will be. Unset "
                    "= the emitter's local -Z axis; with no emitter "
                    "either, shots spray in all directions",
        update=_live_update)
    shot_aim_collection: PointerProperty(
        name="Aim Collection", type=bpy.types.Collection,
        description="Fire at every object in this collection, one per burst "
                    "in turn (overrides the single Aim Target).",
        update=_live_update)
    shot_stick_emitter: BoolProperty(
        name="Stick To Emitter", default=True,
        description="The muzzle end stays attached to the emitter.",
        update=_live_update)
    shot_count: IntProperty(
        name="Shots", default=36, min=1, max=400,
        description="Number of strands fired per burst", update=_live_update)
    shot_bursts: IntProperty(
        name="Bursts", default=1, min=1, max=50,
        description="How many times the emitter fires. Each burst is a "
                    "fresh volley of Shots, sampled at the emitter's "
                    "location at that moment", update=_live_update)
    shot_burst_gap: FloatProperty(
        name="Burst Gap", default=24.0, min=0.0, max=2000.0,
        description="Frames between the start of one burst and the next",
        update=_live_update)
    shot_start: IntProperty(
        name="First Shot Frame", default=15, min=0,
        description="Frame the first strand leaves the emitter",
        update=_live_update)
    shot_interval: FloatProperty(
        name="Shot Interval", default=0.0, min=0.0, max=100.0,
        description="Frames between consecutive shots (0 = the whole "
                    "burst fires at once)", update=_live_update)
    shot_speed: FloatProperty(
        name="Shot Speed", default=60.0, min=0.5, max=2000.0,
        description="Travel speed of the flying tip in metres per second: "
                    "sets how many frames a strand takes to reach its "
                    "impact point", update=_live_update)
    shot_range: FloatProperty(
        name="Range", default=12.0, min=0.1, max=500.0, subtype='DISTANCE',
        description="How far a strand flies before giving up.",
        update=_live_update)
    shot_spread: FloatProperty(
        # ANGLE properties are stored in radians and only displayed in
        # degrees — bounds must be radians too
        name="Spread", default=0.0, min=0.0, max=math.pi,
        subtype='ANGLE',
        description="Cone angle the burst fans out over. 0 = every shot on "
                    "the same line, 180° = spray in all directions",
        update=_live_update)
    shot_whip: FloatProperty(
        name="Whip", default=0.0, min=0.0, max=2.0,
        description="Sideways wander the strand carries in flight: 0 = "
                    "dead straight lines, high = lashing arcs. Several "
                    "waves per strand, so no two bend alike",
        update=_live_update)
    shot_clot: FloatProperty(
        name="Clot", default=0.5, min=0.0, max=0.95,
        description="Fraction of the flight the burst travels bound together "
                    "as a single twisted cord before fanning out",
        update=_live_update)
    shot_clot_size: FloatProperty(
        name="Clot Thickness", default=0.005, min=0.001, max=2.0,
        subtype='DISTANCE',
        description="Radius of the travelling clot. Keep it small so a thin "
                    "cord reads as one rope, and the threads binding the "
                    "fibres together stay hidden inside it",
        update=_live_update)
    shot_clot_twist: FloatProperty(
        name="Clot Twist", default=4.0, min=0.0, max=12.0,
        description="Turns the strands braid around the clot's axis before "
                    "it opens. 0 = parallel cables, higher = a twisted, "
                    "knotted rope", update=_live_update)
    shot_clot_smooth: IntProperty(
        name="Clot Smooth", default=1, min=1, max=8,
        description="Points per braid span in the travelling clot. The "
                    "braid uses eight points per turn of Clot Twist; raising "
                    "this subdivides each span along the true helix so the "
                    "GPU solver simulates smoother turns (multiplies clot "
                    "vertex count)",
        update=_live_update)
    # panel-only: no update hook, folding a section rebuilds nothing
    shot_advanced: BoolProperty(
        name="Advanced", default=False,
        description="Flight shaping and impact splat settings")
    shot_arc: FloatProperty(
        name="Arc", default=0.0, min=-2.0, max=2.0,
        description="Lob: the strand rides up over the straight line and "
                    "drops onto the impact point", update=_live_update)
    shot_slack: FloatProperty(
        name="Slack", default=0.0, min=0.0, max=1.0,
        description="Droop built into a landed strand, as a fraction of "
                    "its length (the solver takes it from there)",
        update=_live_update)
    shot_splat: IntProperty(
        name="Splat Strands", default=0, min=0, max=200,
        description="Silk sprayed across the surface where a shot lands: "
                    "radial strands running out from the impact point with "
                    "their tips stuck to the wall", update=_live_update)
    shot_splat_size: FloatProperty(
        name="Splat Size", default=0.0, min=0.0, max=20.0,
        subtype='DISTANCE',
        description="How far the splat spreads across the surface",
        update=_live_update)
    shot_splat_web: IntProperty(
        name="Splat Web", default=0, min=0, max=200,
        description="Chords knitted between neighbouring splat strands, "
                    "the webbing that fills the splat in", update=_live_update)
    shot_tangle: IntProperty(
        name="Cross Threads", default=200, min=0, max=4000, soft_max=400,
        description="Extra strands strung between shots already fired, "
                    "webbing the burst together. Slider stops at 400 to keep "
                    "vertex counts manageable; type higher values if needed",
        update=_live_update)

    radials: IntProperty(
        name="Radials", default=16, min=3, max=64,
        description="Number of radial threads", update=_live_update)
    rings: IntProperty(
        name="Spiral Turns", default=14, min=2, max=60,
        description="Number of turns in the capture spiral",
        update=_live_update)
    radius: FloatProperty(
        name="Radius", default=1.0, min=0.05, max=50.0,
        subtype='DISTANCE', description="Web radius", update=_live_update)
    hub_factor: FloatProperty(
        name="Hub Size", default=0.08, min=0.01, max=0.5,
        description="Hub radius as a fraction of the web radius",
        update=_live_update)
    jitter: FloatProperty(
        name="Irregularity", default=0.3, min=0.0, max=1.0,
        description="Angular drift, spacing unevenness and positional noise",
        update=_live_update)
    spiral_sag: FloatProperty(
        name="Spiral Sag", default=0.3, min=0.0, max=1.0,
        description="How much spiral threads droop into scallops "
                    "between radials", update=_live_update)
    damage: FloatProperty(
        name="Damage", default=0.15, min=0.0, max=0.9,
        description="Fraction of spiral segments missing (radials break "
                    "at a lower rate)", update=_live_update)
    asymmetry: FloatProperty(
        name="Asymmetry", default=0.25, min=0.0, max=1.0,
        description="Smooth variation of the web radius around the circle",
        update=_live_update)
    tangles: IntProperty(
        name="Tangle Threads", default=8, min=0, max=40,
        description="Slack chaotic threads drooping across the web",
        update=_live_update)
    detail: IntProperty(
        name="Detail", default=2, min=1, max=12, soft_max=5,
        description="Sub-points per thread span (sag resolution for the "
                    "solver and scallops). Web Shot allocates segments per "
                    "unit of flight, so long shots need higher Detail to "
                    "stay curved. Finer segments also tear on smaller local "
                    "displacements.",
        update=_live_update)
    anchors: IntProperty(
        name="Anchor Threads", default=5, min=1, max=16,
        description="Number of anchor threads extended past the rim",
        update=_live_update)
    anchor_extend: FloatProperty(
        name="Anchor Length", default=0.35, min=0.05, max=3.0,
        description="Anchor thread length as a fraction of the web radius",
        update=_live_update)
    seed: IntProperty(name="Seed", default=0, min=0, update=_live_update)
    plane: EnumProperty(
        name="Plane",
        items=[('XZ', "XZ (vertical)",
                "Vertical web, sags naturally under -Z gravity"),
               ('XY', "XY (horizontal)", "Flat web in the ground plane")],
        default='XZ', update=_live_update)

    # ---- realtime tweaking ------------------------------------------------
    live: BoolProperty(
        name="Live Update", default=True,
        description="Rebuild the last generated web instantly as you tweak "
                    "the parameters above. Regenerating changes the "
                    "topology, so this stands down while the solver is "
                    "showing rather than restarting its simulation, switch "
                    "the Arachne GPU Apply modifier's viewport display off "
                    "to tweak live and keep the solver's settings",
        update=_live_update)
    live_obj: PointerProperty(
        type=bpy.types.Object,
        description="The generated web currently being tweaked live")


def build_web_data(context, p, env_objs=None):
    """Build the web mesh datablock from properties. Returns
    (mesh, name), or None for invalid setups (e.g. Chaotic with no
    anchor geometry)."""
    if p.mode == 'CHAOS':
        return _build_cobweb(context, p, env_objs or [])
    if p.mode == 'SHOT':
        return _build_shot(context, p, env_objs or [])
    return _build_orb(context, p)


def build_web_object(context, p, env_objs=None):
    """Create the web object from properties. Returns the object,
    or None (with a reason string) for invalid setups."""
    res = build_web_data(context, p, env_objs)
    if res is None:
        return None
    me, name = res
    return _finalize(context, me, name)


def env_objects(obj):
    """The anchor geometry a web was generated against, restored from the
    names stored on it at generation time. Objects deleted or renamed
    since simply drop out."""
    raw = obj.get("swf_env") if obj is not None else None
    if not raw:
        return []
    try:
        return [bpy.data.objects[n] for n in json.loads(raw)
                if n in bpy.data.objects]
    except Exception:
        return []


def regenerate_live(context, p):
    """Rebuild the tracked live web in place: swap fresh mesh data into
    the existing object so its transform, name and any downstream edits
    of the object (not the mesh) are preserved. Anchor geometry for
    Chaotic mode is restored from names stored at generation time."""
    obj = p.live_obj
    if obj is None or obj.name not in bpy.data.objects:
        return
    if obj.type != 'MESH' or obj.mode != 'OBJECT':
        return
    env = env_objects(obj)
    res = build_web_data(context, p, env)
    if res is None:                              # invalid — keep old data
        return
    me, name = res
    old = obj.data
    obj.data = me
    me.name = name
    # the running simulation belongs to the mesh that was just replaced
    from .gpu_solver import invalidate_state
    invalidate_state(obj)
    if old.users == 0:
        try:
            bpy.data.meshes.remove(old)
        except Exception:
            pass


def _build_orb_core(p):
    """Pure-NumPy biomechanical Araneus orb-web builder with FDM form-finding.

    Constructs:
      * Eccentric upper hub (+0.08 * radius along +Z in vertical XZ plane).
      * Closed outer structural frame polygon suspended by pinned anchor
        cables, relaxed via Force Density Method (_solve_fdm) into concave
        scalloped perimeter arcs before subdivision.
      * Distinct silk classes with >15x radial-vs-spiral stiffness contrast:
        SILK_FRAME (anchors, outer frame, radials), SILK_GUMFOOT (non-sticky
        inner hub spiral), and SILK_TANGLE (sticky capture spiral + tangles).
      * Gravity-true downward (-Z) catenary sag on capture spiral segments,
        strict glue_zone=1.0 on capture spiral interior vertices, and
        spatially clustered dust_load driven gently by p.damage.
    """
    rnd = random.Random(int(p.seed))

    R = max(int(p.radials), 3)
    N = max(int(p.rings), 2)
    radius = float(p.radius)
    hub_factor = float(p.hub_factor)
    jitter = float(p.jitter)
    spiral_sag = float(p.spiral_sag)
    damage = float(np.clip(p.damage, 0.0, 1.0))
    asymmetry = float(p.asymmetry)
    tangles = max(int(p.tangles), 0)
    detail = max(int(p.detail), 1)
    anchors = max(int(p.anchors), 1)
    anchor_extend = float(p.anchor_extend)
    plane = getattr(p, "plane", "XZ")

    two_pi = 2.0 * math.pi
    hub_v = 0.08 * radius if plane == 'XZ' else 0.0
    if N >= 4:
        free = 2
        hub_rings = 2  # rings 0, 1: tight inner hub lacework
    else:
        free = 1
        hub_rings = 1

    # Smooth asymmetric radius multiplier around the circle
    ph1 = rnd.uniform(0.0, two_pi)
    ph2 = rnd.uniform(0.0, two_pi)

    def rad_mult(j):
        a = two_pi * j / R
        return 1.0 + asymmetry * (0.6 * math.sin(a + ph1)
                                  + 0.4 * math.sin(2.0 * a + ph2))

    # Base radial angles starting at top (+pi/2) for symmetric vertical layout
    base_ang = [
        two_pi * j / R + math.pi * 0.5
        + rnd.uniform(-0.5, 0.5) * jitter * two_pi / R
        for j in range(R)
    ]

    # True Araneidae radial zoning:
    #   Zone 1 (inner hub lace): ring 0 (~0.036R) and ring 1 (~0.075R)
    #   Zone 2 (empty radial-only Free Zone): wide gap from 0.075R to 0.175R
    #   Zone 3 (sticky capture spiral): rings free..N-1 from 0.175R to 0.92R
    outer_spiral = 0.92
    if N >= 4:
        hub_r0 = min(max(0.036, hub_factor * 0.45), 0.055)
        hub_r1 = min(max(0.075, hub_factor * 0.95), 0.105)
        free_outer = max(0.175, hub_r1 + 0.095)
        n_cap = N - free
        if n_cap > 1:
            w = [rnd.uniform(max(0.20, 1.0 - 0.65 * jitter),
                             1.0 + 0.65 * jitter) for _ in range(n_cap - 1)]
            csum = [0.0]
            for x in w:
                csum.append(csum[-1] + x)
            cap_fracs = [
                free_outer + (outer_spiral - free_outer) * (csum[k] / csum[-1])
                for k in range(n_cap)
            ]
        else:
            cap_fracs = [outer_spiral]
        ring_frac = [hub_r0, hub_r1] + cap_fracs
    elif N > 1:
        inner_hub = min(max(hub_factor, 0.04), outer_spiral * 0.5)
        ring_frac = [
            inner_hub + (outer_spiral - inner_hub) * (i / (N - 1))
            for i in range(N)
        ]
    else:
        ring_frac = [outer_spiral]

    def place(u, v, out_scale=1.0):
        off = rnd.uniform(-1.0, 1.0) * jitter * 0.015 * radius * out_scale
        if plane == 'XZ':
            return np.array([u, off, v], dtype=np.float64)
        return np.array([u, v, off], dtype=np.float64)

    # ---- Coarse vertex graph ----
    verts = []
    pinned = set()
    coarse_role = []  # 'hub', 'grid', 'rim', 'anchor'

    def add_vert(co, role, is_pin=False):
        idx = len(verts)
        verts.append(np.asarray(co, dtype=np.float64))
        coarse_role.append(role)
        if is_pin:
            pinned.add(idx)
        return idx

    c_idx = add_vert(place(0.0, hub_v, out_scale=0.35), 'hub', False)

    grid = [[0] * R for _ in range(N)]
    rim = [0] * R
    for j in range(R):
        a = base_ang[j]
        rr = radius * rad_mult(j)
        ru, rv = math.cos(a) * rr, math.sin(a) * rr
        for i in range(N):
            frac = ring_frac[i] * (1.0 + rnd.uniform(-1.0, 1.0) * jitter * 0.04)
            frac = min(max(frac, 0.02), 0.95)
            role = 'hub' if i < hub_rings else 'grid'
            grid[i][j] = add_vert(
                place(ru * frac, hub_v + (rv - hub_v) * frac), role, False
            )
        rim[j] = add_vert(place(ru, rv, out_scale=0.5), 'rim', False)

    # ---- Coarse edges + FDM force densities ----
    segs = []
    seg_cls = []
    seg_kind = []  # 'anchor', 'frame', 'radial', 'hub', 'capture'
    q_edges = []

    def add_seg(ia, ib, cls, kind, q_val):
        segs.append([ia, ib])
        seg_cls.append(cls)
        seg_kind.append(kind)
        q_edges.append(float(q_val))

    # Evenly spaced anchor cables extending past the rim to pinned endpoints
    n_anc = max(1, min(anchors, R))
    anc_js = []
    for k in range(n_anc):
        jj = int(round(k * R / n_anc)) % R
        if jj not in anc_js:
            anc_js.append(jj)
    anc_rim_indices = [rim[j] for j in anc_js]
    q_frame = 4.5
    q_anchor = q_frame * (0.35 / max(anchor_extend, 0.12))
    for j in anc_js:
        a = base_ang[j]
        r_a = radius * rad_mult(j) * (1.0 + anchor_extend)
        a_idx = add_vert(
            place(math.cos(a) * r_a, math.sin(a) * r_a, out_scale=0.35),
            'anchor', True
        )
        add_seg(rim[j], a_idx, SILK_FRAME, 'anchor', q_anchor)

    # Closed outer structural frame polygon connecting rim endpoints
    for j in range(R):
        add_seg(rim[j], rim[(j + 1) % R], SILK_FRAME, 'frame', q_frame)

    # Organic asymmetric inner hub lacework: connect c_idx to 3-4 eccentric
    # ring-0 anchors plus 5-7 irregular off-center inner lace chords across
    # grid[0] so the hub reads as spider-spun lacework rather than a wheel.
    n_center_spokes = min(4, max(3, R // 5))
    lace_js = []
    for k in range(n_center_spokes):
        off_j = rnd.randint(-1, 1) if R >= 10 else 0
        jj = (int(round(k * R / n_center_spokes)) + off_j) % R
        if jj not in lace_js:
            lace_js.append(jj)
    for j in lace_js:
        add_seg(c_idx, grid[0][j], SILK_GUMFOOT, 'hub', 1.15)

    # Irregular off-center inner lace chords crisscrossing across ring 0
    if R >= 6:
        n_chords = rnd.randint(5, 7)
        chord_seen = set()
        for _ in range(n_chords * 4):
            if len(chord_seen) >= n_chords:
                break
            j1 = rnd.randrange(R)
            step_j = rnd.randint(max(2, R // 6), max(3, R // 2 - 1))
            j2 = (j1 + step_j) % R
            key_c = (min(j1, j2), max(j1, j2))
            if j1 == j2 or key_c in chord_seen:
                continue
            chord_seen.add(key_c)
            add_seg(grid[0][j1], grid[0][j2], SILK_GUMFOOT, 'hub', 0.25)

    # Dry radial spokes starting cleanly at ring 0 (grid[0][j] -> rim[j]):
    # scale force density inversely by planned segment length, with softer
    # force density across the Free Zone bridge (grid[1] -> grid[2]) so FDM
    # preserves a clear ~2.5-3x spiral-free gap around the inner hub mesh.
    rad_tmp = []
    rad_lens = []
    for j in range(R):
        chain = [grid[i][j] for i in range(N)] + [rim[j]]
        for idx_s, (u, v) in enumerate(zip(chain[:-1], chain[1:])):
            # Keep hub/free-zone spokes and outer rim mooring intact; allow
            # rare breaks only on interior capture-zone radial spans
            if free <= idx_s < N - 1 and rnd.random() < damage * 0.15:
                continue
            L = float(np.linalg.norm(verts[v] - verts[u]))
            rad_tmp.append((u, v, j, idx_s, L))
            rad_lens.append(L)
    L_ref = float(np.mean(rad_lens)) if rad_lens else (radius / max(N, 1))
    q_radial = 2.6
    for u, v, j, idx_s, L in rad_tmp:
        ecc = (1.0 + 0.22 * math.sin(base_ang[j])) if plane == 'XZ' else 1.0
        hub_taper = 0.50 + 0.70 * (idx_s / max(N - 1, 1))
        if N >= 4 and idx_s == hub_rings - 1:
            hub_taper *= 0.52
        q_r = q_radial * (L_ref / max(L, 1e-4)) * ecc * hub_taper
        add_seg(u, v, SILK_FRAME, 'radial', q_r)

    # Non-sticky inner hub lacework (SILK_GUMFOOT) on rings 0 .. hub_rings - 1.
    # Hoop force density scales with (R / 20)^2 so the inner hub ring stays
    # tightly balanced around r ~ 0.036R across any radial count R, leaving
    # a clean radial-only Free Zone before capture spiral starts at i >= free.
    r_scale2 = (R / 20.0) ** 2
    for i in range(hub_rings):
        q_ring = (2.8 if i == 0 else 1.0) * r_scale2
        for j in range(R):
            j2 = (j + 1) % R
            add_seg(grid[i][j], grid[i][j2], SILK_GUMFOOT, 'hub', q_ring)

    # Sticky capture spiral (SILK_TANGLE, low force density, with damage gaps)
    q_spiral = 0.35
    for i in range(free, N):
        for j in range(R):
            if rnd.random() < damage:
                continue
            j2 = (j + 1) % R
            i2 = i + (1 if j + 1 == R else 0)
            if i2 < N:
                add_seg(grid[i][j], grid[i2][j2], SILK_TANGLE, 'capture',
                        q_spiral)

    # ---- Force Density Method static equilibrium ----
    # Only run FDM when >= 3 pinned anchors span the perimeter; fewer than 3
    # anchors would collapse the plane into a 1D line or point.
    if len(pinned) >= 3:
        grav_w = 0.002 if plane == 'XZ' else 0.001
        verts_eq, fdm_residual = _solve_fdm(
            verts, segs, pinned, q_edges, gravity_weight=grav_w
        )
    else:
        verts_eq = np.asarray(verts, dtype=np.float64)
        fdm_residual = 0.0

    # ---- Silk mechanics table (>15x radial-vs-spiral stiffness contrast) ----
    # (compliance_per_len, tear_scale, yield_strain, hysteresis)
    mat_table = (
        (0.000008, 1.45, 0.14, 0.55),  # SILK_FRAME (anchors/frame/radials)
        (0.000140, 2.30, 0.07, 0.72),  # SILK_TANGLE (capture spiral/tangles)
        (0.000035, 1.50, 0.10, 0.60),  # SILK_GUMFOOT (inner hub lace)
    )
    # Biological 4.7x thickness hierarchy across orb silk roles
    kind_rad = {
        'anchor':  1.60,
        'frame':   1.60,
        'radial':  0.88,
        'hub':     0.45,
        'capture': 0.34,
        'tangle':  0.42,
    }

    n_coarse = len(verts_eq)
    coarse_rad = np.full(n_coarse, 0.45, dtype=np.float32)
    for (ia, ib), kind in zip(segs, seg_kind):
        r = kind_rad[kind]
        if r > coarse_rad[ia]:
            coarse_rad[ia] = r
        if r > coarse_rad[ib]:
            coarse_rad[ib] = r

    out_verts = [verts_eq[i].copy() for i in range(n_coarse)]
    out_pin = [i in pinned for i in range(n_coarse)]
    out_pin_break = [0.0] * n_coarse
    out_rad = [float(r) for r in coarse_rad]
    out_drag = [float(1.0 / max(r, 0.25)) for r in coarse_rad]
    # Coarse junctions sit on radials/frame/hub -> glue_zone = 0.0
    out_glue = [0.0] * n_coarse
    v_role = list(coarse_role)
    v_belly = [0.0] * n_coarse

    out_edges = []
    out_cls = []
    out_comp = []
    out_tear = []
    out_yield = []
    out_hyst = []
    seen_edges = set()

    def push_edge(u, v, cls):
        if u == v:
            return
        key = (u, v) if u < v else (v, u)
        if key in seen_edges:
            return
        seen_edges.add(key)
        comp, tscale, ystr, hyst = mat_table[cls]
        out_edges.append((u, v))
        out_cls.append(cls)
        out_comp.append(comp)
        out_tear.append(tscale)
        out_yield.append(ystr)
        out_hyst.append(hyst)

    # ---- Adaptive subdivision with gravity-true downward (-Z) catenary sag ----
    # Radial spokes already carry N + 1 ring vertices so keep them unsubdivided
    # to avoid long serial chains and sub-2mm slivers that cannot propagate
    # tension in few Gauss-Seidel iterations.
    segs_n = detail + 1
    for (ia, ib), cls, kind in zip(segs, seg_cls, seg_kind):
        a, b = verts_eq[ia], verts_eq[ib]
        dvec = b - a
        length = float(np.linalg.norm(dvec))
        if length < 1e-9:
            continue

        if kind == 'radial':
            n_sub = 2 if length > 0.065 else 1
        elif kind == 'hub':
            n_sub = 1
        elif kind == 'capture':
            if length >= 0.020:
                n_sub = max(3, min(segs_n, int(length / 0.014)))
            elif length >= 0.010:
                n_sub = 2
            else:
                n_sub = 1
        elif kind == 'frame':
            n_sub = max(3, min(segs_n, int(length / 0.08)))
        else:  # 'anchor'
            n_sub = max(2, min(max(2, segs_n), int(length / 0.16)))

        vz = abs(dvec[2]) / length
        horiz = math.sqrt(max(1.0 - vz * vz, 0.0))

        skew_amp = 0.0
        if kind == 'capture':
            horiz_eff = max(horiz, 0.42)
            r_mid = float(np.linalg.norm(0.5 * (a + b) - verts_eq[c_idx]))
            r_frac = min(1.0, max(0.15, r_mid / max(radius, 1e-6)))
            # Organic radial progression: inner capture spirals tauter,
            # outer longer spans slightly heavier
            rad_prog = 0.65 + 0.50 * r_frac
            sag_base = 0.60 if plane == 'XZ' else 0.35
            droop = (length * spiral_sag * sag_base * horiz_eff * rad_prog
                     * rnd.uniform(0.70, 1.30))
            skew_amp = rnd.uniform(-0.18, 0.18)
            is_glue = 1.0
            jit_scale = 0.005
        elif kind == 'hub':
            droop = length * spiral_sag * 0.16 * horiz * rnd.uniform(0.6, 1.1)
            is_glue = 0.0
            jit_scale = 0.012
        elif kind == 'frame':
            droop = length * spiral_sag * 0.04 * horiz * rnd.uniform(0.5, 1.0)
            is_glue = 0.0
            jit_scale = 0.008
        elif kind == 'anchor':
            droop = length * spiral_sag * 0.03 * horiz * rnd.uniform(0.5, 1.0)
            is_glue = 0.0
            jit_scale = 0.006
        else:  # 'radial'
            droop = length * 0.015 * horiz
            is_glue = 0.0
            jit_scale = 0.008

        rad_c = kind_rad[kind]
        drag_c = float(1.0 / max(rad_c, 0.25))
        prev = ia
        for s in range(1, n_sub):
            t = s / n_sub
            if kind == 'capture':
                # C2-smooth asymmetric catenary (zero C0 cusp / Runge ripples)
                belly = max(
                    0.0,
                    4.0 * t * (1.0 - t) * (1.0 + skew_amp * (2.0 * t - 1.0)),
                )
            else:
                belly = 4.0 * t * (1.0 - t)
            base_co = a + dvec * t
            co = base_co.copy()
            # Gravity-true downward (-Z) catenary sag, never upward
            co[2] -= belly * droop
            if jitter > 0.0:
                co += (np.array([rnd.uniform(-1.0, 1.0) for _ in range(3)])
                       * jitter * jit_scale * length)
                if kind == 'capture' and droop > 1e-9:
                    # Keep capture spiral scallops strictly below chord
                    max_z = base_co[2] - 0.5 * belly * droop
                    if co[2] > max_z:
                        co[2] = max_z
            vi = len(out_verts)
            out_verts.append(co)
            out_pin.append(False)
            out_pin_break.append(0.0)
            out_rad.append(rad_c)
            out_drag.append(drag_c)
            out_glue.append(is_glue)
            v_role.append(kind)
            v_belly.append(belly)
            push_edge(prev, vi, cls)
            prev = vi
        push_edge(prev, ib, cls)

    # ---- Slack tangle threads drooping across the relaxed web (glue=0) ----
    hub_min = max(radius * hub_factor, 1e-3)
    tangle_rad = kind_rad['tangle']
    tangle_drag = float(1.0 / max(tangle_rad, 0.25))
    for _ in range(tangles):
        i1, j1 = rnd.randrange(free, N), rnd.randrange(R)
        i2, j2 = rnd.randrange(free, N), rnd.randrange(R)
        va, vb = grid[i1][j1], grid[i2][j2]
        if va == vb:
            continue
        ca, cb = verts_eq[va], verts_eq[vb]
        dvec = cb - ca
        length = float(np.linalg.norm(dvec))
        if length < hub_min:
            continue
        vz = abs(dvec[2]) / length
        horiz = math.sqrt(max(1.0 - vz * vz, 0.0))
        droop = (length * max(spiral_sag, 0.15) * (0.45 + 0.55 * horiz)
                 * rnd.uniform(0.5, 1.4))
        n_t = max(2, min(segs_n + 2, int(length / 0.025)))
        prev = va
        for s in range(1, n_t):
            t = s / n_t
            belly = 4.0 * t * (1.0 - t)
            co = ca + dvec * t
            co[2] -= belly * droop
            co[0] += rnd.uniform(-1.0, 1.0) * 0.025 * length
            co[1] += rnd.uniform(-1.0, 1.0) * 0.025 * length
            vi = len(out_verts)
            out_verts.append(co)
            out_pin.append(False)
            out_pin_break.append(0.0)
            out_rad.append(tangle_rad)
            out_drag.append(tangle_drag)
            out_glue.append(0.0)
            v_role.append('tangle')
            v_belly.append(belly)
            push_edge(prev, vi, SILK_TANGLE)
            prev = vi
        push_edge(prev, vb, SILK_TANGLE)

    # ---- Spatially clustered dust load driven gently by p.damage ----
    # More damaged/older orbs gather localized dust specks on tangle threads
    # and outer frame knots (0.0..0.45); fresh capture spirals stay clean
    # (~0.0..0.08).
    verts_arr = np.asarray(out_verts, dtype=np.float64)
    n_out = len(verts_arr)
    dust_rnd = random.Random(int(p.seed) * 7919 + 251)
    dmg_fac = 0.12 + 0.88 * (damage ** 0.7) if damage > 0.0 else 0.08

    # Bias spatial attractors toward outer rim knots and tangle vertices
    cand_pts = [
        i for i, r in enumerate(v_role) if r in ('rim', 'tangle')
    ]
    if not cand_pts:
        cand_pts = list(range(n_out))
    n_clumps = dust_rnd.randint(4, 7)
    clump_centers = []
    clump_radii = []
    clump_strengths = []
    for _ in range(n_clumps):
        ci = dust_rnd.choice(cand_pts)
        clump_centers.append(verts_arr[ci])
        clump_radii.append(max(radius * dust_rnd.uniform(0.14, 0.28), 1e-4))
        clump_strengths.append(dust_rnd.uniform(0.65, 1.0))

    clump_field = np.zeros(n_out, dtype=np.float64)
    for c_pos, c_rad, c_str in zip(clump_centers, clump_radii, clump_strengths):
        d2 = np.sum((verts_arr - c_pos[None, :]) ** 2, axis=1)
        g_val = c_str * np.exp(-0.5 * d2 / (c_rad * c_rad))
        clump_field = np.maximum(clump_field, g_val)

    out_dust = np.zeros(n_out, dtype=np.float32)
    for i in range(n_out):
        role = v_role[i]
        cf = float(clump_field[i])
        belly = float(v_belly[i])
        jitter_d = dust_rnd.uniform(0.92, 1.08)
        if role == 'tangle':
            val = (0.09 + 0.36 * (0.40 + 0.60 * belly) * cf) * dmg_fac
            val = min(val * jitter_d, 0.45)
        elif role == 'rim':
            val = (0.04 + 0.39 * cf) * dmg_fac
            val = min(val * jitter_d, 0.45)
        elif role == 'hub':
            val = (0.03 + 0.24 * cf) * dmg_fac
            val = min(val * jitter_d, 0.32)
        elif role == 'capture':
            val = (0.005 + 0.072 * cf) * dmg_fac
            val = min(val * jitter_d, 0.08)
        elif role in ('frame', 'anchor', 'radial', 'grid'):
            val = (0.015 + 0.18 * cf) * dmg_fac
            val = min(val * jitter_d, 0.25)
        else:
            val = 0.0
        out_dust[i] = float(max(0.0, val))

    return {
        "verts": verts_arr,
        "edges": np.asarray(out_edges, dtype=np.int32),
        "pin": np.asarray(out_pin, dtype=np.bool_),
        "pin_break": np.asarray(out_pin_break, dtype=np.float32),
        "rad_scale": np.asarray(out_rad, dtype=np.float32),
        "drag_scale": np.asarray(out_drag, dtype=np.float32),
        "dust_load": out_dust,
        "glue_zone": np.asarray(out_glue, dtype=np.float32),
        "silk_class": np.asarray(out_cls, dtype=np.int32),
        "compliance": np.asarray(out_comp, dtype=np.float32),
        "tear_scale": np.asarray(out_tear, dtype=np.float32),
        "yield_strain": np.asarray(out_yield, dtype=np.float32),
        "hysteresis": np.asarray(out_hyst, dtype=np.float32),
        "coarse": {
            "verts": verts_eq,
            "segs": segs,
            "seg_cls": seg_cls,
            "pinned": pinned,
            "q_edges": np.asarray(q_edges, dtype=np.float64),
            "fdm_residual": fdm_residual,
            "hub_index": c_idx,
            "rim_indices": list(rim),
            "anchor_rim_indices": list(anc_rim_indices),
        },
    }


def _build_orb(context, p):
    data = _build_orb_core(p)
    if data is None or len(data["edges"]) == 0:
        return None

    me = bpy.data.meshes.new("SpiderWeb")
    me.from_pydata(data["verts"].tolist(), data["edges"].tolist(), [])
    me.update()

    def write_attr(name, dtype, domain, values):
        attr = me.attributes.new(name, dtype, domain)
        attr.data.foreach_set("value", values)

    write_attr(A_PIN,          'BOOLEAN', 'POINT', data["pin"])
    write_attr(A_PIN_BREAK,    'FLOAT',   'POINT', data["pin_break"])
    write_attr(A_RAD_SCALE,    'FLOAT',   'POINT', data["rad_scale"])
    write_attr(A_DRAG_SCALE,   'FLOAT',   'POINT', data["drag_scale"])
    write_attr(A_DUST_LOAD,    'FLOAT',   'POINT', data["dust_load"])
    write_attr(A_GLUE_ZONE,    'FLOAT',   'POINT', data["glue_zone"])
    write_attr(A_SLACK,        'FLOAT',   'POINT',
               data.get("slack", np.zeros(len(data["verts"]), dtype=np.float32)))
    write_attr(A_SILK_CLASS,   'INT',     'EDGE',  data["silk_class"])
    write_attr(A_COMPLIANCE,   'FLOAT',   'EDGE',  data["compliance"])
    write_attr(A_TEAR_SCALE,   'FLOAT',   'EDGE',  data["tear_scale"])
    write_attr(A_YIELD_STRAIN, 'FLOAT',   'EDGE',  data["yield_strain"])
    write_attr(A_HYSTERESIS,   'FLOAT',   'EDGE',  data["hysteresis"])

    return me, "SpiderWeb"


def _finalize(context, me, name):
    obj = bpy.data.objects.new(name, me)
    obj["swf_web"] = True  # excluded from cobweb environment scans
    context.collection.objects.link(obj)
    for o in context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    return obj


# ============================================================================
#  Chaotic cobweb — spider-spinning construction
#  (Chang & Luoh, "Dust and Cobwebs for Toy Story 4"; Thomas Kole's
#  Geometry Nodes implementation). Initial anchor lines are cast between
#  the selected surfaces; spiders then repeatedly jump toward random
#  nearby points, connect to the nearest existing thread, split it, and
#  land there. Rays blocked by geometry become new surface anchors.
# ============================================================================

def _env_data(context, env_objs):
    deps = context.evaluated_depsgraph_get()
    verts, tris = [], []
    for o in env_objs:
        ob = o.evaluated_get(deps)
        me = ob.to_mesh()
        me.calc_loop_triangles()
        mw = o.matrix_world
        base = len(verts)
        verts.extend([tuple(mw @ v.co) for v in me.vertices])
        tris.extend([tuple(base + i for i in lt.vertices)
                     for lt in me.loop_triangles])
        ob.to_mesh_clear()
    if not tris:
        return None
    bvh = BVHTree.FromPolygons(verts, tris)
    V = np.asarray(verts, dtype=np.float64)
    T = np.asarray(tris, dtype=np.int64)
    e1 = V[T[:, 1]] - V[T[:, 0]]
    e2 = V[T[:, 2]] - V[T[:, 0]]
    area = np.linalg.norm(np.cross(e1, e2), axis=1)
    cum = np.cumsum(area)
    if cum[-1] <= 0.0:
        return None
    cum /= cum[-1]
    return bvh, V, T, cum


def _sample_surface(rnd, V, T, cum):
    k = int(np.searchsorted(cum, rnd.random()))
    u, v = rnd.random(), rnd.random()
    if u + v > 1.0:
        u, v = 1.0 - u, 1.0 - v
    a, b, c = V[T[k, 0]], V[T[k, 1]], V[T[k, 2]]
    pnt = a * (1.0 - u - v) + b * u + c * v
    n = np.cross(b - a, c - a)
    n = n / (np.linalg.norm(n) + 1e-12)
    return pnt, n


def _rand_unit(rnd):
    v = np.array([rnd.gauss(0, 1), rnd.gauss(0, 1), rnd.gauss(0, 1)])
    return v / (np.linalg.norm(v) + 1e-12)


def _buried(co, surf, nrm, dist, clear):
    """Is `co` inside the surface whose nearest point is `surf`, or so close
    to it that it should be nudged clear?

    Nearest-surface hands back a face normal, and the obvious test — is the
    offset behind it — is only meaningful when the nearest point lies in
    that face's interior. When it lies on the face's *boundary* the plane
    keeps going and the sign says nothing: a face plane extends past the
    solid it belongs to, so a point metres away and a hair on the far side
    of that plane read as "behind the face" exactly like a point buried in
    the middle of the mesh. That is what put a single strand vertex, 4.5 m
    short of the target and half a millimetre under the plane of its
    bottom face, onto that face — one vertex out of a run of forty, with
    two four-metre edges connecting it back to its neighbours.

    Distance alone cannot separate the two either: a deeply buried point is
    also far from the surface. The angle can. Inside the solid the surface
    faces away from the point, so the offset runs roughly opposite the
    normal; in the false case above it is very nearly tangential (cos was
    -0.0001). Normalising turns a signed depth that scales with distance
    into a direction test that does not."""
    off = co - surf
    if dist < clear:
        # hugging the surface from either side, and `surf` is right there,
        # so the lift is a nudge rather than a jump
        return True
    return float(np.dot(off, nrm)) / max(dist, 1e-12) < -0.5


def _solve_fdm(verts, segs, pinned, q_edges, gravity_weight=0.012,
               max_iter=160, tol=1e-6, nearest=None, vertex_weights=None):
    """Force Density Method (Schek 1974) static tension equilibrium on the
    coarse cobweb graph.

    Solves (L_q)_ff * X_free = F_grav + (L_q)_fp * X_pin via Jacobi-
    preconditioned Conjugate Gradient in pure NumPy. Every free interior
    junction settles into force-balanced 3D Y-angles before subdivision,
    eliminating angular straight-line splits and frame-1 collapse pop.

    When vertex_weights (float64 array of length n) is provided, scales
    per-vertex downward gravity load by vertex_weights so dust-laden zones
    pull the entire connected web downward into an emergent weighted drape.

    Returns (relaxed_verts, mean_residual) where mean_residual is the mean
    dimensionless net-force imbalance across free junctions.
    """
    X = np.asarray(verts, dtype=np.float64).copy()
    n = len(X)
    if n == 0 or not segs:
        return X, 0.0

    se = np.asarray(segs, dtype=np.int64)
    ia = se[:, 0]
    ib = se[:, 1]
    q = np.asarray(q_edges, dtype=np.float64)

    pin_mask = np.zeros(n, dtype=np.bool_)
    if pinned:
        pin_mask[list(pinned)] = True

    diag = np.zeros(n, dtype=np.float64)
    np.add.at(diag, ia, q)
    np.add.at(diag, ib, q)

    free_mask = (~pin_mask) & (diag > 1e-12)
    if not free_mask.any():
        return X, 0.0

    # Gentle self-weight proportional to incident force-density * length
    # so horizontal spans sit subtly lower without distorting tension balance
    f_grav = np.zeros((n, 3), dtype=np.float64)
    if gravity_weight > 0.0:
        seg_len = np.linalg.norm(X[ib] - X[ia], axis=1)
        load = 0.5 * q * seg_len * gravity_weight
        np.add.at(f_grav[:, 2], ia, -load)
        np.add.at(f_grav[:, 2], ib, -load)
        if vertex_weights is not None:
            vw = np.asarray(vertex_weights, dtype=np.float64)
            f_grav[:, 2] *= vw

    # Build RHS: gravity + pinned-neighbor pull
    B = f_grav.copy()
    a_free_b_pin = free_mask[ia] & ~free_mask[ib]
    b_free_a_pin = free_mask[ib] & ~free_mask[ia]
    if a_free_b_pin.any():
        np.add.at(B, ia[a_free_b_pin],
                  q[a_free_b_pin, None] * X[ib[a_free_b_pin]])
    if b_free_a_pin.any():
        np.add.at(B, ib[b_free_a_pin],
                  q[b_free_a_pin, None] * X[ia[b_free_a_pin]])

    # Free-free edge subset for matvec (L_q)_ff * u
    ff = free_mask[ia] & free_mask[ib]
    fa = ia[ff]
    fb = ib[ff]
    fq = q[ff]

    def matvec(U):
        Y = diag[:, None] * U
        if len(fq):
            np.add.at(Y, fa, -fq[:, None] * U[fb])
            np.add.at(Y, fb, -fq[:, None] * U[fa])
        Y[~free_mask] = 0.0
        return Y

    # Jacobi-preconditioned Conjugate Gradient (independent step per axis)
    inv_diag = np.where(free_mask, 1.0 / np.maximum(diag, 1e-12), 0.0)
    U = np.where(free_mask[:, None], X, 0.0)
    R = np.where(free_mask[:, None], B - matvec(U), 0.0)
    Z = inv_diag[:, None] * R
    P = Z.copy()
    rz = np.sum(R * Z, axis=0)
    b_norm = np.maximum(np.linalg.norm(B[free_mask], axis=0), 1e-12)

    for _ in range(max_iter):
        if float(np.max(np.linalg.norm(R[free_mask], axis=0) / b_norm)) < tol:
            break
        AP = matvec(P)
        pAp = np.sum(P * AP, axis=0)
        safe = pAp > 1e-24
        if not safe.any():
            break
        alpha = np.where(safe, rz / np.where(safe, pAp, 1.0), 0.0)
        U += P * alpha[None, :]
        R -= AP * alpha[None, :]
        Z = inv_diag[:, None] * R
        rz_new = np.sum(R * Z, axis=0)
        beta = np.where(rz > 1e-24, rz_new / np.where(rz > 1e-24, rz, 1.0),
                        0.0)
        P = Z + P * beta[None, :]
        rz = rz_new

    X[free_mask] = U[free_mask]

    # Measure dimensionless equilibrium residual before any surface pushout
    T_vec = q[:, None] * (X[ib] - X[ia])
    T_mag = np.linalg.norm(T_vec, axis=1)
    net = f_grav.copy()
    denom = np.zeros(n, dtype=np.float64)
    np.add.at(net, ia, T_vec)
    np.add.at(net, ib, -T_vec)
    np.add.at(denom, ia, T_mag)
    np.add.at(denom, ib, T_mag)
    res_arr = np.linalg.norm(net[free_mask], axis=1) / np.maximum(
        denom[free_mask], 1e-12)
    mean_res = float(np.mean(res_arr)) if len(res_arr) else 0.0

    # Guard relaxed interior points from penetrating non-convex obstacles
    if nearest is not None:
        for i in np.flatnonzero(free_mask):
            hit = nearest(X[i])
            if hit is not None:
                surf, nrm, dist = hit
                if _buried(X[i], surf, nrm, dist, 2e-3):
                    X[i] = surf + nrm * 3e-3

    return X, mean_res


def _build_cobweb_core(V, T, cum, raycast, p, nearest=None):
    """Pure-NumPy 3-zone Theridiidae cobweb builder + FDM form-finding.

    Constructs:
      * Zone 0 (Frame / Scaffolding): crevice-biased corner & bridge draglines
        with permanent anchors and high pre-tension.
      * Zone 1 (Tangle Fill): spider edge-walking spin that caps interior
        valence to produce predominantly degree-3 Y-junctions.
      * Zone 2 (Gumfoot Trap Lines): near-vertical downward threads to
        substrate surfaces with weak breakaway basal attachment discs.
    Relaxes the coarse graph via Force Density Method before parabolic
    catenary subdivision, and emits per-edge/per-point silk mechanics arrays.
    """
    rnd = random.Random(p.seed)
    age = float(getattr(p, "cobweb_age", 0.25))
    gumfoot_amt = float(getattr(p, "cobweb_gumfoot", 0.35))

    verts = []          # list of float64 (3,) arrays
    segs = []           # list of [ia, ib]
    seg_cls = []        # list of SILK_FRAME / SILK_TANGLE / SILK_GUMFOOT
    seg_rank = []       # creation generation rank (preserved on parent splits)
    rank_counter = [0]
    deg = []            # coarse vertex degree
    pinned = set()
    pin_break_coarse = []  # 0.0 = permanent; >0 = dimensionless breakaway

    def add_vert(co, pin=False, pbreak=0.0):
        verts.append(np.asarray(co, dtype=np.float64))
        deg.append(0)
        pin_break_coarse.append(float(pbreak) if pin else 0.0)
        idx = len(verts) - 1
        if pin:
            pinned.add(idx)
        return idx

    def add_seg(ia, ib, cls):
        segs.append([ia, ib])
        seg_cls.append(cls)
        seg_rank.append(rank_counter[0])
        rank_counter[0] += 1
        deg[ia] += 1
        deg[ib] += 1
        return len(segs) - 1

    def split_seg(k, t_val):
        ia, ib = segs[k]
        cls = seg_cls[k]
        rk = seg_rank[k]
        ni = add_vert(verts[ia] * (1.0 - t_val) + verts[ib] * t_val,
                      pin=False)
        segs[k] = [ia, ni]
        k2 = len(segs)
        segs.append([ni, ib])
        seg_cls.append(cls)
        # Both halves of a split parent line keep the parent's original rank
        # so parent strands stay high-tension and sweep cleanly past late tacks
        seg_rank.append(rk)
        # ia and ib keep the same total degree; ni starts with degree 2
        deg[ni] = 2
        return ni, k, k2

    span = p.radius * 2.0
    vmin, vmax = V.min(0), V.max(0)
    diag = float(np.linalg.norm(vmax - vmin))
    bridge = p.cobweb_bridge
    reach = max(span, diag * 1.05) if bridge > 0.0 else span
    min_len = span * 0.05
    if bridge > 0.0:
        min_len = max(min_len, diag * 0.35 * bridge)

    # ---- O(1) crevice-weighted anchor candidate pool ----
    pool_n = min(max(p.cobweb_initial * 6, 96), 400)
    pool_pts = np.empty((pool_n, 3), dtype=np.float64)
    pool_nrm = np.empty((pool_n, 3), dtype=np.float64)
    crevice = np.zeros(pool_n, dtype=np.float64)
    probe_len = max(span * 0.65, min_len * 2.0)

    for i in range(pool_n):
        pt, nrm = _sample_surface(rnd, V, T, cum)
        pool_pts[i] = pt
        pool_nrm[i] = nrm
        # build orthonormal tangent basis around nrm for 5 hemisphere probes
        ref = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.8 \
            else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(nrm, ref)
        t1 /= (np.linalg.norm(t1) + 1e-12)
        t2 = np.cross(nrm, t1)
        dirs = (
            nrm,
            nrm * 0.57 + t1 * 0.82,
            nrm * 0.57 - t1 * 0.82,
            nrm * 0.57 + t2 * 0.82,
            nrm * 0.57 - t2 * 0.82,
        )
        hits = 0
        for dr in dirs:
            h = raycast(pt + nrm * 1e-4, dr, probe_len)
            if h is None:
                dr_flip = dr - nrm * (2.0 * float(np.dot(dr, nrm)))
                h = raycast(pt - nrm * 1e-4, dr_flip, probe_len)
            if h is not None:
                hits += 1
        crevice[i] = hits / 5.0

    z_span = max(float(vmax[2] - vmin[2]), 1e-6)
    z_norm = np.clip((pool_pts[:, 2] - vmin[2]) / z_span, 0.0, 1.0)
    w_corner = (0.18 + 2.8 * crevice) * (0.75 + 0.5 * z_norm)
    cum_corner = np.cumsum(w_corner)
    cum_corner /= max(float(cum_corner[-1]), 1e-12)

    def sample_corner():
        idx = int(np.searchsorted(cum_corner, rnd.random()))
        idx = min(idx, pool_n - 1)
        return pool_pts[idx].copy(), pool_nrm[idx].copy()

    # ---- Zone 0: initial structural frame / scaffolding cables ----
    attempts = 0
    budget = p.cobweb_initial * 60
    while len(segs) < p.cobweb_initial and attempts < budget:
        attempts += 1
        if rnd.random() >= bridge:
            a, na = sample_corner()
            d = _rand_unit(rnd)
            if float(d.dot(na)) < 0.0:
                d = -d
            if rnd.random() < 0.5:
                d = d + na * 1.2
            d = d / (np.linalg.norm(d) + 1e-12)
            hit = raycast(a + na * 1e-4, d, reach)
            if hit is None:
                d2 = d - na * (2.0 * float(d.dot(na)))
                hit = raycast(a - na * 1e-4, d2, reach)
        else:
            a, _na = _sample_surface(rnd, V, T, cum)
            b0, _nb = _sample_surface(rnd, V, T, cum)
            dvec = b0 - a
            dl = float(np.linalg.norm(dvec))
            if dl < 1e-6:
                continue
            dirv = dvec / dl
            hit = raycast(a + dirv * 1e-4, dirv, reach)
        if hit is None:
            continue
        b = np.asarray(hit[0], dtype=np.float64)
        if float(np.linalg.norm(b - a)) < min_len:
            continue
        add_seg(add_vert(a, True, 0.0), add_vert(b, True, 0.0), SILK_FRAME)

    if bridge > 0.0:
        need = max(4, int(p.cobweb_initial * (0.25 + 0.75 * bridge)))
        tries = 0
        while len(segs) < need and tries < p.cobweb_initial * 20:
            tries += 1
            a, _ = _sample_surface(rnd, V, T, cum)
            b, _ = _sample_surface(rnd, V, T, cum)
            if float(np.linalg.norm(b - a)) > max(min_len, diag * 0.25):
                add_seg(add_vert(a, True, 0.0), add_vert(b, True, 0.0),
                        SILK_FRAME)

    tries = 0
    floor = min(4, p.cobweb_initial)
    while len(segs) < floor and tries < 400:
        tries += 1
        a, _ = _sample_surface(rnd, V, T, cum)
        b, _ = _sample_surface(rnd, V, T, cum)
        if float(np.linalg.norm(b - a)) > span * 0.05:
            add_seg(add_vert(a, True, 0.0), add_vert(b, True, 0.0), SILK_FRAME)

    if not segs:
        return None

    # ---- Zone 1: spiders spin valence-capped Y-junction tangle mesh ----
    # Spiders walk along a segment before launching their next thread rather
    # than piling onto the junction they just created, producing predominantly
    # degree-3 Y-junctions matching real Theridiidae 3D web micro-CT graphs.
    min_split_len = p.cobweb_jump * 0.06
    sec_pin_break = 0.35 * (1.0 - 0.35 * age)

    def pick_walk_spot():
        """Choose (seg_idx, t) along an existing thread without splitting
        until a launch actually succeeds (avoids orphaned degree-2 nodes)."""
        best_k = rnd.randrange(len(segs))
        for _ in range(5):
            k = rnd.randrange(len(segs))
            ia, ib = segs[k]
            if float(np.linalg.norm(verts[ib] - verts[ia])) >= min_split_len:
                best_k = k
                break
        return ("edge", best_k, rnd.uniform(0.18, 0.82))

    # Each spider state is either ("edge", seg_idx, t) or ("vert", vert_idx)
    spiders = [pick_walk_spot() for _ in range(p.cobweb_spiders)]

    clump = p.cobweb_clump
    clump_centers = []
    spider_home = [0] * len(spiders)
    if clump > 0.0:
        nc = 3 + int(round(clump * 4))
        crevice_bias = p.cobweb_bridge <= 0.45
        for _ in range(nc):
            ia, ib = segs[rnd.randrange(len(segs))]
            if crevice_bias and len(segs) > 1:
                ia2, ib2 = segs[rnd.randrange(len(segs))]
                if (float(np.linalg.norm(verts[ib2] - verts[ia2]))
                        < float(np.linalg.norm(verts[ib] - verts[ia]))):
                    ia, ib = ia2, ib2
            t = rnd.uniform(0.18, 0.82)
            clump_centers.append(verts[ia] * (1.0 - t) + verts[ib] * t)
        spider_home = [rnd.randrange(nc) for _ in range(len(spiders))]
    clump_p = 0.9 * clump

    def rehome(sj):
        if clump_centers:
            spider_home[sj] = rnd.randrange(len(clump_centers))

    def spider_pos(st):
        if st[0] == "vert":
            return verts[st[1]]
        ia, ib = segs[st[1]]
        t = st[2]
        return verts[ia] * (1.0 - t) + verts[ib] * t

    def commit_origin(st):
        """Materialize a deferred edge walk into a real vertex when a step
        succeeds."""
        if st[0] == "vert":
            return st[1]
        ni, _, _ = split_seg(st[1], st[2])
        return ni

    relocate_every = max(3, int(round(30.0 - 24.0 * p.cobweb_spread)))
    long_jump_p = 0.08 + 0.32 * p.cobweb_spread
    # Spend ~48% of cobweb_steps on a rich, genuinely interconnected spider-
    # spun 3D skeleton, and the remainder on taut multi-scale interconnected
    # micro-lacework cells inside the emergent FDM hammock drape.
    coarse_steps = max(24, int(round(p.cobweb_steps * 0.48)))

    for step in range(coarse_steps):
        si = step % len(spiders)
        if step > 0 and (step // len(spiders)) % relocate_every == 0 \
                and si == 0:
            for sj in range(len(spiders)):
                spiders[sj] = pick_walk_spot()
                rehome(sj)

        st = spiders[si]
        if st[0] == "vert" and (st[1] not in pinned) and deg[st[1]] >= 4:
            st = pick_walk_spot()
            spiders[si] = st

        P = spider_pos(st)
        placed = False
        for _try in range(6):
            jump = p.cobweb_jump * (2.5 if rnd.random() < long_jump_p
                                    else 1.0)
            if clump_centers and rnd.random() < clump_p:
                toward = clump_centers[spider_home[si]] - P
                dc = float(np.linalg.norm(toward))
                if dc > 1e-6:
                    bdir = toward / dc + _rand_unit(rnd) * 0.6
                    bdir = bdir / (np.linalg.norm(bdir) + 1e-12)
                    step_len = min(jump, dc * rnd.uniform(0.35, 0.95))
                    Q = P + bdir * max(step_len, jump * 0.15)
                else:
                    Q = P + _rand_unit(rnd) * rnd.uniform(0.15, 1.0) * jump
            else:
                Q = P + _rand_unit(rnd) * rnd.uniform(0.15, 1.0) * jump

            dvec = Q - P
            dist = float(np.linalg.norm(dvec))
            if dist < 1e-9:
                continue
            dirv = dvec / dist
            hit = raycast(P + dirv * 1e-4, dirv, dist)
            if hit is not None:
                land = (np.asarray(hit[0], dtype=np.float64)
                        + np.asarray(hit[1], dtype=np.float64) * 2e-3)
                if float(np.linalg.norm(land - P)) < p.cobweb_jump * 0.05:
                    continue
                pi = commit_origin(st)
                ni = add_vert(land, True, sec_pin_break)
                k_new = add_seg(pi, ni, SILK_TANGLE)
                # Walk back a short way along the new thread ~75% of the time
                if rnd.random() < 0.75:
                    spiders[si] = ("edge", k_new, rnd.uniform(0.25, 0.78))
                else:
                    spiders[si] = ("vert", ni)
                placed = True
                break

            # Connect to the nearest existing thread (avoiding the segment we
            # are currently standing on when deferred)
            A = np.stack([verts[s[0]] for s in segs])
            B = np.stack([verts[s[1]] for s in segs])
            D = B - A
            L2 = np.einsum('ij,ij->i', D, D)
            t_arr = np.clip(np.einsum('ij,ij->i', Q - A, D)
                            / np.maximum(L2, 1e-12), 0.0, 1.0)
            C = A + D * t_arr[:, None]
            d_sq = np.einsum('ij,ij->i', C - Q, C - Q)
            if st[0] == "edge":
                d_sq[st[1]] = np.inf
            k = int(np.argmin(d_sq))
            if not np.isfinite(d_sq[k]):
                continue
            R = C[k]
            if float(np.linalg.norm(R - P)) < p.cobweb_jump * 0.05:
                continue

            tk = float(t_arr[k])
            ia, ib = segs[k]
            # Never snap onto an interior vertex that already has degree >= 3
            # (split the edge instead to form a clean degree-3 Y-junction)
            can_ia = (ia in pinned) or (deg[ia] < 3)
            can_ib = (ib in pinned) or (deg[ib] < 3)

            pi = commit_origin(st)
            if tk < 0.08 and can_ia and ia != pi:
                ni = ia
                walk_choices = (k,)
            elif tk > 0.92 and can_ib and ib != pi:
                ni = ib
                walk_choices = (k,)
            else:
                t_split = float(np.clip(tk, 0.14, 0.86))
                ni, k1, k2 = split_seg(k, t_split)
                walk_choices = (k1, k2)

            if ni == pi:
                continue
            k_new = add_seg(pi, ni, SILK_TANGLE)

            # Spider edge-walking: crawl along an incident segment ~88% of the
            # time so the landing junction stays at degree 3 (Y-junction)
            if rnd.random() < 0.88:
                cands = list(walk_choices) + [k_new]
                # Prefer segments long enough to split cleanly
                long_c = [
                    ck for ck in cands
                    if float(np.linalg.norm(
                        verts[segs[ck][1]] - verts[segs[ck][0]]))
                    >= min_split_len
                ]
                chosen = rnd.choice(long_c) if long_c else k_new
                spiders[si] = ("edge", chosen, rnd.uniform(0.22, 0.78))
            else:
                spiders[si] = ("vert", ni)
            placed = True
            break

        if not placed:
            spiders[si] = pick_walk_spot()
            rehome(si)

    # ---- Zone 2: vertical pre-tensioned gumfoot breakaway trap lines ----
    # Cast downward from lower-zone tangle spans toward substrate surfaces
    # below; bottom attachment discs carry a low breakaway threshold so they
    # pop and recoil upward when disturbed while the upper frame stays intact.
    if gumfoot_amt > 0.0 and segs:
        n_gum = max(2, int(round(max(8, p.cobweb_initial * 0.5)
                                 * gumfoot_amt)))
        v_arr_tmp = np.asarray(verts, dtype=np.float64)
        z_lo = float(v_arr_tmp[:, 2].min())
        z_hi = float(v_arr_tmp[:, 2].max())
        z_cut = z_lo + 0.70 * max(z_hi - z_lo, 1e-6)
        gum_reach = max(span * 1.4, diag * 0.85)
        gum_min = max(min_len * 0.35, 0.03)
        gum_pin_break = 0.09 * (1.0 - 0.30 * age)

        lower_segs = [
            k for k, (ia, ib) in enumerate(segs)
            if 0.5 * (verts[ia][2] + verts[ib][2]) <= z_cut
            and float(np.linalg.norm(verts[ib] - verts[ia])) >= min_split_len
        ]
        if not lower_segs:
            lower_segs = list(range(len(segs)))

        gum_added = 0
        for _ in range(n_gum * 10):
            if gum_added >= n_gum:
                break
            k = rnd.choice(lower_segs)
            ia, ib = segs[k]
            u = rnd.uniform(0.22, 0.78)
            P = verts[ia] * (1.0 - u) + verts[ib] * u
            # Near-vertical downward ray within +/-14 deg gravity cone
            theta = rnd.uniform(0.0, 0.24)
            phi = rnd.uniform(0.0, 2.0 * math.pi)
            dirv = np.array([
                math.sin(theta) * math.cos(phi),
                math.sin(theta) * math.sin(phi),
                -math.cos(theta),
            ], dtype=np.float64)
            hit = raycast(P + dirv * 1e-4, dirv, gum_reach)
            if hit is None:
                continue
            land = (np.asarray(hit[0], dtype=np.float64)
                    + np.asarray(hit[1], dtype=np.float64) * 2e-3)
            if float(np.linalg.norm(land - P)) < gum_min:
                continue
            nj, _, _ = split_seg(k, u)
            nb = add_vert(land, True, gum_pin_break)
            add_seg(nj, nb, SILK_GUMFOOT)
            gum_added += 1

    # ---- Pass 4a: Force Density Method (FDM) clean static equilibrium ----
    # Steep hierarchical continuous-strand tension: early backbone tangle
    # strands carry ~23x higher force density than late cross-fill (tapering
    # via (1 - u)^2.5) with zero Laplacian smoothing so backbone lines sweep
    # cleanly through junctions without uniform 120-deg Voronoi hexagons.
    q_frame = 5.0 * (1.0 - 0.15 * age)
    q_gum = 1.65 * (1.0 - 0.25 * age)
    q_t_hi = 4.20 * (1.0 - 0.15 * age)
    q_t_lo = 0.18 * (1.0 - 0.20 * age)
    t_ranks = [seg_rank[k] for k, c in enumerate(seg_cls) if c == SILK_TANGLE]
    r_min = min(t_ranks) if t_ranks else 0
    r_span = max((max(t_ranks) - r_min) if t_ranks else 1, 1)
    q_edges = np.empty(len(seg_cls), dtype=np.float64)
    for k, c in enumerate(seg_cls):
        if c == SILK_FRAME:
            q_edges[k] = q_frame
        elif c == SILK_GUMFOOT:
            q_edges[k] = q_gum
        else:
            u_rk = (seg_rank[k] - r_min) / float(r_span)
            q_edges[k] = q_t_lo + (q_t_hi - q_t_lo) * ((1.0 - u_rk) ** 2.5)
    grav_w = 0.012 * (1.0 + 1.5 * age)
    verts_eq, fdm_residual = _solve_fdm(
        verts, segs, pinned, q_edges, gravity_weight=grav_w, nearest=nearest
    )

    # Identify coarse silk-class incidence
    n_coarse = len(verts_eq)
    coarse_has_frame = np.zeros(n_coarse, dtype=np.bool_)
    coarse_has_tangle = np.zeros(n_coarse, dtype=np.bool_)
    coarse_has_gum = np.zeros(n_coarse, dtype=np.bool_)
    for (ia, ib), cls in zip(segs, seg_cls):
        if cls == SILK_FRAME:
            coarse_has_frame[ia] = True
            coarse_has_frame[ib] = True
        elif cls == SILK_TANGLE:
            coarse_has_tangle[ia] = True
            coarse_has_tangle[ib] = True
        elif cls == SILK_GUMFOOT:
            coarse_has_gum[ia] = True
            coarse_has_gum[ib] = True

    # ---- Physical BVH sky-exposure + warped 3D noise helpers ----
    dust_rnd = random.Random(int(p.seed) * 7919 + 137)

    def _vnoise3(pts, s_val):
        ip = np.floor(pts).astype(np.int64)
        fp = pts - ip
        u = fp * fp * fp * (fp * (fp * 6.0 - 15.0) + 10.0)
        ix0, iy0, iz0 = ip[:, 0], ip[:, 1], ip[:, 2]

        def h3(ox, oy, oz):
            h = ((ix0 + ox) * 374761393
                 + (iy0 + oy) * 668265263
                 + (iz0 + oz) * 2147483647
                 + s_val * 1274126177) & 0xFFFFFFFF
            h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
            h = h ^ (h >> 16)
            return h.astype(np.float64) * (1.0 / 4294967295.0)

        c000 = h3(0, 0, 0)
        c100 = h3(1, 0, 0)
        c010 = h3(0, 1, 0)
        c110 = h3(1, 1, 0)
        c001 = h3(0, 0, 1)
        c101 = h3(1, 0, 1)
        c011 = h3(0, 1, 1)
        c111 = h3(1, 1, 1)
        ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
        x00 = c000 + (c100 - c000) * ux
        x10 = c010 + (c110 - c010) * ux
        x01 = c001 + (c101 - c001) * ux
        x11 = c011 + (c111 - c011) * ux
        y0 = x00 + (x10 - x00) * uy
        y1 = x01 + (x11 - x01) * uy
        return y0 + (y1 - y0) * uz

    def _warped_noise3(pts, s_val):
        w = np.stack([
            _vnoise3(pts * 1.4, s_val + 3) - 0.5,
            _vnoise3(pts * 1.4 + np.array([19.1, 7.3, 31.7]), s_val + 11) - 0.5,
            _vnoise3(pts * 1.4 + np.array([5.7, 23.9, 11.3]), s_val + 29) - 0.5,
        ], axis=1)
        Q = pts * 2.2 + 0.70 * w
        return (0.65 * _vnoise3(Q, s_val + 43)
                + 0.35 * _vnoise3(Q * 2.03 + np.array([13.7, 7.1, 19.3]),
                                  s_val + 67))

    up_dirs = []
    for k_ray in range(4):
        phi = k_ray * (0.5 * math.pi) + dust_rnd.uniform(0.0, 0.5 * math.pi)
        theta = dust_rnd.uniform(0.10, 0.60)
        up_dirs.append(np.array([
            math.sin(theta) * math.cos(phi),
            math.sin(theta) * math.sin(phi),
            math.cos(theta),
        ], dtype=np.float64))

    def eval_sky(pt):
        acc = 0.0
        for d_up in up_dirs:
            hit = raycast(pt + d_up * 2e-3, d_up, 0.65)
            if hit is None:
                acc += 1.0
            else:
                hd = float(np.linalg.norm(
                    np.asarray(hit[0], dtype=np.float64) - pt
                ))
                acc += min(hd / 0.65, 1.0)
        return acc * 0.25

    def _coarse_horiz_arr(v_pos):
        h_sum = np.zeros(len(v_pos), dtype=np.float64)
        h_cnt = np.zeros(len(v_pos), dtype=np.int32)
        for ia, ib in segs:
            dv = v_pos[ib] - v_pos[ia]
            ln = float(np.linalg.norm(dv))
            if ln > 1e-9:
                hz = math.sqrt(max(1.0 - (abs(dv[2]) / ln) ** 2, 0.0))
                h_sum[ia] += hz
                h_sum[ib] += hz
                h_cnt[ia] += 1
                h_cnt[ib] += 1
        out_h = np.zeros(len(v_pos), dtype=np.float64)
        nz = h_cnt > 0
        out_h[nz] = h_sum[nz] / h_cnt[nz]
        return out_h

    age_drive = 0.06 + 0.94 * (max(age, 0.0) ** 0.55)
    ambient_floor = 0.28 * age_drive

    # ---- Pass 4b: Coarse dust + aged coherent sheet detachment + weighted FDM drape ----
    # Sag is emergent at the macro scale from dust weight and real anchor
    # detachment on the interconnected skeleton, keeping individual cells taut.
    pinned_active = set(pinned)
    detached_deg1 = []
    if n_coarse > 0 and age > 0.05:
        c_sky0 = np.array([eval_sky(verts_eq[i]) for i in range(n_coarse)],
                          dtype=np.float64)
        c_hz0 = _coarse_horiz_arr(verts_eq)
        c_wn0 = _warped_noise3(verts_eq, int(p.seed) * 31 + 7)
        c_wns0 = np.clip((c_wn0 - 0.36) / 0.36, 0.0, 1.0)
        c_wns0 = c_wns0 * c_wns0 * (3.0 - 2.0 * c_wns0)
        coarse_dust_est = np.zeros(n_coarse, dtype=np.float64)
        for i in range(n_coarse):
            if coarse_has_frame[i] or coarse_has_gum[i]:
                coarse_dust_est[i] = 0.06 * age_drive
            else:
                stl = (0.12 + 0.88 * float(c_sky0[i])) * (0.18 + 0.82 * float(c_hz0[i]))
                ptc = 0.28 + 0.72 * float(c_wns0[i])
                coarse_dust_est[i] = min(0.95, (0.28 + 0.72 * stl * ptc) * age_drive)

        q_drape = q_edges.copy()
        if age >= 0.30:
            # Build coarse adjacency for component-anchoring safety checks
            c_adj = [[] for _ in range(n_coarse)]
            for k_e, (ia, ib) in enumerate(segs):
                c_adj[ia].append((ib, k_e))
                c_adj[ib].append((ia, k_e))

            sec_pins = [
                i for i in pinned
                if pin_break_coarse[i] > 0.0
                and not coarse_has_frame[i]
                and not coarse_has_gum[i]
                and coarse_has_tangle[i]
            ]
            if sec_pins:
                z_lo_d = float(verts_eq[:, 2].min())
                z_sp_d = max(float(verts_eq[:, 2].max()) - z_lo_d, 1e-6)
                z_cut_d = z_lo_d + 0.72 * z_sp_d
                zone_cands = [i for i in sec_pins if verts_eq[i, 2] <= z_cut_d]
                if not zone_cands:
                    zone_cands = list(sec_pins)
                n_zones = 2 if (age >= 0.55 and len(zone_cands) >= 6) else 1
                zone_seeds = [verts_eq[dust_rnd.choice(zone_cands)]
                              for _ in range(n_zones)]

                def _zone_dist(vi):
                    pt = verts_eq[vi]
                    return min(float(np.linalg.norm(pt - zs))
                               for zs in zone_seeds)

                sec_pins.sort(key=_zone_dist)
                n_detach = max(
                    1,
                    int(round(len(sec_pins)
                              * dust_rnd.uniform(0.18, 0.32) * age)),
                )

                def _remains_anchored(start_v, active_set, disabled_edges):
                    if start_v in active_set:
                        return True
                    vis = {start_v}
                    stack = [start_v]
                    while stack:
                        cur = stack.pop()
                        for nb_v, ke in c_adj[cur]:
                            if ke in disabled_edges or nb_v in vis:
                                continue
                            if nb_v in active_set:
                                return True
                            vis.add(nb_v)
                            stack.append(nb_v)
                    return False

                disabled_e = set()
                detached_cnt = 0
                for vp in sec_pins:
                    if detached_cnt >= n_detach:
                        break
                    if vp not in pinned_active:
                        continue
                    inc = [(nb_v, ke) for nb_v, ke in c_adj[vp]
                           if ke not in disabled_e]
                    if not inc:
                        continue
                    pinned_active.remove(vp)
                    local_dis = set(disabled_e)
                    is_deg1 = (len(inc) == 1)
                    if is_deg1:
                        local_dis.add(inc[0][1])
                    safe = all(
                        _remains_anchored(nb_v, pinned_active, local_dis)
                        for nb_v, _ in inc
                    )
                    if not safe:
                        pinned_active.add(vp)
                        continue
                    pin_break_coarse[vp] = 0.0
                    detached_cnt += 1
                    if is_deg1:
                        nb_v, ke = inc[0]
                        orig_l = float(np.linalg.norm(
                            verts_eq[vp] - verts_eq[nb_v]
                        ))
                        q_drape[ke] = 0.0
                        disabled_e.add(ke)
                        detached_deg1.append((vp, nb_v, orig_l))

        # Weighted FDM gravity-drape relaxation: dust-heavy interior zones
        # pull the entire interconnected net downward into a unified hammock.
        vw = np.ones(n_coarse, dtype=np.float64)
        for i in range(n_coarse):
            if not coarse_has_frame[i] and not coarse_has_gum[i]:
                vw[i] = 1.0 + 3.5 * float(coarse_dust_est[i]) * age
        drape_grav = 0.030 * (0.4 + 2.2 * age)
        verts_eq, _ = _solve_fdm(
            verts_eq, segs, pinned_active, q_drape,
            gravity_weight=drape_grav, nearest=nearest, vertex_weights=vw,
        )

        # Position naturally detached deg-1 anchors hanging cleanly below
        # their slumped sheet-edge junction as short severed anchor wisps.
        for vp, nb_v, orig_l in detached_deg1:
            w_len = min(0.14, max(0.04, 0.45 * orig_l))
            dx = dust_rnd.uniform(-0.14, 0.14) * w_len
            dy = dust_rnd.uniform(-0.14, 0.14) * w_len
            co = verts_eq[nb_v] + np.array([dx, dy, -w_len], dtype=np.float64)
            if nearest is not None:
                hit = nearest(co)
                if hit is not None:
                    surf, nrm, dist = hit
                    if _buried(co, surf, nrm, dist, 2e-3):
                        co = surf + nrm * 2e-3
            verts_eq[vp] = co

    detached_deg1_set = {vp for vp, _, _ in detached_deg1}

    # ---- Pass 6: Minimal physical subdivision + mechanical attributes ----
    # Short spans (< 0.12 m) stay completely taut and straight (droop = 0.0);
    # only long unbraced spans carry a subtle self-weight bow. Macro sag comes
    # emergently from Pass 4b weighted FDM + live XPBD gravity.
    mat_table = (
        # SILK_FRAME (major ampullate dragline: airy hairline anchor)
        (0.000008 * (1.0 + 0.45 * age), 1.45 * (1.0 - 0.20 * age),
         0.14, 0.55, 0.08, 0.50 + 0.04 * age),
        # SILK_TANGLE (viscid/capture fill: ~15x softer than frame,
        # hyper-extensible, high viscoelastic hysteresis, ultra-fine gossamer)
        (0.000120 * (1.0 + 0.55 * age), 2.15 * (1.0 - 0.20 * age),
         0.07, 0.72, 0.85, 0.32 + 0.08 * age),
        # SILK_GUMFOOT (pre-tensioned trap line: taut, moderate compliance)
        (0.000035 * (1.0 + 0.40 * age), 0.90,
         0.10, 0.62, 0.04, 0.62 + 0.05 * age),
    )

    coarse_rad = np.full(n_coarse, 0.32, dtype=np.float32)
    for (ia, ib), cls in zip(segs, seg_cls):
        r = mat_table[cls][5]
        if r > coarse_rad[ia]:
            coarse_rad[ia] = r
        if r > coarse_rad[ib]:
            coarse_rad[ib] = r
    for i in range(n_coarse):
        if i not in pinned_active and deg[i] >= 3:
            coarse_rad[i] *= 1.04

    out_verts = [verts_eq[i].copy() for i in range(n_coarse)]
    out_pin = [i in pinned_active for i in range(n_coarse)]
    out_pin_break = list(pin_break_coarse)
    out_rad = list(coarse_rad)
    drag_age = 1.0 + 0.35 * age
    out_drag = [float(drag_age / max(r, 0.25)) for r in coarse_rad]

    v_cls = [-1] * n_coarse
    v_belly = [0.0] * n_coarse
    v_span_id = [-1] * n_coarse
    v_horiz = list(_coarse_horiz_arr(verts_eq))

    out_edges = []
    out_cls = []
    out_comp = []
    out_tear = []
    out_yield = []
    out_hyst = []
    seen_edges = set()

    def push_edge(u, v, cls):
        if u == v:
            return
        key = (u, v) if u < v else (v, u)
        if key in seen_edges:
            return
        seen_edges.add(key)
        comp, tscale, ystr, hyst, _, _ = mat_table[cls]
        out_edges.append((u, v))
        out_cls.append(cls)
        out_comp.append(comp)
        out_tear.append(tscale)
        out_yield.append(ystr)
        out_hyst.append(hyst)

    segn_max = max(p.cobweb_detail, 1) + 1
    min_sub_len = max(p.cobweb_jump * 0.055, 0.022)
    all_sub_spans = []
    tangle_rim_cands = []
    for span_idx, ((ia, ib), cls) in enumerate(zip(segs, seg_cls)):
        a, b = verts_eq[ia], verts_eq[ib]
        dvec = b - a
        length = float(np.linalg.norm(dvec))
        if length < 1e-9:
            continue
        segn = max(1, min(segn_max, int(length / min_sub_len)))
        if cls == SILK_TANGLE and length >= 0.12:
            segn = max(4, min(segn_max, int(length / min_sub_len)))
        vz = abs(dvec[2]) / length
        horiz = math.sqrt(max(1.0 - vz * vz, 0.0))
        sag_mult = mat_table[cls][4]
        rad_c = mat_table[cls][5]
        # Zero per-edge procedural sag on short spans (< 0.12 m); only subtle
        # self-weight bow on long unbraced spans
        if length < 0.12 or ia in detached_deg1_set or ib in detached_deg1_set:
            droop = 0.0
        else:
            droop = ((length - 0.12) * p.cobweb_sag * sag_mult * horiz
                     * (0.18 + 0.35 * age) * rnd.uniform(0.60, 1.10))

        prev = ia
        sub_ids = []
        for s in range(1, segn):
            t = s / segn
            belly = 4.0 * t * (1.0 - t)
            co = a + dvec * t
            co[2] -= belly * droop
            if p.jitter > 0.0 and length >= 0.12:
                co += (np.array([rnd.uniform(-1.0, 1.0) for _ in range(3)])
                       * p.jitter * 0.004 * length * (0.35 + 0.65 * sag_mult))
            vi = len(out_verts)
            out_verts.append(co)
            out_pin.append(False)
            out_pin_break.append(0.0)
            out_rad.append(rad_c)
            out_drag.append(float(drag_age / max(rad_c, 0.25)))
            v_cls.append(cls)
            v_belly.append(belly)
            v_span_id.append(span_idx)
            v_horiz.append(horiz)
            sub_ids.append(vi)
            push_edge(prev, vi, cls)
            prev = vi
        push_edge(prev, ib, cls)
        if sub_ids:
            all_sub_spans.append((ia, ib, sub_ids))
        if (cls == SILK_TANGLE and length >= 0.12 and len(sub_ids) >= 2
                and ia not in detached_deg1_set
                and ib not in detached_deg1_set):
            tangle_rim_cands.append((ia, ib, length, horiz, sub_ids))

    verts_arr = np.asarray(out_verts, dtype=np.float64)
    n_out = len(verts_arr)
    out_dust = np.zeros(n_out, dtype=np.float32)
    out_slack = [0.0] * n_out
    attach_cnt = {}

    if n_out > 0:
        # Evaluate physical sky_open on coarse junctions + every 2nd interior
        # vertex and interpolate along each span
        sky_open = np.ones(n_out, dtype=np.float64)
        for i in range(n_coarse):
            sky_open[i] = eval_sky(verts_arr[i])
        for ia, ib, sub_ids in all_sub_spans:
            k_len = len(sub_ids)
            chain_pts = [ia] + sub_ids + [ib]
            sampled = {0: sky_open[ia], k_len + 1: sky_open[ib]}
            for idx_p in range(1, k_len + 1, 2):
                vi = chain_pts[idx_p]
                s_val = eval_sky(verts_arr[vi])
                sky_open[vi] = s_val
                sampled[idx_p] = s_val
            s_keys = sorted(sampled.keys())
            for ka, kb in zip(s_keys[:-1], s_keys[1:]):
                if kb - ka <= 1:
                    continue
                va, vb = sampled[ka], sampled[kb]
                for idx_p in range(ka + 1, kb):
                    frac = (idx_p - ka) / float(kb - ka)
                    sky_open[chain_pts[idx_p]] = va + (vb - va) * frac

        wn = _warped_noise3(verts_arr, int(p.seed) * 31 + 7)
        wn_s = np.clip((wn - 0.36) / 0.36, 0.0, 1.0)
        wn_s = wn_s * wn_s * (3.0 - 2.0 * wn_s)

        for i in range(n_out):
            sk = float(sky_open[i])
            hz = float(v_horiz[i])
            settle = (0.12 + 0.88 * sk) * (0.18 + 0.82 * hz)
            ns_v = float(wn_s[i])
            patch = 0.28 + 0.72 * ns_v
            jitter_d = dust_rnd.uniform(0.94, 1.06)

            if i < n_coarse:
                if i in detached_deg1_set:
                    val = min(0.95, (0.68 + 0.26 * sk) * age_drive * jitter_d)
                elif i in pinned_active:
                    raw = (0.01 + 0.08 * settle * patch) * age_drive
                    val = min(raw * jitter_d, 0.14)
                elif coarse_has_frame[i]:
                    knot_b = 1.12 if deg[i] >= 3 else 1.0
                    raw = (0.01 + 0.13 * settle * patch) * knot_b * age_drive
                    val = min(raw * jitter_d, 0.16)
                elif deg[i] >= 3:
                    raw = (0.28 + 0.68 * settle * patch) * age_drive
                    val = min(raw * jitter_d, 0.94)
                else:
                    raw = (0.26 + 0.58 * settle * patch) * age_drive
                    val = min(raw * jitter_d, 0.88)
            else:
                cls = v_cls[i]
                belly = float(v_belly[i])
                if cls == SILK_TANGLE:
                    belly_pk = belly * math.sqrt(max(belly, 0.0))
                    raw = ((0.28 + 0.80 * settle * (0.35 + 0.65 * belly)
                            * patch + 0.16 * belly_pk * settle * ns_v * age)
                           * age_drive)
                    val = min(max(raw * jitter_d, ambient_floor * 0.92), 0.96)
                    if not out_pin[i]:
                        out_slack[i] = float(
                            min(1.0, max(0.0,
                                         (0.28 + 0.45 * belly)
                                         * (0.35 + 0.65 * age)))
                        )
                elif cls == SILK_FRAME:
                    raw = ((0.01 + 0.14 * settle * (0.40 + 0.60 * belly)
                            * patch) * age_drive)
                    val = min(raw * jitter_d, 0.16)
                else:  # SILK_GUMFOOT
                    raw = (0.015 + 0.16 * settle * patch) * age_drive
                    val = min(raw * jitter_d, 0.18)
            out_dust[i] = float(max(0.0, val))

        # ---- Pass 5: Localized 3-wave dense taut corner sheet-lacework ----
        # Picks 2-3 localized dense pocket/hammock focus zones and builds a
        # 3-wave interconnected polygonal membrane (5a -> 5b -> 5c) inside
        # corners and draped hammocks while leaving open space airy. Every
        # short cell (< 0.12 m) stays strictly taut and straight (droop = 0.0).
        lace_interior_ids = []
        lace_pool = []
        focus_centers = []
        if n_out > n_coarse:
            n_lace = max(
                240, int(min(p.cobweb_steps, 600) * (1.10 + 0.85 * age))
            )
            lace_pool = [
                i for i in range(n_coarse, len(v_cls))
                if v_cls[i] in (SILK_TANGLE, SILK_FRAME) and not out_pin[i]
            ]
            lace_pool.extend(
                i for i in range(n_coarse)
                if i not in pinned_active
                and i not in detached_deg1_set
                and coarse_has_tangle[i]
                and deg[i] <= 3
            )
            if len(lace_pool) >= 4:
                l_cell = 0.22
                inv_lc = 1.0 / l_cell
                l_hash = {}
                for u in lace_pool:
                    key = (
                        int(math.floor(verts_arr[u, 0] * inv_lc)),
                        int(math.floor(verts_arr[u, 1] * inv_lc)),
                        int(math.floor(verts_arr[u, 2] * inv_lc)),
                    )
                    bkt = l_hash.get(key)
                    if bkt is None:
                        l_hash[key] = [u]
                    else:
                        bkt.append(u)

                z_lo_l = float(verts_arr[:, 2].min())
                z_sp_l = max(float(verts_arr[:, 2].max()) - z_lo_l, 1e-6)

                # Select 2-3 localized dense pocket/hammock focus zones
                n_focus = 3 if len(lace_pool) >= 40 else 2
                focus_scored = []
                for u in lace_pool:
                    key = (
                        int(math.floor(verts_arr[u, 0] * inv_lc)),
                        int(math.floor(verts_arr[u, 1] * inv_lc)),
                        int(math.floor(verts_arr[u, 2] * inv_lc)),
                    )
                    dc = min(float(len(l_hash[key])), 14.0)
                    sh = 1.0 + 0.80 * (1.0 - float(sky_open[u]))
                    lw = 1.0 + 0.90 * (
                        1.0 - (float(verts_arr[u, 2]) - z_lo_l) / z_sp_l
                    )
                    focus_scored.append((dc * max(sh, lw), u))
                focus_scored.sort(key=lambda x: x[0], reverse=True)
                focus_centers = []
                min_fsep = max(0.24 * diag, 0.25)
                for _sc, u_f in focus_scored:
                    pt_f = verts_arr[u_f]
                    if all(float(np.linalg.norm(pt_f - fc)) >= min_fsep
                           for fc in focus_centers):
                        focus_centers.append(pt_f)
                        if len(focus_centers) >= n_focus:
                            break
                if not focus_centers:
                    focus_centers.append(verts_arr[focus_scored[0][1]])
                zone_r = max(0.22 * diag, 0.28)
                inv_zr2 = 1.0 / (zone_r * zone_r)

                focus_weights = []
                drape_weights = []
                for u in lace_pool:
                    pt_u = verts_arr[u]
                    key = (
                        int(math.floor(pt_u[0] * inv_lc)),
                        int(math.floor(pt_u[1] * inv_lc)),
                        int(math.floor(pt_u[2] * inv_lc)),
                    )
                    dens_c = min(float(len(l_hash[key])), 14.0)
                    shelt = 1.0 + 0.70 * (1.0 - float(sky_open[u]))
                    low_w = 1.0 + 0.85 * (
                        1.0 - (float(pt_u[2]) - z_lo_l) / z_sp_l
                    )
                    d2_min = min(
                        float(np.sum((pt_u - fc) ** 2))
                        for fc in focus_centers
                    )
                    z_prox = math.exp(-d2_min * inv_zr2)
                    focus_weights.append(
                        dens_c * (0.20 + 3.40 * z_prox) * shelt
                    )
                    drape_weights.append(
                        dens_c * (0.30 + 2.20 * z_prox) * low_w
                    )
                fw_cum = np.cumsum(np.asarray(focus_weights, dtype=np.float64))
                dw_cum = np.cumsum(np.asarray(drape_weights, dtype=np.float64))
                acc_fw = float(fw_cum[-1]) if len(fw_cum) else 1.0
                acc_dw = float(dw_cum[-1]) if len(dw_cum) else 1.0

                lace_verts = []
                lace_sky = []
                lace_horiz = []
                lace_belly = []
                lace_5a_meta = []  # (vi, u_parent, v_parent, co)
                n_5a = int(round(n_lace * 0.40))
                added_5a = 0

                # (5a) Primary taut cross-threads (0.03..0.22 m, rad 0.13..0.21,
                # 1-2 segments, droop = 0.0 below 0.12 m, zero lat_bow)
                for _ in range(n_5a * 10):
                    if added_5a >= n_5a:
                        break
                    if dust_rnd.random() < 0.75:
                        idx_u = int(np.searchsorted(
                            fw_cum, dust_rnd.random() * acc_fw
                        ))
                    else:
                        idx_u = int(np.searchsorted(
                            dw_cum, dust_rnd.random() * acc_dw
                        ))
                    if idx_u >= len(lace_pool):
                        idx_u = len(lace_pool) - 1
                    u_att = lace_pool[idx_u]
                    if attach_cnt.get(u_att, 0) >= 3:
                        continue
                    pa = verts_arr[u_att]
                    su = v_span_id[u_att] if u_att < len(v_span_id) else -1
                    cx = int(math.floor(pa[0] * inv_lc))
                    cy = int(math.floor(pa[1] * inv_lc))
                    cz = int(math.floor(pa[2] * inv_lc))
                    cands = []
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            for dz in (-1, 0, 1):
                                bkt = l_hash.get((cx + dx, cy + dy, cz + dz))
                                if not bkt:
                                    continue
                                for vc in bkt:
                                    if vc == u_att or attach_cnt.get(vc, 0) >= 3:
                                        continue
                                    sv = (v_span_id[vc]
                                          if vc < len(v_span_id) else -2)
                                    if su >= 0 and sv == su:
                                        continue
                                    ek = (u_att, vc) if u_att < vc else (vc, u_att)
                                    if ek in seen_edges:
                                        continue
                                    diff = verts_arr[vc] - pa
                                    d2 = float(diff[0] * diff[0]
                                               + diff[1] * diff[1]
                                               + diff[2] * diff[2])
                                    if 0.03 * 0.03 <= d2 <= 0.22 * 0.22:
                                        cands.append((d2, vc))
                    if not cands:
                        continue
                    cands.sort(key=lambda x: x[0])
                    pick_k = dust_rnd.randrange(min(len(cands), 5))
                    v_att = cands[pick_k][1]
                    pb = verts_arr[v_att]
                    fvec = pb - pa
                    flen = float(np.linalg.norm(fvec))
                    if flen < 0.03:
                        continue
                    vz = abs(fvec[2]) / flen
                    horiz = math.sqrt(max(1.0 - vz * vz, 0.0))
                    l_rad = dust_rnd.uniform(0.13, 0.21)
                    l_drag = float(drag_age / max(l_rad, 0.25))

                    attach_cnt[u_att] = attach_cnt.get(u_att, 0) + 1
                    attach_cnt[v_att] = attach_cnt.get(v_att, 0) + 1

                    if flen >= 0.050:
                        droop_l = (0.0 if flen < 0.12
                                   else min(0.012 * flen,
                                            (flen - 0.12) * 0.04 * horiz))
                        co = 0.5 * (pa + pb)
                        co[2] -= droop_l
                        if nearest is not None:
                            hit = nearest(co)
                            if hit is not None:
                                surf, nrm, dist = hit
                                if _buried(co, surf, nrm, dist, 2e-3):
                                    co = surf + nrm * 2e-3
                        sk_m = 0.5 * (float(sky_open[u_att])
                                      + float(sky_open[v_att]))
                        vi = n_out + len(lace_verts)
                        lace_verts.append(co)
                        lace_sky.append(sk_m)
                        lace_horiz.append(horiz)
                        lace_belly.append(0.85)
                        lace_interior_ids.append(vi)
                        lace_5a_meta.append((vi, u_att, v_att, co))
                        out_pin.append(False)
                        out_pin_break.append(0.0)
                        out_rad.append(l_rad)
                        out_drag.append(l_drag)
                        out_slack.append(
                            float(min(1.0, (0.30 + 0.35 * age)
                                      * (0.45 + 0.55 * age)))
                        )
                        push_edge(u_att, vi, SILK_TANGLE)
                        push_edge(vi, v_att, SILK_TANGLE)
                    else:
                        push_edge(u_att, v_att, SILK_TANGLE)
                    added_5a += 1

                if lace_verts:
                    lv_arr = np.asarray(lace_verts, dtype=np.float64)
                    wn_l = _warped_noise3(lv_arr, int(p.seed) * 31 + 7)
                    wn_ls = np.clip((wn_l - 0.36) / 0.36, 0.0, 1.0)
                    wn_ls = wn_ls * wn_ls * (3.0 - 2.0 * wn_ls)
                    lace_dust = np.zeros(len(lace_verts), dtype=np.float32)
                    for li in range(len(lace_verts)):
                        sk = float(lace_sky[li])
                        hz = float(lace_horiz[li])
                        settle = (0.12 + 0.88 * sk) * (0.18 + 0.82 * hz)
                        ns_v = float(wn_ls[li])
                        patch = 0.28 + 0.72 * ns_v
                        b_k = float(lace_belly[li])
                        jitter_d = dust_rnd.uniform(0.94, 1.06)
                        raw = ((0.27 + 0.84 * settle * (0.40 + 0.60 * b_k)
                                * patch + 0.14 * settle * ns_v * age)
                               * age_drive)
                        lace_dust[li] = float(
                            min(max(raw * jitter_d, ambient_floor * 0.88), 0.96)
                        )
                    verts_arr = np.concatenate([verts_arr, lv_arr], axis=0)
                    out_dust = np.concatenate([out_dust, lace_dust], axis=0)
                    n_out = len(verts_arr)

                # (5b) Secondary taut micro-weft (0.02..0.10 m, rad 0.11..0.18,
                # droop = 0.0): connects 5a midpoints to nearby 5a midpoints
                # and spawns straight collinear midpoints for Pass 5c nesting.
                n_5b = int(round(n_lace * 0.25))
                lace_5b_meta = []
                b_verts = []
                b_dust = []
                if n_5b > 0 and len(lace_5a_meta) >= 4:
                    w_cell = 0.105
                    inv_wc = 1.0 / w_cell
                    w_hash = {}
                    for vi_m, ua, vb, co_m in lace_5a_meta:
                        wk = (
                            int(math.floor(co_m[0] * inv_wc)),
                            int(math.floor(co_m[1] * inv_wc)),
                            int(math.floor(co_m[2] * inv_wc)),
                        )
                        wb = w_hash.get(wk)
                        if wb is None:
                            w_hash[wk] = [(vi_m, ua, vb)]
                        else:
                            wb.append((vi_m, ua, vb))
                    weft_added = 0
                    mid_order = list(lace_5a_meta)
                    dust_rnd.shuffle(mid_order)
                    for vi_m, ua, vb, co_m in mid_order:
                        if weft_added >= n_5b:
                            break
                        if attach_cnt.get(vi_m, 0) >= 3:
                            continue
                        cx = int(math.floor(co_m[0] * inv_wc))
                        cy = int(math.floor(co_m[1] * inv_wc))
                        cz = int(math.floor(co_m[2] * inv_wc))
                        wcands = []
                        for dx in (-1, 0, 1):
                            for dy in (-1, 0, 1):
                                for dz in (-1, 0, 1):
                                    wb = w_hash.get((cx + dx, cy + dy, cz + dz))
                                    if not wb:
                                        continue
                                    for vj_m, uc, vd in wb:
                                        if (vj_m == vi_m
                                                or attach_cnt.get(vj_m, 0) >= 3):
                                            continue
                                        if (ua in (uc, vd) or vb in (uc, vd)):
                                            continue
                                        ek = ((vi_m, vj_m) if vi_m < vj_m
                                              else (vj_m, vi_m))
                                        if ek in seen_edges:
                                            continue
                                        diff = verts_arr[vj_m] - co_m
                                        d2 = float(diff[0] * diff[0]
                                                   + diff[1] * diff[1]
                                                   + diff[2] * diff[2])
                                        if 0.02 * 0.02 <= d2 <= 0.10 * 0.10:
                                            wcands.append((d2, vj_m))
                        if not wcands:
                            continue
                        wcands.sort(key=lambda x: x[0])
                        d2_p, vj_pick = wcands[dust_rnd.randrange(
                            min(len(wcands), 3)
                        )]
                        attach_cnt[vi_m] = attach_cnt.get(vi_m, 0) + 1
                        attach_cnt[vj_pick] = attach_cnt.get(vj_pick, 0) + 1
                        if d2_p >= 0.042 * 0.042:
                            # Straight collinear midpoint (droop=0.0) so Pass
                            # 5c can weave ultra-fine nested cells
                            co_b = 0.5 * (co_m + verts_arr[vj_pick])
                            vi_b = n_out + len(b_verts)
                            b_rad = dust_rnd.uniform(0.09, 0.16)
                            b_drag = float(drag_age / max(b_rad, 0.25))
                            d_inh = (0.5 * (float(out_dust[vi_m])
                                            + float(out_dust[vj_pick]))
                                     * dust_rnd.uniform(0.95, 1.05))
                            b_verts.append(co_b)
                            b_dust.append(float(min(0.96, max(0.0, d_inh))))
                            lace_interior_ids.append(vi_b)
                            lace_5b_meta.append((vi_b, vi_m, vj_pick, co_b))
                            out_pin.append(False)
                            out_pin_break.append(0.0)
                            out_rad.append(b_rad)
                            out_drag.append(b_drag)
                            out_slack.append(
                                float(min(1.0, (0.28 + 0.32 * age)
                                          * (0.45 + 0.55 * age)))
                            )
                            push_edge(vi_m, vi_b, SILK_TANGLE)
                            push_edge(vi_b, vj_pick, SILK_TANGLE)
                        else:
                            push_edge(vi_m, vj_pick, SILK_TANGLE)
                        weft_added += 1

                    if b_verts:
                        verts_arr = np.concatenate(
                            [verts_arr, np.asarray(b_verts, dtype=np.float64)],
                            axis=0,
                        )
                        out_dust = np.concatenate(
                            [out_dust, np.asarray(b_dust, dtype=np.float32)],
                            axis=0,
                        )
                        n_out = len(verts_arr)

                # (5c) Ultra-fine nested micro-weft (~40% of n_lace): connects
                # nearby 5a/5b lace vertices within 0.012..0.055 m using
                # strictly 1 straight taut segment (droop=0.0, rad 0.09..0.15).
                n_5c = int(round(n_lace * 0.40))
                all_5ab = lace_5a_meta + lace_5b_meta
                if n_5c > 0 and len(all_5ab) >= 4:
                    c_cell = 0.058
                    inv_cc = 1.0 / c_cell
                    c_hash = {}
                    for vi_c, ua, vb, co_c in all_5ab:
                        ck = (
                            int(math.floor(co_c[0] * inv_cc)),
                            int(math.floor(co_c[1] * inv_cc)),
                            int(math.floor(co_c[2] * inv_cc)),
                        )
                        cb = c_hash.get(ck)
                        if cb is None:
                            c_hash[ck] = [(vi_c, ua, vb)]
                        else:
                            cb.append((vi_c, ua, vb))
                    c_added = 0
                    c_order = list(all_5ab)
                    dust_rnd.shuffle(c_order)
                    for _pass_c in range(2):
                        if c_added >= n_5c:
                            break
                        for vi_c, ua, vb, co_c in c_order:
                            if c_added >= n_5c:
                                break
                            if attach_cnt.get(vi_c, 0) >= 4:
                                continue
                            cx = int(math.floor(co_c[0] * inv_cc))
                            cy = int(math.floor(co_c[1] * inv_cc))
                            cz = int(math.floor(co_c[2] * inv_cc))
                            ccands = []
                            for dx in (-1, 0, 1):
                                for dy in (-1, 0, 1):
                                    for dz in (-1, 0, 1):
                                        cb = c_hash.get(
                                            (cx + dx, cy + dy, cz + dz)
                                        )
                                        if not cb:
                                            continue
                                        for vj_c, uc, vd in cb:
                                            if (vj_c == vi_c
                                                    or attach_cnt.get(vj_c, 0) >= 4):
                                                continue
                                            if (vj_c in (ua, vb)
                                                    or vi_c in (uc, vd)):
                                                continue
                                            ek = ((vi_c, vj_c) if vi_c < vj_c
                                                  else (vj_c, vi_c))
                                            if ek in seen_edges:
                                                continue
                                            diff = verts_arr[vj_c] - co_c
                                            d2 = float(diff[0] * diff[0]
                                                       + diff[1] * diff[1]
                                                       + diff[2] * diff[2])
                                            if 0.012 * 0.012 <= d2 <= 0.055 * 0.055:
                                                ccands.append((d2, vj_c))
                            if not ccands:
                                continue
                            ccands.sort(key=lambda x: x[0])
                            vj_pick = ccands[dust_rnd.randrange(
                                min(len(ccands), 3)
                            )][1]
                            attach_cnt[vi_c] = attach_cnt.get(vi_c, 0) + 1
                            attach_cnt[vj_pick] = attach_cnt.get(vj_pick, 0) + 1
                            push_edge(vi_c, vj_pick, SILK_TANGLE)
                            c_added += 1

        # ---- Integrated coalesced hammock rim cables (aged webs only) ----
        # Along the top 4-8 longest, lowest-hanging detached/lower hammock
        # border spans, reinforce the rim with 2-3 tightly bundled tensioned
        # companion silk strands (1.2-3.5 mm offset) that branch directly into
        # nearby existing lacework vertices at their ends (zero loose hair loops).
        if age >= 0.30 and tangle_rim_cands:
            z_lo_r = float(verts_arr[:, 2].min())
            z_sp_r = max(float(verts_arr[:, 2].max()) - z_lo_r, 1e-6)
            det_pts = [verts_arr[vp] for vp in detached_deg1_set]
            rim_scored = []
            for sp_r in tangle_rim_cands:
                ia, ib, s_len, s_horiz, sub_ids = sp_r
                if s_horiz < 0.25:
                    continue
                mid_v = sub_ids[len(sub_ids) // 2]
                p_mid = verts_arr[mid_v]
                low_fac = 1.0 - (float(p_mid[2]) - z_lo_r) / z_sp_r
                d_mid = float(out_dust[mid_v])
                det_bonus = 1.0
                if det_pts:
                    d_det = min(float(np.linalg.norm(p_mid - dp))
                                for dp in det_pts)
                    det_bonus = 1.0 + 0.65 * math.exp(-(d_det / 0.35) ** 2)
                score = (s_len * (0.40 + 0.60 * low_fac)
                         * (0.45 + 0.55 * d_mid) * det_bonus)
                rim_scored.append((score, sp_r))
            rim_scored.sort(key=lambda x: x[0], reverse=True)
            n_rim = min(8, max(4, int(round(4 + 4 * age))))
            chosen_rims = [x[1] for x in rim_scored[:n_rim]]

            branch_pool = lace_interior_ids + [
                u for u in lace_pool if not out_pin[u]
            ]
            bp_arr = (verts_arr[branch_pool] if branch_pool
                      else np.zeros((0, 3), dtype=np.float64))

            rim_verts = []
            rim_dust = []
            for ia, ib, s_len, s_horiz, sub_ids in chosen_rims:
                mid_v = sub_ids[len(sub_ids) // 2]
                sk_m = (float(sky_open[mid_v])
                        if mid_v < len(sky_open) else 0.7)
                exp_rim = (0.35 + 0.65 * sk_m) * (0.35 + 0.65 * s_horiz)
                for vi in sub_ids:
                    b_vi = float(v_belly[vi])
                    d_t = min(0.94, (0.72 + 0.22 * b_vi) * exp_rim)
                    out_dust[vi] = float(max(out_dust[vi], d_t))

                chain_pts = ([verts_arr[ia]]
                             + [verts_arr[vi] for vi in sub_ids]
                             + [verts_arr[ib]])
                n_pts_c = len(chain_pts)
                chord = chain_pts[-1] - chain_pts[0]
                clen = float(np.linalg.norm(chord))
                if clen < 0.12:
                    continue
                tang = chord / clen
                ref_u = (np.array([0.0, 0.0, 1.0], dtype=np.float64)
                         if abs(tang[2]) < 0.90
                         else np.array([1.0, 0.0, 0.0], dtype=np.float64))
                side_u = np.cross(tang, ref_u)
                side_u = side_u / max(float(np.linalg.norm(side_u)), 1e-9)
                side_v = np.cross(tang, side_u)

                # Find nearby lacework vertices around ia and ib to branch into
                near_a = []
                near_b = []
                if len(branch_pool):
                    da = np.linalg.norm(bp_arr - chain_pts[0], axis=1)
                    db = np.linalg.norm(bp_arr - chain_pts[-1], axis=1)
                    na_idx = np.flatnonzero((da >= 0.018) & (da <= 0.10))
                    nb_idx = np.flatnonzero((db >= 0.018) & (db <= 0.10))
                    near_a = [branch_pool[int(k)] for k in na_idx
                              if branch_pool[int(k)] not in sub_ids
                              and attach_cnt.get(branch_pool[int(k)], 0) < 4]
                    near_b = [branch_pool[int(k)] for k in nb_idx
                              if branch_pool[int(k)] not in sub_ids
                              and attach_cnt.get(branch_pool[int(k)], 0) < 4]

                n_comp = dust_rnd.randint(2, 3)
                for c_k in range(n_comp):
                    u_start = (dust_rnd.choice(near_a) if near_a
                               else sub_ids[0])
                    v_end = (dust_rnd.choice(near_b) if near_b
                             else sub_ids[-1])
                    if (u_start == v_end
                            or float(np.linalg.norm(
                                verts_arr[v_end] - verts_arr[u_start]
                            )) < 0.12):
                        u_start, v_end = ia, ib
                    phi0 = (c_k * 2.0 * math.pi / n_comp
                            + dust_rnd.uniform(-0.30, 0.30))
                    r_bundle = dust_rnd.uniform(0.0012, 0.0035)
                    c_rad = dust_rnd.uniform(0.22, 0.32)
                    c_drag = float(drag_age / max(c_rad, 0.25))
                    off_vec = (math.cos(phi0) * side_u
                               + math.sin(phi0) * side_v) * r_bundle

                    attach_cnt[u_start] = attach_cnt.get(u_start, 0) + 1
                    attach_cnt[v_end] = attach_cnt.get(v_end, 0) + 1
                    pa_s = verts_arr[u_start]
                    pb_s = verts_arr[v_end]
                    n_rseg = max(3, n_pts_c - 1)
                    prev = u_start
                    for s in range(1, n_rseg):
                        t = s / float(n_rseg)
                        belly = 4.0 * t * (1.0 - t)
                        ft = t * (n_pts_c - 1)
                        k0 = min(int(ft), n_pts_c - 2)
                        al = ft - k0
                        core_p = (chain_pts[k0] * (1.0 - al)
                                  + chain_pts[k0 + 1] * al + off_vec)
                        # Blend smoothly from lace branch endpoints into tight
                        # tensioned hammock border core (zero extra sag loops)
                        end_p = pa_s * (1.0 - t) + pb_s * t
                        w_core = belly ** 0.75
                        co = end_p * (1.0 - w_core) + core_p * w_core
                        if nearest is not None:
                            hit = nearest(co)
                            if hit is not None:
                                surf, nrm, dist = hit
                                if _buried(co, surf, nrm, dist, 2e-3):
                                    co = surf + nrm * 2e-3
                        vi = n_out + len(rim_verts)
                        rim_verts.append(co)
                        d_rim = min(
                            0.94,
                            max(ambient_floor * 0.95,
                                (0.72 + 0.22 * belly) * exp_rim
                                * dust_rnd.uniform(0.95, 1.05)),
                        )
                        rim_dust.append(float(d_rim))
                        out_pin.append(False)
                        out_pin_break.append(0.0)
                        out_rad.append(c_rad)
                        out_drag.append(c_drag)
                        out_slack.append(
                            float(min(1.0, (0.30 + 0.35 * belly)
                                      * (0.35 + 0.65 * age)))
                        )
                        push_edge(prev, vi, SILK_TANGLE)
                        prev = vi
                    push_edge(prev, v_end, SILK_TANGLE)

            if rim_verts:
                verts_arr = np.concatenate(
                    [verts_arr, np.asarray(rim_verts, dtype=np.float64)],
                    axis=0,
                )
                out_dust = np.concatenate(
                    [out_dust, np.asarray(rim_dust, dtype=np.float32)],
                    axis=0,
                )
                n_out = len(verts_arr)

        # ---- Pass 5d: Localized FDM-relaxed gossamer tulle-lace sheets ----
        # Picks 2-3 well-separated bounding span pairs inside aged corners and
        # draped hammock pockets, weaves an irregular spider-loom warp+weft
        # membrane with natural tear holes and diagonal cross-ties, welds the
        # perimeter directly onto existing span vertices, and solves local FDM
        # with randomized edge force densities so every cell relaxes into an
        # organic, taut, irregular gossamer polygon (5-9 um, droop = 0.0).
        if age >= 0.18 and len(all_sub_spans) >= 2:
            if age >= 0.65:
                n_sheets_target = 5
            elif age >= 0.35:
                n_sheets_target = 3
            elif age >= 0.25:
                n_sheets_target = 2
            else:
                n_sheets_target = 1
            span_chains = []
            for ia, ib, sub_ids in all_sub_spans:
                if (ia in detached_deg1_set or ib in detached_deg1_set
                        or len(sub_ids) < 2):
                    continue
                ch = [ia] + list(sub_ids) + [ib]
                pa, pb = verts_arr[ia], verts_arr[ib]
                slen = float(np.linalg.norm(pb - pa))
                if not (0.14 <= slen <= 0.72):
                    continue
                mid_v = sub_ids[len(sub_ids) // 2]
                pmid = verts_arr[mid_v]
                sk_s = float(sky_open[mid_v]) if mid_v < len(sky_open) else 0.7
                span_chains.append((ch, pmid, slen, sk_s))

            if len(span_chains) >= 2:
                z_lo_t = float(verts_arr[:, 2].min())
                z_sp_t = max(float(verts_arr[:, 2].max()) - z_lo_t, 1e-6)
                pair_cands = []
                n_sc = len(span_chains)
                for i_a in range(n_sc):
                    ch_a, pm_a, ln_a, sk_a = span_chains[i_a]
                    pa0, pa1 = verts_arr[ch_a[0]], verts_arr[ch_a[-1]]
                    va_dir = pa1 - pa0
                    for i_b in range(i_a + 1, n_sc):
                        ch_b, pm_b, ln_b, sk_b = span_chains[i_b]
                        d_mid = float(np.linalg.norm(pm_b - pm_a))
                        if not (0.10 <= d_mid <= 0.48):
                            continue
                        pb0, pb1 = verts_arr[ch_b[0]], verts_arr[ch_b[-1]]
                        # Orient chain B to match chain A without a bowtie twist
                        d_same = (float(np.linalg.norm(pa0 - pb0))
                                  + float(np.linalg.norm(pa1 - pb1)))
                        d_flip = (float(np.linalg.norm(pa0 - pb1))
                                  + float(np.linalg.norm(pa1 - pb0)))
                        ch_b_use = ch_b if d_same <= d_flip else list(reversed(ch_b))
                        # Reject degenerate near-collinear pairs with tiny area
                        area_est = float(np.linalg.norm(
                            np.cross(va_dir, pm_b - pm_a)
                        ))
                        if area_est < 0.015:
                            continue
                        sheet_c = 0.5 * (pm_a + pm_b)
                        shelt_b = 1.0 + 0.75 * (1.0 - 0.5 * (sk_a + sk_b))
                        low_b = 1.0 + 0.75 * (
                            1.0 - (float(sheet_c[2]) - z_lo_t) / z_sp_t
                        )
                        foc_b = 1.0
                        if focus_centers:
                            df_min = min(
                                float(np.linalg.norm(sheet_c - fc))
                                for fc in focus_centers
                            )
                            foc_b = 1.0 + 1.25 * math.exp(-(df_min / 0.35) ** 2)
                        sc_p = (min(area_est, 0.22) * max(shelt_b, low_b)
                                * foc_b)
                        pair_cands.append((sc_p, i_a, i_b, ch_a, ch_b_use, sheet_c))

                pair_cands.sort(key=lambda x: x[0], reverse=True)
                chosen_sheets = []
                used_span_idx = set()
                min_sh_sep = max(0.18 * diag, 0.20)
                for _sc, ia_s, ib_s, ch_a, ch_b_u, sh_c in pair_cands:
                    if ia_s in used_span_idx or ib_s in used_span_idx:
                        continue
                    if any(float(np.linalg.norm(sh_c - oc)) < min_sh_sep
                           for _, _, oc in chosen_sheets):
                        continue
                    chosen_sheets.append((ch_a, ch_b_u, sh_c))
                    used_span_idx.add(ia_s)
                    used_span_idx.add(ib_s)
                    if len(chosen_sheets) >= n_sheets_target:
                        break
                # Fallback without distance separation if room is compact
                if len(chosen_sheets) < n_sheets_target:
                    for _sc, ia_s, ib_s, ch_a, ch_b_u, sh_c in pair_cands:
                        if ia_s in used_span_idx or ib_s in used_span_idx:
                            continue
                        chosen_sheets.append((ch_a, ch_b_u, sh_c))
                        used_span_idx.add(ia_s)
                        used_span_idx.add(ib_s)
                        if len(chosen_sheets) >= n_sheets_target:
                            break

                tulle_verts = []
                tulle_dust = []
                for ch_a, ch_b_u, _sh_c in chosen_sheets:
                    n_warp = (dust_rnd.randint(10, 15) if age >= 0.45
                              else dust_rnd.randint(7, 10))
                    n_weft = (dust_rnd.randint(7, 11) if age >= 0.45
                              else dust_rnd.randint(5, 8))
                    # Irregular monotonic spacing along bounding spans
                    u_pts = [0.0]
                    for w in range(1, n_warp - 1):
                        base_u = w / float(n_warp - 1)
                        jit_u = dust_rnd.uniform(-0.30, 0.30) / float(n_warp - 1)
                        u_pts.append(min(0.96, max(0.04, base_u + jit_u)))
                    u_pts.append(1.0)
                    u_pts.sort()

                    # Weld warp endpoints directly onto actual span vertices
                    na_c = len(ch_a)
                    nb_c = len(ch_b_u)
                    perim_a = [
                        ch_a[min(na_c - 1, int(round(u * (na_c - 1))))]
                        for u in u_pts
                    ]
                    perim_b = [
                        ch_b_u[min(nb_c - 1, int(round(u * (nb_c - 1))))]
                        for u in u_pts
                    ]

                    # Build local node graph: pinned perimeter + interior grid
                    loc_verts = []
                    loc_pinned = set()
                    glob_to_loc = {}
                    loc_to_glob = {}

                    def _get_perim_loc(gv):
                        lv = glob_to_loc.get(gv)
                        if lv is None:
                            lv = len(loc_verts)
                            loc_verts.append(verts_arr[gv].copy())
                            loc_pinned.add(lv)
                            glob_to_loc[gv] = lv
                            loc_to_glob[lv] = gv
                        return lv

                    grid_loc = [[0] * (n_weft + 1) for _ in range(n_warp)]
                    node_uv = {}
                    for w in range(n_warp):
                        la = _get_perim_loc(perim_a[w])
                        lb = _get_perim_loc(perim_b[w])
                        grid_loc[w][0] = la
                        grid_loc[w][n_weft] = lb
                        pa_w = loc_verts[la]
                        pb_w = loc_verts[lb]
                        # Irregular monotonic stations across warp w
                        v_vals = [0.0]
                        for s in range(1, n_weft):
                            bv = s / float(n_weft)
                            jv = dust_rnd.uniform(-0.26, 0.26) / float(n_weft)
                            v_vals.append(min(0.94, max(0.06, bv + jv)))
                        v_vals.append(1.0)
                        v_vals.sort()
                        for s in range(1, n_weft):
                            v_f = v_vals[s]
                            pt_i = pa_w * (1.0 - v_f) + pb_w * v_f
                            pt_i += np.array([
                                dust_rnd.uniform(-0.006, 0.006),
                                dust_rnd.uniform(-0.006, 0.006),
                                dust_rnd.uniform(-0.006, 0.006),
                            ], dtype=np.float64)
                            lv = len(loc_verts)
                            loc_verts.append(pt_i)
                            grid_loc[w][s] = lv
                            node_uv[lv] = (u_pts[w], v_f)

                    # Natural organic tear holes + 18-26% random decay + diagonal ties
                    n_holes = dust_rnd.randint(1, 3)
                    holes = [
                        (dust_rnd.uniform(1.0, max(1.5, n_warp - 2.0)),
                         dust_rnd.uniform(1.0, max(1.5, n_weft - 1.5)),
                         dust_rnd.uniform(0.95, 1.75))
                        for _ in range(n_holes)
                    ]
                    decay_p = dust_rnd.uniform(0.18, 0.26)

                    def _in_hole(wf, sf):
                        for hw, hs, hr in holes:
                            if ((wf - hw) ** 2 + (sf - hs) ** 2) < hr * hr:
                                return True
                        return False

                    raw_edges = set()

                    def _add_loc_e(u_l, v_l):
                        if u_l == v_l:
                            return
                        k_e = (u_l, v_l) if u_l < v_l else (v_l, u_l)
                        raw_edges.add(k_e)

                    # Warp links
                    for w in range(n_warp):
                        is_border = (w == 0 or w == n_warp - 1)
                        for s in range(n_weft):
                            if not is_border:
                                if _in_hole(w, s + 0.5):
                                    continue
                                if dust_rnd.random() < decay_p * 0.55:
                                    continue
                            _add_loc_e(grid_loc[w][s], grid_loc[w][s + 1])

                    # Weft links + irregular diagonal cross-ties
                    for w in range(n_warp - 1):
                        for s in range(1, n_weft):
                            if _in_hole(w + 0.5, s):
                                continue
                            if dust_rnd.random() >= decay_p:
                                _add_loc_e(grid_loc[w][s], grid_loc[w + 1][s])
                            # Diagonal cross-tie (~30%) to break rectilinear grid
                            if dust_rnd.random() < 0.30:
                                s2 = s + dust_rnd.choice((-1, 1))
                                if 1 <= s2 < n_weft and not _in_hole(w + 0.5, 0.5 * (s + s2)):
                                    _add_loc_e(grid_loc[w][s], grid_loc[w + 1][s2])

                    # Iteratively prune unpinned nodes with degree < 2 so zero
                    # dangling stubs remain inside the tulle sheet
                    n_loc = len(loc_verts)
                    alive = [True] * n_loc
                    edge_list = list(raw_edges)
                    changed = True
                    while changed:
                        changed = False
                        ldeg = [0] * n_loc
                        for u_l, v_l in edge_list:
                            if alive[u_l] and alive[v_l]:
                                ldeg[u_l] += 1
                                ldeg[v_l] += 1
                        for lv in range(n_loc):
                            if alive[lv] and lv not in loc_pinned and ldeg[lv] < 2:
                                alive[lv] = False
                                changed = True
                    edge_list = [
                        (u_l, v_l) for u_l, v_l in edge_list
                        if alive[u_l] and alive[v_l]
                        and not (u_l in loc_pinned and v_l in loc_pinned)
                    ]
                    if len(edge_list) < 6:
                        continue

                    # Keep only components anchored to loc_pinned
                    ladj = [[] for _ in range(n_loc)]
                    for u_l, v_l in edge_list:
                        ladj[u_l].append(v_l)
                        ladj[v_l].append(u_l)
                    reach_pin = set(loc_pinned)
                    stk = list(loc_pinned)
                    while stk:
                        cur = stk.pop()
                        for nb_l in ladj[cur]:
                            if nb_l not in reach_pin:
                                reach_pin.add(nb_l)
                                stk.append(nb_l)
                    edge_list = [
                        (u_l, v_l) for u_l, v_l in edge_list
                        if u_l in reach_pin and v_l in reach_pin
                    ]
                    if len(edge_list) < 6:
                        continue

                    # Randomized edge force densities so cells relax into organic
                    # irregular polygons (outer border warps slightly tauter)
                    border_nodes = (set(grid_loc[0]) | set(grid_loc[n_warp - 1]))
                    loc_q = np.empty(len(edge_list), dtype=np.float64)
                    for ei, (u_l, v_l) in enumerate(edge_list):
                        if u_l in border_nodes and v_l in border_nodes:
                            loc_q[ei] = dust_rnd.uniform(1.8, 2.8)
                        else:
                            loc_q[ei] = dust_rnd.uniform(0.4, 2.2)

                    tulle_grav = 0.015 * (0.3 + 2.0 * age)
                    loc_eq, _ = _solve_fdm(
                        loc_verts, edge_list, loc_pinned, loc_q,
                        gravity_weight=tulle_grav, max_iter=120, tol=1e-5,
                        nearest=nearest,
                    )

                    # Fast 5-point sky_open sampling on sheet corners + center
                    sk_a0 = eval_sky(verts_arr[ch_a[0]])
                    sk_a1 = eval_sky(verts_arr[ch_a[-1]])
                    sk_b0 = eval_sky(verts_arr[ch_b_u[0]])
                    sk_b1 = eval_sky(verts_arr[ch_b_u[-1]])
                    p_cen = 0.25 * (verts_arr[ch_a[0]] + verts_arr[ch_a[-1]]
                                    + verts_arr[ch_b_u[0]] + verts_arr[ch_b_u[-1]])
                    sk_cen = eval_sky(p_cen)

                    # Compute true per-node horizontality from relaxed edges
                    lh_sum = np.zeros(n_loc, dtype=np.float64)
                    lh_cnt = np.zeros(n_loc, dtype=np.int32)
                    kept_edges = []
                    for u_l, v_l in edge_list:
                        dv = loc_eq[v_l] - loc_eq[u_l]
                        ln = float(np.linalg.norm(dv))
                        if ln < 0.004:
                            continue
                        kept_edges.append((u_l, v_l))
                        hz = math.sqrt(max(1.0 - (abs(dv[2]) / ln) ** 2, 0.0))
                        lh_sum[u_l] += hz
                        lh_sum[v_l] += hz
                        lh_cnt[u_l] += 1
                        lh_cnt[v_l] += 1
                    if not kept_edges:
                        continue

                    used_int = sorted({
                        lv for e_uv in kept_edges for lv in e_uv
                        if lv not in loc_pinned
                    })
                    if not used_int:
                        continue
                    int_pts = loc_eq[used_int]
                    wn_t = _warped_noise3(int_pts, int(p.seed) * 31 + 7)
                    wn_ts = np.clip((wn_t - 0.36) / 0.36, 0.0, 1.0)
                    wn_ts = wn_ts * wn_ts * (3.0 - 2.0 * wn_ts)

                    for idx_i, lv in enumerate(used_int):
                        gv = n_out + len(tulle_verts)
                        loc_to_glob[lv] = gv
                        tulle_verts.append(loc_eq[lv])
                        u_f, v_f = node_uv.get(lv, (0.5, 0.5))
                        sk_bilin = (
                            (1.0 - u_f) * (1.0 - v_f) * sk_a0
                            + u_f * (1.0 - v_f) * sk_a1
                            + (1.0 - u_f) * v_f * sk_b0
                            + u_f * v_f * sk_b1
                        )
                        belly_uv = 4.0 * v_f * (1.0 - v_f)
                        sk_l = 0.65 * sk_bilin + 0.35 * sk_cen
                        hz_l = (float(lh_sum[lv] / lh_cnt[lv])
                                if lh_cnt[lv] > 0 else 0.7)
                        settle_t = (0.12 + 0.88 * sk_l) * (0.18 + 0.82 * hz_l)
                        ns_t = float(wn_ts[idx_i])
                        patch_t = 0.28 + 0.72 * ns_t
                        # Gentle sheltered-pocket boost so tulle sheets read
                        # softly in both backlight and flat daylight
                        shelt_boost = 0.10 * age * (1.0 - 0.5 * sk_l)
                        raw_t = (
                            (0.28 + shelt_boost
                             + 0.78 * settle_t * (0.45 + 0.55 * belly_uv)
                             * patch_t)
                            * age_drive
                        )
                        d_t = min(
                            0.94,
                            max(ambient_floor * 0.90,
                                raw_t * dust_rnd.uniform(0.95, 1.05)),
                        )
                        tulle_dust.append(float(d_t))
                        t_rad = dust_rnd.uniform(0.11, 0.18)
                        t_drag = float(drag_age / max(t_rad, 0.25))
                        out_pin.append(False)
                        out_pin_break.append(0.0)
                        out_rad.append(t_rad)
                        out_drag.append(t_drag)
                        out_slack.append(
                            float(min(1.0, (0.30 + 0.35 * belly_uv)
                                      * (0.40 + 0.60 * age)))
                        )
                        lace_interior_ids.append(gv)

                    for u_l, v_l in kept_edges:
                        gu = loc_to_glob.get(u_l)
                        gv = loc_to_glob.get(v_l)
                        if gu is not None and gv is not None:
                            push_edge(gu, gv, SILK_TANGLE)

                if tulle_verts:
                    verts_arr = np.concatenate(
                        [verts_arr, np.asarray(tulle_verts, dtype=np.float64)],
                        axis=0,
                    )
                    out_dust = np.concatenate(
                        [out_dust, np.asarray(tulle_dust, dtype=np.float32)],
                        axis=0,
                    )
                    n_out = len(verts_arr)

        # ---- Pass 7a: Sparse fresh taut repair threads (two-gen palimpsest) ----
        # On aged webs (age >= 0.25), spin a sparse generation of crisp,
        # razor-thin, clean, taut straight repair draglines cutting across the
        # older dusty web (rad_scale=0.24, dust=0.01..0.05, slack=0.0, droop=0).
        if age >= 0.25 and n_out > n_coarse:
            n_repair = max(50, int(min(p.cobweb_steps, 600) * 0.26 * age))
            repair_pool = [
                i for i in range(n_coarse, len(v_cls))
                if v_cls[i] == SILK_TANGLE and not out_pin[i]
                and attach_cnt.get(i, 0) == 0
            ]
            repair_pool.extend(
                i for i in lace_interior_ids if attach_cnt.get(i, 0) == 0
            )
            if len(repair_pool) >= 4:
                rep_min = max(0.15 * span, 0.06)
                rep_max = max(0.85 * span, rep_min + 0.10)
                rep_verts = []
                rep_dust = []
                rep_rad = 0.24
                rep_drag = float(drag_age / max(rep_rad, 0.25))
                used_rep = set()
                added_rep = 0
                for _ in range(n_repair * 10):
                    if added_rep >= n_repair:
                        break
                    u_att = dust_rnd.choice(repair_pool)
                    if u_att in used_rep:
                        continue
                    pa = verts_arr[u_att]
                    v_att = -1
                    pb = None
                    pin_b = False
                    if dust_rnd.random() < 0.30:
                        rdir = _rand_unit(dust_rnd)
                        hit = raycast(pa + rdir * 2e-3, rdir, rep_max)
                        if hit is not None:
                            cand_b = (np.asarray(hit[0], dtype=np.float64)
                                      + np.asarray(hit[1], dtype=np.float64)
                                      * 2e-3)
                            rlen = float(np.linalg.norm(cand_b - pa))
                            if rep_min <= rlen <= rep_max:
                                pb = cand_b
                                pin_b = True
                    if pb is None:
                        v_cand = dust_rnd.choice(repair_pool)
                        if v_cand == u_att or v_cand in used_rep:
                            continue
                        if (v_cand < len(v_span_id) and u_att < len(v_span_id)
                                and v_span_id[v_cand] == v_span_id[u_att]):
                            continue
                        cand_b = verts_arr[v_cand]
                        rlen = float(np.linalg.norm(cand_b - pa))
                        if not (rep_min <= rlen <= rep_max):
                            continue
                        v_att = v_cand
                        pb = cand_b

                    fvec = pb - pa
                    rlen = float(np.linalg.norm(fvec))
                    if rlen < 1e-6:
                        continue
                    r_segn = max(3, min(4, int(rlen / 0.10) + 1))

                    if pin_b:
                        v_att = n_out + len(rep_verts)
                        rep_verts.append(pb)
                        out_pin.append(True)
                        out_pin_break.append(sec_pin_break)
                        out_rad.append(rep_rad)
                        out_drag.append(rep_drag)
                        out_slack.append(0.0)
                        rep_dust.append(dust_rnd.uniform(0.01, 0.04))
                    else:
                        used_rep.add(v_att)
                    used_rep.add(u_att)

                    prev = u_att
                    for s in range(1, r_segn):
                        t = s / r_segn
                        co = pa + fvec * t
                        vi = n_out + len(rep_verts)
                        rep_verts.append(co)
                        out_pin.append(False)
                        out_pin_break.append(0.0)
                        out_rad.append(rep_rad)
                        out_drag.append(rep_drag)
                        out_slack.append(0.0)
                        rep_dust.append(dust_rnd.uniform(0.01, 0.05))
                        push_edge(prev, vi, SILK_TANGLE)
                        if out_comp:
                            out_comp[-1] = 0.000035
                        prev = vi
                    push_edge(prev, v_att, SILK_TANGLE)
                    if out_comp:
                        out_comp[-1] = 0.000035
                    added_rep += 1

                if rep_verts:
                    verts_arr = np.concatenate(
                        [verts_arr, np.asarray(rep_verts, dtype=np.float64)],
                        axis=0,
                    )
                    out_dust = np.concatenate(
                        [out_dust, np.asarray(rep_dust, dtype=np.float32)],
                        axis=0,
                    )
                    n_out = len(verts_arr)

        # ---- Pass 7b: Sparse broken anchor wisps (6..12 total on aged webs) ----
        # Only a delicate handful of genuinely severed single anchor threads
        # (0.04..0.13 m) hanging naturally from lower draped hammock edges.
        if age >= 0.35 and n_out > n_coarse:
            n_wisp_target = int(6 + 6 * age)
            need_wisps = max(0, n_wisp_target - len(detached_deg1))
            if need_wisps > 0:
                wisp_cands = [
                    i for i in range(n_coarse, len(v_cls))
                    if v_cls[i] == SILK_TANGLE and not out_pin[i]
                    and attach_cnt.get(i, 0) < 2
                ]
                if wisp_cands:
                    z_lo_w = float(verts_arr[:, 2].min())
                    z_sp_w = max(float(verts_arr[:, 2].max()) - z_lo_w, 1e-6)
                    wisp_cands.sort(
                        key=lambda idx: (
                            (1.0 - (float(verts_arr[idx, 2]) - z_lo_w) / z_sp_w)
                            * 0.65 + float(out_dust[idx]) * 0.35
                        ),
                        reverse=True,
                    )
                    top_w = wisp_cands[:max(need_wisps * 4, 24)]
                    dust_rnd.shuffle(top_w)
                    wisp_verts = []
                    wisp_dust = []
                    wisp_added = 0
                    for u_root in top_w:
                        if wisp_added >= need_wisps:
                            break
                        if attach_cnt.get(u_root, 0) >= 2:
                            continue
                        p_root = verts_arr[u_root]
                        w_len = dust_rnd.uniform(0.04, 0.13)
                        w_segs = dust_rnd.randint(2, 3)
                        lean_x = dust_rnd.uniform(-0.14, 0.14) * w_len
                        lean_y = dust_rnd.uniform(-0.14, 0.14) * w_len
                        w_rad = dust_rnd.uniform(0.16, 0.24)
                        w_drag = float(drag_age / max(w_rad, 0.25))
                        sk_r = (float(sky_open[u_root])
                                if u_root < len(sky_open) else eval_sky(p_root))
                        exp_w = 0.72 + 0.28 * sk_r
                        attach_cnt[u_root] = attach_cnt.get(u_root, 0) + 1
                        prev = u_root
                        for s in range(1, w_segs + 1):
                            t = s / float(w_segs)
                            co = np.array([
                                p_root[0] + lean_x * t,
                                p_root[1] + lean_y * t,
                                p_root[2] - w_len * t,
                            ], dtype=np.float64)
                            if nearest is not None:
                                hit = nearest(co)
                                if hit is not None:
                                    surf, nrm, dist = hit
                                    if _buried(co, surf, nrm, dist, 2e-3):
                                        co = surf + nrm * 2e-3
                            vi = n_out + len(wisp_verts)
                            wisp_verts.append(co)
                            d_tip = min(
                                0.95,
                                (0.45 + 0.50 * (t ** 1.4)) * exp_w
                                * dust_rnd.uniform(0.95, 1.05),
                            )
                            wisp_dust.append(float(d_tip))
                            out_pin.append(False)
                            out_pin_break.append(0.0)
                            out_rad.append(w_rad)
                            out_drag.append(w_drag)
                            out_slack.append(float(min(1.0, 0.50 + 0.40 * t)))
                            push_edge(prev, vi, SILK_TANGLE)
                            prev = vi
                        wisp_added += 1
                    if wisp_verts:
                        verts_arr = np.concatenate(
                            [verts_arr, np.asarray(wisp_verts, dtype=np.float64)],
                            axis=0,
                        )
                        out_dust = np.concatenate(
                            [out_dust, np.asarray(wisp_dust, dtype=np.float32)],
                            axis=0,
                        )
                        n_out = len(verts_arr)

    return {
        "verts": verts_arr,
        "edges": np.asarray(out_edges, dtype=np.int32),
        "pin": np.asarray(out_pin, dtype=np.bool_),
        "pin_break": np.asarray(out_pin_break, dtype=np.float32),
        "rad_scale": np.asarray(out_rad, dtype=np.float32),
        "drag_scale": np.asarray(out_drag, dtype=np.float32),
        "dust_load": out_dust,
        "glue_zone": np.zeros(n_out, dtype=np.float32),
        "slack": np.asarray(out_slack, dtype=np.float32),
        "silk_class": np.asarray(out_cls, dtype=np.int32),
        "compliance": np.asarray(out_comp, dtype=np.float32),
        "tear_scale": np.asarray(out_tear, dtype=np.float32),
        "yield_strain": np.asarray(out_yield, dtype=np.float32),
        "hysteresis": np.asarray(out_hyst, dtype=np.float32),
        "coarse": {
            "verts": verts_eq,
            "segs": segs,
            "seg_cls": seg_cls,
            "deg": deg,
            "pinned": pinned_active,
            "q_edges": q_edges,
            "fdm_residual": fdm_residual,
        },
    }


def _build_cobweb(context, p, env_objs):
    env_objs = [o for o in env_objs
                if o.type == 'MESH' and not o.get("swf_web")]
    if not env_objs:
        return None
    env = _env_data(context, env_objs)
    if env is None:
        return None
    bvh, V, T, cum = env
    from mathutils import Vector

    def raycast(origin, direction, max_dist):
        hit = bvh.ray_cast(Vector(origin), Vector(direction), float(max_dist))
        if hit[0] is None:
            return None
        return (np.asarray(hit[0], dtype=np.float64),
                np.asarray(hit[1], dtype=np.float64))

    def nearest(pt):
        co, nrm, _idx, d = bvh.find_nearest(Vector(pt))
        if co is None or d is None:
            return None
        return (np.asarray(co, dtype=np.float64),
                np.asarray(nrm, dtype=np.float64), float(d))

    data = _build_cobweb_core(V, T, cum, raycast, p, nearest=nearest)
    if data is None or len(data["edges"]) == 0:
        return None

    me = bpy.data.meshes.new("Cobweb")
    me.from_pydata(data["verts"].tolist(), data["edges"].tolist(), [])
    me.update()

    def write_attr(name, dtype, domain, values):
        attr = me.attributes.new(name, dtype, domain)
        attr.data.foreach_set("value", values)

    write_attr(A_PIN,          'BOOLEAN', 'POINT', data["pin"])
    write_attr(A_PIN_BREAK,    'FLOAT',   'POINT', data["pin_break"])
    write_attr(A_RAD_SCALE,    'FLOAT',   'POINT', data["rad_scale"])
    write_attr(A_DRAG_SCALE,   'FLOAT',   'POINT', data["drag_scale"])
    write_attr(A_DUST_LOAD,    'FLOAT',   'POINT', data["dust_load"])
    write_attr(A_GLUE_ZONE,    'FLOAT',   'POINT', data["glue_zone"])
    write_attr(A_SLACK,        'FLOAT',   'POINT',
               data.get("slack", np.zeros(len(data["verts"]), dtype=np.float32)))
    write_attr(A_SILK_CLASS,   'INT',     'EDGE',  data["silk_class"])
    write_attr(A_COMPLIANCE,   'FLOAT',   'EDGE',  data["compliance"])
    write_attr(A_TEAR_SCALE,   'FLOAT',   'EDGE',  data["tear_scale"])
    write_attr(A_YIELD_STRAIN, 'FLOAT',   'EDGE',  data["yield_strain"])
    write_attr(A_HYSTERESIS,   'FLOAT',   'EDGE',  data["hysteresis"])

    return me, "Cobweb"


# ============================================================================
#  Web shot — strands fired from an emitter over time.
#
#  Each shot is a polyline built from the emitter's position at its fire
#  frame to whatever it hits. Every point stores the frame the flying tip
#  reaches it (A_SHOT); Strandify's Shot Reveal culls points that haven't
#  been reached yet, so a strand visibly grows out to its impact point at
#  Shot Speed. The muzzle end is pinned where the emitter was when it
#  fired — and, with Stick To Emitter, marked A_EMIT so the GPU solver
#  carries it along with the emitter from that frame on; the tip is pinned
#  only if it hit geometry — a miss leaves a free end that whips under the
#  solver. The whole thing repeats Bursts times, Burst Gap frames apart.
# ============================================================================

def _action_fcurves(obj):
    """F-curves of `obj`'s action, from either a legacy action or a
    slotted (4.4+) one."""
    ad = obj.animation_data
    act = ad.action if ad else None
    if act is None:
        return []
    curves = list(getattr(act, "fcurves", []))
    if curves:
        return curves
    slot = getattr(ad, "action_slot", None)
    for layer in getattr(act, "layers", []):
        for strip in getattr(layer, "strips", []):
            cb = strip.channelbag(slot) if (
                slot is not None and hasattr(strip, "channelbag")) else None
            if cb is not None:
                curves.extend(cb.fcurves)
    return curves


def _obj_loc_at(obj, frame):
    """World location of `obj` at `frame`, evaluated straight off its
    location F-curves. Reading the curves rather than stepping the scene
    frame keeps this callable from the Live Update timer. Rotation,
    parenting and constraints are taken as they stand now."""
    if obj is None:
        return None
    here = np.asarray(obj.matrix_world.translation, dtype=np.float64)
    loc = list(obj.location)
    animated = False
    for fc in _action_fcurves(obj):
        if fc.data_path == "location" and 0 <= fc.array_index < 3:
            loc[fc.array_index] = fc.evaluate(frame)
            animated = True
    if not animated:
        return here
    from mathutils import Vector
    basis = obj.matrix_basis.copy()
    basis.translation = Vector(loc)
    parent = obj.matrix_world @ obj.matrix_basis.inverted_safe()
    return np.asarray((parent @ basis).translation, dtype=np.float64)


def _is_animated(obj):
    """Can this object's world transform differ from frame to frame?

    Anything up the parent chain counts: an emitter empty parented to an
    animated rig moves without a single key of its own. Constraints and a
    bone parent count for the same reason, and drivers and NLA strips both
    live under animation_data."""
    seen = set()
    while obj is not None and obj.name not in seen:
        seen.add(obj.name)
        if obj.animation_data is not None or len(obj.constraints):
            return True
        if obj.parent is not None and obj.parent_type == 'BONE':
            return True
        obj = obj.parent
    return False


def _aim_geometry(context, env_base, aim_pool, used):
    """Hit-test geometry as it stands right now: the shared environment
    BVH, and per used aim target its surface sampler, its location and the
    BVH a burst aimed at it tests against (environment plus that one
    target).

    Split out of _build_shot so an animated setup can rebuild it at each
    volley's own frame — a target has to be hit where it will be when the
    shot arrives, not where the playhead happened to leave it.

    The rest of the pool is deliberately absent from every BVH. Reach runs
    to 1.15x the sampled distance, so a sibling target sitting slightly
    nearer along the same line caught shots meant for the far one, and with
    the targets clustered that strung cords between objects each burst was
    supposed to hit on its own. Each volley reaches only what it was aimed
    at. Members no burst fires at are skipped entirely."""
    env = _env_data(context, env_base) if env_base else None
    out = []
    for i, a in enumerate(aim_pool):
        if i not in used:
            out.append((None, np.zeros(3), None))
            continue
        is_mesh = a.type == 'MESH'
        surf = _env_data(context, [a]) if is_mesh else None
        if is_mesh and not env_base:
            hit = surf                  # nothing to merge in; reuse the BVH
        else:
            objs = env_base + ([a] if is_mesh else [])
            hit = _env_data(context, objs) if objs else None
        out.append((surf,
                    np.asarray(a.matrix_world.translation, dtype=np.float64),
                    hit[0] if hit is not None else None))
    return (env[0] if env is not None else None), out


# True while _ShotHosts is stepping the scene to bake transforms. Our own
# frame_set calls fire frame_change and depsgraph handlers, which would
# advance the GPU solver and queue live rebuilds; both watch this and stand
# down. Module-level rather than passed around because the handlers are
# reached through Blender, not through our call stack.
_SAMPLING = False


def sampling_frames():
    """Whether a frame change came from our own transform bake."""
    return _SAMPLING


class _ShotHosts:
    """Everything about a Web Shot that depends on what frame it is.

    The emitter and the aim targets can be animated — keyframed, parented
    to a rig or a bone, driven, constrained, or moved by an NLA strip — and
    every volley is meant to fire from wherever the emitter actually was
    when it went off, at wherever its target actually was. Reading location
    F-curves sees none of that past a plain keyframe, so the scene is
    stepped to each volley's frame and the transforms are read straight off
    the evaluated depsgraph, along with the collision geometry when the
    thing being shot at is moving too.

    A static setup pays nothing: no frame is ever set, and the geometry is
    built once exactly as before."""

    def __init__(self, context, emit, aim_pool, used, env_base,
                 burst_start, span):
        self.emit = emit
        self.aim_pool = aim_pool
        self._burst_start = burst_start
        hosts = [o for o in ([emit] + aim_pool) if o is not None]
        self._live = {o.name: o.matrix_world.copy() for o in hosts}
        self.animated = any(_is_animated(o) for o in hosts + env_base)
        self._mat = {}          # frame -> {object name: world matrix}
        self._geo = {}          # frame -> (env BVH, per-target geometry)
        self._keys = []
        if self.animated:
            # volley start and end: with Shot Interval above zero a burst
            # spans several frames, and the emitter keeps moving through it
            self._keys = sorted({f for b0 in burst_start
                                 for f in ((b0,) if span <= 0.0
                                           else (b0, b0 + span))})
            self._bake(context, hosts, env_base, used, set(burst_start))
        else:
            self._static = _aim_geometry(context, env_base, aim_pool, used)

    def _bake(self, context, hosts, env_base, used, geo_frames):
        global _SAMPLING
        scene = context.scene
        keep, keep_sub = scene.frame_current, scene.frame_subframe
        _SAMPLING = True
        try:
            for f in self._keys:
                fi = int(math.floor(f))
                scene.frame_set(fi, subframe=float(f) - fi)
                self._mat[f] = {o.name: o.matrix_world.copy() for o in hosts}
                # geometry only at the frame each volley goes off on —
                # a BVH per burst, not per sampled instant
                if f in geo_frames:
                    self._geo[f] = _aim_geometry(context, env_base,
                                                 self.aim_pool, used)
        finally:
            scene.frame_set(keep, subframe=keep_sub)
            _SAMPLING = False

    def matrix(self, obj, frame):
        """World matrix of `obj` at `frame`, interpolated between the two
        baked instants that bracket it. Falls back to where the object
        stands now, which is the whole answer for a static setup."""
        if obj is None:
            return None
        live = self._live.get(obj.name)
        ks = self._keys
        if not ks:
            return live
        if frame <= ks[0]:
            return self._mat[ks[0]].get(obj.name, live)
        if frame >= ks[-1]:
            return self._mat[ks[-1]].get(obj.name, live)
        j = bisect.bisect_right(ks, frame)
        f0, f1 = ks[j - 1], ks[j]
        m0 = self._mat[f0].get(obj.name, live)
        m1 = self._mat[f1].get(obj.name, live)
        if m0 is None or m1 is None or f1 <= f0:
            return m0 if m0 is not None else live
        try:
            return m0.lerp(m1, (frame - f0) / (f1 - f0))
        except Exception:       # pre-4.x mathutils, degenerate matrix
            return m0

    def loc(self, obj, frame):
        m = self.matrix(obj, frame)
        return (None if m is None
                else np.asarray(m.translation, dtype=np.float64))

    def axis(self, obj, frame):
        """The emitter's aim direction — its local -Z — at `frame`. None
        when there is no emitter or it is degenerate."""
        m = self.matrix(obj, frame)
        if m is None:
            return None
        a = -np.array([m[0][2], m[1][2], m[2][2]], dtype=np.float64)
        n = float(np.linalg.norm(a))
        return a / n if n > 1e-9 else None

    def burst(self, b):
        """(target, surface sampler, target location, hit BVH) for volley
        `b`, read at that volley's own frame when the setup is animated.
        The BVH falls back to the environment when the burst has no target
        of its own to test against."""
        env_bvh, geo = (self._geo[self._burst_start[b]] if self.animated
                        else self._static)
        if not self.aim_pool:
            return None, None, np.zeros(3), env_bvh
        i = b % len(self.aim_pool)
        surf, now, hit = geo[i]
        return (self.aim_pool[i], surf, now,
                hit if hit is not None else env_bvh)


def _cone_dir(rnd, axis, half_angle):
    """Random unit vector inside a cone of `half_angle` around `axis`."""
    ca = math.cos(min(max(half_angle, 0.0), math.pi))
    z = rnd.uniform(ca, 1.0)
    r = math.sqrt(max(0.0, 1.0 - z * z))
    ph = rnd.uniform(0.0, 2.0 * math.pi)
    a = np.asarray(axis, dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-12)
    t = (np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9
         else np.array([1.0, 0.0, 0.0]))
    u = np.cross(t, a)
    u = u / (np.linalg.norm(u) + 1e-12)
    v = np.cross(a, u)
    return u * (r * math.cos(ph)) + v * (r * math.sin(ph)) + a * z


def _build_shot(context, p, env_objs):
    from mathutils import Vector

    rnd = random.Random(p.seed)
    scene = context.scene
    fps = scene.render.fps / max(scene.render.fps_base, 1e-6)
    speed = max(p.shot_speed, 1e-3)
    emit = p.shot_emitter
    cursor = np.asarray(scene.cursor.location, dtype=np.float64)

    # An Aim Collection fires at each of its members in turn, one per burst;
    # the single Aim Target is the one-element case. Same override idiom as
    # collider / collider_collection.
    if p.shot_aim_collection is not None:
        aim_pool = [o for o in p.shot_aim_collection.objects
                    if o is not emit and not o.get("swf_web")]
    else:
        aim_pool = [p.shot_aim] if p.shot_aim is not None else []
    aim_pool = [o for o in aim_pool if o is not None]

    # Which pool members some burst actually fires at. Three in the
    # collection with Bursts 1 uses only the first, and the other two must
    # then stay out of everything below — as hit-test geometry they would
    # catch shots the spread threw wide and deflect silk off their surfaces,
    # hanging threads on objects this web was never pointed at.
    n_bursts = max(p.shot_bursts, 1)
    used = ({b % len(aim_pool) for b in range(n_bursts)} if aim_pool
            else set())

    # Scene geometry that is not an aim target. Selected explicitly, so it
    # stays hittable for every burst. The emitter is taken out — silk leaving
    # a hand should not immediately stick to that hand.
    env_base = [o for o in env_objs
                if o.type == 'MESH' and not o.get("swf_web")
                and o is not emit and o not in aim_pool]

    # Where every volley goes off. The emitter, the targets and — when they
    # are moving too — the surfaces the shots have to hit are all read at
    # these frames, so an animated emitter fires each burst from where it
    # actually is rather than from wherever the playhead left it.
    burst_start = [float(p.shot_start) + b * p.shot_burst_gap
                   for b in range(n_bursts)]
    span = max(p.shot_count * p.shot_interval, 0.0)
    hosts = _ShotHosts(context, emit, aim_pool, used, env_base,
                       burst_start, span)
    bvh = None                                      # rebound per burst

    def outside(co, clear=8e-3):
        """Lift a point back out of whatever it landed inside.

        Silk is laid out analytically lobbed, whipped, sagging with no
        idea the target is in the way, so spans near an impact and cross
        threads strung between two landed tips end up buried in the surface.
        Nearest-surface tells us how far in; the normal takes it back out."""
        if bvh is None:
            return co
        near = bvh.find_nearest(Vector(co))
        if near[0] is None:
            return co
        surf = np.asarray(near[0], dtype=np.float64)
        nrm = np.asarray(near[1], dtype=np.float64)
        if _buried(co, surf, nrm, float(near[3]), clear):
            return surf + nrm * clear
        return co

    verts, times, segs, pinned = [], [], [], set()
    muzzles = set()                 # anchors that ride the emitter
    emit_at = {}                    # fire frame -> where the emitter was

    def add_vert(co, t, pin=False, muzzle_end=False):
        verts.append(np.asarray(co, dtype=np.float64))
        times.append(float(t))
        if pin:
            pinned.add(len(verts) - 1)
        if muzzle_end:
            muzzles.add(len(verts) - 1)
        return len(verts) - 1

    def add_splat(hub, center, normal, arrive):
        """The impact splat: silk sprayed across the surface the shot just
        hit — radial strands out from the impact point with their tips
        stuck down, knitted together by a few chords. `hub` is the
        strand's tip vertex, already sitting on the surface."""
        if p.shot_splat <= 0 or p.shot_splat_size <= 0.0:
            return
        nrm = normal / (np.linalg.norm(normal) + 1e-12)
        t0 = np.cross(nrm, _rand_unit(rnd))
        if np.linalg.norm(t0) < 1e-9:
            t0 = np.cross(nrm, np.array([1.0, 0.0, 0.0]))
        t0 = t0 / (np.linalg.norm(t0) + 1e-12)
        t1 = np.cross(nrm, t0)

        sub = max(p.detail, 1) + 2

        def ray(from_idx, start, tang, reach, born):
            """One filament running out across the surface. Returns
            (tip vertex, mid vertex)."""
            end = start + tang * reach
            # drop the tip back onto the surface, so the splat wraps
            # corners and curved props instead of floating off them
            if bvh is not None:
                h2 = bvh.ray_cast(Vector(end + nrm * reach), Vector(-nrm),
                                  reach * 2.0)
                if h2[0] is not None:
                    end = (np.asarray(h2[0], dtype=np.float64)
                           + np.asarray(h2[1], dtype=np.float64) * 1e-3)
            # the spray reaches the rim a beat after the tip lands
            spread_t = 1.5 * reach / max(p.shot_splat_size, 1e-6)
            prev, mid = from_idx, None
            for s in range(1, sub + 1):
                t = s / sub
                co = start + (end - start) * t
                if s < sub:
                    # silk lifts a little off the wall between anchors
                    co = co + nrm * (math.sin(math.pi * t) * reach * 0.12)
                    co += (np.array([rnd.uniform(-1, 1) for _ in range(3)])
                           * p.jitter * 0.08 * reach)
                vi = add_vert(co, born + spread_t * t, s == sub)
                segs.append([prev, vi])
                prev = vi
                if mid is None and t >= 0.55:
                    mid = vi
            return prev, (mid if mid is not None else prev)

        rays = p.shot_splat
        mids = []
        for j in range(rays):
            ang = ((j + rnd.uniform(-0.4, 0.4)) * 2.0 * math.pi) / rays
            # short filaments crowd the core, a few long spikes reach out
            reach = p.shot_splat_size * (0.35 + 0.65
                                         * rnd.random() ** 1.3)
            tang = t0 * math.cos(ang) + t1 * math.sin(ang)
            tip, mid = ray(hub, center, tang, reach, arrive)
            mids.append(mid)
            # a third of them fork part-way out — the frayed look of silk
            # hitting a wall at speed
            if rnd.random() < 0.35:
                fang = ang + rnd.uniform(0.4, 1.1) * rnd.choice((-1.0, 1.0))
                ftang = t0 * math.cos(fang) + t1 * math.sin(fang)
                ray(mid, verts[mid], ftang,
                    reach * rnd.uniform(0.25, 0.6), times[mid])

        for _ in range(p.shot_splat_web if len(mids) > 1 else 0):
            j = rnd.randrange(len(mids))
            segs.append([mids[j], mids[(j + 1) % len(mids)]])

    def shot_samples(clot):
        """Where to put points along a shot, 0 = muzzle, 1 = impact.
        Returns (ts, clot_s), clot_s being the last index still fully
        balled up.

        Split rather than evenly spaced, because the two halves of a shot
        need resolution for different reasons. The travelling clot is a
        helix: it wants about eight points per turn of Clot Twist or the
        braid reads as a zigzag. The opened fan wants points for sag and
        curvature, which is what Detail is for. One uniform spacing served
        whichever half happened to be longer — at Clot 0.8 it put 24 of 31
        points inside the rope and left 6 for the part that fans out.

        Counts are per unit of flight, NOT per region. Handing the fan a
        flat `detail * 6` crammed a whole strand's worth of points into
        whatever short stretch was left past the clot: at Clot 0.8 the fan
        got 30 points across 20% of the flight, so its segments came out
        five times shorter than the rope's. Tearing measures strain against
        rest length and rest length is the segment, so five-times-shorter
        segments tear on a fifth of the movement — and with Stickiness high
        each of those extra points is another latched pin that cannot give.
        Density is span-proportional now, so a fan segment comes out at
        1/(Detail*6) of the flight whatever the Clot fraction is — the exact
        length the old uniform spacing gave, and therefore the exact tear
        behaviour. FAN_BOOST above 1.0 subdivides the fan finer than that
        and makes it correspondingly easier to tear; it is left at 1.0 for
        that reason. Detail is still a fan-only dial, which was the point:
        the rope takes its density from Clot Twist and no longer competes
        for the budget.

        Capped, because 12 turns at 36 shots is a lot of vertices to spend
        on a rope the camera sees for a few frames."""
        FAN_BOOST = 1.0
        density = max(p.detail, 1) * 6          # points per unit of flight
        if clot <= 1e-6:
            opened_n = max(4, int(round(density)))
            return [s / opened_n for s in range(opened_n + 1)], 0
        opened_n = max(4, int(round((1.0 - clot) * density * FAN_BOOST)))
        # Clot Smooth multiplies the braid's own count and nothing else. It
        # is a subdivision of the spans that already exist, so clot_s still
        # lands on `clot` exactly and every consumer that walks the clot by
        # index (binders, the whipping ties, the neighbour lashing) follows
        # the finer sampling without knowing about it. The cap applies
        # before the multiply — 72 is where the braid stops gaining shape
        # from Clot Twist alone; past that the points are the dial's job.
        braid_n = max(6, min(72, int(round(max(clot * density,
                                              p.shot_clot_twist * 8))))) \
            * max(p.shot_clot_smooth, 1)
        ts = [clot * s / braid_n for s in range(braid_n)]
        # ts[braid_n] lands exactly on clot, where opened() is still 0
        ts += [clot + (1.0 - clot) * s / opened_n
               for s in range(opened_n + 1)]
        return ts, braid_n

    # clamped: a .blend saved before Spread's bounds were corrected to
    # radians can still hold a huge value
    half = min(max(p.shot_spread, 0.0), math.pi) * 0.5

    # Edges the solver must never tear, accumulated across every burst.
    # Declared out here on purpose: per-burst it only ever kept the last
    # volley's, so with Bursts > 1 the earlier clots went unflagged and
    # burst apart on their own.
    binders = []

    # The emitter fires Bursts volleys of Shots each, Burst Gap frames
    # apart. Every volley is built on its own: its own clot, its own
    # lashing and its own cross threads, from the emitter's location at the
    # moment it goes off, so a moving hand leaves a separate web behind
    # per shot rather than one fan smeared along its path.
    for burst in range(n_bursts):
        b_start = burst_start[burst]
        strands = []            # (vertex indices, arrival frames, angle)

        # This volley's target, cycling through the pool. One target per
        # burst on purpose: the clot below averages the volley into a single
        # rope, which only reads right when its shots agree on a direction.
        #
        # `bvh` is rebound here, not just read: outside() closes over it, so
        # lifting silk out of surfaces follows the same per-burst hit test
        # and stops shoving this volley's threads off a sibling target.
        aim, aim_surf, aim_now, bvh = hosts.burst(burst)

        # ---- pass 1: where every shot starts, aims and lands ---------
        fired = []
        for i in range(p.shot_count):
            fire = b_start + i * p.shot_interval
            if p.shot_interval > 0.0:
                fire += rnd.uniform(-0.35, 0.35) * p.shot_interval * p.jitter
                fire = max(fire, b_start)   # never before the burst starts
            muzzle = hosts.loc(emit, fire)
            if muzzle is None:
                muzzle = cursor
            else:
                emit_at[round(fire, 4)] = muzzle

            reach = p.shot_range
            if aim is not None:
                # spread the burst over the target's surface instead of
                # converging every strand on its origin — a bundle of
                # lines all through one point is what reads as "fired
                # by a machine"
                if aim_surf is not None:
                    pnt, _n = _sample_surface(rnd, aim_surf[1], aim_surf[2],
                                              aim_surf[3])
                    # the surface was sampled at the volley's own frame, so
                    # this delta is zero there and only carries the target
                    # on through a burst that spans several frames
                    tgt = pnt + (hosts.loc(aim, fire) - aim_now)
                else:
                    tgt = hosts.loc(aim, fire)
                d = tgt - muzzle
                dl = float(np.linalg.norm(d))
                axis = d / dl if dl > 1e-9 else _rand_unit(rnd)
                # Range adapts to the target: far enough to reach it (Range
                # on its own strands every shot in mid-air whenever the
                # target sits farther away), and no farther, so the ones the
                # spread throws wide stop level with it instead of sailing
                # metres past. `over` covers the target's own depth — the
                # sampled point can be on its near face while the shot flies
                # at the far one.
                over = 1.15 + min(max(p.shot_spread, 0.0), math.pi) * 0.25
                reach = dl * over
            else:
                # no target: the emitter's own -Z at the moment it fires,
                # so a hand that turns through a burst sprays with it
                axis = hosts.axis(emit, fire)
                if axis is None:
                    axis = _rand_unit(rnd)   # no emitter either: spray out
            dirv = _cone_dir(rnd, axis, half)

            hit = (bvh.ray_cast(Vector(muzzle + dirv * 1e-4), Vector(dirv),
                                reach)
                   if bvh is not None else (None, None, None, None))
            if hit[0] is not None:
                hit_n = np.asarray(hit[1], dtype=np.float64)
                end = np.asarray(hit[0], dtype=np.float64) + hit_n * 2e-3
                stick = True
            else:
                hit_n = None
                # `reach`, not Range: with an Aim Target the reach is what
                # the target's distance allows, and a miss that ignored it
                # sailed the full Range straight through the target
                end = muzzle + dirv * reach
                stick = False

            L = float(np.linalg.norm(end - muzzle))
            if L < 1e-4:
                continue
            fired.append((fire, muzzle, dirv, end, stick, hit_n, L))

        if not fired:
            continue        # this volley found nowhere to go; try the next

        # ---- the clot ------------------------------------------------
        # The burst leaves as one mass of web fluid and only opens into
        # separate strands partway to the target, so every strand rides a
        # shared path first and blends out to its own line after that.
        clot = min(max(p.shot_clot, 0.0), 0.95)
        mu_c = np.mean([f[1] for f in fired], axis=0)
        ax_c = np.sum([f[2] for f in fired], axis=0)
        nax = float(np.linalg.norm(ax_c))
        ax_c = ax_c / nax if nax > 1e-9 else fired[0][2]
        L_c = float(np.mean([f[6] for f in fired]))
        up_c = np.array([0.0, 0.0, 1.0]) - ax_c * float(ax_c[2])
        nu_c = float(np.linalg.norm(up_c))
        up_c = (up_c / nu_c if nu_c > 1e-6
                else np.cross(ax_c, np.array([1.0, 0.0, 0.0])))
        arc_c = p.shot_arc * L_c * 0.35
        # the clot has volume: each strand sits at its own spot inside the mass
        clot_r = p.shot_clot_size
        e1_c, e2_c = up_c, np.cross(ax_c, up_c)
        # The rope meanders as a unit shared by every strand, so the bundle
        # snakes instead of running dead straight like a cable.
        #
        # Two low-frequency waves only ever produced one broad bow across
        # the whole cord, and at 1.5% of the flight that reads as a straight
        # line however long the clot runs. Three components over a wider
        # band put two or three visible kinks in it instead, and the base
        # amplitude is doubled so they are actually legible at range. Whip
        # still stacks on top; this is what the cord does at Whip 0, which
        # is where the dial sits whenever someone wants the landed strands
        # left alone.
        mean_amp = L_c * (0.03 + 0.03 * p.shot_whip)
        waves_c = [[(rnd.uniform(0.8, 5.0), rnd.uniform(0.0, 2.0 * math.pi),
                     rnd.uniform(-1.0, 1.0)) for _ in range(3)]
                   for _axis in range(2)]
        twist = p.shot_clot_twist * 2.0 * math.pi
        # clot_s = last segment still fully balled up (opened() is 0 there).
        # Lashing stops at it: one segment further the strands have already
        # begun to separate, and a binder thread there would span metres and
        # haul the opening fan back together.
        ts_all, clot_s = shot_samples(clot)
        nseg = len(ts_all) - 1
        open_s = min(nseg - 1, clot_s + 1)
        # One "station" every `tie` points: the sampling Clot Smooth 1 would
        # have produced. The lashing hangs off these, and so do the shortcut
        # constraints below.
        tie = max(p.shot_clot_smooth, 1)

        def opened(t):
            """0 while the shots are still balled together, easing to 1 (fully
            on their own lines) by the time they land."""
            if t <= clot:
                return 0.0
            x = (t - clot) / max(1.0 - clot, 1e-6)
            return x * x * (3.0 - 2.0 * x)

        def rope(t, lob):
            """Centre line of the travelling clot."""
            mean = sum(amp * math.sin(math.pi * t * freq + ph)
                       for freq, ph, amp in waves_c[0]) * 0.5
            mean2 = sum(amp * math.sin(math.pi * t * freq + ph)
                        for freq, ph, amp in waves_c[1]) * 0.5
            env = math.sin(math.pi * min(t / max(clot, 1e-6), 1.0) ** 0.7)
            return (mu_c + ax_c * (t * L_c) + up_c * (lob * arc_c)
                    + e1_c * (mean * mean_amp * env)
                    + e2_c * (mean2 * mean_amp * env))

        # ---- pass 2: build the strands -------------------------------
        for fire, muzzle, dirv, end, stick, hit_n, L in fired:
            flight = (L / speed) * fps           # frames the tip is airborne
            # where this strand sits in the rope's cross-section, and how its
            # braid is phased sqrt keeps the mass evenly filled
            c_rad = clot_r * math.sqrt(rnd.random())
            c_ph = rnd.uniform(0.0, 2.0 * math.pi)
            # fibres in a real bundle wander in and out, touching and parting
            # again along its length instead of holding a fixed spacing
            f_freq = rnd.uniform(1.5, 4.5)
            f_ph = rnd.uniform(0.0, 2.0 * math.pi)

            # the lash: a perpendicular basis per strand carrying a few waves
            # of different frequency, so shots read as thrown silk rather than
            # laser lines. Both ends are held by the sin(pi t) envelope.
            u = np.cross(dirv, _rand_unit(rnd))
            u = (u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-9
                 else _rand_unit(rnd))
            w = np.cross(dirv, u)
            waves = [[(rnd.uniform(0.6, 3.2), rnd.uniform(0.0, 2.0 * math.pi),
                       rnd.uniform(-1.0, 1.0)) for _ in range(3)]
                     for _axis in range(2)]
            # each strand leans its own way, so a burst fans out in flight
            bow_u, bow_w = rnd.uniform(-1.0, 1.0), rnd.uniform(-1.0, 1.0)

            # the lob: world-up component perpendicular to the flight line, so
            # the strand rides over the straight path and drops onto the hit
            upw = np.array([0.0, 0.0, 1.0]) - dirv * float(dirv[2])
            nu = float(np.linalg.norm(upw))
            upw = upw / nu if nu > 1e-6 else u
            arc_h = p.shot_arc * L * 0.35 * rnd.uniform(0.75, 1.25)
            hook = rnd.uniform(-1.0, 1.0)

            def wander(t, axis):
                v = sum(amp * math.sin(math.pi * t * freq + ph)
                        for freq, ph, amp in waves[axis])
                return v / 3.0

            idx, arrive = [], []
            for s in range(nseg + 1):
                t = ts_all[s]
                # t**1.8 skews the lob's peak to ~0.68 of the way out: shallow
                # off the muzzle, steep climb, then the drop onto the hit
                lob = math.sin(math.pi * t ** 1.8)
                own = muzzle + (end - muzzle) * t
                if 0 < s < nseg:                 # never shift the two anchors
                    # Everything below pushes the strand sideways off the
                    # flight line, and right before the impact point that
                    # buries the last span in the surface it is landing on.
                    # Taper it out over the final stretch: silk straightens
                    # as it lands anyway.
                    land = min(1.0, (1.0 - t) / 0.2) if stick else 1.0
                    own = own + upw * (lob * arc_h * land) \
                              + u * (lob * arc_h * 0.3 * hook * land)
                    env = (math.sin(math.pi * t) * p.shot_whip * L * 0.12
                           * land)
                    own = own + u * (env * (wander(t, 0) + bow_u * 0.6)) \
                              + w * (env * (wander(t, 1) + bow_w * 0.6))
                    own[2] -= math.sin(math.pi * t) * L * p.shot_slack * land
                    own += (np.array([rnd.uniform(-1, 1) for _ in range(3)])
                            * p.jitter * 0.01 * L * land)
                b = 1.0 if s == nseg else opened(t)
                if b < 1.0:
                    # still (partly) inside the travelling clot: braided round
                    # the rope's axis, with the bundle swelling and pinching
                    # along its length so it reads knotted rather than spun
                    aa = c_ph + twist * t
                    bulge = 1.0 + 0.4 * math.sin(math.pi * t * 3.0 + c_ph)
                    fib = 1.0 + 0.55 * math.sin(f_freq * math.pi * t + f_ph)
                    off = (e1_c * math.cos(aa) + e2_c * math.sin(aa)) \
                        * (c_rad * bulge * fib)
                    co = (rope(t, lob) + off) * (1.0 - b) + own * b
                else:
                    co = own
                if 0 < s < nseg:
                    # after the clot blend, not before: the rope's centre
                    # line runs from the burst's mean muzzle to its mean
                    # landing point and thinks nothing of going straight
                    # through the target. Anchors are left alone — the
                    # muzzle belongs to the emitter, the tip is already
                    # sitting on the surface it hit.
                    co = outside(co)
                pin = (s == 0) or (s == nseg and stick)
                at = fire + flight * t
                idx.append(add_vert(co, at, pin, muzzle_end=(s == 0)))
                arrive.append(at)
                if s:
                    segs.append([idx[-2], idx[-1]])
                    if s <= clot_s:
                        # Inside the travelling clot. The braid needs eight
                        # points per turn of Clot Twist, which makes these
                        # segments several times shorter than the fan's, and
                        # tearing measures strain against the segment — so
                        # any jostle snapped the rope along its own length.
                        # A cord of fluid should not be coming apart there
                        # anyway; it opens into strands, it does not fray.
                        # Same reasoning as the binder threads below.
                        binders.append((idx[-2], idx[-1]))
            # Shortcut constraints across the braid: the coarse chain Clot
            # Smooth 1 would have built, kept alongside the subdivided one.
            #
            # The solver relaxes positions, so a correction travels about one
            # edge per iteration. Cutting the cord five times finer put five
            # times as many edges between the muzzle and the tip, and with
            # Iterations fixed the pull thinned out over that distance: the
            # rope hung in a catenary at a Tension that used to hold it
            # straight, and the whipping drooped off it in loops. These span
            # `tie` points each, so tension crosses the cord in exactly the
            # number of hops it did before the dial existed.
            #
            # They are geometry too, but they are chords across a few
            # millimetres of a helix that is itself millimetres wide — they
            # sit inside the cord, alongside the fibre they shadow, the same
            # place the binder threads already live.
            if tie > 1:
                for s in range(0, clot_s, tie):
                    segs.append([idx[s], idx[s + tie]])
                    binders.append((idx[s], idx[s + tie]))
            # angle around the burst axis, so "neighbouring" strands are known
            # and ring threads can be strung between them
            e2 = np.cross(ax_c, up_c)
            ang_c = math.atan2(float(np.dot(dirv, e2)),
                               float(np.dot(dirv, up_c)))
            strands.append((idx, arrive, ang_c))
            if stick:
                add_splat(idx[-1], end, hit_n, arrive[-1])

        # ---- webbing -------------------------------------------------
        # The strands are the radials; this knits them into something that
        # reads as a spider web rather than a fan of parallel curves:
        #   * ring threads run between angularly neighbouring strands at a
        #     similar distance out, the concentric pass of a real orb web
        #   * bridge threads hop to whichever strand is actually nearest,
        #     sometimes chaining on to a third the irregular part
        # Nothing is strung inside the clot: while the burst is still one mass
        # a cross thread would just be a chord through overlapping strands, and
        # those repeated chords are what made the geometry look stamped out.
        def link(va, vb, extra=0.0):
            """Silk between two existing points, sagging under its own weight.
            Born once both ends exist."""
            A, B = verts[va], verts[vb]
            span = float(np.linalg.norm(B - A))
            if span < 1e-4:
                return
            born = max(times[va], times[vb]) + extra
            sub = max(p.detail, 1) + 1
            droop = span * max(p.shot_slack, 0.04) * rnd.uniform(0.6, 2.2)
            prev = va
            inner = []
            for s in range(1, sub):
                t = s / sub
                co = A + (B - A) * t
                co[2] -= math.sin(math.pi * t) * droop
                co += (np.array([rnd.uniform(-1, 1) for _ in range(3)])
                       * p.jitter * 0.03 * span)
                co = outside(co)
                ni = add_vert(co, born)
                segs.append([prev, ni])
                prev = ni
                inner.append(ni)
            segs.append([prev, vb])
            # loose fibres trailing off the thread every junction in a real
            # web frays, and it is most of what makes one read as silk
            if inner and rnd.random() < 0.4:
                root = rnd.choice(inner)
                d = _rand_unit(rnd) * span * rnd.uniform(0.06, 0.22)
                prev2 = root
                for k in range(2):
                    co = verts[root] + d * ((k + 1) * 0.5)
                    co[2] -= span * 0.015 * (k + 1)
                    nv = add_vert(outside(co), times[root])
                    segs.append([prev2, nv])
                    prev2 = nv

        # ---- rope: lash the clot together ----------------------------
        # Bunching the strands at build time is not enough once the
        # solver runs, gravity and the constraints pull them apart into a
        # ribbon. Short binder threads between neighbours at every clot
        # segment (plus a few chords across the bundle) hold the mass
        # together as one rope, and since silk only pulls they never push
        # the strands apart.
        if len(strands) > 1 and clot_s > 1:
            ring = sorted(range(len(strands)), key=lambda k: strands[k][2])

            # Whipping: threads spiralling around the outside of the bundle,
            # tied to whichever fibre they pass. This is how silk (and rope)
            # actually holds together, and it reads as one cord. A ladder of
            # straight rungs between neighbours binds just as well but renders
            # as the cross-bars of a cable harness.
            for _wi in range(max(2, len(strands) // 6)):
                ph = rnd.uniform(0.0, 2.0 * math.pi)
                turns = p.shot_clot_twist + rnd.uniform(1.5, 4.0)
                rad_k = rnd.uniform(1.02, 1.3)
                prev = None
                for s in range(0, clot_s + 1):
                    t = ts_all[s]
                    aa = ph + turns * 2.0 * math.pi * (t / max(clot, 1e-6))
                    lob = math.sin(math.pi * t ** 1.8)
                    co = rope(t, lob) + (
                        e1_c * math.cos(aa)
                        + e2_c * math.sin(aa)) * (clot_r * rad_k)
                    born = times[strands[ring[0]][0][s]]
                    vi = add_vert(co, born, s == 0, muzzle_end=(s == 0))
                    if prev is not None:
                        segs.append([prev, vi])
                    prev = vi
                    # Bite onto the nearest fibre that tie is what binds.
                    # Every second point, not every second station: this
                    # thread hangs between its bites, and what it hangs by
                    # is the number of edges in the gap, not their length.
                    # Strided with Clot Smooth it drooped off the cord in
                    # visible loops.
                    if s % 2 == 0:
                        best, bd = None, 1e18
                        for a in ring:
                            va = strands[a][0][s]
                            d = float(np.linalg.norm(verts[va] - co))
                            if d < bd:
                                best, bd = va, d
                        if best is not None:
                            segs.append([vi, best])
                            binders.append((vi, best))

            # Ties between neighbouring fibres at every station. These are
            # what actually holds the cord: they are short, so radial
            # separation stretches them immediately. Diagonal ties along the
            # bundle look nicer but barely constrain anything their length
            # is dominated by the axial span, so fibres drift centimetres
            # before they pull. Keeping Clot Thickness small hides them.
            for pos, a in enumerate(ring):
                b_i = ring[(pos + 1) % len(ring)]
                if a == b_i:
                    continue
                for s in range(tie, clot_s + 1, tie):
                    va, vb = strands[a][0][s], strands[b_i][0][s]
                    segs.append([va, vb])
                    binders.append((va, vb))

            # chords straight across the bundle at every station. Neighbour
            # ties alone leave the cross-section free to inflate each
            # fibre only feels its two neighbours, and 5% of slack per link
            # adds up around the ring. A chord spans the diameter, so it
            # caps the thickness.
            # (`opp`, not `half`: the spread half-angle above is still needed
            # by the next burst)
            opp = max(len(ring) // 2, 1)
            for s in range(tie, clot_s + 1, tie):
                for k in rnd.sample(range(len(ring)),
                                    min(len(ring), max(2, len(ring) // 3))):
                    a = ring[k]
                    b_i = ring[(k + opp) % len(ring)]
                    if a == b_i:
                        continue
                    va, vb = strands[a][0][s], strands[b_i][0][s]
                    segs.append([va, vb])
                    binders.append((va, vb))

        if len(strands) > 1 and p.shot_tangle > 0:
            # only the opened-out part of each strand can carry webbing
            cand = list(range(open_s, nseg))
            by_angle = sorted(range(len(strands)), key=lambda k: strands[k][2])

            if cand:
                # pool of attachable points for the nearest-neighbour search
                pool_v, pool_owner = [], []
                for si, (idx_s, _arr, _ang) in enumerate(strands):
                    for s in cand:
                        pool_v.append(idx_s[s])
                        pool_owner.append(si)
                P = np.stack([verts[v] for v in pool_v])
                owner = np.asarray(pool_owner)

                rings = int(round(p.shot_tangle * 0.55))
                for k in range(p.shot_tangle):
                    if k < rings:
                        # concentric: neighbour strand, similar distance out
                        j = rnd.randrange(len(by_angle))
                        a = by_angle[j]
                        b = by_angle[(j + 1) % len(by_angle)]
                        if a == b:
                            continue
                        sa = rnd.choice(cand)
                        sb = min(max(sa + rnd.randint(-1, 1), cand[0]),
                                 cand[-1])
                        link(strands[a][0][sa], strands[b][0][sb],
                             rnd.uniform(0.0, 1.5))
                    else:
                        # bridge: reach for the nearest point on another strand
                        src = rnd.randrange(len(pool_v))
                        d = np.linalg.norm(P - P[src], axis=1)
                        d[owner == owner[src]] = np.inf
                        if not np.isfinite(d).any():
                            continue
                        # partition, not a full sort: only the three nearest
                        # matter, and this runs once per cross thread
                        # sorting the whole pool put an n log n inside the
                        # loop for nothing
                        if d.size > 3:
                            near = np.argpartition(d, 3)[:3]
                        else:
                            near = np.argsort(d)[:3]
                        near = near[np.isfinite(d[near])]
                        if near.size == 0:
                            continue
                        dst = int(rnd.choice(near))
                        link(pool_v[src], pool_v[dst], rnd.uniform(0.0, 1.5))
                        # a third of them carry on to yet another strand, which
                        # is what builds junctions instead of isolated chords
                        if rnd.random() < 0.35:
                            d2 = np.linalg.norm(P - P[dst], axis=1)
                            d2[owner == owner[dst]] = np.inf
                            d2[owner == owner[src]] = np.inf
                            if np.isfinite(d2).any():
                                link(pool_v[dst],
                                     pool_v[int(np.argmin(d2))],
                                     rnd.uniform(0.0, 2.0))

    if not segs:
        return None

    bm = bmesh.new()
    bverts = [bm.verts.new(tuple(co)) for co in verts]
    for ia, ib in segs:
        if ia == ib:
            continue
        try:
            bm.edges.new((bverts[ia], bverts[ib]))
        except ValueError:
            pass
    bm.verts.index_update()
    mesh_idx = [v.index for v in bverts]

    me = bpy.data.meshes.new("Web Shot")
    bm.to_mesh(me)
    bm.free()

    pin_attr = me.attributes.new(A_PIN, 'BOOLEAN', 'POINT')
    for i in pinned:
        pin_attr.data[mesh_idx[i]].value = True
    tarr = np.zeros(len(verts), dtype=np.float32)
    for i, mi in enumerate(mesh_idx):
        tarr[mi] = times[i]
    me.attributes.new(A_SHOT, 'FLOAT', 'POINT').data.foreach_set(
        "value", tarr)

    # Muzzle anchors ride the emitter. The GPU solver carries them with its
    # transform from the frame they fire onward the same mechanism that
    # keeps an impact point stuck to the geometry it hit so the strands
    # trail a moving emitter instead of hanging where they left it.
    if emit is not None and p.shot_stick_emitter and muzzles:
        marr = np.zeros(len(verts), dtype=np.bool_)
        for i in muzzles:
            marr[mesh_idx[i]] = True
        me.attributes.new(A_EMIT, 'BOOLEAN', 'POINT').data.foreach_set(
            "value", marr)
        me[P_EMITTER] = emit.name
        # Where the emitter stood when each volley went off, keyed by the
        # fire frame those muzzles carry in A_SHOT. Baked here so the solver
        # rides them on the offsets the web was actually built from — left
        # to re-derive the emitter's animation itself it could only read
        # location F-curves, and would drift on any rig, constraint or
        # driver that this build resolved properly.
        me[P_EMIT_AT] = json.dumps(
            [[f] + [float(c) for c in emit_at[f]]
             for f in sorted(emit_at)])

    # Everything inside the travelling clot: the binder threads, which are
    # only millimetres long, and the strand segments themselves, which the
    # braid's point density makes short. Either way a jostle passes the tear
    # threshold in relative terms and the cord bursts apart. Flag the lot
    # unbreakable the clot opens into strands, it does not fray.
    if binders:
        want = {frozenset((mesh_idx[a], mesh_idx[b])) for a, b in binders}
        flags = np.zeros(len(me.edges), dtype=np.bool_)
        for ei, e in enumerate(me.edges):
            if frozenset((e.vertices[0], e.vertices[1])) in want:
                flags[ei] = True
        me.attributes.new(A_NOTEAR, 'BOOLEAN', 'EDGE').data.foreach_set(
            "value", flags)

    return me, "Web Shot"


class ARN_OT_generate_web(Operator):
    """Generate a natural orb web (anchor endpoints pre-pinned)"""
    bl_idname = "arachne.generate_web"
    bl_label = "Generate Web"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        p = context.scene.swf_web
        env = [o for o in context.selected_objects
               if o.type == 'MESH' and not o.get("swf_web")]
        obj = build_web_object(context, p, env)
        if obj is None:
            self.report({'ERROR'},
                        "Nothing to build, Chaotic Cobweb needs selected "
                        "mesh geometry to anchor to (select a corner/prop, "
                        "then generate); Web Shot needs at least one shot "
                        "that travels a nonzero distance.")
            return {'CANCELLED'}
        # remember the anchor geometry and track this web so Live Update
        # can rebuild it in place as parameters change
        obj["swf_env"] = json.dumps([o.name for o in env])
        p.live_obj = obj
        # baseline the host transforms now — generating tags the depsgraph,
        # and unseen hosts there would read as a drag and rebuild instantly
        from .gpu_solver import note_hosts
        note_hosts(p)
        return {'FINISHED'}


classes = (ARN_WebProps, ARN_OT_generate_web)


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
    # a pointer property referencing a ghost class blocks its eviction
    # clear the pointer first, then classes can be safely re-registered
    if hasattr(bpy.types.Scene, "swf_web"):
        try:
            del bpy.types.Scene.swf_web
        except Exception:
            pass
    for c in classes:
        _safe_register(c)
    bpy.types.Scene.swf_web = bpy.props.PointerProperty(type=ARN_WebProps)


def unregister():
    del bpy.types.Scene.swf_web
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
