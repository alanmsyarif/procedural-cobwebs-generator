# Arachne Demo Scenes (Blender 5.2+ LTS)

Standalone, Zstd-compressed `.blend` files with packed textures, Strandify Geometry Nodes, Cycles AgX lighting, and pre-baked GPU XPBD caches. Every scene opens, plays back, and renders directly in Blender 5.2+ LTS even before installing Arachne. With Arachne installed, click **Free Bake** in `3D View -> Sidebar (N) -> Arachne` to switch back to live GPU simulation or regenerate webs.

| File | Size | Mode & Setup | Included Cameras & Rigs |
|---|---:|---|---|
| `arachne_attic_cobweb_demo.blend` | ~10.0 MB | Chaotic Cobweb (`age = 0.88`, `seed = 23`) on fixed-UV CC0 timber rafters, 48-frame baked GPU cache, 5 packed CC0 textures/HDRI | `Cam_Attic_Wide` (active), `Cam_Macro_Garland`, `Cam_Macro_Pocket`; toggle `Lights_Backlight` vs `Lights_Frontlight` collections |
| `arachne_orb_web_demo.blend` | ~0.9 MB | Anatomical Orb Web (`22` radials, `16` rings, `seed = 11`) with Plateau-Rayleigh glue pearls and procedural garden bokeh, 48-frame baked cache | `Cam_Orb_FullFrame` (active), `Cam_Orb_Macro_1to1` |
| `arachne_web_shot_demo.blend` | ~0.9 MB | Animated 3-burst Web Shot from moving `ShotEmitter` into `AimTargets` collection with `Synth Web` cure shader, 60-frame baked cache | `Cam_WebShot` (active) |

## Quick Usage

1. Open any `.blend` file in Blender 5.2+ LTS and press **Space** to preview the baked simulation or **F12** to render in Cycles.
2. Switch cameras in the Outliner (`Cameras` collection) to inspect 5 cm / 1:1 macro silk, frosted dust motes, or Orb glue pearls.
3. In `arachne_attic_cobweb_demo.blend`, hide `Lights_Backlight` and enable `Lights_Frontlight` to compare grazing backlight against directional daylight on the same mesh.
4. To edit parameters or simulate live with Arachne installed, select the web object, click **Free Bake** in the **Arachne** sidebar tab, rewind to **Frame 1**, and press **Space**.

## Asset Attribution

The packed timber, rusted conduit, and attic environment textures in `arachne_attic_cobweb_demo.blend` (`dark_wooden_planks`, `rusty_metal_02`, `industrial_wooden_attic_2k.hdr`) are CC0 public-domain assets from Poly Haven.
