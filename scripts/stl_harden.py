"""Collision-free, concave-safe triangulation and float32 STL hardening for watertight native-mm exports.

Importable as a module:
    from stl_harden import safe_triangulate_and_stl_harden, configure_mm_blend_scene

Or runnable standalone via Blender CLI (converts/hardens to native mm .blend + binary .stl):
    blender --background --python-exit-code 1 --python stl_harden.py -- \
        --input repaired.blend --target-height-mm 1450 \
        --output-blend repaired-1450mm.blend --output-stl repaired-1450mm.stl
"""
import argparse
import math
import os
import struct
import sys
import bpy
import bmesh
from mathutils import Vector


def _f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def _concave_safe_triangulate_ngons(bm):
    """Triangulate >4-vert N-gons without folding across concave notches or creating chord collisions.

    - Concave N-gons (reflex vertex present, e.g. circular cap notched by a boolean cylinder/thumb):
      triangulated in vertex-disjoint batches using BEAUTY ear-clipping (dynamic pre-existing chord check),
      so triangles never fold back coplanarly over the concave notch.
    - Convex N-gons: poked with a fresh center vertex (guaranteed interior, zero chord collisions).
    """
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if not ngons:
        return

    concave_ngons = []
    convex_ngons = []
    for f in ngons:
        n = f.normal
        if n.length < 1e-9:
            concave_ngons.append(f)
            continue
        n = n.normalized()
        lvs = [lp.vert.co for lp in f.loops]
        k = len(lvs)
        is_concave = False
        for i in range(k):
            e1 = lvs[i] - lvs[i - 1]
            e2 = lvs[(i + 1) % k] - lvs[i]
            if e1.cross(e2).dot(n) < -1e-10:
                is_concave = True
                break
        if is_concave:
            concave_ngons.append(f)
        else:
            convex_ngons.append(f)

    concave_tri = 0
    concave_poke = 0
    remaining = list(concave_ngons)
    rounds = 0
    while remaining:
        rounds += 1
        batch_tri = []
        batch_poke = []
        used_verts = set()
        next_rem = []
        for f in remaining:
            if not f.is_valid:
                continue
            f_vset = set(f.verts)
            if f_vset & used_verts:
                next_rem.append(f)
                continue
            f_eset = set(f.edges)
            has_chord = any(
                (e not in f_eset and e.other_vert(v) in f_vset)
                for v in f.verts
                for e in v.link_edges
            )
            if not has_chord:
                batch_tri.append(f)
                used_verts.update(f_vset)
            else:
                batch_poke.append(f)
        if batch_tri:
            bmesh.ops.triangulate(bm, faces=batch_tri, quad_method="BEAUTY", ngon_method="BEAUTY")
            concave_tri += len(batch_tri)
        if batch_poke:
            bmesh.ops.poke(bm, faces=batch_poke)
            concave_poke += len(batch_poke)
        if not batch_tri and not batch_poke:
            break
        remaining = next_rem

    valid_convex = [f for f in convex_ngons if f.is_valid]
    if valid_convex:
        bmesh.ops.poke(bm, faces=valid_convex)

    print(
        f"STL harden N-gons: total={len(ngons)}, rounds={rounds}, "
        f"concave_BEAUTY={concave_tri}, concave_poke={concave_poke}, convex_poke={len(valid_convex)}"
    )


def configure_mm_blend_scene(obj, target_height_mm=None, center_xy=True, ground_z=True):
    """Normalize obj to native mm (1 Blender unit = 1 mm) and configure Blender scene/VIEW_3D for mm 3D printing.

    Sets Metric Millimeters (scale_length=0.001), adjusts VIEW_3D clip_start/clip_end/grid_scale so large
    300mm-2000mm+ sculptures are immediately visible and centered on open, and guarantees default manual
    File -> Export -> STL (global_scale=1.0, use_scene_unit=False) writes native mm coordinates directly.
    """
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    cur_h = max(max(zs) - min(zs), 1e-9) if zs else 1.0
    sc = (float(target_height_mm) / cur_h) if target_height_mm is not None else 1.0
    cx = 0.5 * (min(xs) + max(xs)) if (center_xy and xs) else 0.0
    cy = 0.5 * (min(ys) + max(ys)) if (center_xy and ys) else 0.0
    minz = min(zs) if (ground_z and zs) else 0.0

    if target_height_mm is not None or center_xy or ground_z:
        for v in bm.verts:
            v.co.x = (v.co.x - cx) * sc
            v.co.y = (v.co.y - cy) * sc
            v.co.z = (v.co.z - minz) * sc
        bm.to_mesh(obj.data)
        obj.data.update()
    bm.free()

    h_mm = cur_h * sc
    scn = bpy.context.scene
    scn.unit_settings.system = "METRIC"
    scn.unit_settings.length_unit = "MILLIMETERS"
    scn.unit_settings.scale_length = 0.001

    clip_start = 1.0
    clip_end = max(100000.0, 50.0 * h_mm)
    v3d_cnt = 0
    for scr in bpy.data.screens:
        for area in scr.areas:
            if area.type == "VIEW_3D":
                for sp in area.spaces:
                    if sp.type == "VIEW_3D":
                        v3d_cnt += 1
                        sp.clip_start = clip_start
                        sp.clip_end = clip_end
                        sp.overlay.grid_scale = 0.001
                        if sp.region_3d is not None:
                            sp.region_3d.view_location = Vector((0.0, 0.0, 0.5 * h_mm))
                            sp.region_3d.view_distance = max(200.0, 2.6 * h_mm)

    for cam in bpy.data.cameras:
        cam.clip_start = clip_start
        cam.clip_end = clip_end

    print(
        f"Configured native-mm Blender scene: H={h_mm:.3f}mm | "
        f"unit=(METRIC, MILLIMETERS, scale_length=0.001) | "
        f"VIEW_3D_spaces={v3d_cnt} (clip=[{clip_start:.1f}, {clip_end:.1f}]mm)"
    )
    return h_mm


def safe_triangulate_and_stl_harden(
    bm, nudge_m=None, area_tol=None, max_rounds=5, mark_sharp_angle_deg=35.0, unit="auto"
):
    """Triangulate a 2-manifold bmesh without foldovers or chord collisions, then prevent float32 STL welding/degeneracy.

    Supports both native millimeter coordinates (unit='mm', default for 3D printing, H > 10) and legacy meter
    coordinates (unit='m', H <= 10). In 'auto' mode, meshes with Z height > 10.0 are treated as millimeters.
    """
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    zs = [v.co.z for v in bm.verts]
    h = max(zs) - min(zs) if zs else 1.0
    if unit == "auto":
        resolved_unit = "mm" if h > 10.0 else "m"
    elif unit in ("mm", "m"):
        resolved_unit = unit
    else:
        raise ValueError(f"Unsupported unit '{unit}': expected 'auto', 'mm', or 'm'.")

    if nudge_m is None:
        if resolved_unit == "mm":
            # Scale-adaptive micron nudge in mm (0.005mm..0.025mm = 5um..25um; exceeds Magics ~0.005-0.01mm weld tol)
            nudge = max(0.005, min(0.025, 1.5e-5 * h))
        else:
            # Legacy meter-unit nudge (5um..25um in meters)
            nudge = max(5e-6, min(2.5e-5, 1.5e-5 * h))
    else:
        nudge = float(nudge_m)

    if area_tol is None:
        area_tol = 1e-5 if resolved_unit == "mm" else 1e-11

    print(
        f"STL harden init: unit={resolved_unit} H={h:.3f}{resolved_unit} "
        f"nudge={nudge:.6f}{resolved_unit} area_tol={area_tol:.1e}{resolved_unit}^2"
    )

    # 1. Concave-safe N-gon triangulation (vertex-disjoint BEAUTY for concave N-gons, poke for convex N-gons).
    _concave_safe_triangulate_ngons(bm)
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # 2. Classify quads: poke only quads whose diagonal already exists or collides with another quad.
    quads = [f for f in bm.faces if len(f.verts) == 4]
    if quads:
        used_pairs = set()
        q_poke = []
        q_tri = []
        for q in quads:
            vs = q.verts
            p1 = (vs[0], vs[2]) if vs[0].index < vs[2].index else (vs[2], vs[0])
            p2 = (vs[1], vs[3]) if vs[1].index < vs[3].index else (vs[3], vs[1])
            if (
                bm.edges.get(p1) is not None
                or bm.edges.get(p2) is not None
                or p1 in used_pairs
                or p2 in used_pairs
            ):
                q_poke.append(q)
            else:
                used_pairs.add(p1)
                used_pairs.add(p2)
                q_tri.append(q)
        if q_poke:
            bmesh.ops.poke(bm, faces=q_poke)
        if q_tri:
            bmesh.ops.triangulate(bm, faces=q_tri, quad_method="BEAUTY")

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    b_cnt = sum(1 for e in bm.edges if e.is_boundary)
    nm_cnt = sum(1 for e in bm.edges if not e.is_manifold)
    w_cnt = sum(1 for e in bm.edges if e.is_wire)
    assert b_cnt == 0 and nm_cnt == 0 and w_cnt == 0, f"Pre-harden topology failed: b={b_cnt}, nm={nm_cnt}, w={w_cnt}"

    bm.normal_update()

    # 3. Separate float32 vertex collisions and un-degenerate float32 sliver triangles
    for rnd in range(max_rounds):
        seen = {}
        dups = []
        for v in bm.verts:
            k = (_f32(v.co.x), _f32(v.co.y), _f32(v.co.z))
            if k in seen:
                dups.append(v)
            else:
                seen[k] = v
        for v in dups:
            if v.link_faces:
                c = sum((f.calc_center_median() for f in v.link_faces), Vector((0, 0, 0))) / len(v.link_faces)
                d = c - v.co
                v.co += (d.normalized() * nudge) if d.length > 1e-12 else Vector((nudge, nudge * 0.5, -nudge * 0.5))
            else:
                v.co += Vector((nudge, nudge * 0.5, -nudge * 0.5))

        degen_faces = []
        for f in bm.faces:
            vs = f.verts
            p0 = Vector((_f32(vs[0].co.x), _f32(vs[0].co.y), _f32(vs[0].co.z)))
            p1 = Vector((_f32(vs[1].co.x), _f32(vs[1].co.y), _f32(vs[1].co.z)))
            p2 = Vector((_f32(vs[2].co.x), _f32(vs[2].co.y), _f32(vs[2].co.z)))
            if 0.5 * (p1 - p0).cross(p2 - p0).length < area_tol:
                degen_faces.append(f)

        for f in degen_faces:
            vs = list(f.verts)
            lengths = [
                ((vs[1].co - vs[0].co).length, vs[0], vs[1], vs[2]),
                ((vs[2].co - vs[1].co).length, vs[1], vs[2], vs[0]),
                ((vs[0].co - vs[2].co).length, vs[2], vs[0], vs[1]),
            ]
            lengths.sort(key=lambda x: -x[0])
            _, va, vb, v_opp = lengths[0]
            edge_dir = vb.co - va.co
            if edge_dir.length > 1e-12:
                edge_dir.normalize()
                n_ref = v_opp.normal if v_opp.normal.length > 1e-6 else Vector((0, 0, 1))
                perp = edge_dir.cross(n_ref)
                if perp.length < 1e-6:
                    perp = edge_dir.cross(Vector((1, 0, 0)) if abs(edge_dir.x) < 0.9 else Vector((0, 1, 0)))
                perp.normalize()
                v_opp.co += perp * nudge
            else:
                v_opp.co += Vector((nudge, -nudge * 0.5, nudge * 0.5))

        print(f"STL harden round {rnd}: dup32_nudged={len(dups)}, degen32_nudged={len(degen_faces)}")
        if len(dups) == 0 and len(degen_faces) == 0:
            break

    bm.normal_update()

    # Final strict audit
    seen = {}
    dup32 = 0
    for v in bm.verts:
        k = (_f32(v.co.x), _f32(v.co.y), _f32(v.co.z))
        if k in seen:
            dup32 += 1
        else:
            seen[k] = 1

    zero32 = 0
    vol = 0.0
    for f in bm.faces:
        vs = f.verts
        p0 = Vector((_f32(vs[0].co.x), _f32(vs[0].co.y), _f32(vs[0].co.z)))
        p1 = Vector((_f32(vs[1].co.x), _f32(vs[1].co.y), _f32(vs[1].co.z)))
        p2 = Vector((_f32(vs[2].co.x), _f32(vs[2].co.y), _f32(vs[2].co.z)))
        if 0.5 * (p1 - p0).cross(p2 - p0).length < area_tol:
            zero32 += 1
        vol += vs[0].co.dot(vs[1].co.cross(vs[2].co)) / 6.0

    b_cnt = sum(1 for e in bm.edges if e.is_boundary)
    nm_cnt = sum(1 for e in bm.edges if not e.is_manifold)
    w_cnt = sum(1 for e in bm.edges if e.is_wire)
    print(
        f"Hardened bmesh ({resolved_unit}): V={len(bm.verts)} F={len(bm.faces)} "
        f"b={b_cnt} nm={nm_cnt} w={w_cnt} dup32={dup32} zero32={zero32} vol={vol:.6f}{resolved_unit}^3"
    )
    assert b_cnt == 0 and nm_cnt == 0 and w_cnt == 0 and dup32 == 0 and zero32 == 0 and vol > 0

    # 4. Mark sharp edges by dihedral angle for clean Blender viewport shading (zero geometry change; STL unaffected)
    if mark_sharp_angle_deg is not None:
        sharp_rad = math.radians(mark_sharp_angle_deg)
        for e in bm.edges:
            e.smooth = (e.calc_face_angle(0.0) <= sharp_rad)

    return {"verts": len(bm.verts), "faces": len(bm.faces), "vol": vol, "unit": resolved_unit}


def _load_mesh_into_ui_scene(input_path, obj_name=None):
    """Load target mesh into a clean factory UI scene (preserves VIEW_3D screens for clip_end & framing config)."""
    bpy.ops.wm.read_factory_settings(use_empty=False)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".blend":
        with bpy.data.libraries.load(input_path, link=False) as (df, dt):
            dt.objects = list(df.objects)
        mesh_objs = [o for o in dt.objects if o is not None and o.type == "MESH"]
        if not mesh_objs:
            raise RuntimeError(f"No MESH objects found in '{input_path}'.")
        obj = (
            next((o for o in mesh_objs if o.name == obj_name), None)
            if obj_name
            else max(mesh_objs, key=lambda o: len(o.data.polygons))
        )
        if obj is None:
            raise RuntimeError(f"Mesh object '{obj_name}' not found in '{input_path}'.")
        bpy.context.scene.collection.objects.link(obj)
        for o in dt.objects:
            if o is not None and o != obj:
                bpy.data.objects.remove(o, do_unlink=True)
        return obj

    if ext == ".stl":
        bpy.ops.wm.stl_import(filepath=input_path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=input_path)
    else:
        raise ValueError(f"Unsupported input format: {ext}")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No MESH objects imported from '{input_path}'.")
    obj = (
        bpy.data.objects.get(obj_name)
        if obj_name
        else max(meshes, key=lambda o: len(o.data.polygons))
    )
    for o in meshes:
        if o != obj:
            bpy.data.objects.remove(o, do_unlink=True)
    return obj


def _main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(
        description="Harden a closed mesh and export watertight native-mm .blend + binary STL."
    )
    p.add_argument("--input", required=True, help="Input .blend, .stl, or .obj path.")
    p.add_argument("--output-blend", default=None, help="Optional output .blend path.")
    p.add_argument("--output-stl", required=True, help="Output binary .stl path.")
    p.add_argument("--object", default=None, help="Optional mesh object name.")
    p.add_argument(
        "--target-height-mm",
        type=float,
        default=None,
        help="Optional target Z height in native millimeters (e.g. 1450). Normalizes, centers X/Y, grounds Z=0.",
    )
    p.add_argument(
        "--unit",
        choices=["auto", "mm", "m"],
        default="mm",
        help="Coordinate unit for export/hardening (default: mm).",
    )
    p.add_argument(
        "--object-name",
        default=None,
        help="Optional new name for the exported mesh object in .blend.",
    )
    args = p.parse_args(argv)

    obj = _load_mesh_into_ui_scene(args.input, args.object)
    if args.object_name:
        obj.name = args.object_name
        obj.data.name = args.object_name

    if args.unit == "mm" or args.target_height_mm is not None:
        # Auto-convert legacy meter mesh (Z <= 10) to mm (*1000) when --unit mm and --target-height-mm omitted
        zs_pre = [v.co.z for v in obj.data.vertices]
        h_pre = max(zs_pre) - min(zs_pre) if zs_pre else 1.0
        target_mm = args.target_height_mm
        if target_mm is None and args.unit == "mm" and h_pre <= 10.0:
            target_mm = h_pre * 1000.0
            print(f"Auto-scaling legacy meter mesh ({h_pre:.5f}m) to native mm ({target_mm:.3f}mm).")
        configure_mm_blend_scene(obj, target_height_mm=target_mm, center_xy=True, ground_z=True)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    safe_triangulate_and_stl_harden(bm, unit=args.unit)
    bm.to_mesh(obj.data)
    bm.free()

    n_poly = len(obj.data.polygons)
    obj.data.polygons.foreach_set("use_smooth", [True] * n_poly)
    obj.data.update()

    if args.output_blend:
        bpy.ops.wm.save_as_mainfile(filepath=args.output_blend)
        print(f"Saved BLEND: {args.output_blend} ({os.path.getsize(args.output_blend)} bytes)")

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.stl_export(
        filepath=args.output_stl,
        export_selected_objects=True,
        ascii_format=False,
        global_scale=1.0,
        use_scene_unit=False,
    )
    print(f"Saved STL:   {args.output_stl} ({os.path.getsize(args.output_stl)} bytes)")


if __name__ == "__main__":
    _main()
