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
from mathutils.kdtree import KDTree

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
from timing_log import TimingLogger


def _f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def _concave_safe_triangulate_ngons(bm):
    """Triangulate >4-vert N-gons without folding across concave notches or creating chord collisions.

    - Concave N-gons (reflex vertex present, e.g. circular cap notched by a boolean cylinder/thumb or
      coplanar Z=0 bases): processed largest-first in vertex-disjoint batches using BEAUTY ear-clipping.
      When a concave N-gon has pre-existing chord edges between its vertices, those chord edges are
      subdivided (cuts=1) instead of falling back to poke() (which causes 180-deg coplanar foldovers!).
    - Convex N-gons: poked with a fresh center vertex (guaranteed interior, zero chord collisions).
    """
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    total_init = sum(1 for f in bm.faces if len(f.verts) > 4)
    if total_init == 0:
        return

    def _is_concave(f):
        n = f.normal
        if n.length < 1e-9:
            return True
        nn = n.normalized()
        lvs = [lp.vert.co for lp in f.loops]
        k = len(lvs)
        for i in range(k):
            e1 = lvs[i] - lvs[i - 1]
            e2 = lvs[(i + 1) % k] - lvs[i]
            if e1.cross(e2).dot(nn) < -1e-10:
                return True
        return False

    concave_tri = 0
    concave_poke = 0
    chord_splits = 0
    passes = 0

    # Iterative chord-breaking concave BEAUTY loop (largest-first, zero concave_poke foldovers)
    for pass_idx in range(15):
        ngons = sorted([f for f in bm.faces if len(f.verts) > 4], key=lambda f: -len(f.verts))
        concave = [f for f in ngons if _is_concave(f)]
        if not concave:
            break
        passes = pass_idx + 1
        used_verts = set()
        batch_tri = []
        chords_to_cut = set()
        for f in concave:
            f_vset = set(f.verts)
            if f_vset & used_verts:
                continue
            f_eset = set(f.edges)
            chords = [e for v in f.verts for e in v.link_edges if e not in f_eset and e.other_vert(v) in f_vset]
            if chords:
                chords_to_cut.update(chords)
            else:
                batch_tri.append(f)
                used_verts.update(f_vset)

        if chords_to_cut:
            bmesh.ops.subdivide_edges(bm, edges=list(chords_to_cut), cuts=1)
            chord_splits += len(chords_to_cut)
            bm.normal_update()
        if batch_tri:
            valid_b = [f for f in batch_tri if f.is_valid and len(f.verts) > 4]
            if valid_b:
                bmesh.ops.triangulate(bm, faces=valid_b, quad_method="BEAUTY", ngon_method="BEAUTY")
                concave_tri += len(valid_b)
                bm.normal_update()
        if not chords_to_cut and not batch_tri:
            break

    # Defensive fallback if any degenerate concave N-gon remained after 15 passes
    rem_concave = [f for f in bm.faces if len(f.verts) > 4 and _is_concave(f)]
    if rem_concave:
        bmesh.ops.poke(bm, faces=rem_concave)
        concave_poke += len(rem_concave)
        bm.normal_update()

    # Remaining >4-vert faces are strictly convex -> safe to poke
    valid_convex = [f for f in bm.faces if f.is_valid and len(f.verts) > 4]
    if valid_convex:
        bmesh.ops.poke(bm, faces=valid_convex)

    print(
        f"STL harden N-gons: total={total_init}, passes={passes}, chord_splits={chord_splits}, "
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
    bm,
    nudge_m=None,
    area_tol=None,
    max_rounds=15,
    mark_sharp_angle_deg=35.0,
    unit="auto",
    min_vert_sep_mm=0.0012,
    preserve_z0_base=True,
):
    """Triangulate a 2-manifold bmesh without foldovers or chord collisions, prevent float32 STL
    degeneracy and Magics implicit vertex welding (< min_vert_sep_mm), and preserve exact Z=0 grounding.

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

    mm_scale = 1.0 if resolved_unit == "mm" else 0.001
    base_tol = 0.002 * mm_scale
    grounded_z0 = bool(preserve_z0_base and zs and abs(min(zs)) < 0.5 * mm_scale)

    if nudge_m is None:
        if resolved_unit == "mm":
            # Scale-adaptive micron nudge in mm (0.005mm..0.025mm = 5um..25um)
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
        f"nudge={nudge:.6f}{resolved_unit} area_tol={area_tol:.1e}{resolved_unit}^2 grounded_z0={grounded_z0}"
    )

    # 1. Concave-safe N-gon triangulation (chord-free vertex-disjoint BEAUTY for concave, poke for convex).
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

    def _nudge_bad_face(f, on_base):
        vs = list(f.verts)
        # Preserve cyclic order (va, vb, v_opp) so (vb - va) x (v_opp - va) matches face outward normal
        lengths = [
            ((vs[1].co - vs[0].co).length, vs[0], vs[1], vs[2]),
            ((vs[2].co - vs[1].co).length, vs[1], vs[2], vs[0]),
            ((vs[0].co - vs[2].co).length, vs[2], vs[0], vs[1]),
        ]
        lengths.sort(key=lambda x: -x[0])
        _, va, vb, v_opp = lengths[0]
        edge_dir = vb.co - va.co
        if edge_dir.length > 1e-12:
            ed_n = edge_dir.normalized()
            if on_base:
                # Place v_opp strictly on the outward -Z side of va->vb (guaranteed n.z < 0 and Z == 0)
                perp = Vector((0.0, 0.0, -1.0)).cross(ed_n)
                if perp.length < 1e-6:
                    perp = Vector((1.0, 0.0, 0.0))
                perp.normalize()
                t_proj = (v_opp.co - va.co).dot(ed_n)
                foot = va.co + ed_n * t_proj
                v_opp.co = Vector((foot.x + perp.x * nudge, foot.y + perp.y * nudge, 0.0))
            else:
                n_ref = v_opp.normal if v_opp.normal.length > 1e-6 else Vector((0, 0, 1))
                perp = n_ref.cross(ed_n)
                if perp.length < 1e-6:
                    perp = ed_n.cross(Vector((1, 0, 0)) if abs(ed_n.x) < 0.9 else Vector((0, 1, 0)))
                perp.normalize()
                v_opp.co += perp * nudge
        else:
            v_opp.co += Vector((nudge, 0.0, 0.0)) if on_base else Vector((nudge, -nudge * 0.5, nudge * 0.5))
        if grounded_z0 and v_opp.co.z < 0.0:
            v_opp.co.z = 0.0

    # 3. Separate float32 vertex collisions and un-degenerate float32 sliver triangles (preserving Z=0 base).
    # Note: Blender BMVert.co is natively C float32, so direct Vector math matches binary STL float32 exactly
    # while running ~12x faster than per-coordinate struct.pack/unpack; rounds >= 1 scan only dirty faces (<1ms).
    dirty_faces = None
    seen_onbase_sets = set()
    for rnd in range(max_rounds):
        seen = {}
        dups = []
        for v in bm.verts:
            k = (v.co.x, v.co.y, v.co.z)
            if k in seen:
                dups.append(v)
            else:
                seen[k] = v
        moved_verts = set()
        for v in dups:
            on_base_v = grounded_z0 and v.co.z <= base_tol
            if v.link_faces:
                c = sum((f.calc_center_median() for f in v.link_faces), Vector((0, 0, 0))) / len(v.link_faces)
                d = c - v.co
                if on_base_v:
                    d.z = 0.0
                delta = (d.normalized() * nudge) if d.length > 1e-12 else (
                    Vector((nudge, 0.0, 0.0)) if on_base_v else Vector((nudge, nudge * 0.5, -nudge * 0.5))
                )
            else:
                delta = Vector((nudge, 0.0, 0.0)) if on_base_v else Vector((nudge, nudge * 0.5, -nudge * 0.5))
            v.co += delta
            if grounded_z0 and v.co.z < 0.0:
                v.co.z = 0.0
            moved_verts.add(v)

        scan_faces = bm.faces if dirty_faces is None else dirty_faces
        degen_faces = []
        zero_area_cnt = 0
        for f in scan_faces:
            vs = f.verts
            p0, p1, p2 = vs[0].co, vs[1].co, vs[2].co
            on_base = grounded_z0 and (p0.z <= base_tol and p1.z <= base_tol and p2.z <= base_tol)
            cr = (p1 - p0).cross(p2 - p0)
            is_zero = (0.5 * cr.length < area_tol)
            if is_zero:
                zero_area_cnt += 1
                degen_faces.append((f, on_base))
            elif on_base and cr.z >= 0.0:
                degen_faces.append((f, True))

        # Guard against microscopic adjacent Z=0 slivers oscillating (any period) once zero_area_cnt == 0
        if len(dups) == 0 and zero_area_cnt == 0 and len(degen_faces) > 0:
            cur_ids = frozenset(f.index for f, _ in degen_faces)
            if cur_ids in seen_onbase_sets:
                print(
                    f"STL harden round {rnd}: dup32=0, zero32=0; stopping early on "
                    f"{len(degen_faces)} non-degenerate oscillating micro Z=0 face(s)"
                )
                break
            seen_onbase_sets.add(cur_ids)
        else:
            seen_onbase_sets.clear()

        for f, on_base in degen_faces:
            _nudge_bad_face(f, on_base)
            moved_verts.update(f.verts)

        print(f"STL harden round {rnd}: dup32_nudged={len(dups)}, degen32_nudged={len(degen_faces)}")
        if len(dups) == 0 and len(degen_faces) == 0:
            break
        dirty_faces = {lf for v in moved_verts for lf in v.link_faces}

    # 3B. Fast Magics-safe proximity separation (< min_vert_sep_mm) + Z=0 base grounding lock
    # Prevents Materialise Magics' ~0.00003-0.0005mm STL import vertex welding from creating noise shells.
    clamped_verts = set()
    if grounded_z0:
        for v in bm.verts:
            if v.co.z < 0.0:
                v.co.z = 0.0
                clamped_verts.add(v)

    if min_vert_sep_mm and min_vert_sep_mm > 0.0:
        min_sep = float(min_vert_sep_mm) * mm_scale
        target_sep = min_sep * 1.35
        min_step = min_sep * 0.25
        need_kdtree = True
        kd_builds = 0
        dirty_prox_faces = {lf for v in clamped_verts for lf in v.link_faces}
        seen_prox_sets = set()
        for rnd in range(max_rounds):
            close_pairs = []
            moved_prox = set()
            if need_kdtree:
                bm.verts.ensure_lookup_table()
                bm.normal_update()
                kd = KDTree(len(bm.verts))
                for idx_v, v in enumerate(bm.verts):
                    kd.insert(v.co, idx_v)
                kd.balance()
                kd_builds += 1
                for idx_v, v in enumerate(bm.verts):
                    for _, j, dist in kd.find_range(v.co, min_sep):
                        if j > idx_v:
                            close_pairs.append((idx_v, j, dist))
                if not close_pairs:
                    # Skip rebuilding full 800k+ KDTree on subsequent pure bad-face cleanup rounds!
                    need_kdtree = False
                else:
                    for i, j, dist in close_pairs:
                        vi = bm.verts[i]
                        vj = bm.verts[j]
                        d = vi.co - vj.co
                        if d.length > 1e-12:
                            dir_v = d.normalized()
                        elif vi.normal.length > 1e-6:
                            dir_v = vi.normal.normalized()
                        else:
                            dir_v = Vector((1.0, 0.3, 0.2)).normalized()
                        step = max(0.5 * (target_sep - d.length), min_step)
                        di = dir_v * step
                        dj = -dir_v * step
                        if grounded_z0 and vi.co.z <= base_tol:
                            di.z = 0.0
                            if di.length < 1e-12:
                                di = Vector((step, 0.0, 0.0))
                        if grounded_z0 and vj.co.z <= base_tol:
                            dj.z = 0.0
                            if dj.length < 1e-12:
                                dj = Vector((-step, 0.0, 0.0))
                        vi.co += di
                        vj.co += dj
                        if grounded_z0 and vi.co.z < 0.0:
                            vi.co.z = 0.0
                        if grounded_z0 and vj.co.z < 0.0:
                            vj.co.z = 0.0
                        moved_prox.add(vi)
                        moved_prox.add(vj)

            if moved_prox:
                dirty_prox_faces.update(lf for v in moved_prox for lf in v.link_faces)

            bad_faces = []
            prox_zero_cnt = 0
            for f in dirty_prox_faces:
                vs = f.verts
                p0, p1, p2 = vs[0].co, vs[1].co, vs[2].co
                on_base = grounded_z0 and (p0.z <= base_tol and p1.z <= base_tol and p2.z <= base_tol)
                cr = (p1 - p0).cross(p2 - p0)
                if 0.5 * cr.length < area_tol:
                    prox_zero_cnt += 1
                    bad_faces.append((f, on_base))
                elif on_base and cr.z >= 0.0:
                    bad_faces.append((f, True))

            if not close_pairs and prox_zero_cnt == 0 and bad_faces:
                cur_ids = frozenset(f.index for f, _ in bad_faces)
                if cur_ids in seen_prox_sets:
                    break
                seen_prox_sets.add(cur_ids)
            else:
                seen_prox_sets.clear()

            next_dirty = set()
            for f, on_base in bad_faces:
                _nudge_bad_face(f, on_base)
                next_dirty.update(lf for v in f.verts for lf in v.link_faces)

            if close_pairs or bad_faces:
                print(
                    f"Magics proximity/ground round {rnd}: close_pairs(<{min_vert_sep_mm}mm)={len(close_pairs)}, "
                    f"bad_faces={len(bad_faces)} (kd_builds={kd_builds})"
                )
            if not close_pairs and not bad_faces:
                break
            dirty_prox_faces = next_dirty

    bm.normal_update()

    # Final strict audit (direct C float32 coordinates)
    seen = {}
    dup32 = 0
    for v in bm.verts:
        k = (v.co.x, v.co.y, v.co.z)
        if k in seen:
            dup32 += 1
        else:
            seen[k] = 1

    zero32 = 0
    vol = 0.0
    for f in bm.faces:
        vs = f.verts
        p0, p1, p2 = vs[0].co, vs[1].co, vs[2].co
        if 0.5 * (p1 - p0).cross(p2 - p0).length < area_tol:
            zero32 += 1
        vol += p0.dot(p1.cross(p2)) / 6.0

    b_cnt = sum(1 for e in bm.edges if e.is_boundary)
    nm_cnt = sum(1 for e in bm.edges if not e.is_manifold)
    w_cnt = sum(1 for e in bm.edges if e.is_wire)
    min_z_out = min(v.co.z for v in bm.verts) if bm.verts else 0.0
    print(
        f"Hardened bmesh ({resolved_unit}): V={len(bm.verts)} F={len(bm.faces)} "
        f"b={b_cnt} nm={nm_cnt} w={w_cnt} dup32={dup32} zero32={zero32} "
        f"min_z={min_z_out:.6f}{resolved_unit} vol={vol:.6f}{resolved_unit}^3"
    )
    assert b_cnt == 0 and nm_cnt == 0 and w_cnt == 0 and dup32 == 0 and zero32 == 0 and vol > 0

    # 4. Mark sharp edges by dihedral angle for clean Blender viewport shading (zero geometry change; STL unaffected)
    if mark_sharp_angle_deg is not None:
        sharp_rad = math.radians(mark_sharp_angle_deg)
        for e in bm.edges:
            e.smooth = (e.calc_face_angle(0.0) <= sharp_rad)

    return {"verts": len(bm.verts), "faces": len(bm.faces), "vol": vol, "unit": resolved_unit, "min_z": min_z_out}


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
    p.add_argument(
        "--timing-log",
        default=None,
        help="Optional UTF-8 JSONL timing log path (recommended inside scratch/).",
    )
    args = p.parse_args(argv)
    tlog = TimingLogger(args.timing_log)

    with tlog.stage(
        "stl_harden",
        meta={"input": args.input, "output_stl": args.output_stl, "unit": args.unit},
    ) as top_rec:
        with tlog.stage("stl_harden", substage="load_and_normalize"):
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

        with tlog.stage("stl_harden", substage="harden_bmesh") as sub_rec:
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            stats = safe_triangulate_and_stl_harden(bm, unit=args.unit)
            bm.to_mesh(obj.data)
            bm.free()

            n_poly = len(obj.data.polygons)
            obj.data.polygons.foreach_set("use_smooth", [True] * n_poly)
            obj.data.update()
            sub_rec.set_meta(verts=stats["verts"], faces=stats["faces"], min_z=round(stats["min_z"], 6))

        with tlog.stage("stl_harden", substage="export_blend_stl") as sub_rec:
            if args.output_blend:
                bpy.context.preferences.filepaths.save_version = 0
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
            stl_bytes = os.path.getsize(args.output_stl)
            print(f"Saved STL:   {args.output_stl} ({stl_bytes} bytes)")
            sub_rec.set_meta(stl_bytes=stl_bytes)

        top_rec.set_meta(verts=stats["verts"], faces=stats["faces"], unit=stats["unit"])


if __name__ == "__main__":
    _main()
