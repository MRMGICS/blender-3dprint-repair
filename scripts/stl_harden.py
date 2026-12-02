"""Collision-free, concave-safe triangulation and float32 STL hardening for watertight native-mm exports.

Importable as a module:
    from stl_harden import safe_triangulate_and_stl_harden, configure_mm_blend_scene

Or runnable standalone via Blender CLI (hardens to native-mm binary .stl, optional .blend,
and cleans non-manifold pinch vertices such as post-Magics nm_v > 0 artifacts):
    blender --background --python-exit-code 1 --python stl_harden.py -- \
        --input repaired.stl --target-height-mm 1450 \
        --output-stl repaired-1450mm.stl [--output-blend repaired-1450mm.blend]
"""
import argparse
import math
import os
import struct
import sys

import bmesh
import bpy
import mathutils
from mathutils import Vector
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from mesh_utils import clean_pinch_vertices_bmesh, find_close_vertex_pairs_numpy
from timing_log import TimingLogger


def _f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def _concave_safe_triangulate_ngons(bm, max_passes=250):
    """Triangulate >4-vert N-gons without folding across concave notches or creating chord collisions.

    v2 improvements:
    - Tracks only the active >4-vert N-gon subset instead of rescanning millions of faces every pass.
    - Updates normals per active face (f.normal_update()) instead of global bm.normal_update().
    - Dynamic convergence up to max_passes (default 250) and NEVER falls back to poke() on concave N-gons!
    """
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    active_ngons = [f for f in bm.faces if len(f.verts) > 4]
    total_init = len(active_ngons)
    if total_init == 0:
        return

    for f in active_ngons:
        f.normal_update()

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
    chord_splits = 0
    passes = 0

    for pass_idx in range(max_passes):
        active_ngons = [f for f in active_ngons if f.is_valid and len(f.verts) > 4]
        if not active_ngons:
            break
        active_ngons.sort(key=lambda f: -len(f.verts))
        concave = [f for f in active_ngons if _is_concave(f)]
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
            touched_before = {lf for e in chords_to_cut for lf in e.link_faces}
            ret_sub = bmesh.ops.subdivide_edges(bm, edges=list(chords_to_cut), cuts=1)
            chord_splits += len(chords_to_cut)
            active_set = set(active_ngons)
            for f in touched_before:
                if f.is_valid and len(f.verts) > 4:
                    f.normal_update()
                    if f not in active_set:
                        active_ngons.append(f)
                        active_set.add(f)
            for g in ret_sub.get("geom", ()):
                if isinstance(g, bmesh.types.BMFace) and g.is_valid and len(g.verts) > 4:
                    g.normal_update()
                    if g not in active_set:
                        active_ngons.append(g)
                        active_set.add(g)

        if batch_tri:
            valid_b = [f for f in batch_tri if f.is_valid and len(f.verts) > 4]
            if valid_b:
                bmesh.ops.triangulate(bm, faces=valid_b, quad_method="BEAUTY", ngon_method="BEAUTY")
                concave_tri += len(valid_b)

        if not chords_to_cut and not batch_tri:
            break

    # Safety scan for any remaining >4-vert faces
    rem_all = [f for f in bm.faces if f.is_valid and len(f.verts) > 4]
    for f in rem_all:
        f.normal_update()

    # NEVER fall back to poke() on concave N-gons (prevents 180-deg coplanar foldovers!)
    rem_concave = [f for f in rem_all if _is_concave(f)]
    if rem_concave:
        bmesh.ops.triangulate(bm, faces=rem_concave, quad_method="BEAUTY", ngon_method="BEAUTY")

    # Strictly convex >4-vert faces are safe to poke
    valid_convex = [f for f in bm.faces if f.is_valid and len(f.verts) > 4]
    if valid_convex:
        bmesh.ops.poke(bm, faces=valid_convex)

    print(
        f"STL harden N-gons: total={total_init}, passes={passes}, chord_splits={chord_splits}, "
        f"concave_BEAUTY={concave_tri}, rem_concave_BEAUTY={len(rem_concave)}, concave_poke=0, "
        f"convex_poke={len(valid_convex)}"
    )


def configure_mm_blend_scene(obj, target_height_mm=None, center_xy=True, ground_z=True):
    """Normalize obj to native mm (1 Blender unit = 1 mm) and configure Blender scene/VIEW_3D for mm 3D printing.

    Uses fast NumPy foreach_get/foreach_set coordinate scaling (~0.05s on 2.2M vertices).
    """
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    mesh = obj.data
    n_v = len(mesh.vertices)
    if n_v > 0:
        coords = np.empty(n_v * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", coords)
        pts = coords.reshape((n_v, 3)).astype(np.float64)
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        cur_h = max(float(hi[2] - lo[2]), 1e-9)
        sc = (float(target_height_mm) / cur_h) if target_height_mm is not None else 1.0
        cx = 0.5 * float(lo[0] + hi[0]) if center_xy else 0.0
        cy = 0.5 * float(lo[1] + hi[1]) if center_xy else 0.0
        minz = float(lo[2]) if ground_z else 0.0

        if target_height_mm is not None or center_xy or ground_z:
            pts[:, 0] = (pts[:, 0] - cx) * sc
            pts[:, 1] = (pts[:, 1] - cy) * sc
            pts[:, 2] = (pts[:, 2] - minz) * sc
            mesh.vertices.foreach_set("co", pts.astype(np.float32).ravel())
            mesh.update()
        h_mm = cur_h * sc
    else:
        h_mm = float(target_height_mm or 1.0)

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


def _bmesh_coords_f32(bm):
    """Extract float32 (V, 3) coordinates array from bmesh."""
    n_v = len(bm.verts)
    arr = np.fromiter((c for v in bm.verts for c in v.co), dtype=np.float32, count=n_v * 3)
    return arr.reshape((n_v, 3))


def _bmesh_tri_indices(bm):
    """Extract int32 (F, 3) vertex index array from a triangulated bmesh (indices must be up to date)."""
    n_f = len(bm.faces)
    arr = np.fromiter((v.index for f in bm.faces for v in f.verts), dtype=np.int32, count=n_f * 3)
    return arr.reshape((n_f, 3))


def _separate_zero_dist_coplanar(bm, sep_mm, grounded_z0, base_tol):
    """Optionally nudge strictly touching coplanar non-adjacent overlapping faces apart by sep_mm."""
    if not sep_mm or sep_mm <= 0.0:
        return 0
    bm.verts.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    bvh = mathutils.bvhtree.BVHTree.FromBMesh(bm)
    fverts = [tuple(v.index for v in f.verts) for f in bm.faces]
    accum = {}
    pairs_touched = 0
    for fi, fj in bvh.overlap(bvh):
        if fi >= fj:
            continue
        vi, vj = fverts[fi], fverts[fj]
        if vi[0] in vj or vi[1] in vj or vi[2] in vj:
            continue
        f0, f1 = bm.faces[fi], bm.faces[fj]
        n0, n1 = f0.normal, f1.normal
        if abs(n0.dot(n1)) < 0.99:
            continue
        c0 = f0.calc_center_median()
        c1 = f1.calc_center_median()
        if abs((c1 - c0).dot(n0)) > max(0.005, sep_mm):
            continue
        pairs_touched += 1
        for f, nf in ((f0, n0), (f1, n1)):
            for v in f.verts:
                if grounded_z0 and v.co.z <= base_tol:
                    continue
                acc = accum.get(v)
                if acc is None:
                    accum[v] = [1, nf.copy()]
                else:
                    acc[0] += 1
                    acc[1] += nf

    for v, (_, nsum) in accum.items():
        if nsum.length > 1e-6:
            v.co += nsum.normalized() * sep_mm
            if grounded_z0 and v.co.z < 0.0:
                v.co.z = 0.0
    if accum:
        bm.normal_update()
    print(f"Coplanar separation pass ({sep_mm:.4f}mm): pairs={pairs_touched}, verts_nudged={len(accum)}")
    return len(accum)


def safe_triangulate_and_stl_harden(
    bm,
    nudge_m=None,
    area_tol=None,
    max_rounds=15,
    mark_sharp_angle_deg=None,
    unit="auto",
    min_vert_sep_mm=0.0012,
    preserve_z0_base=True,
    fix_pinch_verts=True,
    separate_coplanar_mm=0.0,
):
    """Triangulate a 2-manifold bmesh without foldovers or chord collisions, prevent float32 STL
    degeneracy and Magics implicit vertex welding (< min_vert_sep_mm), detach non-manifold pinch
    vertices (nm_verts), and preserve exact Z=0 grounding.

    v2 performance:
    - Active-set concave-safe N-gon triangulation (zero concave_poke foldovers).
    - NumPy vectorized duplicate/degenerate/volume scans and O(N log N) 8-shift spatial grid hash
      for Magics <0.0012mm proximity separation (~1.5-2.5s on 2.2M vertices).
    - Skips 6M+ edge sharp-angle marking unless mark_sharp_angle_deg is explicitly passed (e.g. for .blend).
    """
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    coords0 = _bmesh_coords_f32(bm)
    if len(coords0) > 0:
        min_z0 = float(coords0[:, 2].min())
        max_z0 = float(coords0[:, 2].max())
        h = max(max_z0 - min_z0, 1e-9)
    else:
        min_z0, h = 0.0, 1.0

    if unit == "auto":
        resolved_unit = "mm" if h > 10.0 else "m"
    elif unit in ("mm", "m"):
        resolved_unit = unit
    else:
        raise ValueError(f"Unsupported unit '{unit}': expected 'auto', 'mm', or 'm'.")

    mm_scale = 1.0 if resolved_unit == "mm" else 0.001
    base_tol = 0.002 * mm_scale
    grounded_z0 = bool(preserve_z0_base and len(coords0) > 0 and abs(min_z0) < 0.5 * mm_scale)

    if nudge_m is None:
        if resolved_unit == "mm":
            nudge = max(0.005, min(0.025, 1.5e-5 * h))
        else:
            nudge = max(5e-6, min(2.5e-5, 1.5e-5 * h))
    else:
        nudge = float(nudge_m)

    if area_tol is None:
        area_tol = 1e-5 if resolved_unit == "mm" else 1e-11

    print(
        f"STL harden init: unit={resolved_unit} H={h:.3f}{resolved_unit} "
        f"nudge={nudge:.6f}{resolved_unit} area_tol={area_tol:.1e}{resolved_unit}^2 grounded_z0={grounded_z0}"
    )

    # 1. Concave-safe N-gon triangulation (active-set chord-splitting BEAUTY; zero concave_poke foldovers).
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

    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Detach any non-manifold pinch vertices (e.g. post-Magics nm_v > 0 or tangential boolean kisses)
    pinch_fixed = 0
    if fix_pinch_verts:
        pinch_fixed = clean_pinch_vertices_bmesh(
            bm,
            sep_mm=max(0.008, float(min_vert_sep_mm or 0.0012) * 4.0) * mm_scale,
            grounded_z0=grounded_z0,
            base_tol=base_tol,
        )
        if pinch_fixed:
            print(f"STL harden pinch cleanup: detached {pinch_fixed} non-manifold vertex(es)")

    b_cnt = sum(1 for e in bm.edges if e.is_boundary)
    nm_cnt = sum(1 for e in bm.edges if not e.is_manifold)
    w_cnt = sum(1 for e in bm.edges if e.is_wire)
    assert b_cnt == 0 and nm_cnt == 0 and w_cnt == 0, f"Pre-harden topology failed: b={b_cnt}, nm={nm_cnt}, w={w_cnt}"

    bm.normal_update()

    def _nudge_bad_face(f, on_base):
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
            ed_n = edge_dir.normalized()
            if on_base:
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

    # 3. Vectorized Round 0 + targeted dirty-set rounds for float32 duplicate vertices & sliver triangles
    bm.verts.index_update()
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    coords = _bmesh_coords_f32(bm)
    x_ord = np.argsort(coords[:, 0])
    sx_init = coords[x_ord, 0].astype(np.float64)
    search_pad = float(max(nudge * 4.0, 0.1 * mm_scale))

    def _find_local_pairs(query_ids, tol_dist):
        """Fast O(|Q| log N) exact neighbor lookup via Round-0 sorted-X slice (avoids full re-sort)."""
        found = {}
        tol_sq = float(tol_dist * tol_dist)
        win = float(tol_dist) + search_pad
        for qi in query_ids:
            p = coords[qi].astype(np.float64)
            lo_i = int(np.searchsorted(sx_init, p[0] - win, side="left"))
            hi_i = int(np.searchsorted(sx_init, p[0] + win, side="right"))
            if hi_i <= lo_i:
                continue
            cand = x_ord[lo_i:hi_i]
            sub = coords[cand].astype(np.float64)
            diff = sub - p
            mask = (
                (np.abs(diff[:, 0]) <= tol_dist)
                & (np.abs(diff[:, 1]) <= tol_dist)
                & (np.abs(diff[:, 2]) <= tol_dist)
            )
            hits = cand[mask]
            for hj in hits.tolist():
                if hj == qi:
                    continue
                d = coords[hj].astype(np.float64) - p
                d2 = float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
                if d2 <= tol_sq:
                    a, b = (qi, hj) if qi < hj else (hj, qi)
                    if (a, b) not in found:
                        found[(a, b)] = math.sqrt(d2)
        return sorted((a, b, dist) for (a, b), dist in found.items())

    dirty_faces = None
    last_moved_ids = set()
    seen_onbase_sets = set()
    for rnd in range(max_rounds):
        if rnd == 0:
            v_order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))
            sc = coords[v_order]
            dup_mask = np.all(sc[1:] == sc[:-1], axis=1) if len(sc) > 1 else np.zeros(0, dtype=bool)
            dup_indices = v_order[1:][dup_mask].tolist()
        elif last_moved_ids:
            dup_pairs = _find_local_pairs(last_moved_ids, 0.0)
            dup_indices = sorted({b for _, b, _ in dup_pairs})
        else:
            dup_indices = []
        dups = [bm.verts[i] for i in dup_indices]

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
            coords[v.index] = (v.co.x, v.co.y, v.co.z)
            moved_verts.add(v)

        degen_faces = []
        zero_area_cnt = 0
        if dirty_faces is None:
            tris = _bmesh_tri_indices(bm)
            p0 = coords[tris[:, 0]].astype(np.float64)
            p1 = coords[tris[:, 1]].astype(np.float64)
            p2 = coords[tris[:, 2]].astype(np.float64)
            cr = np.cross(p1 - p0, p2 - p0)
            areas = 0.5 * np.linalg.norm(cr, axis=1)
            zero_mask = areas < area_tol
            if grounded_z0:
                on_base_mask = (p0[:, 2] <= base_tol) & (p1[:, 2] <= base_tol) & (p2[:, 2] <= base_tol)
                flip_base_mask = (~zero_mask) & on_base_mask & (cr[:, 2] >= 0.0)
            else:
                on_base_mask = np.zeros(len(tris), dtype=bool)
                flip_base_mask = np.zeros(len(tris), dtype=bool)
            zero_ids = np.flatnonzero(zero_mask)
            zero_area_cnt = len(zero_ids)
            for fi in zero_ids.tolist():
                degen_faces.append((bm.faces[fi], bool(on_base_mask[fi])))
            for fi in np.flatnonzero(flip_base_mask).tolist():
                degen_faces.append((bm.faces[fi], True))
        else:
            for f in dirty_faces:
                if not f.is_valid:
                    continue
                vs = f.verts
                p0, p1, p2 = vs[0].co, vs[1].co, vs[2].co
                on_base = grounded_z0 and (p0.z <= base_tol and p1.z <= base_tol and p2.z <= base_tol)
                cr = (p1 - p0).cross(p2 - p0)
                if 0.5 * cr.length < area_tol:
                    zero_area_cnt += 1
                    degen_faces.append((f, on_base))
                elif on_base and cr.z >= 0.0:
                    degen_faces.append((f, True))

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
            for v in f.verts:
                coords[v.index] = (v.co.x, v.co.y, v.co.z)
                moved_verts.add(v)

        print(f"STL harden round {rnd}: dup32_nudged={len(dups)}, degen32_nudged={len(degen_faces)}")
        if len(dups) == 0 and len(degen_faces) == 0:
            break
        last_moved_ids = {v.index for v in moved_verts}
        dirty_faces = {lf for v in moved_verts for lf in v.link_faces}

    # 3B. Fast NumPy 8-shift spatial grid (Round 0) + O(|Q| log N) incremental local check (Rounds 1+)
    clamped_verts = set()
    if grounded_z0:
        for v in bm.verts:
            if v.co.z < 0.0:
                v.co.z = 0.0
                coords[v.index, 2] = 0.0
                clamped_verts.add(v)

    if min_vert_sep_mm and min_vert_sep_mm > 0.0:
        min_sep = float(min_vert_sep_mm) * mm_scale
        target_sep = min_sep * 1.35
        min_step = min_sep * 0.25
        grid_runs = 0
        dirty_prox_faces = {lf for v in clamped_verts for lf in v.link_faces}
        prox_query_ids = None  # None -> full Round-0 grid scan; set -> fast local check
        seen_prox_sets = set()
        for rnd in range(max_rounds):
            close_pairs = []
            moved_prox = set()
            if prox_query_ids is None:
                close_pairs = find_close_vertex_pairs_numpy(coords, min_sep)
                grid_runs += 1
                prox_query_ids = set()
            elif prox_query_ids:
                close_pairs = _find_local_pairs(prox_query_ids, min_sep)
                prox_query_ids = set()

            if close_pairs:
                if rnd == 0:
                    bm.normal_update()
                for i, j, _ in close_pairs:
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
                    coords[i] = (vi.co.x, vi.co.y, vi.co.z)
                    coords[j] = (vj.co.x, vj.co.y, vj.co.z)
                    moved_prox.add(vi)
                    moved_prox.add(vj)

            if moved_prox:
                dirty_prox_faces.update(lf for v in moved_prox for lf in v.link_faces)

            bad_faces = []
            prox_zero_cnt = 0
            for f in dirty_prox_faces:
                if not f.is_valid:
                    continue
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
                for v in f.verts:
                    coords[v.index] = (v.co.x, v.co.y, v.co.z)
                    moved_prox.add(v)
                next_dirty.update(lf for v in f.verts for lf in v.link_faces)

            if close_pairs or bad_faces:
                print(
                    f"Magics proximity/ground round {rnd}: close_pairs(<{min_vert_sep_mm}mm)={len(close_pairs)}, "
                    f"bad_faces={len(bad_faces)} (grid_runs={grid_runs})"
                )
            if not close_pairs and not bad_faces:
                break
            prox_query_ids = {v.index for v in moved_prox}
            dirty_prox_faces = next_dirty

    # 3C. Optional zero-distance coplanar overlap separation (for post-Magics overlapping faces if requested)
    if separate_coplanar_mm and separate_coplanar_mm > 0.0:
        _separate_zero_dist_coplanar(bm, float(separate_coplanar_mm) * mm_scale, grounded_z0, base_tol)

    bm.verts.index_update()
    bm.faces.index_update()
    bm.normal_update()

    # Final vectorized strict audit (direct C float32 coordinates)
    coords_fin = _bmesh_coords_f32(bm)
    tris_fin = _bmesh_tri_indices(bm)
    v_ord_fin = np.lexsort((coords_fin[:, 2], coords_fin[:, 1], coords_fin[:, 0]))
    sc_fin = coords_fin[v_ord_fin]
    dup32 = int(np.count_nonzero(np.all(sc_fin[1:] == sc_fin[:-1], axis=1))) if len(sc_fin) > 1 else 0

    p0 = coords_fin[tris_fin[:, 0]].astype(np.float64)
    p1 = coords_fin[tris_fin[:, 1]].astype(np.float64)
    p2 = coords_fin[tris_fin[:, 2]].astype(np.float64)
    cr = np.cross(p1 - p0, p2 - p0)
    zero32 = int(np.count_nonzero(0.5 * np.linalg.norm(cr, axis=1) < area_tol))
    origin = p0[0] if len(p0) > 0 else np.zeros(3)
    vol = float(np.einsum("ij,ij->i", p0 - origin, np.cross(p1 - origin, p2 - origin)).sum() / 6.0)

    b_cnt = sum(1 for e in bm.edges if e.is_boundary)
    nm_cnt = sum(1 for e in bm.edges if not e.is_manifold)
    nm_verts = sum(1 for v in bm.verts if not v.is_manifold)
    w_cnt = sum(1 for e in bm.edges if e.is_wire)
    min_z_out = float(coords_fin[:, 2].min()) if len(coords_fin) > 0 else 0.0
    print(
        f"Hardened bmesh ({resolved_unit}): V={len(bm.verts)} F={len(bm.faces)} "
        f"b={b_cnt} nm={nm_cnt} nm_v={nm_verts} w={w_cnt} dup32={dup32} zero32={zero32} "
        f"min_z={min_z_out:.6f}{resolved_unit} vol={vol:.6f}{resolved_unit}^3"
    )
    assert (
        b_cnt == 0 and nm_cnt == 0 and nm_verts == 0 and w_cnt == 0 and dup32 == 0 and zero32 == 0 and vol > 0
    ), f"Post-harden audit FAILED: b={b_cnt}, nm={nm_cnt}, nm_v={nm_verts}, w={w_cnt}, dup32={dup32}, zero32={zero32}, vol={vol}"

    # 4. Mark sharp edges ONLY when requested (e.g. saving .blend; STL carries no edge-smooth flags)
    if mark_sharp_angle_deg is not None:
        sharp_rad = math.radians(mark_sharp_angle_deg)
        for e in bm.edges:
            e.smooth = e.calc_face_angle(0.0) <= sharp_rad

    return {
        "verts": len(bm.verts),
        "faces": len(bm.faces),
        "vol": vol,
        "unit": resolved_unit,
        "min_z": min_z_out,
        "pinch_fixed": pinch_fixed,
    }


def _load_mesh_into_ui_scene(input_path, obj_name=None, need_ui=False):
    """Load target mesh into a clean scene (preserves VIEW_3D screens only when need_ui=True for .blend output)."""
    bpy.ops.wm.read_factory_settings(use_empty=(not need_ui))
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
        bpy.ops.wm.stl_import(filepath=input_path, global_scale=1.0, use_scene_unit=False, use_mesh_validate=False)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=input_path)
    else:
        raise ValueError(f"Unsupported input format: {ext}")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No MESH objects imported from '{input_path}'.")
    obj = bpy.data.objects.get(obj_name) if obj_name else max(meshes, key=lambda o: len(o.data.polygons))
    for o in meshes:
        if o != obj:
            bpy.data.objects.remove(o, do_unlink=True)
    return obj


def _main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(
        description="Harden a closed mesh (incl. pinch-vertex & Magics-proximity protection) and export native-mm binary STL."
    )
    p.add_argument("--input", required=True, help="Input .blend, .stl, or .obj path.")
    p.add_argument("--output-blend", default=None, help="Optional output .blend path (omitted by default).")
    p.add_argument("--output-stl", required=True, help="Output binary .stl path.")
    p.add_argument("--object", default=None, help="Optional mesh object name.")
    p.add_argument(
        "--target-height-mm",
        type=float,
        default=None,
        help="Optional target Z height in native millimeters (e.g. 1450). Normalizes, centers X/Y, grounds Z=0.",
    )
    p.add_argument(
        "--no-recenter",
        action="store_true",
        help="Keep original XY/Z coordinates untouched (useful when cleaning a post-Magics STL in place).",
    )
    p.add_argument(
        "--unit",
        choices=["auto", "mm", "m"],
        default="mm",
        help="Coordinate unit for export/hardening (default: mm).",
    )
    p.add_argument(
        "--post-magics",
        action="store_true",
        help="Surgical post-Magics cleanup mode for blender-3dprint-hollow: detaches nm_v pinch vertices and exact zero-area triangles with minimal 0.002mm nudge without disturbing zero-intersection tight folds.",
    )
    p.add_argument(
        "--separate-coplanar-mm",
        type=float,
        default=0.0,
        help="Optional micron separation (e.g. 0.01) to detach strictly 0-distance coplanar overlaps.",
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
            obj = _load_mesh_into_ui_scene(args.input, args.object, need_ui=bool(args.output_blend))
            if args.object_name:
                obj.name = args.object_name
                obj.data.name = args.object_name

            if (args.unit == "mm" or args.target_height_mm is not None) and not args.no_recenter:
                n_v = len(obj.data.vertices)
                co_tmp = np.empty(n_v * 3, dtype=np.float32)
                obj.data.vertices.foreach_get("co", co_tmp)
                zs_pre = co_tmp.reshape((n_v, 3))[:, 2]
                h_pre = float(zs_pre.max() - zs_pre.min()) if n_v > 0 else 1.0
                target_mm = args.target_height_mm
                if target_mm is None and args.unit == "mm" and h_pre <= 10.0:
                    target_mm = h_pre * 1000.0
                    print(f"Auto-scaling legacy meter mesh ({h_pre:.5f}m) to native mm ({target_mm:.3f}mm).")
                configure_mm_blend_scene(obj, target_height_mm=target_mm, center_xy=True, ground_z=True)

        with tlog.stage("stl_harden", substage="harden_bmesh") as sub_rec:
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            if args.post_magics:
                stats = safe_triangulate_and_stl_harden(
                    bm,
                    nudge_m=0.002,
                    area_tol=1e-12,
                    min_vert_sep_mm=0.0,
                    unit=args.unit,
                    mark_sharp_angle_deg=(35.0 if args.output_blend else None),
                    fix_pinch_verts=True,
                    separate_coplanar_mm=args.separate_coplanar_mm,
                )
            else:
                stats = safe_triangulate_and_stl_harden(
                    bm,
                    unit=args.unit,
                    mark_sharp_angle_deg=(35.0 if args.output_blend else None),
                    fix_pinch_verts=True,
                    separate_coplanar_mm=args.separate_coplanar_mm,
                )
            bm.to_mesh(obj.data)
            bm.free()
            obj.data.update()
            sub_rec.set_meta(verts=stats["verts"], faces=stats["faces"], min_z=round(stats["min_z"], 6))

        with tlog.stage("stl_harden", substage="export_blend_stl") as sub_rec:
            if args.output_blend:
                n_poly = len(obj.data.polygons)
                obj.data.polygons.foreach_set("use_smooth", [True] * n_poly)
                obj.data.update()
                bpy.context.preferences.filepaths.save_version = 0
                bpy.ops.wm.save_as_mainfile(filepath=args.output_blend)
                print(f"Saved BLEND: {args.output_blend} ({os.path.getsize(args.output_blend)} bytes)")

            os.makedirs(os.path.dirname(os.path.abspath(args.output_stl)), exist_ok=True)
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
