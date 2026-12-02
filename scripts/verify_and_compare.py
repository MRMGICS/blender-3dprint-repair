"""Automated 4-gate STL watertightness, foldover/sliver detection, bidirectional BVH diff,
2x2 contact-sheet QA renderer, and fast on-demand macro close-up inspector (v2).

Usage (v2 Fast QA reusing diagnose_mesh cache + repair_report):
    blender --background --python-exit-code 1 --python verify_and_compare.py -- \
        --orig-cache scratch/components_cache.blend --stl out/model-已修复-1450mm.stl \
        --repair-report scratch/repair_report.json --diagnosis scratch/diagnosis.json \
        --out-dir out/qa --stl-unit mm --target-height-mm 1450 --timing-log scratch/timing.jsonl

Usage (Legacy direct --orig mode):
    blender --background --python-exit-code 1 --python verify_and_compare.py -- \
        --orig original.obj --stl repaired-1450mm.stl --out-dir ./qa_out \
        --stl-unit mm --target-height-mm 1450

Usage (Fast On-Demand Macro Close-Ups):
    blender --background --python-exit-code 1 --python verify_and_compare.py -- \
        --stl repaired-1450mm.stl --out-dir ./qa_out --closeup-only \
        --closeup "pole_cap=6.5,376.8,504.5,160"
"""
import argparse
import json
import math
import os
import re
import sys
import tempfile
from collections import deque

import bmesh
import bpy
import mathutils
from mathutils import Vector
import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from mesh_utils import (
    find_close_vertex_pairs_numpy,
    numpy_mesh_arrays,
    numpy_mesh_stats,
    stitch_contact_sheet,
)
from timing_log import TimingLogger


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Verify repaired STL and render 2x2 contact-sheet + close-up QA views.")
    p.add_argument("--orig", default=None, help="Original model path (.blend, .obj, or .stl). Optional if --orig-cache or --closeup-only is set.")
    p.add_argument("--orig-cache", default=None, help="Path to components_cache.blend from diagnose_mesh.py (skips OBJ re-import & BFS).")
    p.add_argument("--repair-report", default=None, help="Optional repair_report.json from repair_engine.py (auto-inherits dropped_ids).")
    p.add_argument("--diagnosis", default=None, help="Optional diagnosis.json from diagnose_mesh.py (computes self-intersection net delta).")
    p.add_argument("--stl", required=True, help="Repaired binary .stl path (or .blend when using --closeup-only).")
    p.add_argument("--out-dir", required=True, help="Directory for QA preview PNGs and qa_summary.json.")
    p.add_argument("--summary-out", default=None, help="Optional explicit path for qa_summary.json (default: <out-dir>/qa_summary.json).")
    p.add_argument("--target-height-mm", type=float, default=None, help="Expected Z height in millimeters (recommended, e.g. 1450).")
    p.add_argument("--target-height", type=float, default=None, help="Legacy expected Z height in meters (optional, e.g. 1.45).")
    p.add_argument(
        "--stl-unit",
        choices=["auto", "mm", "m"],
        default="auto",
        help="Coordinate unit of --stl ('auto' detects mm when Z height > 10; pass 'mm' to enforce native mm STL).",
    )
    p.add_argument("--front-axis", choices=["+X", "-X", "+Y", "-Y"], default="+X", help="Model front facing axis.")
    p.add_argument("--protrusion-warn-mm", type=float, default=None, help="Threshold in mm for reverse protrusion report.")
    p.add_argument(
        "--allow-dropped",
        default="",
        help="Comma-separated 1-based original component IDs confirmed as extra unwanted fragments to drop (e.g. '15,42').",
    )
    p.add_argument(
        "--allow-foldovers",
        action="store_true",
        help="Warn instead of hard-failing if Gate 1B detects newly introduced major coplanar 180-deg foldover edges.",
    )
    p.add_argument(
        "--allow-cavities",
        action="store_true",
        help="Warn instead of hard-failing if Gate 1C detects a large narrow enclosed internal cavity.",
    )
    p.add_argument(
        "--join-orig-objects",
        action="store_true",
        help="Join all MESH objects in --orig (except --exclude-orig-objects) for multi-object OBJ/BLEND comparison.",
    )
    p.add_argument(
        "--exclude-orig-objects",
        default="",
        help="Comma-separated object names to exclude from --orig when --join-orig-objects is set (e.g. 'Text').",
    )
    p.add_argument(
        "--check-self-inter",
        action="store_true",
        help="Render qa_self_inter_flat.png when self-intersections exist.",
    )
    p.add_argument(
        "--skip-self-inter",
        action="store_true",
        help="Skip Gate 1D non-adjacent self-intersection audit (ignored when --strict-self-inter is set).",
    )
    p.add_argument(
        "--strict-self-inter",
        action="store_true",
        help="Strict SLA/Magics/hollow tier: hard-fail Gate 1D if any non-adjacent self-intersecting triangle pair exists.",
    )
    p.add_argument(
        "--individual-renders",
        action="store_true",
        help="Legacy mode: save all 10 panoramic views as separate PNG files in addition to contact sheets.",
    )
    p.add_argument(
        "--no-render",
        action="store_true",
        help="Fast numeric-only QA mode: run Gates 1, 1B, 1C, 1D, 2, 3 and skip all PNG rendering.",
    )
    p.add_argument(
        "--timing-log",
        default=None,
        help="Optional UTF-8 JSONL timing log path (recommended inside scratch/).",
    )
    p.add_argument(
        "--closeup",
        action="append",
        default=[],
        help="Repeatable macro close-up target: '[label=]x,y,z[,dist[,dx,dy,dz]]' in --stl coordinate units.",
    )
    p.add_argument(
        "--closeup-only",
        action="store_true",
        help="Fast macro-only mode: skip Gates 1-3 & full views and render only --closeup targets (Smooth + Flat).",
    )
    p.add_argument(
        "--closeup-compare",
        action="store_true",
        help="With --closeup and --orig/--orig-cache: also render an aligned original-model Flat close-up from the same camera.",
    )
    return p.parse_args(argv)


def resolve_stl_unit(stl_unit_arg, r_h):
    if stl_unit_arg == "auto":
        return "mm" if r_h > 10.0 else "m"
    if stl_unit_arg == "mm":
        assert r_h > 10.0, (
            f"GATE 1 FAILED: --stl-unit mm requires native millimeter coordinates (Z height > 10), "
            f"but got Z height={r_h:.5f}. Re-export with stl_harden.py --unit mm!"
        )
        return "mm"
    if stl_unit_arg == "m":
        assert r_h <= 10.0, f"GATE 1 FAILED: --stl-unit m expected meter height <= 10, got {r_h:.3f}."
        return "m"
    raise ValueError(f"Unsupported --stl-unit: {stl_unit_arg}")


def parse_closeup_spec(spec, idx):
    if "=" in spec:
        raw_lbl, coords = spec.split("=", 1)
        label = re.sub(r"[^A-Za-z0-9_\-]+", "_", raw_lbl.strip()).strip("_") or f"{idx}"
    else:
        label = f"{idx}"
        coords = spec
    vals = [float(v.strip()) for v in coords.split(",") if v.strip()]
    if len(vals) not in (3, 4, 7):
        raise ValueError(
            f"Invalid --closeup '{spec}': expected 'x,y,z', 'x,y,z,dist', or 'x,y,z,dist,dx,dy,dz'."
        )
    pt = Vector((vals[0], vals[1], vals[2]))
    dist = vals[3] if len(vals) >= 4 else None
    vdir = Vector((vals[4], vals[5], vals[6])).normalized() if len(vals) == 7 else None
    return label, pt, dist, vdir


def pick_exterior_view_dir(bvh, pt, preferred_n, model_center, up_vec, ray_eps=0.0015):
    candidates = []
    if preferred_n is not None and preferred_n.length > 1e-6:
        n = preferred_n.normalized()
        candidates.extend([n, -n])
    radial = pt - model_center
    if radial.length > 1e-6:
        r_n = radial.normalized()
        candidates.append((r_n + up_vec * 0.35).normalized())
        candidates.append(r_n)
    candidates.extend([up_vec, Vector((1, 0, 0)), Vector((0, 1, 0))])
    for d in candidates:
        if bvh.ray_cast(pt + d * ray_eps, d)[0] is None:
            return d
    return candidates[0]


def front_right_vectors(front_axis):
    f_map = {
        "+X": Vector((1, 0, 0)),
        "-X": Vector((-1, 0, 0)),
        "+Y": Vector((0, 1, 0)),
        "-Y": Vector((0, -1, 0)),
    }
    fwd = f_map[front_axis]
    up = Vector((0, 0, 1))
    right = up.cross(fwd).normalized()
    return fwd, right, up


def point_camera_at(cam_obj, target_pt):
    direction = Vector(target_pt) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_macro_closeup(
    scene, cam_obj, cam_data, rep_obj, orig_obj, label, pt, dist, view_dir, out_dir,
    render_orig=False, r_h=1.0, unit_lbl="mm"
):
    cam_data.lens = 65
    cam_data.clip_start = max(0.001, 0.0005 * r_h)
    cam_data.clip_end = max(1000.0, 25.0 * r_h)
    cam_obj.location = pt + view_dir * dist
    point_camera_at(cam_obj, pt)

    scene.render.resolution_x = 900
    scene.render.resolution_y = 900
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.72, 0.72, 0.74)
    scene.display.shading.show_cavity = True

    rep_obj.hide_render = False
    rep_obj.location = Vector((0, 0, 0))
    if orig_obj is not None:
        orig_obj.hide_render = True

    n_poly = len(rep_obj.data.polygons)
    rep_obj.data.polygons.foreach_set("use_smooth", [True] * n_poly)
    rep_obj.data.update()
    p_smooth = os.path.join(out_dir, f"closeup_{label}_smooth.png")
    scene.render.filepath = p_smooth
    bpy.ops.render.render(write_still=True)

    rep_obj.data.polygons.foreach_set("use_smooth", [False] * n_poly)
    rep_obj.data.update()
    p_flat = os.path.join(out_dir, f"closeup_{label}_flat.png")
    scene.render.filepath = p_flat
    bpy.ops.render.render(write_still=True)
    print(f"Rendered macro: {p_flat} @ {tuple(round(c,2) for c in pt)}, dist={dist:.2f}{unit_lbl}")

    if render_orig and orig_obj is not None:
        rep_obj.hide_render = True
        orig_obj.hide_render = False
        orig_obj.location = Vector((0, 0, 0))
        n_orig = len(orig_obj.data.polygons)
        orig_obj.data.polygons.foreach_set("use_smooth", [False] * n_orig)
        orig_obj.data.update()
        p_orig = os.path.join(out_dir, f"closeup_{label}_orig_flat.png")
        scene.render.filepath = p_orig
        bpy.ops.render.render(write_still=True)
        orig_obj.hide_render = True
        rep_obj.hide_render = False


def _finalize_orig_meshes(mesh_objs, join_all=False, exclude_names=None):
    if not mesh_objs:
        raise RuntimeError("No MESH objects found in --orig.")
    excl = {x.strip() for x in (exclude_names or "").split(",") if x.strip()}
    if join_all and len(mesh_objs) > 1:
        kept = [o for o in mesh_objs if o.name not in excl]
        if not kept:
            raise RuntimeError(f"No MESH objects left in --orig after excluding {sorted(excl)}.")
        for o in mesh_objs:
            if o not in kept:
                bpy.data.objects.remove(o, do_unlink=True)
        for o in kept:
            o.modifiers.clear()
            bpy.ops.object.select_all(action="DESELECT")
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        bpy.ops.object.select_all(action="DESELECT")
        for o in kept:
            o.select_set(True)
        active = max(kept, key=lambda o: len(o.data.polygons))
        bpy.context.view_layer.objects.active = active
        if len(kept) > 1:
            bpy.ops.object.join()
        obj = bpy.context.view_layer.objects.active
        bm_tmp = bmesh.new()
        bm_tmp.from_mesh(obj.data)
        wires = [e for e in bm_tmp.edges if e.is_wire]
        if wires:
            bmesh.ops.delete(bm_tmp, geom=wires, context="EDGES")
        orphs = [v for v in bm_tmp.verts if len(v.link_faces) == 0]
        if orphs:
            bmesh.ops.delete(bm_tmp, geom=orphs, context="VERTS")
        bm_tmp.to_mesh(obj.data)
        bm_tmp.free()
        obj.data.update()
        return obj

    obj = max(mesh_objs, key=lambda o: len(o.data.polygons))
    for o in mesh_objs:
        if o != obj:
            bpy.data.objects.remove(o, do_unlink=True)
    obj.modifiers.clear()
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


def load_orig_mesh_data(orig_path, join_all=False, exclude_names=None):
    ext = os.path.splitext(orig_path)[1].lower()
    if ext == ".blend":
        with bpy.data.libraries.load(orig_path, link=False) as (df, dt):
            dt.objects = list(df.objects)
        mesh_objs = [o for o in dt.objects if o is not None and o.type == "MESH"]
        for o in mesh_objs:
            bpy.context.scene.collection.objects.link(o)
        for o in dt.objects:
            if o is not None and o.type != "MESH":
                bpy.data.objects.remove(o, do_unlink=True)
        return _finalize_orig_meshes(mesh_objs, join_all=join_all, exclude_names=exclude_names)
    before_objs = set(bpy.data.objects)
    if ext == ".obj":
        bpy.ops.wm.obj_import(filepath=orig_path)
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=orig_path)
    else:
        raise ValueError(f"Unsupported orig format: {ext}")
    new_meshes = [o for o in bpy.data.objects if o not in before_objs and o.type == "MESH"]
    return _finalize_orig_meshes(new_meshes, join_all=join_all, exclude_names=exclude_names)


def load_orig_from_cache(cache_blend_path):
    """Fast load of pre-split Comp_001..Comp_NNN from components_cache.blend (skips OBJ parse & BFS!).

    Returns (joined_orig_obj, comp_entries) where each entry is (idx_1based, n_faces, is_open_stray, verts_np).
    """
    with bpy.data.libraries.load(cache_blend_path, link=False) as (df, dt):
        dt.objects = [name for name in df.objects if name.startswith("Comp_")]
    comp_objs = []
    for o in dt.objects:
        if o is not None and o.type == "MESH":
            try:
                cid = int(o.name.split("_")[1])
                bpy.context.scene.collection.objects.link(o)
                comp_objs.append((cid, o))
            except (IndexError, ValueError):
                bpy.data.objects.remove(o, do_unlink=True)
    comp_objs.sort(key=lambda t: t[0])
    if not comp_objs:
        raise RuntimeError(f"No Comp_NNN objects found in cache '{cache_blend_path}'.")

    comp_entries = []
    for cid, o in comp_objs:
        v_arr, t_arr = numpy_mesh_arrays(o.data)
        nf = len(o.data.polygons)
        is_stray = False
        if nf <= 20:
            bm_s = bmesh.new()
            bm_s.from_mesh(o.data)
            is_stray = any(e.is_boundary for e in bm_s.edges)
            bm_s.free()
        comp_entries.append({"id": cid, "n_faces": nf, "is_open_stray": is_stray, "verts": v_arr})

    bpy.ops.object.select_all(action="DESELECT")
    for _, o in comp_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = comp_objs[0][1]
    if len(comp_objs) > 1:
        bpy.ops.object.join()
    orig_obj = bpy.context.view_layer.objects.active
    orig_obj.name = "ORIG_CACHED"
    return orig_obj, comp_entries


def align_orig_to_repaired_bbox(orig_obj, r_cx, r_cy, r_minz, r_h):
    n_v = len(orig_obj.data.vertices)
    if n_v == 0:
        return
    co = np.empty(n_v * 3, dtype=np.float32)
    orig_obj.data.vertices.foreach_get("co", co)
    pts = co.reshape((n_v, 3)).astype(np.float64)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    sc = r_h / max(float(hi[2] - lo[2]), 1e-9)
    ocx = 0.5 * float(lo[0] + hi[0])
    ocy = 0.5 * float(lo[1] + hi[1])
    ominz = float(lo[2])
    pts[:, 0] = (pts[:, 0] - ocx) * sc + r_cx
    pts[:, 1] = (pts[:, 1] - ocy) * sc + r_cy
    pts[:, 2] = (pts[:, 2] - ominz) * sc + r_minz
    orig_obj.data.vertices.foreach_set("co", pts.astype(np.float32).ravel())
    orig_obj.data.update()


def run_closeup_only(args):
    if not args.closeup:
        raise ValueError("--closeup-only requires at least one --closeup target.")
    ext = os.path.splitext(args.stl)[1].lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=args.stl)
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        rep_obj = max(meshes, key=lambda o: len(o.data.polygons))
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.stl_import(filepath=args.stl, global_scale=1.0, use_scene_unit=False, use_mesh_validate=False)
        rep_obj = [o for o in bpy.data.objects if o.type == "MESH"][0]

    verts_r, _ = numpy_mesh_arrays(rep_obj.data)
    lo_r, hi_r = verts_r.min(axis=0).astype(np.float64), verts_r.max(axis=0).astype(np.float64)
    r_h = float(hi_r[2] - lo_r[2])
    r_cx = 0.5 * float(lo_r[0] + hi_r[0])
    r_cy = 0.5 * float(lo_r[1] + hi_r[1])
    r_minz = float(lo_r[2])
    center = Vector((r_cx, r_cy, r_minz + 0.5 * r_h))

    bm_rep = bmesh.new()
    bm_rep.from_mesh(rep_obj.data)
    bvh_rep = mathutils.bvhtree.BVHTree.FromBMesh(bm_rep)
    bm_rep.free()

    orig_obj = None
    if args.closeup_compare and (args.orig_cache or args.orig):
        if args.orig_cache and os.path.isfile(args.orig_cache):
            orig_obj, _ = load_orig_from_cache(args.orig_cache)
        elif args.orig:
            orig_obj = load_orig_mesh_data(
                args.orig, join_all=args.join_orig_objects, exclude_names=args.exclude_orig_objects
            )
        if orig_obj is not None:
            align_orig_to_repaired_bbox(orig_obj, r_cx, r_cy, r_minz, r_h)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.image_settings.file_format = "PNG"
    cam_data = bpy.data.cameras.new("CloseupCam")
    cam_obj = bpy.data.objects.new("CloseupCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    stl_unit = resolve_stl_unit(args.stl_unit, r_h)
    coord_to_mm = 1.0 if stl_unit == "mm" else 1000.0
    ray_eps = 1.5 / coord_to_mm

    _, _, up = front_right_vectors(args.front_axis)
    for idx, spec in enumerate(args.closeup, 1):
        label, pt, dist, vdir = parse_closeup_spec(spec, idx)
        if dist is None:
            dist = 0.18 * r_h
        if vdir is None:
            _, n_hit, _, _ = bvh_rep.find_nearest(pt)
            vdir = pick_exterior_view_dir(bvh_rep, pt, n_hit, center, up, ray_eps=ray_eps)
        render_macro_closeup(
            scene, cam_obj, cam_data, rep_obj, orig_obj, label, pt, dist, vdir, args.out_dir,
            render_orig=bool(args.closeup_compare and orig_obj is not None),
            r_h=r_h, unit_lbl=stl_unit,
        )


def _vectorized_gate1b(verts, tris, coord_to_mm, scale_f):
    """Fast NumPy Gate 1B scan: coplanar 180-deg foldovers, extreme slivers, micro-edges, and 1um vertex proximity."""
    area_to_mm2 = coord_to_mm ** 2
    fold_min_area = 0.05 * (scale_f ** 2)
    fold_min_len = 1.0 * scale_f
    fold_sd_tol = 0.01 * scale_f
    fold_major_len = 5.0 * scale_f
    fold_major_area = 1.5 * (scale_f ** 2)
    sliver_min_len = 10.0 * scale_f

    p0 = verts[tris[:, 0]].astype(np.float64)
    p1 = verts[tris[:, 1]].astype(np.float64)
    p2 = verts[tris[:, 2]].astype(np.float64)
    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2
    l0 = np.linalg.norm(e01, axis=1) * coord_to_mm
    l1 = np.linalg.norm(e12, axis=1) * coord_to_mm
    l2 = np.linalg.norm(e20, axis=1) * coord_to_mm

    cr = np.cross(e01, -e20)
    cr_norm = np.linalg.norm(cr, axis=1)
    areas_mm2 = 0.5 * cr_norm * area_to_mm2
    fn = cr / np.where(cr_norm[:, None] > 1e-18, cr_norm[:, None], 1.0)

    # Vectorized extreme sliver check (AR > 5000 & L > sliver_min_len)
    emax = np.maximum(np.maximum(l0, l1), l2)
    emin = np.minimum(np.minimum(l0, l1), l2)
    ar = emax / np.maximum(emin, 1e-9)
    sliv_mask = (emax > sliver_min_len) & (ar > 5000.0)
    extreme_slivers = int(np.count_nonzero(sliv_mask))
    max_sliver_ar = 0.0
    top_sliver = None
    if extreme_slivers > 0:
        sliv_ids = np.flatnonzero(sliv_mask)
        best_fi = int(sliv_ids[np.argmax(ar[sliv_ids])])
        max_sliver_ar = float(ar[best_fi])
        c_sl = (p0[best_fi] + p1[best_fi] + p2[best_fi]) / 3.0
        top_sliver = (max_sliver_ar, float(emax[best_fi]), Vector(c_sl.tolist()), Vector(fn[best_fi].tolist()))

    # Vectorized unique interior edges with opposite face indices (f0, f1) and opposite verts (u0, u1)
    n_f = len(tris)
    f_ids = np.arange(n_f, dtype=np.int32)
    # Half-edges: (a, b, face_id, opp_vert_id)
    he_a = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    he_b = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    he_f = np.concatenate([f_ids, f_ids, f_ids])
    he_u = np.concatenate([tris[:, 2], tris[:, 0], tris[:, 1]])
    e_lo = np.minimum(he_a, he_b)
    e_hi = np.maximum(he_a, he_b)

    order = np.lexsort((e_hi, e_lo))
    e_lo, e_hi, he_f, he_u = e_lo[order], e_hi[order], he_f[order], he_u[order]

    # On a closed manifold mesh, every edge appears exactly twice -> reshape pairs
    is_new = np.empty(len(e_lo), dtype=bool)
    is_new[0] = True
    is_new[1:] = (e_lo[1:] != e_lo[:-1]) | (e_hi[1:] != e_hi[:-1])
    starts = np.flatnonzero(is_new)
    counts = np.diff(np.append(starts, len(e_lo)))
    two_mask = counts == 2
    s2 = starts[two_mask]

    v_a = e_lo[s2]
    v_b = e_hi[s2]
    f0 = he_f[s2]
    f1 = he_f[s2 + 1]
    u0 = he_u[s2]
    u1 = he_u[s2 + 1]

    ed_vec = verts[v_b].astype(np.float64) - verts[v_a].astype(np.float64)
    elen_mm = np.linalg.norm(ed_vec, axis=1) * coord_to_mm
    micro_edges_001mm = int(np.count_nonzero(elen_mm < 0.01))

    # Filter ONLY ~180-deg anti-parallel adjacent faces (usually < 100 out of 6.6M edges!)
    dots = np.einsum("ij,ij->i", fn[f0], fn[f1])
    cand_mask = (dots <= -0.9999) & (elen_mm >= fold_min_len) & (np.minimum(areas_mm2[f0], areas_mm2[f1]) >= fold_min_area)
    cand_ids = np.flatnonzero(cand_mask)

    foldovers = []
    for k in cand_ids.tolist():
        va_co = verts[v_a[k]].astype(np.float64)
        vb_co = verts[v_b[k]].astype(np.float64)
        u0_co = verts[u0[k]].astype(np.float64)
        u1_co = verts[u1[k]].astype(np.float64)
        n0 = fn[f0[k]]
        n1 = fn[f1[k]]
        sd1 = float(np.dot(u1_co - va_co, n0) * coord_to_mm)
        sd0 = float(np.dot(u0_co - va_co, n1) * coord_to_mm)
        if abs(sd1) >= fold_sd_tol or abs(sd0) >= fold_sd_tol:
            continue
        ed = vb_co - va_co
        ed_l = float(np.linalg.norm(ed))
        if ed_l < 1e-12:
            continue
        in_plane_perp = np.cross(n0, ed / ed_l)
        s0 = float(np.dot(u0_co - va_co, in_plane_perp))
        s1 = float(np.dot(u1_co - va_co, in_plane_perp))
        if s0 * s1 <= 0.0:
            continue
        a0_v = float(areas_mm2[f0[k]])
        a1_v = float(areas_mm2[f1[k]])
        c_edge = Vector((0.5 * (va_co + vb_co)).tolist())
        foldovers.append((max(a0_v, a1_v), min(a0_v, a1_v), float(elen_mm[k]), float(dots[k]), sd1, c_edge, Vector(n0.tolist())))

    foldovers.sort(key=lambda x: -x[0])

    # Fast NumPy 1um Magics weld-safety proximity audit
    tol_1um = 0.001 / coord_to_mm
    pairs_1um = len(find_close_vertex_pairs_numpy(verts, tol_1um))

    return {
        "foldovers": foldovers,
        "fold_major_len": fold_major_len,
        "fold_major_area": fold_major_area,
        "sliver_min_len": sliver_min_len,
        "extreme_slivers": extreme_slivers,
        "max_sliver_ar": max_sliver_ar,
        "top_sliver": top_sliver,
        "micro_edges_001mm": micro_edges_001mm,
        "pairs_1um": pairs_1um,
    }


def _is_preexisting_foldover(bvh_orig, orig_face_normals, pt, radius_units):
    """Check whether the original mesh already contains a tight ~180-deg crease within radius_units of pt."""
    hits = bvh_orig.find_nearest_range(pt, radius_units)
    if len(hits) < 2:
        return False
    # Check up to 40 nearest faces for an anti-parallel pair (tight sculpted fold)
    norms = []
    for _, _, fi, _ in hits[:40]:
        if 0 <= fi < len(orig_face_normals):
            n = orig_face_normals[fi]
            if n.length > 1e-6:
                norms.append(n)
    for i in range(len(norms)):
        ni = norms[i]
        for j in range(i + 1, len(norms)):
            if ni.dot(norms[j]) < -0.985:
                return True
    return False


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    tlog = TimingLogger(args.timing_log)

    if args.closeup_only:
        with tlog.stage("verify_closeup", meta={"stl": args.stl, "targets": len(args.closeup)}):
            run_closeup_only(args)
        return

    if not args.orig and not args.orig_cache:
        raise ValueError("Either --orig or --orig-cache is required unless --closeup-only is set.")

    # Auto-inherit dropped IDs from repair_report.json and orig self-inter baseline from diagnosis.json
    allowed_dropped = {int(x.strip()) for x in args.allow_dropped.split(",") if x.strip()}
    if args.repair_report and os.path.isfile(args.repair_report):
        with open(args.repair_report, "r", encoding="utf-8") as rf:
            rep_meta = json.load(rf)
        allowed_dropped.update(int(i) for i in rep_meta.get("dropped_ids", []))

    orig_si_baseline = None
    if args.diagnosis and os.path.isfile(args.diagnosis):
        with open(args.diagnosis, "r", encoding="utf-8") as df:
            diag_meta = json.load(df)
        orig_si_baseline = diag_meta.get("totals", {}).get("internal_self_inter_pairs")

    with tlog.stage(
        "verify",
        meta={
            "orig": args.orig_cache or args.orig,
            "stl": args.stl,
            "strict_self_inter": args.strict_self_inter,
            "no_render": args.no_render,
        },
    ) as top_rec:
        # Gate 1: Fresh empty scene STL re-import & fast NumPy + bmesh watertight check
        with tlog.stage("verify", substage="gate1_import_topology") as sub_rec:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.wm.stl_import(filepath=args.stl, global_scale=1.0, use_scene_unit=False, use_mesh_validate=False)
            rep_obj = [o for o in bpy.data.objects if o.type == "MESH"][0]

            rep_verts, rep_tris = numpy_mesh_arrays(rep_obj.data)
            r_h_raw = float(rep_verts[:, 2].max() - rep_verts[:, 2].min()) if len(rep_verts) else 0.0
            stl_unit = resolve_stl_unit(args.stl_unit, r_h_raw)
            coord_to_mm = 1.0 if stl_unit == "mm" else 1000.0
            area_tol = 1e-5 if stl_unit == "mm" else 1e-11

            np_st = numpy_mesh_stats(rep_obj.data, area_tol=area_tol)

            bm_rep = bmesh.new()
            bm_rep.from_mesh(rep_obj.data)
            bm_rep.verts.index_update()
            bm_rep.faces.index_update()
            bm_rep.verts.ensure_lookup_table()
            bm_rep.faces.ensure_lookup_table()
            nm_verts = sum(1 for v in bm_rep.verts if not v.is_manifold)
            w_edges = sum(1 for e in bm_rep.edges if e.is_wire)

            lo_r = np_st["lo"]
            hi_r = np_st["hi"]
            r_h = hi_r[2] - lo_r[2]
            r_cx = 0.5 * (lo_r[0] + hi_r[0])
            r_cy = 0.5 * (lo_r[1] + hi_r[1])
            r_minz = lo_r[2]
            r_h_mm = r_h * coord_to_mm
            r_h_m = r_h_mm / 1000.0
            r_minz_mm = r_minz * coord_to_mm
            r_maxz_mm = hi_r[2] * coord_to_mm
            dim_x_mm = (hi_r[0] - lo_r[0]) * coord_to_mm
            dim_y_mm = (hi_r[1] - lo_r[1]) * coord_to_mm

            print(
                f"GATE 1 (STL, unit={stl_unit}): V={np_st['verts']} E={np_st['edges']} F={np_st['faces']} | "
                f"boundary={np_st['boundary']} non_manifold={np_st['non_manifold']} nc={np_st['non_contiguous']} "
                f"nm_verts={nm_verts} wire={w_edges} comps={np_st['comps']} zero_area={np_st['exact_zero_area']} "
                f"vol={np_st['vol']:.2f}{stl_unit}^3 dim=({dim_x_mm:.2f}, {dim_y_mm:.2f}, {r_h_mm:.2f})mm "
                f"Z=[{r_minz_mm:.2f},{r_maxz_mm:.2f}]mm"
            )
            sub_rec.set_meta(verts=np_st["verts"], faces=np_st["faces"], comps=np_st["comps"], height_mm=round(r_h_mm, 3))
            assert np_st["boundary"] == 0, f"GATE 1 FAILED: boundary={np_st['boundary']}"
            assert np_st["non_manifold"] == 0, f"GATE 1 FAILED: non_manifold={np_st['non_manifold']}"
            assert np_st["non_contiguous"] == 0, f"GATE 1 FAILED: non_contiguous={np_st['non_contiguous']}"
            assert nm_verts == 0, f"GATE 1 FAILED: non_manifold_verts={nm_verts}"
            assert w_edges == 0, f"GATE 1 FAILED: wire={w_edges}"
            assert np_st["comps"] == 1, f"GATE 1 FAILED: comps={np_st['comps']}"
            assert np_st["vol"] > 0, f"GATE 1 FAILED: vol={np_st['vol']}"
            assert np_st["exact_zero_area"] == 0, f"GATE 1 FAILED: exact_zero_area={np_st['exact_zero_area']}"

            expected_mm = (
                args.target_height_mm
                if args.target_height_mm is not None
                else (args.target_height * 1000.0 if args.target_height is not None else None)
            )
            if expected_mm is not None:
                assert abs(r_h_mm - expected_mm) < 1.0, f"GATE 1 FAILED: height={r_h_mm:.2f}mm != {expected_mm:.2f}mm"
                assert abs(r_minz_mm) < 1.0, f"GATE 1 FAILED: min_z={r_minz_mm:.2f}mm != 0mm"

        scale_f = max(0.20, min(r_h_m / 1.45, 2.0))

        # Gate 1B: Vectorized Coplanar 180-deg Foldover, Extreme Sliver & Magics 1um Weld-Safety Audit
        with tlog.stage("verify", substage="gate1b_foldover_magics") as sub_rec:
            g1b = _vectorized_gate1b(rep_verts, rep_tris, coord_to_mm, scale_f)
            foldovers = g1b["foldovers"]
            fold_major_len = g1b["fold_major_len"]
            fold_major_area = g1b["fold_major_area"]
            all_major_foldovers = [e for e in foldovers if e[2] > fold_major_len or e[0] > fold_major_area]
            extreme_slivers = g1b["extreme_slivers"]
            max_sliver_ar = g1b["max_sliver_ar"]
            top_sliver = g1b["top_sliver"]
            pairs_1um = g1b["pairs_1um"]
            sub_rec.set_meta(major_foldovers=len(all_major_foldovers), extreme_slivers=extreme_slivers, pairs_1um=pairs_1um)

        # Load original components (fast cache path or legacy raw OBJ/BLEND path) & build BVHs
        with tlog.stage("verify", substage="load_orig_and_bvh") as sub_rec:
            if args.orig_cache and os.path.isfile(args.orig_cache):
                orig_obj, o_comp_entries = load_orig_from_cache(args.orig_cache)
                # Ensure exact bbox alignment (cache is already normalized mm, align handles any minor offset)
                kept_pts_list = [
                    e["verts"] for e in o_comp_entries
                    if not e["is_open_stray"] and e["id"] not in allowed_dropped and len(e["verts"]) > 0
                ]
                if kept_pts_list:
                    all_kp = np.concatenate(kept_pts_list, axis=0).astype(np.float64)
                    lo_k, hi_k = all_kp.min(axis=0), all_kp.max(axis=0)
                    sc = r_h / max(float(hi_k[2] - lo_k[2]), 1e-9)
                    ocx = 0.5 * float(lo_k[0] + hi_k[0])
                    ocy = 0.5 * float(lo_k[1] + hi_k[1])
                    ominz = float(lo_k[2])
                    if abs(sc - 1.0) > 1e-4 or abs(ocx - r_cx) > 0.05 or abs(ocy - r_cy) > 0.05 or abs(ominz - r_minz) > 0.05:
                        for e in o_comp_entries:
                            p = e["verts"].astype(np.float64)
                            p[:, 0] = (p[:, 0] - ocx) * sc + r_cx
                            p[:, 1] = (p[:, 1] - ocy) * sc + r_cy
                            p[:, 2] = (p[:, 2] - ominz) * sc + r_minz
                            e["verts"] = p.astype(np.float32)
                        ov_all = np.empty(len(orig_obj.data.vertices) * 3, dtype=np.float32)
                        orig_obj.data.vertices.foreach_get("co", ov_all)
                        op = ov_all.reshape((-1, 3)).astype(np.float64)
                        op[:, 0] = (op[:, 0] - ocx) * sc + r_cx
                        op[:, 1] = (op[:, 1] - ocy) * sc + r_cy
                        op[:, 2] = (op[:, 2] - ominz) * sc + r_minz
                        orig_obj.data.vertices.foreach_set("co", op.astype(np.float32).ravel())
                        orig_obj.data.update()
                bm_orig = bmesh.new()
                bm_orig.from_mesh(orig_obj.data)
                bm_orig.normal_update()
                orig_source = "cache_blend"
            else:
                orig_obj = load_orig_mesh_data(
                    args.orig, join_all=args.join_orig_objects, exclude_names=args.exclude_orig_objects
                )
                bm_orig = bmesh.new()
                bm_orig.from_mesh(orig_obj.data)
                bm_orig.verts.index_update()
                bm_orig.edges.index_update()
                bm_orig.faces.index_update()
                bm_orig.verts.ensure_lookup_table()
                bm_orig.edges.ensure_lookup_table()
                bm_orig.faces.ensure_lookup_table()

                vis_o = [False] * len(bm_orig.faces)
                o_comps = []
                for i in range(len(bm_orig.faces)):
                    if vis_o[i]:
                        continue
                    q = deque([bm_orig.faces[i]])
                    vis_o[i] = True
                    fs = []
                    while q:
                        f = q.popleft()
                        fs.append(f)
                        for e in f.edges:
                            for lf in e.link_faces:
                                if not vis_o[lf.index]:
                                    vis_o[lf.index] = True
                                    q.append(lf)
                    o_comps.append(fs)
                o_comps.sort(key=lambda x: -len(x))

                kept_verts = []
                o_comp_entries = []
                for idx, fs in enumerate(o_comps, 1):
                    has_open = any(e.is_boundary for f in fs for e in f.edges)
                    is_stray = len(fs) <= 20 and has_open
                    vs_c = list({v for f in fs for v in f.verts})
                    if not is_stray and idx not in allowed_dropped:
                        kept_verts.extend(vs_c)
                    o_comp_entries.append({"id": idx, "n_faces": len(fs), "is_open_stray": is_stray, "bm_verts": vs_c})

                if not kept_verts:
                    kept_verts = list(bm_orig.verts)
                oxs = [v.co.x for v in kept_verts]
                oys = [v.co.y for v in kept_verts]
                ozs = [v.co.z for v in kept_verts]
                sc = r_h / max(max(ozs) - min(ozs), 1e-9)
                ocx = 0.5 * (min(oxs) + max(oxs))
                ocy = 0.5 * (min(oys) + max(oys))
                ominz = min(ozs)
                for v in bm_orig.verts:
                    v.co.x = (v.co.x - ocx) * sc + r_cx
                    v.co.y = (v.co.y - ocy) * sc + r_cy
                    v.co.z = (v.co.z - ominz) * sc + r_minz
                bm_orig.normal_update()
                bm_orig.to_mesh(orig_obj.data)
                orig_obj.data.update()
                for e in o_comp_entries:
                    e["verts"] = np.array([[v.co.x, v.co.y, v.co.z] for v in e.pop("bm_verts")], dtype=np.float32)
                orig_source = "raw_orig"

            bvh_rep = mathutils.bvhtree.BVHTree.FromBMesh(bm_rep)
            bvh_orig = mathutils.bvhtree.BVHTree.FromBMesh(bm_orig)
            orig_face_normals = [f.normal.copy() for f in bm_orig.faces]
            sub_rec.set_meta(orig_comps=len(o_comp_entries), orig_faces=len(bm_orig.faces), source=orig_source)

        # Classify Gate 1B major foldovers into NEW vs PRE_EXISTING (original tight sculpted folds)
        new_major_foldovers = []
        preexisting_major_foldovers = []
        pre_rad = (2.5 * scale_f) / coord_to_mm
        for entry in all_major_foldovers:
            if _is_preexisting_foldover(bvh_orig, orig_face_normals, entry[5], pre_rad):
                preexisting_major_foldovers.append(entry)
            else:
                new_major_foldovers.append(entry)

        print(
            f"GATE 1B (FOLDOVER & SLIVER, scale_f={scale_f:.2f}): "
            f"coplanar_foldovers={len(foldovers)} (major_new={len(new_major_foldovers)}, "
            f"major_preexisting={len(preexisting_major_foldovers)}, thresh L>{fold_major_len:.1f}mm or A>{fold_major_area:.2f}mm2) | "
            f"extreme_slivers={extreme_slivers} (max_AR={max_sliver_ar:.1f}) | "
            f"edges<0.01mm={g1b['micro_edges_001mm']} | pairs<0.001mm={pairs_1um}"
        )
        if pairs_1um > 0:
            print(f"  WARNING (Magics Weld Safety): {pairs_1um} vertex pair(s) < 0.001mm!")
        for entry in (new_major_foldovers + preexisting_major_foldovers)[:8]:
            max_a, min_a, elen, dot, sd1, pt, _ = entry
            tag = "MAJOR_NEW_FOLDOVER" if entry in new_major_foldovers else "PRE_EXISTING_FOLDOVER"
            print(
                f"  {tag}: L={elen:6.2f}mm A=[{min_a:.3f},{max_a:.3f}]mm2 dot={dot:.6f} sd={sd1:+.5f}mm "
                f"@ ({pt.x:+.2f}, {pt.y:+.2f}, {pt.z:+.2f})"
            )

        # Gate 1C: Enclosed Narrow Internal Cavity Scan
        with tlog.stage("verify", substage="gate1c_internal_cavity") as sub_rec:
            grid_step_mm = max(4.0, min(15.0, 0.02 * r_h_mm))
            grid_step = grid_step_mm / coord_to_mm
            cell_area_mm2 = grid_step_mm * grid_step_mm
            cav_max_gap_mm = 12.0 * max(1.0, scale_f)
            cav_warn_area_mm2 = max(250.0, 600.0 * scale_f)
            ray_step = 0.002 / coord_to_mm
            horiz_dirs = [Vector((math.cos(2.0 * math.pi * k / 12.0), math.sin(2.0 * math.pi * k / 12.0), 0.0)) for k in range(12)]

            x_min_r, x_max_r = lo_r[0], hi_r[0]
            y_min_r, y_max_r = lo_r[1], hi_r[1]
            nx_g = max(1, int((x_max_r - x_min_r) / grid_step))
            ny_g = max(1, int((y_max_r - y_min_r) / grid_step))

            boxed_cells = {}
            for ix in range(nx_g + 1):
                gx = x_min_r + ix * grid_step
                for iy in range(ny_g + 1):
                    gy = y_min_r + iy * grid_step
                    hits = []
                    p = Vector((gx, gy, r_minz - 1.0 / coord_to_mm))
                    up_d = Vector((0.0, 0.0, 1.0))
                    for _ in range(20):
                        loc, hn, _, _ = bvh_rep.ray_cast(p + up_d * ray_step, up_d)
                        if loc is None:
                            break
                        hits.append((loc.z, hn.z > 0.0))
                        p = loc
                    for k in range(len(hits) - 1):
                        z0, up0 = hits[k]
                        z1, up1 = hits[k + 1]
                        if up0 and not up1:
                            gap_mm = (z1 - z0) * coord_to_mm
                            if 0.05 < gap_mm < cav_max_gap_mm:
                                mid = Vector((gx, gy, 0.5 * (z0 + z1)))
                                if all(bvh_rep.ray_cast(mid, hd)[0] is not None for hd in horiz_dirs):
                                    band = int(((z0 - r_minz) * coord_to_mm) // 20.0)
                                    boxed_cells[(ix, iy, band)] = (
                                        (z0 - r_minz) * coord_to_mm,
                                        (z1 - r_minz) * coord_to_mm,
                                        gap_mm,
                                        gx * coord_to_mm,
                                        gy * coord_to_mm,
                                    )

            vis_c = set()
            cavity_clusters = []
            for key in boxed_cells:
                if key in vis_c:
                    continue
                q = deque([key])
                vis_c.add(key)
                cl = []
                while q:
                    cx_i, cy_i, cb = q.popleft()
                    cl.append(boxed_cells[(cx_i, cy_i, cb)])
                    for dx_i, dy_i in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        for db in (-1, 0, 1):
                            nk = (cx_i + dx_i, cy_i + dy_i, cb + db)
                            if nk in boxed_cells and nk not in vis_c:
                                vis_c.add(nk)
                                q.append(nk)
                cavity_clusters.append((len(cl) * cell_area_mm2, cl))
            cavity_clusters.sort(key=lambda x: -x[0])
            major_cavities = [c for c in cavity_clusters if c[0] >= cav_warn_area_mm2]

            print(
                f"GATE 1C (INTERNAL CAVITY SCAN, step={grid_step_mm:.1f}mm): "
                f"boxed_clusters={len(cavity_clusters)} (major>={cav_warn_area_mm2:.0f}mm2: {len(major_cavities)})"
            )
            for area_est, cl in cavity_clusters[:5]:
                z0s = [t[0] for t in cl]
                z1s = [t[1] for t in cl]
                ghs = [t[2] for t in cl]
                xs_c = [t[3] for t in cl]
                ys_c = [t[4] for t in cl]
                tag = "MAJOR_CAVITY" if area_est >= cav_warn_area_mm2 else "minor_cavity"
                print(
                    f"  {tag}: area~{area_est:6.0f}mm2 | Z=[{min(z0s):.1f},{max(z1s):.1f}]mm | "
                    f"gap_h=[{min(ghs):.2f},{max(ghs):.2f}]mm | X=[{min(xs_c):.0f},{max(xs_c):.0f}] Y=[{min(ys_c):.0f},{max(ys_c):.0f}]mm"
                )
            sub_rec.set_meta(boxed_clusters=len(cavity_clusters), major_cavities=len(major_cavities))

        # Gate 1D: Non-adjacent Self-Intersection Audit (splits true cross vs coplanar overlap + net delta!)
        si_pairs = 0
        si_cross_pairs = 0
        si_coplanar_pairs = 0
        si_faces = set()
        top_si_cluster = None
        run_self_inter = (not args.skip_self_inter) or args.strict_self_inter or args.check_self_inter
        if run_self_inter:
            with tlog.stage("verify", substage="gate1d_self_inter") as sub_rec:
                bm_rep.normal_update()
                raw_ov = bvh_rep.overlap(bvh_rep)
                for fi, fj in raw_ov:
                    if fi >= fj:
                        continue
                    vi = rep_tris[fi]
                    vj = rep_tris[fj]
                    if vi[0] in vj or vi[1] in vj or vi[2] in vj:
                        continue
                    si_pairs += 1
                    si_faces.add(fi)
                    si_faces.add(fj)
                    if abs(bm_rep.faces[fi].normal.dot(bm_rep.faces[fj].normal)) > 0.99:
                        si_coplanar_pairs += 1
                    else:
                        si_cross_pairs += 1
                si_mode = "strict" if args.strict_self_inter else "info"
                delta_str = ""
                if orig_si_baseline is not None:
                    delta_str = f" (orig_internal={orig_si_baseline}, net_delta={si_pairs - orig_si_baseline:+d})"
                print(
                    f"GATE 1D (SELF-INTERSECTION, mode={si_mode}): "
                    f"non_adj_pairs={si_pairs} [cross={si_cross_pairs}, coplanar={si_coplanar_pairs}], "
                    f"affected_faces={len(si_faces)}{delta_str}"
                )
                if si_faces:
                    bins = {}
                    for fi in si_faces:
                        f_si = bm_rep.faces[fi]
                        c = f_si.calc_center_median()
                        bk = (
                            round((c.x * coord_to_mm) / 10.0) * 10,
                            round((c.y * coord_to_mm) / 10.0) * 10,
                            round(((c.z - r_minz) * coord_to_mm) / 10.0) * 10,
                        )
                        acc = bins.get(bk)
                        if acc is None:
                            bins[bk] = [1, c.copy(), f_si.normal.copy()]
                        else:
                            acc[0] += 1
                            acc[1] += c
                            acc[2] += f_si.normal
                    ranked_si = sorted(bins.items(), key=lambda x: -x[1][0])
                    for bk, acc in ranked_si[:5]:
                        print(f"  cluster~{bk}mm: {acc[0]} faces")
                    top_cnt, top_sum_c, top_sum_n = ranked_si[0][1]
                    top_si_cluster = (top_cnt, top_sum_c / top_cnt, top_sum_n)
                sub_rec.set_meta(
                    mode=si_mode,
                    non_adj_pairs=si_pairs,
                    cross_pairs=si_cross_pairs,
                    coplanar_pairs=si_coplanar_pairs,
                    affected_faces=len(si_faces),
                )

        # Gate 2: Forward Anti-Missing-Part BVH Check
        match_tol_mm = 1.5 * scale_f
        miss_hard_mm = 0.5 * scale_f
        miss_soft_mm = 0.3 * scale_f
        prot_warn_mm = args.protrusion_warn_mm if args.protrusion_warn_mm is not None else round(4.0 * scale_f, 2)
        prot_min_mm = round(2.5 * scale_f, 2)

        with tlog.stage("verify", substage="gate2_forward_missing") as sub_rec:
            print(
                f"GATE 2 (FORWARD ANTI-MISSING, {len(o_comp_entries)} orig comps, "
                f"scale_f={scale_f:.2f}, miss_tol={miss_soft_mm:.2f}/{miss_hard_mm:.2f}mm):"
            )
            missing_details = []
            for entry in o_comp_entries:
                idx = entry["id"]
                nf = entry["n_faces"]
                vs_np = entry["verts"]
                if len(vs_np) == 0:
                    continue
                step = max(1, len(vs_np) // 1000)
                ds = sorted(bvh_rep.find_nearest(tuple(pt))[3] * coord_to_mm for pt in vs_np[::step])
                pct = 100.0 * sum(1 for d in ds if d <= match_tol_mm) / len(ds)
                min_d, p50_d, p95_d = ds[0], ds[len(ds) // 2], ds[int(len(ds) * 0.95)]
                if min_d > miss_hard_mm or (min_d > miss_soft_mm and pct < 25.0):
                    lo_c = vs_np.min(axis=0)
                    hi_c = vs_np.max(axis=0)
                    bbox_s = f"X=[{lo_c[0]:+.1f},{hi_c[0]:+.1f}] Y=[{lo_c[1]:+.1f},{hi_c[1]:+.1f}] Z=[{lo_c[2]:+.1f},{hi_c[2]:+.1f}]"
                    if entry["is_open_stray"]:
                        tag = "DROPPED_STRAY"
                    elif idx in allowed_dropped:
                        tag = "DROPPED_ALLOWED"
                    else:
                        tag = "MISSING/DROPPED"
                        missing_details.append((idx, nf, bbox_s))
                    print(
                        f"  {tag} #{idx:2d} F={nf:7d} | match<={match_tol_mm:.2f}mm={pct:5.1f}% | "
                        f"min={min_d:5.2f}mm p50={p50_d:5.2f}mm p95={p95_d:5.2f}mm {bbox_s}"
                    )
                elif pct < 50.0:
                    print(
                        f"  PARTIAL/BURIED #{idx:2d} F={nf:7d} | match<={match_tol_mm:.2f}mm={pct:5.1f}% | "
                        f"min={min_d:4.2f}mm p50={p50_d:4.2f}mm"
                    )
            if not missing_details:
                print(f"  GATE 2 OK: 0 unexpected components missing (allowed_dropped={sorted(allowed_dropped)}).")
            sub_rec.set_meta(missing_comps=len(missing_details))

        # Gate 3: Reverse Anti-Webbing / Protrusion BVH Check
        with tlog.stage("verify", substage="gate3_reverse_protrusion") as sub_rec:
            r_step = max(1, len(rep_verts) // 80000)
            over_min = 0
            over_warn = 0
            prots = []
            for pt_arr in rep_verts[::r_step]:
                d_mm = bvh_orig.find_nearest(tuple(pt_arr))[3] * coord_to_mm
                if d_mm > prot_min_mm:
                    over_min += 1
                    prots.append((d_mm, Vector(pt_arr.tolist())))
                if d_mm > prot_warn_mm:
                    over_warn += 1
            prots.sort(key=lambda x: -x[0])
            print(
                f"GATE 3 (REVERSE PROTRUSION, sampled {len(rep_verts[::r_step])} verts): "
                f">{prot_min_mm:.2f}mm={over_min}, >{prot_warn_mm:.2f}mm={over_warn}"
            )
            for d_mm, pt in prots[:8]:
                print(f"  prot={d_mm:6.2f}mm @ ({pt.x:+.2f}, {pt.y:+.2f}, {pt.z:+.2f})")
            sub_rec.set_meta(max_prot_mm=round(prots[0][0], 3) if prots else 0.0, over_warn=over_warn)

        # Evaluate numeric gates BEFORE rendering!
        numeric_failures = []
        if new_major_foldovers and not args.allow_foldovers:
            top = new_major_foldovers[0]
            numeric_failures.append(
                f"GATE 1B FAILED — {len(new_major_foldovers)} NEW major coplanar 180-deg foldover edge(s) detected "
                f"(worst: L={top[2]:.2f}mm, A={top[0]:.2f}mm2 @ {tuple(round(c,2) for c in top[5])}). "
                f"Inspect qa_foldover_flat.png!"
            )
        if major_cavities and not args.allow_cavities:
            top_area, top_cl = major_cavities[0]
            z0s = [t[0] for t in top_cl]
            z1s = [t[1] for t in top_cl]
            numeric_failures.append(
                f"GATE 1C FAILED — {len(major_cavities)} large narrow enclosed internal cavity cluster(s) detected "
                f"(worst: area~{top_area:.0f}mm2 @ Z=[{min(z0s):.1f},{max(z1s):.1f}]mm). "
                f"Use solid_plug_to_host / seat_inner_wall_to_host (or pass --allow-cavities if intentional)."
            )
        if args.strict_self_inter and si_pairs > 0:
            loc_s = ""
            if top_si_cluster is not None:
                c_pt = top_si_cluster[1]
                loc_s = f" (top cluster: {top_si_cluster[0]} faces @ ({c_pt.x:+.1f}, {c_pt.y:+.1f}, {c_pt.z:+.1f}){stl_unit})"
            numeric_failures.append(
                f"GATE 1D FAILED (--strict-self-inter) — {si_pairs} non-adjacent self-intersecting pair(s) "
                f"[cross={si_cross_pairs}, coplanar={si_coplanar_pairs}]{loc_s}."
            )
        if missing_details:
            summary_m = "; ".join(f"#{i} (F={nf}, {bb})" for i, nf, bb in missing_details)
            numeric_failures.append(f"GATE 2 FAILED — {len(missing_details)} component(s) disappeared: {summary_m}.")

        # Write qa_summary.json (always written, even on failure!)
        hollow_ready = (len(numeric_failures) == 0 and si_pairs == 0 and nm_verts == 0 and np_st["exact_zero_area"] == 0)
        summary_payload = {
            "version": 2,
            "stl": args.stl,
            "numeric_passed": len(numeric_failures) == 0,
            "failures": numeric_failures,
            "gate1_topology": {
                "unit": stl_unit,
                "verts": np_st["verts"],
                "edges": np_st["edges"],
                "faces": np_st["faces"],
                "comps": np_st["comps"],
                "boundary": np_st["boundary"],
                "non_manifold_edges": np_st["non_manifold"],
                "non_contiguous_edges": np_st["non_contiguous"],
                "non_manifold_verts": nm_verts,
                "exact_zero_area": np_st["exact_zero_area"],
                "dup32_verts": np_st["dup32_verts"],
                "vol": round(np_st["vol"], 2),
                "dims_mm": [round(dim_x_mm, 3), round(dim_y_mm, 3), round(r_h_mm, 3)],
                "z_range_mm": [round(r_minz_mm, 3), round(r_maxz_mm, 3)],
            },
            "gate1b_foldover_magics": {
                "coplanar_foldovers_total": len(foldovers),
                "major_new_foldovers": len(new_major_foldovers),
                "major_preexisting_foldovers": len(preexisting_major_foldovers),
                "extreme_slivers": extreme_slivers,
                "max_sliver_ar": round(max_sliver_ar, 1),
                "pairs_lt_0_001mm": pairs_1um,
            },
            "gate1c_cavities": {
                "boxed_clusters": len(cavity_clusters),
                "major_cavities": len(major_cavities),
            },
            "gate1d_self_inter": {
                "non_adj_pairs": si_pairs,
                "cross_pairs": si_cross_pairs,
                "coplanar_pairs": si_coplanar_pairs,
                "affected_faces": len(si_faces),
                "orig_internal_baseline": orig_si_baseline,
                "net_delta": (si_pairs - orig_si_baseline) if orig_si_baseline is not None else None,
            },
            "gate2_missing_comps": len(missing_details),
            "gate3_reverse_protrusion": {
                "max_prot_mm": round(prots[0][0], 3) if prots else 0.0,
                "over_warn": over_warn,
            },
            "downstream_readiness": {
                "bambu_studio": len(numeric_failures) == 0,
                "blender_3dprint_split": len(numeric_failures) == 0 and stl_unit == "mm",
                "blender_3dprint_hollow": hollow_ready,
                "hollow_handoff_note": (
                    "Ready directly for blender-3dprint-hollow."
                    if hollow_ready
                    else (
                        f"Has {si_pairs} self-inter pairs (cross={si_cross_pairs}, coplanar={si_coplanar_pairs}). "
                        "If running current blender-3dprint-hollow: clean intersecting triangles in Materialise Magics 29 "
                        "and run `stl_harden.py --no-recenter --post-magics` if Magics introduces nm_v > 0."
                    )
                ),
            },
        }
        summary_path = args.summary_out or os.path.join(args.out_dir, "qa_summary.json")
        with open(summary_path, "w", encoding="utf-8") as sf:
            json.dump(summary_payload, sf, ensure_ascii=False, indent=2)
        print(f"Saved QA summary: {summary_path}")

        top_rec.set_meta(
            verts=np_st["verts"],
            faces=np_st["faces"],
            major_new_foldovers=len(new_major_foldovers),
            major_preexisting_foldovers=len(preexisting_major_foldovers),
            pairs_1um=pairs_1um,
            major_cavities=len(major_cavities),
            self_inter_pairs=si_pairs,
            missing_comps=len(missing_details),
            numeric_passed=(len(numeric_failures) == 0),
        )

        # Pick targeted camera directions before freeing bmesh
        center_pre = Vector((r_cx, r_cy, r_minz + 0.5 * r_h))
        _, _, up_pre = front_right_vectors(args.front_axis)
        ray_eps = 1.5 / coord_to_mm

        foldover_cam = None
        if new_major_foldovers:
            _, _, f_len, _, _, f_pt, f_n = new_major_foldovers[0]
            foldover_cam = (f_pt, pick_exterior_view_dir(bvh_rep, f_pt, f_n, center_pre, up_pre, ray_eps=ray_eps), f_len)
        elif args.individual_renders and foldovers:
            _, _, f_len, _, _, f_pt, f_n = foldovers[0]
            foldover_cam = (f_pt, pick_exterior_view_dir(bvh_rep, f_pt, f_n, center_pre, up_pre, ray_eps=ray_eps), f_len)

        sliver_cam = None
        if top_sliver is not None and (args.individual_renders or top_sliver[0] > 50000.0):
            s_ar, s_len, s_pt, s_n = top_sliver
            sliver_cam = (s_pt, pick_exterior_view_dir(bvh_rep, s_pt, s_n, center_pre, up_pre, ray_eps=ray_eps), s_ar, s_len)

        self_inter_cam = None
        if top_si_cluster is not None and (args.strict_self_inter or args.check_self_inter):
            si_cnt, si_pt, si_n = top_si_cluster
            self_inter_cam = (si_pt, pick_exterior_view_dir(bvh_rep, si_pt, si_n, center_pre, up_pre, ray_eps=ray_eps), si_cnt)

        custom_closeups = []
        for idx, spec in enumerate(args.closeup, 1):
            label, pt, dist, vdir = parse_closeup_spec(spec, idx)
            if dist is None:
                dist = 0.18 * r_h
            if vdir is None:
                _, n_hit, _, _ = bvh_rep.find_nearest(pt)
                vdir = pick_exterior_view_dir(bvh_rep, pt, n_hit, center_pre, up_pre, ray_eps=ray_eps)
            custom_closeups.append((label, pt, dist, vdir))

        bm_rep.free()
        bm_orig.free()

        if args.no_render:
            print("SKIPPING all renders (--no-render).")
            if numeric_failures:
                raise AssertionError("\n".join(numeric_failures))
            return

        # Shared Workbench render setup
        scene = bpy.context.scene
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "SINGLE"
        scene.display.shading.single_color = (0.72, 0.72, 0.74)
        scene.display.shading.show_cavity = True
        scene.render.image_settings.file_format = "PNG"

        cam_data = bpy.data.cameras.new("QACam")
        cam_data.clip_start = max(0.001, 0.0005 * r_h)
        cam_data.clip_end = max(1000.0, 25.0 * r_h)
        cam_obj = bpy.data.objects.new("QACam", cam_data)
        scene.collection.objects.link(cam_obj)
        scene.camera = cam_obj

        fwd, right, up = front_right_vectors(args.front_axis)
        center = Vector((r_cx, r_cy, r_minz + 0.5 * r_h))
        span_lr = max(hi_r[0] - lo_r[0], hi_r[1] - lo_r[1])
        offset = 0.62 * span_lr

        if numeric_failures:
            print(f"NUMERIC GATE FAILURE ({len(numeric_failures)}): skipping panoramic contact sheets; rendering diagnostic close-ups only.")
        else:
            with tlog.stage("verify", substage="render_contact_sheets") as sub_rec:
                for o in (orig_obj, rep_obj):
                    n_poly = len(o.data.polygons)
                    o.data.polygons.foreach_set("use_smooth", [True] * n_poly)
                    o.data.update()

                with tempfile.TemporaryDirectory(prefix="qa_tiles_") as td:
                    tile_dir = args.out_dir if args.individual_renders else td

                    # Sheet 1: 2x2 Before-vs-After Comparison (FRONT, 3/4 LEFT, 3/4 RIGHT, BACK)
                    scene.render.resolution_x = 1200 if not args.individual_renders else 1600
                    scene.render.resolution_y = 675 if not args.individual_renders else 900
                    sbs_views = [
                        ("compare_front.png", "FRONT (ORIG | REPAIRED)", center + fwd * (2.25 * r_h) + up * (0.04 * r_h), center, 38),
                        ("compare_34.png", "3/4 LEFT (ORIG | REPAIRED)", center + fwd * (2.15 * r_h) - right * (0.90 * r_h) + up * (0.12 * r_h), center - up * (0.02 * r_h), 38),
                        ("compare_34_right.png", "3/4 RIGHT (ORIG | REPAIRED)", center + fwd * (2.15 * r_h) + right * (0.90 * r_h) + up * (0.12 * r_h), center - up * (0.02 * r_h), 38),
                        ("compare_back.png", "BACK (ORIG | REPAIRED)", center - fwd * (2.25 * r_h) + up * (0.04 * r_h), center, 38),
                    ]
                    sbs_paths, sbs_labels = [], []
                    for fname, lbl, loc, tgt, lens in sbs_views:
                        view_horiz = Vector((loc.x - tgt.x, loc.y - tgt.y, 0.0)).normalized()
                        cam_screen_right = up.cross(view_horiz).normalized()
                        orig_obj.location = -cam_screen_right * offset
                        rep_obj.location = cam_screen_right * offset
                        cam_data.lens = lens
                        cam_obj.location = loc
                        point_camera_at(cam_obj, tgt)
                        out_p = os.path.join(tile_dir, fname)
                        scene.render.filepath = out_p
                        bpy.ops.render.render(write_still=True)
                        sbs_paths.append(out_p)
                        sbs_labels.append(lbl)

                    compare_sheet = os.path.join(args.out_dir, "qa_compare_2x2.png")
                    stitch_contact_sheet(sbs_paths, sbs_labels, compare_sheet, cols=2, rows=2, pad=8, label_scale=2)
                    print(f"Rendered contact sheet: {compare_sheet}")

                    # Sheet 2: 2x2 Blind-Spot & Glossy Inspection (LOW FRONT, LOW REAR, HIGH 45, GLOSSY MATCAP)
                    orig_obj.hide_render = True
                    rep_obj.location = Vector((0, 0, 0))
                    scene.render.resolution_x = 800 if not args.individual_renders else 1024
                    scene.render.resolution_y = 800 if not args.individual_renders else 1024

                    insp_views = [
                        ("qa_low_front.png", "LOW FRONT", center + fwd * (0.85 * r_h) - right * (0.20 * r_h) - up * (0.22 * r_h), center - up * (0.05 * r_h), 55),
                        ("qa_low_rear.png", "LOW REAR", center - fwd * (0.75 * r_h) - right * (0.25 * r_h) - up * (0.30 * r_h), center - up * (0.22 * r_h), 50),
                        ("qa_high_front.png", "HIGH 45", center + fwd * (1.25 * r_h) + right * (0.45 * r_h) + up * (1.15 * r_h), center + up * (0.05 * r_h), 45),
                    ]
                    insp_paths, insp_labels = [], []
                    for fname, lbl, loc, tgt, lens in insp_views:
                        cam_data.lens = lens
                        cam_obj.location = loc
                        point_camera_at(cam_obj, tgt)
                        out_p = os.path.join(tile_dir, fname)
                        scene.render.filepath = out_p
                        bpy.ops.render.render(write_still=True)
                        insp_paths.append(out_p)
                        insp_labels.append(lbl)

                    # 4th tile: Glossy MatCap surface reflection check
                    matcaps = [sl.name for sl in bpy.context.preferences.studio_lights if sl.type == "MATCAP"]
                    glossy_mc = next(
                        (m for pat in ("metal", "ceramic", "anisotropic", "car", "reflection", "basic_1") for m in matcaps if pat in m.lower()),
                        matcaps[0] if matcaps else None,
                    )
                    if glossy_mc:
                        scene.display.shading.light = "MATCAP"
                        scene.display.shading.studio_light = glossy_mc
                        scene.display.shading.color_type = "MATERIAL"
                    cam_data.lens = 58
                    cam_obj.location = center + fwd * (0.85 * r_h) - right * (0.18 * r_h) + up * (0.34 * r_h)
                    point_camera_at(cam_obj, center + up * (0.28 * r_h))
                    out_mc = os.path.join(tile_dir, "qa_top_front_glossy.png")
                    scene.render.filepath = out_mc
                    bpy.ops.render.render(write_still=True)
                    insp_paths.append(out_mc)
                    insp_labels.append("GLOSSY MATCAP")

                    inspect_sheet = os.path.join(args.out_dir, "qa_inspect_2x2.png")
                    stitch_contact_sheet(insp_paths, insp_labels, inspect_sheet, cols=2, rows=2, pad=8, label_scale=2)
                    print(f"Rendered contact sheet: {inspect_sheet}")

                    # Optional max-protrusion close-up ONLY when over_warn is significant or legacy mode
                    if prots and (args.individual_renders or prots[0][0] > max(15.0 * scale_f, prot_warn_mm * 3.0)):
                        scene.display.shading.light = "STUDIO"
                        scene.display.shading.color_type = "SINGLE"
                        scene.display.shading.single_color = (0.72, 0.72, 0.74)
                        top_d, top_pt = prots[0]
                        horiz = Vector((top_pt.x - r_cx, top_pt.y - r_cy, 0.0))
                        horiz = horiz.normalized() if horiz.length >= 1e-3 else fwd
                        cam_data.lens = 65
                        cam_obj.location = top_pt + horiz * (0.55 * r_h) - up * (0.08 * r_h)
                        point_camera_at(cam_obj, top_pt)
                        out_p = os.path.join(args.out_dir, "qa_max_protrusion.png")
                        scene.render.filepath = out_p
                        bpy.ops.render.render(write_still=True)
                        print(f"Rendered protrusion alert: {out_p} ({top_d:.2f}mm)")

                sub_rec.set_meta(contact_sheets=2, individual_renders=args.individual_renders)

        # Auto-targeted Flat diagnostic close-ups ONLY when defects/alerts or custom --closeup are present
        has_targeted = bool(foldover_cam or sliver_cam or self_inter_cam or custom_closeups)
        if has_targeted:
            with tlog.stage("verify", substage="render_targeted") as sub_rec:
                tgt_cnt = 0
                if foldover_cam is not None or sliver_cam is not None or self_inter_cam is not None:
                    orig_obj.hide_render = True
                    rep_obj.hide_render = False
                    rep_obj.location = Vector((0, 0, 0))
                    n_poly_r = len(rep_obj.data.polygons)
                    rep_obj.data.polygons.foreach_set("use_smooth", [False] * n_poly_r)
                    rep_obj.data.update()
                    scene.render.resolution_x = 900
                    scene.render.resolution_y = 900
                    scene.display.shading.light = "STUDIO"
                    scene.display.shading.color_type = "SINGLE"
                    scene.display.shading.single_color = (0.72, 0.72, 0.74)
                    scene.display.shading.show_cavity = True
                    cam_data.lens = 65
                    cam_data.clip_start = max(0.001, 0.0005 * r_h)
                    cam_data.clip_end = max(1000.0, 25.0 * r_h)

                if foldover_cam is not None:
                    f_pt, view_n, f_len = foldover_cam
                    cam_dist = max(0.13 * r_h, min(0.28 * r_h, 5.0 * f_len / coord_to_mm))
                    cam_obj.location = f_pt + view_n * cam_dist
                    point_camera_at(cam_obj, f_pt)
                    out_fold = os.path.join(args.out_dir, "qa_foldover_flat.png")
                    scene.render.filepath = out_fold
                    bpy.ops.render.render(write_still=True)
                    tgt_cnt += 1
                    print(f"Rendered: {out_fold}")

                if sliver_cam is not None:
                    s_pt, view_s, s_ar, s_len = sliver_cam
                    cam_dist = max(0.13 * r_h, min(0.28 * r_h, 7.0 * s_len / coord_to_mm))
                    cam_obj.location = s_pt + view_s * cam_dist
                    point_camera_at(cam_obj, s_pt)
                    out_sliv = os.path.join(args.out_dir, "qa_sliver_flat.png")
                    scene.render.filepath = out_sliv
                    bpy.ops.render.render(write_still=True)
                    tgt_cnt += 1
                    print(f"Rendered: {out_sliv}")

                if self_inter_cam is not None:
                    si_pt, view_si, si_cnt = self_inter_cam
                    cam_obj.location = si_pt + view_si * (0.20 * r_h)
                    point_camera_at(cam_obj, si_pt)
                    out_si = os.path.join(args.out_dir, "qa_self_inter_flat.png")
                    scene.render.filepath = out_si
                    bpy.ops.render.render(write_still=True)
                    tgt_cnt += 1
                    print(f"Rendered: {out_si}")

                for label, pt, dist, vdir in custom_closeups:
                    render_macro_closeup(
                        scene, cam_obj, cam_data, rep_obj, orig_obj, label, pt, dist, vdir, args.out_dir,
                        render_orig=args.closeup_compare, r_h=r_h, unit_lbl=stl_unit,
                    )
                    tgt_cnt += 3 if args.closeup_compare else 2
                sub_rec.set_meta(images=tgt_cnt)

        if numeric_failures:
            raise AssertionError("\n".join(numeric_failures))


if __name__ == "__main__":
    main()
