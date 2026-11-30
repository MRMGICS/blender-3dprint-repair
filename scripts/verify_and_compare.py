"""Automated 4-gate STL watertightness, foldover/sliver detection, bidirectional BVH diff,
omnidirectional + MatCap QA renderer, and fast on-demand macro close-up inspector.

Usage (Full 4-Gate QA — native mm default):
    blender --background --python-exit-code 1 --python verify_and_compare.py -- \
        --orig original.obj --stl repaired-1450mm.stl --out-dir ./qa_out \
        --stl-unit mm --target-height-mm 1450

Usage (Fast On-Demand Macro Close-Ups — Smooth + Flat Bambu view, coordinates in STL units):
    blender --background --python-exit-code 1 --python verify_and_compare.py -- \
        --stl repaired-1450mm.stl --out-dir ./qa_out --closeup-only \
        --closeup "pole_cap=6.5,376.8,504.5,160"
"""
import argparse
import math
import os
import re
import sys
from collections import deque
import bpy
import bmesh
import mathutils
from mathutils import Vector
from mathutils.kdtree import KDTree

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
from timing_log import TimingLogger


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Verify repaired STL and render omnidirectional + close-up QA views.")
    p.add_argument("--orig", default=None, help="Original model path (.blend, .obj, or .stl). Required unless --closeup-only.")
    p.add_argument("--stl", required=True, help="Repaired binary .stl path (or .blend when using --closeup-only).")
    p.add_argument("--out-dir", required=True, help="Directory for QA preview PNGs.")
    p.add_argument("--target-height-mm", type=float, default=None, help="Expected Z height in millimeters (recommended, e.g. 1450).")
    p.add_argument("--target-height", type=float, default=None, help="Legacy expected Z height in meters (optional, e.g. 1.45).")
    p.add_argument(
        "--stl-unit",
        choices=["auto", "mm", "m"],
        default="auto",
        help="Coordinate unit of --stl ('auto' detects mm when Z height > 10; pass 'mm' to enforce native mm STL).",
    )
    p.add_argument("--front-axis", choices=["+X", "-X", "+Y", "-Y"], default="+X", help="Model front facing axis.")
    p.add_argument("--protrusion-warn-mm", type=float, default=None, help="Threshold in mm for reverse protrusion report (auto-scales with height if omitted).")
    p.add_argument(
        "--allow-dropped",
        default="",
        help="Comma-separated 1-based original component IDs confirmed as extra unwanted fragments to drop (e.g. '15,42').",
    )
    p.add_argument(
        "--allow-foldovers",
        action="store_true",
        help="Warn instead of hard-failing if Gate 1B detects major coplanar 180-deg foldover edges.",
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
        help="Explicitly request non-adjacent self-intersection audit and render qa_self_inter_flat.png if any exist (informational audit already runs by default unless --skip-self-inter).",
    )
    p.add_argument(
        "--skip-self-inter",
        action="store_true",
        help="Skip Gate 1D non-adjacent self-intersection audit (ignored when --strict-self-inter is set).",
    )
    p.add_argument(
        "--strict-self-inter",
        action="store_true",
        help="Strict SLA/Magics tier: hard-fail Gate 1D if any non-adjacent self-intersecting triangle pair exists, rendering only qa_self_inter_flat.png and skipping panoramic views.",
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
        help="Repeatable macro close-up target: '[label=]x,y,z[,dist[,dx,dy,dz]]' in --stl coordinate units (mm for mm-STL).",
    )
    p.add_argument(
        "--closeup-only",
        action="store_true",
        help="Fast macro-only mode: skip Gates 1-3 & full views and render only --closeup targets (Smooth + Flat).",
    )
    p.add_argument(
        "--closeup-compare",
        action="store_true",
        help="With --closeup and --orig: also render an aligned original-model Flat close-up from the exact same camera.",
    )
    return p.parse_args(argv)


def resolve_stl_unit(stl_unit_arg, r_h):
    """Resolve STL coordinate unit ('mm' or 'm') and enforce sanity guard when explicitly set."""
    if stl_unit_arg == "auto":
        return "mm" if r_h > 10.0 else "m"
    if stl_unit_arg == "mm":
        assert r_h > 10.0, (
            f"GATE 1 FAILED: --stl-unit mm requires native millimeter coordinates (Z height > 10), "
            f"but got Z height={r_h:.5f}. Re-export with stl_harden.py --unit mm so Materialise Magics "
            f"does not misread meters as inches!"
        )
        return "mm"
    if stl_unit_arg == "m":
        assert r_h <= 10.0, f"GATE 1 FAILED: --stl-unit m expected meter height <= 10, got {r_h:.3f}."
        return "m"
    raise ValueError(f"Unsupported --stl-unit: {stl_unit_arg}")


def parse_closeup_spec(spec, idx):
    """Parse '[label=]x,y,z[,dist_m[,dx,dy,dz]]' into (safe_label, Vector(x,y,z), dist_or_None, dir_or_None)."""
    if "=" in spec:
        raw_lbl, coords = spec.split("=", 1)
        label = re.sub(r"[^A-Za-z0-9_\-]+", "_", raw_lbl.strip()).strip("_") or f"{idx}"
    else:
        label = f"{idx}"
        coords = spec
    vals = [float(v.strip()) for v in coords.split(",") if v.strip()]
    if len(vals) not in (3, 4, 7):
        raise ValueError(
            f"Invalid --closeup '{spec}': expected 'x,y,z', 'x,y,z,dist', or 'x,y,z,dist,dx,dy,dz' (optional 'label=' prefix)."
        )
    pt = Vector((vals[0], vals[1], vals[2]))
    dist = vals[3] if len(vals) >= 4 else None
    vdir = Vector((vals[4], vals[5], vals[6])).normalized() if len(vals) == 7 else None
    return label, pt, dist, vdir


def pick_exterior_view_dir(bvh, pt, preferred_n, model_center, up_vec, ray_eps=0.0015):
    """Pick an exterior viewing direction that has a clear line-of-sight away from pt."""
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


def render_macro_closeup(
    scene, cam_obj, cam_data, rep_obj, orig_obj, label, pt, dist, view_dir, out_dir,
    render_orig=False, r_h=1.0, unit_lbl="mm"
):
    """Render Smooth + Flat (Bambu Studio) macro close-ups of pt, plus optional aligned-original Flat close-up."""
    cam_data.lens = 65
    cam_data.clip_start = max(0.001, 0.0005 * r_h)
    cam_data.clip_end = max(1000.0, 25.0 * r_h)
    cam_obj.location = pt + view_dir * dist
    point_camera_at(cam_obj, pt)

    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.72, 0.72, 0.74)
    scene.display.shading.show_cavity = True

    rep_obj.hide_render = False
    rep_obj.location = Vector((0, 0, 0))
    if orig_obj is not None:
        orig_obj.hide_render = True

    n_poly = len(rep_obj.data.polygons)
    # 1. Smooth close-up
    rep_obj.data.polygons.foreach_set("use_smooth", [True] * n_poly)
    rep_obj.data.update()
    p_smooth = os.path.join(out_dir, f"closeup_{label}_smooth.png")
    scene.render.filepath = p_smooth
    bpy.ops.render.render(write_still=True)
    print(f"Rendered: {p_smooth} (macro smooth @ {tuple(round(c,3) for c in pt)}, dist={dist:.3f}{unit_lbl})")

    # 2. Flat close-up (Bambu Studio / slicer shading)
    rep_obj.data.polygons.foreach_set("use_smooth", [False] * n_poly)
    rep_obj.data.update()
    p_flat = os.path.join(out_dir, f"closeup_{label}_flat.png")
    scene.render.filepath = p_flat
    bpy.ops.render.render(write_still=True)
    print(f"Rendered: {p_flat} (macro flat/slicer @ {tuple(round(c,3) for c in pt)}, dist={dist:.3f}{unit_lbl})")

    # 3. Optional aligned original Flat close-up from the exact same camera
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
        print(f"Rendered: {p_orig} (macro original flat @ {tuple(round(c,3) for c in pt)}, dist={dist:.3f}{unit_lbl})")
        orig_obj.hide_render = True
        rep_obj.hide_render = False


def front_right_vectors(front_axis):
    f_map = {
        "+X": Vector((1, 0, 0)),
        "-X": Vector((-1, 0, 0)),
        "+Y": Vector((0, 1, 0)),
        "-Y": Vector((0, -1, 0)),
    }
    fwd = f_map[front_axis]
    up = Vector((0, 0, 1))
    # Camera looking from +fwd toward origin sees screen-right along up.cross(fwd) -> wait:
    # cam forward is -fwd, cam up is +Z, so cam right = (-fwd).cross(up) = up.cross(fwd)
    right = up.cross(fwd).normalized()
    return fwd, right, up


def point_camera_at(cam_obj, target_pt):
    direction = Vector(target_pt) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _finalize_orig_meshes(mesh_objs, join_all=False, exclude_names=None):
    """Select largest mesh or join all non-excluded meshes (stripping wire edges) as original reference."""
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
        # Strip wire edges so component counting matches solid faces cleanly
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
        print(f"ORIG MULTI-OBJECT: Joined {len(kept)} object(s) (excluded={sorted(excl)}).")
        return obj

    obj = max(mesh_objs, key=lambda o: len(o.data.polygons))
    if len(mesh_objs) > 1:
        print(
            f"NOTE: --orig has {len(mesh_objs)} MESH objects; using largest '{obj.name}'. "
            f"Pass --join-orig-objects (and optional --exclude-orig-objects \"Text\") to compare all body parts."
        )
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


def align_orig_to_repaired_bbox(orig_obj, r_cx, r_cy, r_minz, r_h):
    """Fast bbox alignment of original mesh to repaired mesh for --closeup-only --closeup-compare."""
    bm_orig = bmesh.new()
    bm_orig.from_mesh(orig_obj.data)
    oxs = [v.co.x for v in bm_orig.verts]
    oys = [v.co.y for v in bm_orig.verts]
    ozs = [v.co.z for v in bm_orig.verts]
    sc = r_h / max(max(ozs) - min(ozs), 1e-9)
    ocx = 0.5 * (min(oxs) + max(oxs))
    ocy = 0.5 * (min(oys) + max(oys))
    ominz = min(ozs)
    for v in bm_orig.verts:
        v.co.x = (v.co.x - ocx) * sc + r_cx
        v.co.y = (v.co.y - ocy) * sc + r_cy
        v.co.z = (v.co.z - ominz) * sc + r_minz
    bm_orig.to_mesh(orig_obj.data)
    orig_obj.data.update()
    bm_orig.free()


def run_closeup_only(args):
    """Fast ~2-3s on-demand macro inspection mode without running Gates 1-3 or full renders."""
    if not args.closeup:
        raise ValueError("--closeup-only requires at least one --closeup target.")
    ext = os.path.splitext(args.stl)[1].lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=args.stl)
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        rep_obj = max(meshes, key=lambda o: len(o.data.polygons))
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.stl_import(filepath=args.stl)
        rep_obj = [o for o in bpy.data.objects if o.type == "MESH"][0]

    bm_rep = bmesh.new()
    bm_rep.from_mesh(rep_obj.data)
    bm_rep.normal_update()
    rxs = [v.co.x for v in bm_rep.verts]
    rys = [v.co.y for v in bm_rep.verts]
    rzs = [v.co.z for v in bm_rep.verts]
    r_h = max(rzs) - min(rzs)
    r_cx = 0.5 * (min(rxs) + max(rxs))
    r_cy = 0.5 * (min(rys) + max(rys))
    r_minz = min(rzs)
    center = Vector((r_cx, r_cy, r_minz + 0.5 * r_h))
    bvh_rep = mathutils.bvhtree.BVHTree.FromBMesh(bm_rep)
    bm_rep.free()

    orig_obj = None
    if args.closeup_compare and args.orig:
        orig_obj = load_orig_mesh_data(
            args.orig, join_all=args.join_orig_objects, exclude_names=args.exclude_orig_objects
        )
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


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    tlog = TimingLogger(args.timing_log)

    if args.closeup_only:
        with tlog.stage("verify_closeup", meta={"stl": args.stl, "targets": len(args.closeup)}):
            run_closeup_only(args)
        return

    if not args.orig:
        raise ValueError("--orig is required unless --closeup-only is set.")

    with tlog.stage(
        "verify",
        meta={
            "orig": args.orig,
            "stl": args.stl,
            "strict_self_inter": args.strict_self_inter,
            "no_render": args.no_render,
        },
    ) as top_rec:
        # Gate 1: Fresh empty scene STL re-import & strict watertight check
        with tlog.stage("verify", substage="gate1_import_topology") as sub_rec:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.wm.stl_import(filepath=args.stl)
            rep_obj = [o for o in bpy.data.objects if o.type == "MESH"][0]

            bm_rep = bmesh.new()
            bm_rep.from_mesh(rep_obj.data)
            bm_rep.verts.index_update()
            bm_rep.edges.index_update()
            bm_rep.faces.index_update()
            bm_rep.verts.ensure_lookup_table()
            bm_rep.edges.ensure_lookup_table()
            bm_rep.faces.ensure_lookup_table()

            b_edges = sum(1 for e in bm_rep.edges if e.is_boundary)
            nm_edges = sum(1 for e in bm_rep.edges if not e.is_manifold)
            w_edges = sum(1 for e in bm_rep.edges if e.is_wire)
            nm_verts = sum(1 for v in bm_rep.verts if not v.is_manifold)

            vis = [False] * len(bm_rep.faces)
            comps = 0
            for i in range(len(bm_rep.faces)):
                if vis[i]:
                    continue
                comps += 1
                q = deque([bm_rep.faces[i]])
                vis[i] = True
                while q:
                    f = q.popleft()
                    for e in f.edges:
                        for lf in e.link_faces:
                            if not vis[lf.index]:
                                vis[lf.index] = True
                                q.append(lf)

            vol = 0.0
            for f in bm_rep.faces:
                v0 = f.verts[0].co
                for k in range(1, len(f.verts) - 1):
                    vol += v0.dot(f.verts[k].co.cross(f.verts[k + 1].co)) / 6.0

            rxs = [v.co.x for v in bm_rep.verts]
            rys = [v.co.y for v in bm_rep.verts]
            rzs = [v.co.z for v in bm_rep.verts]
            r_h = max(rzs) - min(rzs)
            r_cx = 0.5 * (min(rxs) + max(rxs))
            r_cy = 0.5 * (min(rys) + max(rys))
            r_minz = min(rzs)

            stl_unit = resolve_stl_unit(args.stl_unit, r_h)
            coord_to_mm = 1.0 if stl_unit == "mm" else 1000.0
            area_to_mm2 = coord_to_mm ** 2
            r_h_mm = r_h * coord_to_mm
            r_h_m = r_h_mm / 1000.0
            r_minz_mm = r_minz * coord_to_mm
            r_maxz_mm = max(rzs) * coord_to_mm
            dim_x_mm = (max(rxs) - min(rxs)) * coord_to_mm
            dim_y_mm = (max(rys) - min(rys)) * coord_to_mm

            print(
                f"GATE 1 (STL, unit={stl_unit}): V={len(bm_rep.verts)} E={len(bm_rep.edges)} F={len(bm_rep.faces)} | "
                f"boundary={b_edges} non_manifold={nm_edges} nm_verts={nm_verts} wire={w_edges} comps={comps} "
                f"vol={vol:.6f}{stl_unit}^3 dim=({dim_x_mm:.2f}, {dim_y_mm:.2f}, {r_h_mm:.2f})mm Z=[{r_minz_mm:.2f},{r_maxz_mm:.2f}]mm"
            )
            sub_rec.set_meta(verts=len(bm_rep.verts), faces=len(bm_rep.faces), comps=comps, height_mm=round(r_h_mm, 3))
            assert b_edges == 0, f"GATE 1 FAILED: boundary={b_edges}"
            assert nm_edges == 0, f"GATE 1 FAILED: non_manifold={nm_edges}"
            assert nm_verts == 0, f"GATE 1 FAILED: non_manifold_verts={nm_verts}"
            assert w_edges == 0, f"GATE 1 FAILED: wire={w_edges}"
            assert comps == 1, f"GATE 1 FAILED: comps={comps}"
            assert vol > 0, f"GATE 1 FAILED: vol={vol}"

            expected_mm = (
                args.target_height_mm
                if args.target_height_mm is not None
                else (args.target_height * 1000.0 if args.target_height is not None else None)
            )
            if expected_mm is not None:
                assert abs(r_h_mm - expected_mm) < 1.0, f"GATE 1 FAILED: height={r_h_mm:.2f}mm != {expected_mm:.2f}mm"
                assert abs(r_minz_mm) < 1.0, f"GATE 1 FAILED: min_z={r_minz_mm:.2f}mm != 0mm"

        # Scale-adaptive QA factor for exhibition models (0.3m .. 2.0m+ physical height)
        scale_f = max(0.20, min(r_h_m / 1.45, 2.0))

        # Gate 1B: Coplanar 180-deg Foldover Check, Extreme Sliver & Magics Weld-Safety Diagnostic
        # Catches coplanar overlapping inverted-normal foldovers (e.g. blind poke on concave boolean N-gons)
        # that stay 2-manifold (b=0, nm=0, dup32=0) yet show up as black Z-fighting hairlines in slicers!
        with tlog.stage("verify", substage="gate1b_foldover_magics") as sub_rec:
            bm_rep.normal_update()
            fold_min_area = 0.05 * (scale_f ** 2)        # mm^2 (both adjacent faces)
            fold_min_len = 1.0 * scale_f                 # mm
            fold_sd_tol = 0.01 * scale_f                 # mm (zero-thickness coplanar plane deviation)
            fold_major_len = 5.0 * scale_f               # mm (hard-fail visible crease length)
            fold_major_area = 1.5 * (scale_f ** 2)       # mm^2 (hard-fail visible triangle area)
            sliver_min_len = 10.0 * scale_f              # mm

            foldovers = []
            major_foldovers = []
            micro_edges_001mm = 0
            for e in bm_rep.edges:
                elen = e.calc_length() * coord_to_mm
                if elen < 0.01:
                    micro_edges_001mm += 1
                if len(e.link_faces) != 2:
                    continue
                f0, f1 = e.link_faces[0], e.link_faces[1]
                dot = f0.normal.dot(f1.normal)
                if dot > -0.9999:
                    continue
                a0 = f0.calc_area() * area_to_mm2
                a1 = f1.calc_area() * area_to_mm2
                if min(a0, a1) < fold_min_area or elen < fold_min_len:
                    continue
                e_vs = set(e.verts)
                u0 = next((v for v in f0.verts if v not in e_vs), None)
                u1 = next((v for v in f1.verts if v not in e_vs), None)
                if u0 is None or u1 is None:
                    continue
                sd1 = (u1.co - e.verts[0].co).dot(f0.normal) * coord_to_mm
                sd0 = (u0.co - e.verts[0].co).dot(f1.normal) * coord_to_mm
                if abs(sd1) >= fold_sd_tol or abs(sd0) >= fold_sd_tol:
                    continue
                ed = e.verts[1].co - e.verts[0].co
                if ed.length < 1e-12:
                    continue
                in_plane_perp = f0.normal.cross(ed.normalized())
                s0 = (u0.co - e.verts[0].co).dot(in_plane_perp)
                s1 = (u1.co - e.verts[0].co).dot(in_plane_perp)
                if s0 * s1 <= 0.0:
                    continue
                c_edge = 0.5 * (e.verts[0].co + e.verts[1].co)
                entry = (max(a0, a1), min(a0, a1), elen, dot, sd1, c_edge, f0.normal.copy())
                foldovers.append(entry)
                if elen > fold_major_len or max(a0, a1) > fold_major_area:
                    major_foldovers.append(entry)

            foldovers.sort(key=lambda x: -x[0])
            major_foldovers.sort(key=lambda x: -x[0])

            extreme_slivers = 0
            max_sliver_ar = 0.0
            top_sliver = None  # (ar, emax_mm, center_pt, normal)
            for f in bm_rep.faces:
                es = [e.calc_length() * coord_to_mm for e in f.edges]
                emax = max(es)
                if emax > sliver_min_len:
                    ar = emax / max(min(es), 1e-9)
                    if ar > 5000.0:
                        extreme_slivers += 1
                        if ar > max_sliver_ar:
                            max_sliver_ar = ar
                            top_sliver = (ar, emax, f.calc_center_median().copy(), f.normal.copy())

            # Magics implicit-weld proximity audit (< 0.001 mm vertex pairs)
            kd_rep = KDTree(len(bm_rep.verts))
            for i_v, v in enumerate(bm_rep.verts):
                kd_rep.insert(v.co, i_v)
            kd_rep.balance()
            tol_1um = 0.001 / coord_to_mm
            pairs_1um = 0
            for i_v, v in enumerate(bm_rep.verts):
                for _, j_v, _ in kd_rep.find_range(v.co, tol_1um):
                    if j_v > i_v:
                        pairs_1um += 1

            print(
                f"GATE 1B (FOLDOVER & SLIVER, scale_f={scale_f:.2f}): "
                f"coplanar_foldovers={len(foldovers)} (major={len(major_foldovers)}, "
                f"thresh L>{fold_major_len:.1f}mm or A>{fold_major_area:.2f}mm2) | "
                f"extreme_slivers(AR>5000, L>{sliver_min_len:.1f}mm)={extreme_slivers} (max_AR={max_sliver_ar:.1f}) | "
                f"edges<0.01mm={micro_edges_001mm} | pairs<0.001mm={pairs_1um}"
            )
            if pairs_1um > 0:
                print(
                    f"  WARNING (Magics Weld Safety): {pairs_1um} vertex pair(s) closer than 0.001mm! "
                    f"Materialise Magics may weld them into a noise shell on import; harden with updated stl_harden.py."
                )
            for max_a, min_a, elen, dot, sd1, pt, _ in foldovers[:8]:
                tag = "MAJOR_FOLDOVER" if (elen > fold_major_len or max_a > fold_major_area) else "minor_foldover"
                print(
                    f"  {tag}: L={elen:6.2f}mm A=[{min_a:.3f},{max_a:.3f}]mm2 dot={dot:.6f} sd={sd1:+.5f}mm "
                    f"@ ({pt.x:+.3f}, {pt.y:+.3f}, {pt.z:+.3f})"
                )
            sub_rec.set_meta(major_foldovers=len(major_foldovers), extreme_slivers=extreme_slivers, pairs_1um=pairs_1um)

        allowed_dropped = {int(x.strip()) for x in args.allow_dropped.split(",") if x.strip()}

        # Load original model and split components first so dropped outlier debris cannot skew bbox alignment
        with tlog.stage("verify", substage="load_orig_and_bvh") as sub_rec:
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

            # Compute alignment bbox from retained components (excluding tiny <=20f open slivers & allowed_dropped)
            kept_verts = []
            comp_is_open_stray = []
            for idx, fs in enumerate(o_comps, 1):
                has_open = any(e.is_boundary for f in fs for e in f.edges)
                is_stray = len(fs) <= 20 and has_open
                comp_is_open_stray.append(is_stray)
                if not is_stray and idx not in allowed_dropped:
                    kept_verts.extend({v for f in fs for v in f.verts})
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
            bm_orig.to_mesh(orig_obj.data)
            orig_obj.data.update()

            bvh_rep = mathutils.bvhtree.BVHTree.FromBMesh(bm_rep)
            bvh_orig = mathutils.bvhtree.BVHTree.FromBMesh(bm_orig)
            sub_rec.set_meta(orig_comps=len(o_comps), orig_faces=len(bm_orig.faces))

        # Gate 1C: Enclosed Narrow Internal Cavity Scan (Z-ray grid reusing bvh_rep, < 0.5s)
        # Catches semi-enclosed internal air pockets (e.g. hollow gap between hat dome and head connected by a hairline slit)
        # that stay part of comps=1 yet trigger "unsupported overhang" warnings and stringing in Bambu Studio!
        with tlog.stage("verify", substage="gate1c_internal_cavity") as sub_rec:
            grid_step_mm = max(4.0, min(15.0, 0.02 * r_h_mm))
            grid_step = grid_step_mm / coord_to_mm
            cell_area_mm2 = grid_step_mm * grid_step_mm
            cav_max_gap_mm = 12.0 * max(1.0, scale_f)
            cav_warn_area_mm2 = max(250.0, 600.0 * scale_f)
            ray_step = 0.002 / coord_to_mm
            horiz_dirs = [Vector((math.cos(2.0 * math.pi * k / 12.0), math.sin(2.0 * math.pi * k / 12.0), 0.0)) for k in range(12)]

            x_min_r, x_max_r = min(rxs), max(rxs)
            y_min_r, y_max_r = min(rys), max(rys)
            nx_g = max(1, int((x_max_r - x_min_r) / grid_step))
            ny_g = max(1, int((y_max_r - y_min_r) / grid_step))

            # Map (ix, iy, band_idx) -> (z0_mm, z1_mm, gap_mm, x_mm, y_mm) for 360-deg boxed narrow cavities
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

            # Group contiguous 4-connected boxed cavity cells (within +/-1 Z band) into distinct cavity clusters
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
                area_est = len(cl) * cell_area_mm2
                cavity_clusters.append((area_est, cl))
            cavity_clusters.sort(key=lambda x: -x[0])
            major_cavities = [c for c in cavity_clusters if c[0] >= cav_warn_area_mm2]

            print(
                f"GATE 1C (INTERNAL CAVITY SCAN, step={grid_step_mm:.1f}mm, max_gap<{cav_max_gap_mm:.1f}mm): "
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
                    f"  {tag}: area~{area_est:6.0f}mm2 | Z=[{min(z0s):.1f},{max(z1s):.1f}]mm "
                    f"(layer~{int(min(z0s)/0.2)+1}-{int(max(z1s)/0.2)+1}) | gap_h=[{min(ghs):.2f},{max(ghs):.2f}]mm | "
                    f"X=[{min(xs_c):.0f},{max(xs_c):.0f}] Y=[{min(ys_c):.0f},{max(ys_c):.0f}]mm"
                )
            sub_rec.set_meta(boxed_clusters=len(cavity_clusters), major_cavities=len(major_cavities))

        # Gate 1D: Non-adjacent Self-Intersection Audit (informational by default; hard-fail with --strict-self-inter)
        si_pairs = 0
        si_faces = set()
        top_si_cluster = None  # (cnt, center_pt_stl_units, avg_normal)
        run_self_inter = (not args.skip_self_inter) or args.strict_self_inter or args.check_self_inter
        if run_self_inter:
            with tlog.stage("verify", substage="gate1d_self_inter") as sub_rec:
                raw_ov = bvh_rep.overlap(bvh_rep)
                rep_fverts = [tuple(v.index for v in f.verts) for f in bm_rep.faces]
                for fi, fj in raw_ov:
                    if fi >= fj:
                        continue
                    vi = rep_fverts[fi]
                    vj = rep_fverts[fj]
                    if len(vi) == 3 and len(vj) == 3:
                        if vi[0] in vj or vi[1] in vj or vi[2] in vj:
                            continue
                    else:
                        if not set(vi).isdisjoint(vj):
                            continue
                    si_pairs += 1
                    si_faces.add(fi)
                    si_faces.add(fj)
                si_mode = "strict" if args.strict_self_inter else "info"
                print(
                    f"GATE 1D (SELF-INTERSECTION, mode={si_mode}): "
                    f"non_adj_pairs={si_pairs}, affected_faces={len(si_faces)}"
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
                sub_rec.set_meta(mode=si_mode, non_adj_pairs=si_pairs, affected_faces=len(si_faces))

        # Scale-adaptive QA tolerances for exhibition models (0.3m .. 2.0m+)
        match_tol_mm = 1.5 * scale_f
        miss_hard_mm = 0.5 * scale_f
        miss_soft_mm = 0.3 * scale_f
        prot_warn_mm = args.protrusion_warn_mm if args.protrusion_warn_mm is not None else round(4.0 * scale_f, 2)
        prot_min_mm = round(2.5 * scale_f, 2)

        with tlog.stage("verify", substage="gate2_forward_missing") as sub_rec:
            print(
                f"GATE 2 (FORWARD ANTI-MISSING, {len(o_comps)} orig comps, "
                f"scale_f={scale_f:.2f}, miss_tol={miss_soft_mm:.2f}/{miss_hard_mm:.2f}mm):"
            )
            missing_details = []
            for idx, fs in enumerate(o_comps, 1):
                vs = list({v for f in fs for v in f.verts})
                step = max(1, len(vs) // 1000)
                ds = sorted(bvh_rep.find_nearest(v.co)[3] * coord_to_mm for v in vs[::step])
                pct = 100.0 * sum(1 for d in ds if d <= match_tol_mm) / len(ds)
                min_d, p50_d, p95_d = ds[0], ds[len(ds) // 2], ds[int(len(ds) * 0.95)]
                if min_d > miss_hard_mm or (min_d > miss_soft_mm and pct < 25.0):
                    xs_c = [v.co.x for v in vs]
                    ys_c = [v.co.y for v in vs]
                    zs_c = [v.co.z for v in vs]
                    bbox_s = f"X=[{min(xs_c):+.3f},{max(xs_c):+.3f}] Y=[{min(ys_c):+.3f},{max(ys_c):+.3f}] Z=[{min(zs_c):+.3f},{max(zs_c):+.3f}]"
                    if comp_is_open_stray[idx - 1]:
                        tag = "DROPPED_STRAY"
                    elif idx in allowed_dropped:
                        tag = "DROPPED_ALLOWED"
                    else:
                        tag = "MISSING/DROPPED"
                        missing_details.append((idx, len(fs), bbox_s))
                    print(
                        f"  {tag} #{idx:2d} F={len(fs):7d} | match<={match_tol_mm:.2f}mm={pct:5.1f}% | "
                        f"min={min_d:5.2f}mm p50={p50_d:5.2f}mm p95={p95_d:5.2f}mm {bbox_s}"
                    )
                elif pct < 50.0:
                    print(
                        f"  PARTIAL/BURIED #{idx:2d} F={len(fs):7d} | match<={match_tol_mm:.2f}mm={pct:5.1f}% | "
                        f"min={min_d:4.2f}mm p50={p50_d:5.2f}mm"
                    )
            if not missing_details:
                print(f"  GATE 2 OK: 0 unexpected components missing (allowed_dropped={sorted(allowed_dropped)}).")
            sub_rec.set_meta(missing_comps=len(missing_details))

        # Gate 3: Reverse Anti-Webbing / Protrusion BVH Check (Repaired -> Original)
        with tlog.stage("verify", substage="gate3_reverse_protrusion") as sub_rec:
            rvs = list(bm_rep.verts)
            r_step = max(1, len(rvs) // 80000)
            over_min = 0
            over_warn = 0
            prots = []
            for v in rvs[::r_step]:
                d_mm = bvh_orig.find_nearest(v.co)[3] * coord_to_mm
                if d_mm > prot_min_mm:
                    over_min += 1
                    prots.append((d_mm, v.co.copy()))
                if d_mm > prot_warn_mm:
                    over_warn += 1
            prots.sort(key=lambda x: -x[0])
            print(
                f"GATE 3 (REVERSE PROTRUSION, sampled {len(rvs[::r_step])} verts): "
                f">{prot_min_mm:.2f}mm={over_min}, >{prot_warn_mm:.2f}mm={over_warn}"
            )
            for d_mm, pt in prots[:12]:
                print(f"  prot={d_mm:6.2f}mm @ ({pt.x:+.3f}, {pt.y:+.3f}, {pt.z:+.3f})")
            sub_rec.set_meta(max_prot_mm=round(prots[0][0], 3) if prots else 0.0, over_warn=over_warn)

        # Evaluate all numeric gates BEFORE spending time on panoramic renders!
        numeric_failures = []
        if major_foldovers and not args.allow_foldovers:
            top = major_foldovers[0]
            numeric_failures.append(
                f"GATE 1B FAILED — {len(major_foldovers)} major coplanar 180-deg foldover edge(s) detected "
                f"(worst: L={top[2]:.2f}mm, A={top[0]:.2f}mm2 @ {tuple(round(c,3) for c in top[5])}). "
                f"Inspect qa_foldover_flat.png! Usually caused by blind poke() on a concave boolean N-gon; "
                f"use updated stl_harden.py concave-safe N-gon triangulation (or pass --allow-foldovers if visually confirmed benign)."
            )
        if major_cavities and not args.allow_cavities:
            top_area, top_cl = major_cavities[0]
            z0s = [t[0] for t in top_cl]
            z1s = [t[1] for t in top_cl]
            numeric_failures.append(
                f"GATE 1C FAILED — {len(major_cavities)} large narrow enclosed internal cavity cluster(s) detected "
                f"(worst: area~{top_area:.0f}mm2 @ Z=[{min(z0s):.1f},{max(z1s):.1f}]mm). "
                f"Such trapped air pockets cause unsupported-overhang warnings and stringing in Bambu Studio! "
                f"Plug open shell caps inward/downward into the solid host core instead of recessing away from the host "
                f"(or pass --allow-cavities if an intentional hollow chamber)."
            )
        if args.strict_self_inter and si_pairs > 0:
            loc_s = ""
            if top_si_cluster is not None:
                c_pt = top_si_cluster[1]
                loc_s = f" (top cluster: {top_si_cluster[0]} faces @ ({c_pt.x:+.2f}, {c_pt.y:+.2f}, {c_pt.z:+.2f}){stl_unit})"
            numeric_failures.append(
                f"GATE 1D FAILED (--strict-self-inter) — {si_pairs} non-adjacent self-intersecting triangle pair(s) "
                f"({len(si_faces)} affected faces){loc_s}. Inspect qa_self_inter_flat.png and fix locally per component/seam "
                f"(do NOT run whole-mesh EXACT Boolean on million-face meshes!)."
            )
        if missing_details:
            summary = "; ".join(f"#{i} (F={nf}, {bb})" for i, nf, bb in missing_details)
            numeric_failures.append(
                f"GATE 2 FAILED — {len(missing_details)} component(s) disappeared: {summary}. "
                f"If it is a real feature (e.g. eye/button), root it into the parent mesh; "
                f"if visually confirmed to be unwanted modeling junk, pass --allow-dropped \"{','.join(str(i) for i,_,_ in missing_details)}\"."
            )

        top_rec.set_meta(
            verts=len(bm_rep.verts),
            faces=len(bm_rep.faces),
            major_foldovers=len(major_foldovers),
            pairs_1um=pairs_1um,
            major_cavities=len(major_cavities),
            self_inter_pairs=si_pairs,
            missing_comps=len(missing_details),
            numeric_passed=(len(numeric_failures) == 0),
        )

        # Pick exterior viewing side for targeted diagnostic & custom close-ups before freeing bm_rep/bvh_rep
        center_pre = Vector((r_cx, r_cy, r_minz + 0.5 * r_h))
        _, _, up_pre = front_right_vectors(args.front_axis)
        ray_eps = 1.5 / coord_to_mm

        foldover_cam = None
        if foldovers:
            _, _, f_len, _, _, f_pt, f_n = foldovers[0]
            view_n = pick_exterior_view_dir(bvh_rep, f_pt, f_n, center_pre, up_pre, ray_eps=ray_eps)
            foldover_cam = (f_pt, view_n, f_len)

        sliver_cam = None
        if top_sliver is not None:
            s_ar, s_len, s_pt, s_n = top_sliver
            view_s = pick_exterior_view_dir(bvh_rep, s_pt, s_n, center_pre, up_pre, ray_eps=ray_eps)
            sliver_cam = (s_pt, view_s, s_ar, s_len)

        self_inter_cam = None
        if top_si_cluster is not None and (args.strict_self_inter or args.check_self_inter):
            si_cnt, si_pt, si_n = top_si_cluster
            view_si = pick_exterior_view_dir(bvh_rep, si_pt, si_n, center_pre, up_pre, ray_eps=ray_eps)
            self_inter_cam = (si_pt, view_si, si_cnt)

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
        span_lr = max(max(rxs) - min(rxs), max(rys) - min(rys))
        offset = 0.62 * span_lr

        # Gate 4 (Panoramic): ONLY run full 10-view panoramic sweep when ALL numeric gates passed!
        if numeric_failures:
            print(
                f"NUMERIC GATE FAILURE ({len(numeric_failures)} gate(s)): skipping panoramic renders; "
                f"rendering targeted diagnostic close-up(s) only."
            )
            orig_obj.hide_render = True
            rep_obj.location = Vector((0, 0, 0))
            scene.render.resolution_x = 1024
            scene.render.resolution_y = 1024
        else:
            with tlog.stage("verify", substage="render_panoramic") as sub_rec:
                for o in (orig_obj, rep_obj):
                    n_poly = len(o.data.polygons)
                    o.data.polygons.foreach_set("use_smooth", [True] * n_poly)
                    o.data.update()

                # 4a. Side-by-side comparison views (Left = Before, Right = After, 360-deg horizontal coverage)
                # Offset models perpendicular to the camera's viewing axis so both models stay equidistant and never crop!
                scene.render.resolution_x = 1600
                scene.render.resolution_y = 900
                sbs_views = [
                    ("compare_front.png", center + fwd * (2.25 * r_h) + up * (0.04 * r_h), center, 48),
                    ("compare_34.png", center + fwd * (2.15 * r_h) - right * (0.90 * r_h) + up * (0.12 * r_h), center - up * (0.02 * r_h), 38),
                    ("compare_34_right.png", center + fwd * (2.15 * r_h) + right * (0.90 * r_h) + up * (0.12 * r_h), center - up * (0.02 * r_h), 38),
                    ("compare_back.png", center - fwd * (2.25 * r_h) + up * (0.04 * r_h), center, 48),
                ]
                pan_cnt = 0
                for fname, loc, tgt, lens in sbs_views:
                    view_horiz = Vector((loc.x - tgt.x, loc.y - tgt.y, 0.0)).normalized()
                    cam_screen_right = up.cross(view_horiz).normalized()
                    orig_obj.location = -cam_screen_right * offset
                    rep_obj.location = cam_screen_right * offset
                    cam_data.lens = lens
                    cam_obj.location = loc
                    point_camera_at(cam_obj, tgt)
                    out_p = os.path.join(args.out_dir, fname)
                    scene.render.filepath = out_p
                    bpy.ops.render.render(write_still=True)
                    pan_cnt += 1
                    print(f"Rendered: {out_p}")

                # 4b. Single-model blind-spot (low underside + high 45-deg top-down oblique) + glossy MatCap views
                orig_obj.hide_render = True
                rep_obj.location = Vector((0, 0, 0))
                scene.render.resolution_x = 1024
                scene.render.resolution_y = 1024

                single_views = [
                    ("qa_low_rear.png", center - fwd * (0.75 * r_h) - right * (0.25 * r_h) - up * (0.30 * r_h), center - up * (0.22 * r_h), 50),
                    ("qa_low_front.png", center + fwd * (0.85 * r_h) - right * (0.20 * r_h) - up * (0.22 * r_h), center - up * (0.05 * r_h), 55),
                    ("qa_high_front.png", center + fwd * (1.25 * r_h) + right * (0.45 * r_h) + up * (1.15 * r_h), center + up * (0.05 * r_h), 45),
                    ("qa_high_back.png", center - fwd * (1.25 * r_h) - right * (0.45 * r_h) + up * (1.15 * r_h), center + up * (0.05 * r_h), 45),
                ]
                for fname, loc, tgt, lens in single_views:
                    cam_data.lens = lens
                    cam_obj.location = loc
                    point_camera_at(cam_obj, tgt)
                    out_p = os.path.join(args.out_dir, fname)
                    scene.render.filepath = out_p
                    bpy.ops.render.render(write_still=True)
                    pan_cnt += 1
                    print(f"Rendered: {out_p}")

                # Auto-targeted close-up on top reverse-protrusion point (if > prot_min_mm)
                if prots:
                    top_d, top_pt = prots[0]
                    horiz = Vector((top_pt.x - r_cx, top_pt.y - r_cy, 0.0))
                    if horiz.length < 1e-3:
                        horiz = fwd
                    horiz.normalize()
                    cam_data.lens = 65
                    cam_obj.location = top_pt + horiz * (0.55 * r_h) - up * (0.08 * r_h)
                    point_camera_at(cam_obj, top_pt)
                    out_p = os.path.join(args.out_dir, "qa_max_protrusion.png")
                    scene.render.filepath = out_p
                    bpy.ops.render.render(write_still=True)
                    pan_cnt += 1
                    print(f"Rendered: {out_p} (targeting {top_d:.2f}mm @ {tuple(round(c,3) for c in top_pt)})")

                # Glossy MatCap surface reflection check (upper front / curved features)
                matcaps = [sl.name for sl in bpy.context.preferences.studio_lights if sl.type == "MATCAP"]
                glossy_mc = next(
                    (m for pat in ("metal", "ceramic", "anisotropic", "car", "reflection", "basic_1") for m in matcaps if pat in m.lower()),
                    matcaps[0] if matcaps else None,
                )
                if glossy_mc:
                    scene.display.shading.light = "MATCAP"
                    scene.display.shading.studio_light = glossy_mc
                    scene.display.shading.color_type = "MATERIAL"
                    print(f"Glossy MatCap: {glossy_mc}")
                cam_data.lens = 58
                cam_obj.location = center + fwd * (0.85 * r_h) - right * (0.18 * r_h) + up * (0.34 * r_h)
                point_camera_at(cam_obj, center + up * (0.28 * r_h))
                out_mc = os.path.join(args.out_dir, "qa_top_front_glossy.png")
                scene.render.filepath = out_mc
                bpy.ops.render.render(write_still=True)
                pan_cnt += 1
                print(f"Rendered: {out_mc}")
                sub_rec.set_meta(images=pan_cnt)

        # Auto-targeted Flat-Shaded diagnostic close-ups (rendered both on pass and on failure for defect localization)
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
                    scene.render.resolution_x = 1024
                    scene.render.resolution_y = 1024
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
                    print(f"Rendered: {out_fold} (Flat Bambu-style close-up on L={f_len:.2f}mm foldover @ {tuple(round(c,3) for c in f_pt)})")

                if sliver_cam is not None:
                    s_pt, view_s, s_ar, s_len = sliver_cam
                    cam_dist = max(0.13 * r_h, min(0.28 * r_h, 7.0 * s_len / coord_to_mm))
                    cam_obj.location = s_pt + view_s * cam_dist
                    point_camera_at(cam_obj, s_pt)
                    out_sliv = os.path.join(args.out_dir, "qa_sliver_flat.png")
                    scene.render.filepath = out_sliv
                    bpy.ops.render.render(write_still=True)
                    tgt_cnt += 1
                    print(f"Rendered: {out_sliv} (Flat Bambu-style close-up on AR={s_ar:.0f}, L={s_len:.1f}mm sliver @ {tuple(round(c,3) for c in s_pt)})")

                if self_inter_cam is not None:
                    si_pt, view_si, si_cnt = self_inter_cam
                    cam_dist = 0.20 * r_h
                    cam_obj.location = si_pt + view_si * cam_dist
                    point_camera_at(cam_obj, si_pt)
                    out_si = os.path.join(args.out_dir, "qa_self_inter_flat.png")
                    scene.render.filepath = out_si
                    bpy.ops.render.render(write_still=True)
                    tgt_cnt += 1
                    print(f"Rendered: {out_si} (Flat Bambu-style close-up on {si_cnt}-face self-intersection cluster @ {tuple(round(c,3) for c in si_pt)})")

                # On-demand user --closeup macro targets (Smooth + Flat + optional aligned original Flat)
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
