"""Read-only Blender headless topology diagnostic, cache builder, and repair_plan.json draft generator.

Usage (v2 Pipeline — generates components_cache.blend, diagnosis.json, repair_plan.json, diag_overview_2x2.png):
    blender --background --python-exit-code 1 --python diagnose_mesh.py -- \
        --input model.obj --target-height-mm 1450 --out-dir scratch/ --timing-log scratch/timing.jsonl

Usage (Stdout-only legacy read-only diagnosis):
    blender --background --python-exit-code 1 --python diagnose_mesh.py -- --input model.obj
"""
import argparse
import json
import math
import os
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

from mesh_utils import stitch_contact_sheet
from timing_log import TimingLogger


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Diagnose mesh topology and generate v2 cache + repair_plan.json.")
    p.add_argument("--input", default=None, help="Path to .blend, .obj, or .stl (optional if .blend already loaded).")
    p.add_argument("--object", default=None, help="Specific mesh object name (defaults to largest mesh).")
    p.add_argument("--all-objects", action="store_true", help="Join all mesh objects (except --exclude-objects) for unified multi-object diagnosis.")
    p.add_argument("--exclude-objects", default="", help="Comma-separated object names to exclude with --all-objects (e.g. 'Text').")
    p.add_argument("--target-height-mm", type=float, default=None, help="Target physical height in native mm (e.g. 1450). Normalizes cache & plan coordinates.")
    p.add_argument("--out-dir", default=None, help="Optional scratch directory to write components_cache.blend, diagnosis.json, repair_plan.json, and diag_overview_2x2.png.")
    p.add_argument("--front-axis", choices=["+X", "-X", "+Y", "-Y"], default="+X", help="Model front axis for overview contact sheet (default: +X).")
    p.add_argument("--no-cache", action="store_true", help="Do not write components_cache.blend even when --out-dir is set.")
    p.add_argument("--no-overview", action="store_true", help="Do not render diag_overview_2x2.png even when --out-dir is set.")
    p.add_argument("--skip-floating", action="store_true", help="Skip inter-component floating distance check.")
    p.add_argument("--skip-self-inter", action="store_true", help="Skip per-component internal non-adjacent self-intersection scan.")
    p.add_argument("--timing-log", default=None, help="Optional UTF-8 JSONL timing log path (recommended inside scratch/).")
    return p.parse_args(argv)


def _summarize_mesh_objects(meshes):
    """Print an inventory of all MESH objects (highlighting flat 2D planes like Text annotations)."""
    print(f"MESH_OBJECTS: {len(meshes)}")
    for idx, o in enumerate(sorted(meshes, key=lambda x: x.name), 1):
        bm_o = bmesh.new()
        bm_o.from_mesh(o.data)
        xs = [v.co.x for v in bm_o.verts]
        ys = [v.co.y for v in bm_o.verts]
        zs = [v.co.z for v in bm_o.verts]
        dx = (max(xs) - min(xs)) if xs else 0.0
        dy = (max(ys) - min(ys)) if ys else 0.0
        dz = (max(zs) - min(zs)) if zs else 0.0
        nb = sum(1 for e in bm_o.edges if e.is_boundary)
        nnm = sum(1 for e in bm_o.edges if not e.is_manifold)
        nw = sum(1 for e in bm_o.edges if e.is_wire)
        ng = sum(1 for f in bm_o.faces if len(f.verts) > 4)
        flat_tag = " [2D_FLAT_PLANE]" if (max(dx, dy, dz) > 1e-6 and min(dx, dy, dz) < 1e-4 * max(dx, dy, dz)) else ""
        if xs:
            bb_s = f"X=[{min(xs):+.2f},{max(xs):+.2f}] Y=[{min(ys):+.2f},{max(ys):+.2f}] Z=[{min(zs):+.2f},{max(zs):+.2f}]"
        else:
            bb_s = "EMPTY"
        print(
            f"  [{idx:2d}] {o.name:36s} V={len(bm_o.verts):7d} F={len(bm_o.faces):7d} "
            f"b={nb:4d} nm={nnm:4d} w={nw:3d} ng={ng:3d} | {bb_s}{flat_tag}"
        )
        bm_o.free()


def load_mesh_object(input_path, obj_name, all_objects=False, exclude_objects=None):
    if input_path:
        ext = os.path.splitext(input_path)[1].lower()
        if ext == ".blend":
            bpy.ops.wm.open_mainfile(filepath=input_path)
        else:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            if ext == ".obj":
                bpy.ops.wm.obj_import(filepath=input_path)
            elif ext == ".stl":
                bpy.ops.wm.stl_import(filepath=input_path)
            else:
                raise ValueError(f"Unsupported input format: {ext}")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("No MESH objects found in scene.")

    for o in meshes:
        o.modifiers.clear()
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    if len(meshes) > 1:
        _summarize_mesh_objects(meshes)

    if obj_name:
        obj = bpy.data.objects.get(obj_name)
        if obj is None or obj.type != "MESH":
            raise RuntimeError(f"Mesh object '{obj_name}' not found.")
        return obj, [obj.name]

    if all_objects and len(meshes) > 1:
        excl = {x.strip() for x in (exclude_objects or "").split(",") if x.strip()}
        kept = [o for o in meshes if o.name not in excl]
        if not kept:
            raise RuntimeError(f"No MESH objects left after excluding {sorted(excl)}.")
        for o in meshes:
            if o not in kept:
                bpy.data.objects.remove(o, do_unlink=True)
        src_names = [o.name for o in kept]
        for idx_o, o in enumerate(kept):
            existing = o.data.attributes.get("_diag_src_id")
            if existing is not None:
                o.data.attributes.remove(existing)
            attr = o.data.attributes.new(name="_diag_src_id", type="INT", domain="FACE")
            if len(o.data.polygons) > 0:
                attr.data.foreach_set("value", [idx_o] * len(o.data.polygons))
        bpy.ops.object.select_all(action="DESELECT")
        for o in kept:
            o.select_set(True)
        active = max(kept, key=lambda o: len(o.data.polygons))
        bpy.context.view_layer.objects.active = active
        if len(kept) > 1:
            bpy.ops.object.join()
        joined = bpy.context.view_layer.objects.active
        joined.name = f"JOINED_{len(kept)}_OBJECTS"
        print(f"MULTI-OBJECT MODE: Joined {len(kept)} object(s) (excluded={sorted(excl)}) for cross-object analysis.")
        return joined, src_names

    if len(meshes) > 1:
        print(
            f"NOTE: File contains {len(meshes)} MESH objects; diagnosing largest object only. "
            f"Re-run with --all-objects (and optional --exclude-objects \"Text\") for cross-object connectivity & floating checks."
        )
    largest = max(meshes, key=lambda o: len(o.data.polygons))
    return largest, [largest.name]


def trace_loops(b_edges):
    adj = {}
    for e in b_edges:
        adj.setdefault(e.verts[0], []).append(e)
        adj.setdefault(e.verts[1], []).append(e)
    seen = set()
    loops = []
    for e in b_edges:
        if e in seen:
            continue
        stack = [e]
        seen.add(e)
        es = []
        vs = set()
        while stack:
            cur = stack.pop()
            es.append(cur)
            for v in cur.verts:
                vs.add(v)
                for ne in adj[v]:
                    if ne not in seen:
                        seen.add(ne)
                        stack.append(ne)
        xs = [v.co.x for v in vs]
        ys = [v.co.y for v in vs]
        zs = [v.co.z for v in vs]
        diam = math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)
        z_span = max(zs) - min(zs)
        cx, cy, cz = sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)
        loops.append((len(es), diam, z_span, (cx, cy, cz), (min(zs), max(zs))))
    loops.sort(key=lambda x: (-x[0], -x[1]))
    return loops


def manifold_subregion_sizes(faces):
    fset = set(faces)
    vis = set()
    sizes = []
    for f in faces:
        if f in vis:
            continue
        q = deque([f])
        vis.add(f)
        cnt = 0
        while q:
            cur = q.popleft()
            cnt += 1
            for e in cur.edges:
                if len(e.link_faces) != 2:
                    continue
                for lf in e.link_faces:
                    if lf in fset and lf not in vis:
                        vis.add(lf)
                        q.append(lf)
        sizes.append(cnt)
    sizes.sort(reverse=True)
    return sizes


def _build_component_bmesh(fs):
    """Build an isolated bmesh for a single connected face component (safe get() mapping, zero orphan verts)."""
    sub = bmesh.new()
    vm = {}
    for f in fs:
        f_verts = []
        for v in f.verts:
            nv = vm.get(v)
            if nv is None:
                nv = sub.verts.new(v.co)
                vm[v] = nv
            f_verts.append(nv)
        sub.faces.new(f_verts)
    sub.verts.index_update()
    sub.faces.index_update()
    sub.verts.ensure_lookup_table()
    sub.faces.ensure_lookup_table()
    return sub


def scan_component_self_inter(fs, bin_size):
    """Scan a single connected component for internal non-adjacent face self-intersections."""
    sub = _build_component_bmesh(fs)
    bvh = mathutils.bvhtree.BVHTree.FromBMesh(sub)
    raw_ov = bvh.overlap(bvh)
    fverts = [tuple(v.index for v in f.verts) for f in sub.faces]

    si_pairs = 0
    si_faces = set()
    for fi, fj in raw_ov:
        if fi >= fj:
            continue
        vi = fverts[fi]
        vj = fverts[fj]
        if len(vi) == 3 and len(vj) == 3:
            if vi[0] in vj or vi[1] in vj or vi[2] in vj:
                continue
        elif len(vi) <= 4 and len(vj) <= 4:
            if any(v in vj for v in vi):
                continue
        else:
            if not set(vi).isdisjoint(vj):
                continue
        si_pairs += 1
        si_faces.add(fi)
        si_faces.add(fj)

    top_clusters = []
    if si_faces:
        bins = {}
        inv_bin = 1.0 / max(bin_size, 1e-6)
        for fi in si_faces:
            c = sub.faces[fi].calc_center_median()
            bk = (int(round(c.x * inv_bin)), int(round(c.y * inv_bin)), int(round(c.z * inv_bin)))
            acc = bins.get(bk)
            if acc is None:
                bins[bk] = [1, c.x, c.y, c.z]
            else:
                acc[0] += 1
                acc[1] += c.x
                acc[2] += c.y
                acc[3] += c.z
        ranked = sorted(bins.values(), key=lambda x: -x[0])[:3]
        for cnt, sx, sy, sz in ranked:
            top_clusters.append((cnt, (sx / cnt, sy / cnt, sz / cnt)))

    sub.free()
    return si_pairs, len(si_faces), top_clusters, bvh


def _face_is_convex(f):
    n = f.normal
    if n.length < 1e-9:
        return False
    nn = n.normalized()
    lvs = [lp.vert.co for lp in f.loops]
    k = len(lvs)
    for i in range(k):
        e1 = lvs[i] - lvs[i - 1]
        e2 = lvs[(i + 1) % k] - lvs[i]
        if e1.cross(e2).dot(nn) < -1e-10:
            return False
    return True


def _local_host_core_and_depth(host_verts, part_bb):
    """Compute a safe interior point and local depth of host near part_bb's Z band."""
    pz0, pz1 = part_bb[4], part_bb[5]
    pcz = 0.5 * (pz0 + pz1)
    pdz = max(pz1 - pz0, 10.0)
    band = max(50.0, 0.75 * pdz)

    xs_b, ys_b, zs_b = [], [], []
    step = max(1, len(host_verts) // 4000)
    for v in host_verts[::step]:
        if abs(v.co.z - pcz) <= band:
            xs_b.append(v.co.x)
            ys_b.append(v.co.y)
            zs_b.append(v.co.z)

    if len(xs_b) >= 16:
        core = [round(sum(xs_b) / len(xs_b), 2), round(sum(ys_b) / len(ys_b), 2), round(sum(zs_b) / len(zs_b), 2)]
        dx = max(xs_b) - min(xs_b)
        dy = max(ys_b) - min(ys_b)
        dz = max(zs_b) - min(zs_b)
        depth = round(max(min(dx, dy), 10.0), 2)
        return core, depth

    xs = [v.co.x for v in host_verts[::step]]
    ys = [v.co.y for v in host_verts[::step]]
    zs = [v.co.z for v in host_verts[::step]]
    core = [round(0.5 * (min(xs) + max(xs)), 2), round(0.5 * (min(ys) + max(ys)), 2), round(0.5 * (min(zs) + max(zs)), 2)]
    depth = round(max(min(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)), 10.0), 2)
    return core, depth


def _render_diag_overview(obj, h_mm, front_axis, out_png):
    """Render a 4-angle Workbench overview contact sheet (FRONT / BACK / LEFT / RIGHT) in ~2s."""
    f_map = {
        "+X": Vector((1, 0, 0)),
        "-X": Vector((-1, 0, 0)),
        "+Y": Vector((0, 1, 0)),
        "-Y": Vector((0, -1, 0)),
    }
    fwd = f_map[front_axis]
    up = Vector((0, 0, 1))
    right = up.cross(fwd).normalized()

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.72, 0.72, 0.74)
    scene.display.shading.show_cavity = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x = 800
    scene.render.resolution_y = 800

    n_poly = len(obj.data.polygons)
    obj.data.polygons.foreach_set("use_smooth", [True] * n_poly)
    obj.data.update()

    cam_data = bpy.data.cameras.new("DiagCam")
    cam_data.lens = 45
    cam_data.clip_start = max(0.5, 0.0005 * h_mm)
    cam_data.clip_end = max(10000.0, 25.0 * h_mm)
    cam_obj = bpy.data.objects.new("DiagCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    center = Vector((0.0, 0.0, 0.5 * h_mm))
    dist = 1.95 * h_mm
    views = [
        (f"FRONT ({front_axis})", center + fwd * dist + up * (0.04 * h_mm)),
        ("BACK", center - fwd * dist + up * (0.04 * h_mm)),
        ("LEFT", center - right * dist + up * (0.04 * h_mm)),
        ("RIGHT", center + right * dist + up * (0.04 * h_mm)),
    ]

    tmp_paths = []
    labels = []
    with tempfile.TemporaryDirectory(prefix="diag_ov_") as td:
        for idx, (lbl, loc) in enumerate(views):
            cam_obj.location = loc
            direction = center - loc
            cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
            tp = os.path.join(td, f"v{idx}.png")
            scene.render.filepath = tp
            bpy.ops.render.render(write_still=True)
            tmp_paths.append(tp)
            labels.append(lbl)
        stitch_contact_sheet(tmp_paths, labels, out_png, cols=2, rows=2, pad=8, label_scale=2)

    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data)
    print(f"Rendered overview contact sheet: {out_png}")


def _save_components_cache(comps, cache_path, target_h_mm):
    """Save pre-normalized, pre-split components as Comp_001..Comp_NNN in a compact .blend cache."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.unit_settings.system = "METRIC"
    scn.unit_settings.length_unit = "MILLIMETERS"
    scn.unit_settings.scale_length = 0.001

    for idx, fs in enumerate(comps, 1):
        sub = _build_component_bmesh(fs)
        m = bpy.data.meshes.new(f"Comp_{idx:03d}")
        sub.to_mesh(m)
        sub.free()
        o = bpy.data.objects.new(f"Comp_{idx:03d}", m)
        scn.collection.objects.link(o)

    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=cache_path)
    print(f"Saved component cache ({len(comps)} comps, H={target_h_mm:.2f}mm): {cache_path}")


def _suggest_plan_entry(meta, h_mm):
    """Auto-classify a component into 'auto' or 'review_needed' with concrete safe operator actions."""
    cid = meta["id"]
    nf = meta["faces"]
    b_edges = meta["boundary_edges"]
    gt2 = meta["nm_gt2_edges"]
    flipped = meta["flipped"]
    floating = meta["floating"]
    curved_ngons = meta["curved_ngons"]
    convex_caps = meta["convex_planar_caps"]
    has_non_z0_ngon = meta["has_non_z0_ngon"]
    loops = meta["loops"]
    host_core = meta["host_core_mm"]
    host_depth = meta["host_depth_mm"]
    self_width = meta["self_min_width_mm"]
    dist_host = meta["dist_to_host_mm"]

    # 1. Tiny open stray fragment
    if nf <= 20 and b_edges > 0:
        return {
            "id": cid,
            "status": "auto",
            "actions": [{"op": "drop"}],
            "reason": f"Tiny open stray fragment (F={nf}, b={b_edges})",
        }

    # 2. >2-face T-junction internal lining flap
    if gt2 > 0:
        actions = [{"op": "drop_nm_flap", "max_drop_ratio": 0.15}]
        if b_edges > 0 or len(meta.get("nm_subregions", [])) >= 3:
            # Ensure target_z sits strictly ABOVE the highest point of the main wavy open loop (e.g. crotch notch)
            z_loop_top = loops[0]["z_range_mm"][1] if loops else meta["bbox_mm"][4]
            z_span_bb = meta["bbox_mm"][5] - meta["bbox_mm"][4]
            z_safe = min(
                meta["bbox_mm"][5] - 0.05 * z_span_bb,
                max(
                    meta["bbox_mm"][4] + 0.15 * z_span_bb,
                    z_loop_top + max(15.0, 0.015 * h_mm),
                ),
            )
            actions.append(
                {
                    "op": "recess_cap_loop",
                    "loop_index": 0,
                    "scale_xy": 0.62,
                    "target_z": round(z_safe, 1),
                }
            )
            actions.append({"op": "cap_holes_fan"})
        if has_non_z0_ngon:
            actions.append({"op": "pre_triangulate_ngons"})
        return {
            "id": cid,
            "status": "review_needed",
            "actions": actions,
            "reason": f"Has nm>2={gt2} T-junction flap (subs={meta.get('nm_subregions', [])[:4]}); verify target_z / remaining loops after flap drop",
        }

    # 3. Floating exterior part (F > 20)
    if floating:
        return {
            "id": cid,
            "status": "review_needed",
            "actions": [
                {
                    "op": "root_floating_part",
                    "host_core": host_core,
                    "host_depth_mm": host_depth,
                }
            ],
            "reason": f"Floating part (min_dist={meta['floating_dist_mm']:.2f}mm to #{meta['nearest_host_id']}); confirm real feature vs trash",
        }

    # 4. High-curvature concave N-gon: draft replace_curved_visor if ANY curved N-gon is large & front-facing (and not a bottom dome cap)
    if curved_ngons:
        top_ng = curved_ngons[0]
        front_ng_cands = [ng for ng in curved_ngons if ng.get("front_dot", 0.0) > 0.35 and ng["verts"] >= 150]
        has_bot_cap = any(ng.get("normal_z", 0.0) < -0.5 for ng in curved_ngons)
        actions = []
        if b_edges > 0:
            actions.append({"op": "cap_holes_fan"})
        if front_ng_cands and not has_bot_cap:
            actions.append({"op": "replace_curved_visor"})
            note = f"Front-facing curved visor candidate ({front_ng_cands[0]['verts']}v, dev={front_ng_cands[0]['dev_mm']:.1f}mm)"
        else:
            actions.append({"op": "pre_triangulate_ngons"})
            note = f"Closed/hidden/non-front curved N-gon ({top_ng['verts']}v, dev={top_ng['dev_mm']:.1f}mm; switch to replace_curved_visor only if exposed lens)"
        return {
            "id": cid,
            "status": "review_needed",
            "actions": actions,
            "reason": note,
        }

    # 5. Low-poly part (20 < F <= 500)
    if 20 < nf <= 500:
        if b_edges > 0:
            # Could be low-poly tail (subsurf) OR tiny thin open ribbon (solidify/plug)
            if self_width < 0.015 * h_mm and len(loops) == 1 and loops[0]["diam_mm"] > 2.5 * self_width:
                return {
                    "id": cid,
                    "status": "review_needed",
                    "actions": [
                        {
                            "op": "solidify_thin_patch",
                            "ref_center": host_core,
                            "host_depth_mm": host_depth,
                            "self_min_width_mm": self_width,
                        }
                    ],
                    "reason": f"Narrow thin open strip (F={nf}, width~{self_width:.1f}mm); double-clamped solidify",
                }
            return {
                "id": cid,
                "status": "review_needed",
                "actions": [{"op": "subsurf_lowpoly", "host_core": host_core, "levels": 3}],
                "reason": f"Low-poly open part (F={nf}); verify if visible exterior part needing Catmull-Clark subsurf or simple solid_plug_to_host",
            }
        actions = [{"op": "orient_closed"}] if flipped else []
        if convex_caps:
            actions.append({"op": "poke_convex_caps"})
        if not actions:
            actions = [{"op": "keep"}]
        return {
            "id": cid,
            "status": "auto",
            "actions": actions,
            "reason": f"Closed low-poly part (F={nf})",
        }

    # 6. Open shells (F > 500 or remaining open parts)
    if b_edges > 0:
        max_diam = max((lp["diam_mm"] for lp in loops), default=0.0)
        max_edges = max((lp["edges"] for lp in loops), default=0)
        if not flipped and max_diam < 0.04 * h_mm and max_edges <= 80:
            return {
                "id": cid,
                "status": "auto",
                "actions": [{"op": "cap_holes_fan"}],
                "reason": f"Small pinhole(s) only ({len(loops)} loop(s), max_d={max_diam:.1f}mm)",
            }
        if self_width < 0.015 * h_mm and max_diam > 2.5 * self_width:
            return {
                "id": cid,
                "status": "review_needed",
                "actions": [
                    {
                        "op": "solidify_thin_patch",
                        "ref_center": host_core,
                        "host_depth_mm": host_depth,
                        "self_min_width_mm": self_width,
                    }
                ],
                "reason": f"Narrow thin strip (width~{self_width:.1f}mm); double-clamped solidify",
            }
        # Default for open/flipped shell seated near/on a solid host: solid-plug into host core!
        need_rev = flipped or max_diam > 0.08 * h_mm or (dist_host is not None and dist_host > 0.02 * h_mm)
        return {
            "id": cid,
            "status": "review_needed" if need_rev else "auto",
            "actions": [
                {
                    "op": "solid_plug_to_host",
                    "host_core": host_core,
                    "lerp_factor": 0.45,
                }
            ],
            "reason": f"Open{' flipped' if flipped else ''} shell ({len(loops)} loops, max_d={max_diam:.1f}mm, host=#{meta['nearest_host_id']})",
        }

    # 7. Closed manifold components (flag SEATED_GAP_RISK when hovering 0.3..8mm off a larger host)
    actions = []
    if flipped:
        actions.append({"op": "orient_closed"})
    if convex_caps:
        actions.append({"op": "poke_convex_caps"})
    elif has_non_z0_ngon:
        actions.append({"op": "pre_triangulate_ngons"})
    if not actions:
        actions = [{"op": "keep"}]

    gap_risk = (
        not meta.get("floating", False)
        and cid > 1
        and "SEATED_GAP_RISK" in meta.get("tags", [])
    )
    if gap_risk:
        return {
            "id": cid,
            "status": "review_needed",
            "actions": actions,
            "reason": (
                f"Closed part sits very close to host #{meta['nearest_host_id']} (min_d={dist_host:.2f}mm, no deep overlap) — "
                "check for Gate 1C narrow internal gap (consider seat_inner_wall_to_host or shift_bottom_ngons)"
            ),
        }
    return {
        "id": cid,
        "status": "auto",
        "actions": actions,
        "reason": "Closed manifold component" + (" (pre-poked convex caps)" if convex_caps else ""),
    }


def main():
    args = parse_args()
    tlog = TimingLogger(args.timing_log)
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    with tlog.stage(
        "diagnose",
        meta={
            "input": args.input,
            "all_objects": args.all_objects,
            "target_height_mm": args.target_height_mm,
            "skip_self_inter": args.skip_self_inter,
            "skip_floating": args.skip_floating,
        },
    ) as top_rec:
        mod_rna = bpy.types.BooleanModifier.bl_rna.properties["solver"]
        solvers = [i.identifier for i in mod_rna.enum_items]
        print(f"BLENDER: {bpy.app.version_string} | BOOLEAN_SOLVERS: {solvers}")

        with tlog.stage("diagnose", substage="load_mesh") as sub_rec:
            obj, src_names = load_mesh_object(
                args.input, args.object, all_objects=args.all_objects, exclude_objects=args.exclude_objects
            )
            sub_rec.set_meta(object=obj.name, source_objects=len(src_names))

        # Fast NumPy normalization to native mm BEFORE splitting when --target-height-mm or --out-dir is set
        n_v_raw = len(obj.data.vertices)
        co_raw = np.empty(n_v_raw * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", co_raw)
        pts_raw = co_raw.reshape((n_v_raw, 3)).astype(np.float64)
        lo_raw = pts_raw.min(axis=0)
        hi_raw = pts_raw.max(axis=0)
        raw_dims = hi_raw - lo_raw
        raw_h = max(float(raw_dims[2]), 1e-6)

        print(f"OBJECT: {obj.name} | raw_dim=({raw_dims[0]:.4f}, {raw_dims[1]:.4f}, {raw_h:.4f})")
        if raw_h > 10.0:
            print(f"UNIT_HINT: Raw Z height is {raw_h:.2f} (>10) — likely already in mm (or cm).")
        else:
            print(f"UNIT_HINT: Raw Z height is {raw_h:.4f} (<=10) — likely in meters (~{raw_h*1000:.1f}mm).")
        print(
            f"RAW_BBOX: X=[{lo_raw[0]:.3f},{hi_raw[0]:.3f}] "
            f"Y=[{lo_raw[1]:.3f},{hi_raw[1]:.3f}] Z=[{lo_raw[2]:.3f},{hi_raw[2]:.3f}]"
        )

        # Normalize coordinates to native mm (centered XY, Z_min=0) whenever --target-height-mm or --out-dir is passed
        normalized_mm = False
        work_h_mm = raw_h if raw_h > 10.0 else raw_h * 1000.0
        if args.target_height_mm is not None:
            work_h_mm = float(args.target_height_mm)
        if args.target_height_mm is not None or args.out_dir is not None:
            sc = work_h_mm / raw_h
            cx = 0.5 * float(lo_raw[0] + hi_raw[0])
            cy = 0.5 * float(lo_raw[1] + hi_raw[1])
            minz = float(lo_raw[2])
            pts_raw[:, 0] = (pts_raw[:, 0] - cx) * sc
            pts_raw[:, 1] = (pts_raw[:, 1] - cy) * sc
            pts_raw[:, 2] = (pts_raw[:, 2] - minz) * sc
            obj.data.vertices.foreach_set("co", pts_raw.astype(np.float32).ravel())
            obj.data.update()
            normalized_mm = True
            print(f"NORMALIZED_MM: H={work_h_mm:.3f}mm (scale={sc:.6f}, centered XY, grounded Z=0)")

        if args.out_dir and not args.no_overview:
            with tlog.stage("diagnose", substage="render_overview"):
                ov_path = os.path.join(args.out_dir, "diag_overview_2x2.png")
                _render_diag_overview(obj, work_h_mm, args.front_axis, ov_path)

        with tlog.stage("diagnose", substage="topology_and_components") as sub_rec:
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            bm.verts.index_update()
            bm.edges.index_update()
            bm.faces.index_update()
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            bm.normal_update()
            src_layer = bm.faces.layers.int.get("_diag_src_id")

            n_v, n_e, n_f = len(bm.verts), len(bm.edges), len(bm.faces)
            b_all = sum(1 for e in bm.edges if e.is_boundary)
            nm_all = sum(1 for e in bm.edges if not e.is_manifold)
            gt2_all = sum(1 for e in bm.edges if len(e.link_faces) > 2)
            wire_all = sum(1 for e in bm.edges if e.is_wire)
            ngon_all = sum(1 for f in bm.faces if len(f.verts) > 4)
            coord_h = work_h_mm if normalized_mm else raw_h
            curved_tol = 0.0014 * coord_h
            plan_tol = 0.0002 * coord_h
            print(f"TOTAL: V={n_v} E={n_e} F={n_f} | boundary={b_all} non_manifold={nm_all} >2faces={gt2_all} wire={wire_all} ngons={ngon_all}")

            vis = [False] * n_f
            comps = []
            for i in range(n_f):
                if vis[i]:
                    continue
                q = deque([bm.faces[i]])
                vis[i] = True
                fs = []
                while q:
                    f = q.popleft()
                    fs.append(f)
                    for e in f.edges:
                        for lf in e.link_faces:
                            if not vis[lf.index]:
                                vis[lf.index] = True
                                q.append(lf)
                comps.append(fs)
            comps.sort(key=lambda x: -len(x))
            print(f"COMPONENTS: {len(comps)}")

            comp_bboxes = []
            comp_verts = []
            comp_meta = []
            for idx, fs in enumerate(comps, 1):
                vs = list({v for f in fs for v in f.verts})
                comp_verts.append(vs)
                es = {e for f in fs for e in f.edges}
                b_edges = [e for e in es if e.is_boundary]
                gt2_edges = [e for e in es if len(e.link_faces) > 2]
                xs = [v.co.x for v in vs]
                ys = [v.co.y for v in vs]
                zs = [v.co.z for v in vs]
                bb = (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))
                comp_bboxes.append(bb)
                dims = (bb[1] - bb[0], bb[3] - bb[2], bb[5] - bb[4])
                s_dims = sorted(dims)
                # Median dimension best estimates ribbon/strip width without collapsing on thin flat sheets
                self_min_width = max(s_dims[1], 1.0) if s_dims[0] < 0.25 * s_dims[1] else max(s_dims[0], 1.0)

                src_label = src_names[0]
                if src_layer is not None and len(src_names) > 1:
                    sids = sorted({f[src_layer] for f in fs if 0 <= f[src_layer] < len(src_names)})
                    if sids:
                        src_label = "+".join(src_names[s] for s in sids[:2])
                        if len(sids) > 2:
                            src_label += f"+{len(sids)-2}"

                vol = 0.0
                curved_ngons = []
                convex_planar_caps = 0
                has_non_z0_ngon = False
                f_map = {"+X": Vector((1, 0, 0)), "-X": Vector((-1, 0, 0)), "+Y": Vector((0, 1, 0)), "-Y": Vector((0, -1, 0))}
                fwd_vec = f_map[args.front_axis]
                for f in fs:
                    v0 = f.verts[0].co
                    for k in range(1, len(f.verts) - 1):
                        vol += v0.dot(f.verts[k].co.cross(f.verts[k + 1].co)) / 6.0
                    nfv = len(f.verts)
                    if nfv > 4:
                        if not all(abs(v.co.z) <= 0.05 for v in f.verts):
                            has_non_z0_ngon = True
                        if nfv >= 16:
                            c = f.calc_center_median()
                            n = f.normal
                            max_dev = max(abs((v.co - c).dot(n)) for v in f.verts) if n.length > 1e-6 else 0.0
                            if nfv >= 20 and max_dev > curved_tol:
                                curved_ngons.append({
                                    "verts": nfv,
                                    "dev_mm": round(max_dev, 2),
                                    "area": round(f.calc_area(), 2),
                                    "front_dot": round(float(n.normalized().dot(fwd_vec)) if n.length > 1e-6 else 0.0, 3),
                                    "normal_z": round(float(n.normalized().z) if n.length > 1e-6 else 0.0, 3),
                                })
                            elif max_dev <= plan_tol and _face_is_convex(f):
                                convex_planar_caps += 1

                vdeg = {}
                for e in b_edges:
                    for v in e.verts:
                        vdeg[v] = vdeg.get(v, 0) + 1
                pinch_cnt = sum(1 for d in vdeg.values() if d > 2)

                tags = []
                nm_subs = []
                if gt2_edges:
                    nm_subs = manifold_subregion_sizes(fs)
                    tags.append(f"NM>2({len(gt2_edges)}, subs={nm_subs[:5]})")

                loops_info = []
                if b_edges:
                    loops = trace_loops(b_edges)
                    for ne, d, dz, ctr, (lz0, lz1) in loops:
                        loops_info.append(
                            {
                                "edges": ne,
                                "diam_mm": round(d, 2),
                                "z_span_mm": round(dz, 2),
                                "center_mm": [round(ctr[0], 2), round(ctr[1], 2), round(ctr[2], 2)],
                                "z_range_mm": [round(lz0, 2), round(lz1, 2)],
                            }
                        )
                    l_str = ", ".join(f"{ne}e/d={d:.1f}/dz={dz:.1f}" for ne, d, dz, _, _ in loops[:4])
                    if len(loops) > 4:
                        l_str += f" +{len(loops)-4}more"
                    tags.append(f"OPEN({len(b_edges)}e, {len(loops)} loops: {l_str})")
                if pinch_cnt:
                    tags.append(f"PINCH_VERTS({pinch_cnt})")

                flipped = False
                if not b_edges:
                    if vol < 0:
                        flipped = True
                        tags.append(f"FLIPPED(vol={vol:+.2f})")
                else:
                    c_comp = Vector((sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)))
                    dots = [
                        f.normal.dot((f.calc_center_median() - c_comp).normalized())
                        for f in fs
                        if (f.calc_center_median() - c_comp).length > 1e-6
                    ]
                    avg_out_dot = sum(dots) / len(dots) if dots else 0.0
                    if avg_out_dot < -0.15:
                        flipped = True
                        tags.append(f"FLIPPED(open, avg_out_dot={avg_out_dot:+.3f})")

                if curved_ngons:
                    curved_ngons.sort(key=lambda x: -x["dev_mm"])
                    ng_s = ", ".join(f"{ng['verts']}v/dev={ng['dev_mm']:.1f}" for ng in curved_ngons[:3])
                    tags.append(f"CURVED_NGON({ng_s})")
                if len(fs) <= 20 and b_edges:
                    tags.append("STRAY_CANDIDATE")
                elif 20 < len(fs) <= 500:
                    tags.append("LOW_POLY")

                comp_meta.append(
                    {
                        "id": idx,
                        "verts": len(vs),
                        "faces": len(fs),
                        "vol_mm3": round(vol, 2),
                        "bbox_mm": [round(v, 2) for v in bb],
                        "dims_mm": [round(v, 2) for v in dims],
                        "self_min_width_mm": round(self_min_width, 2),
                        "src": src_label,
                        "boundary_edges": len(b_edges),
                        "nm_gt2_edges": len(gt2_edges),
                        "nm_subregions": nm_subs[:6],
                        "pinch_verts": pinch_cnt,
                        "flipped": flipped,
                        "loops": loops_info[:8],
                        "curved_ngons": curved_ngons[:4],
                        "convex_planar_caps": convex_planar_caps,
                        "has_non_z0_ngon": has_non_z0_ngon,
                        "floating": False,
                        "floating_dist_mm": 0.0,
                        "nearest_host_id": 1,
                        "dist_to_host_mm": 0.0,
                        "host_core_mm": [0.0, 0.0, round(0.5 * coord_h, 2)],
                        "host_depth_mm": round(0.3 * coord_h, 2),
                        "self_inter_pairs": 0,
                        "self_inter_faces": 0,
                        "self_inter_hotspots": [],
                        "tags": tags,
                    }
                )
            sub_rec.set_meta(verts=n_v, faces=n_f, components=len(comps), boundary=b_all, non_manifold=nm_all)

        # Per-component internal self-intersection scan
        bvh_cache = {}
        cached_faces = 0
        max_cache_faces = 2_500_000
        si_reports = []
        total_si_pairs = 0
        total_si_faces = 0
        if not args.skip_self_inter:
            with tlog.stage("diagnose", substage="component_self_inter") as sub_rec:
                bin_size = max(1e-4, 0.03 * coord_h)
                for ci, fs in enumerate(comps):
                    si_pairs, si_f_cnt, top_clusters, bvh_i = scan_component_self_inter(fs, bin_size)
                    if not args.skip_floating and len(comps) > 1 and (ci == 0 or cached_faces + len(fs) <= max_cache_faces):
                        bvh_cache[ci] = bvh_i
                        cached_faces += len(fs)
                    comp_meta[ci]["self_inter_pairs"] = si_pairs
                    comp_meta[ci]["self_inter_faces"] = si_f_cnt
                    comp_meta[ci]["self_inter_hotspots"] = [
                        {"faces": cnt, "center_mm": [round(cx, 2), round(cy, 2), round(cz, 2)]}
                        for cnt, (cx, cy, cz) in top_clusters
                    ]
                    if si_pairs > 0:
                        total_si_pairs += si_pairs
                        total_si_faces += si_f_cnt
                        comp_meta[ci]["tags"].append(f"SELF_INTER(pairs={si_pairs}, faces={si_f_cnt})")
                        si_reports.append((si_pairs, si_f_cnt, comp_meta[ci], top_clusters))
                sub_rec.set_meta(
                    affected_components=len(si_reports),
                    total_non_adj_pairs=total_si_pairs,
                    total_affected_faces=total_si_faces,
                )

        # Floating check + nearest host & safe interior host_core resolution
        floating_found = 0
        if not args.skip_floating and len(comps) > 1:
            with tlog.stage("diagnose", substage="floating_and_hosts") as sub_rec:
                print("=== FLOATING & HOST CHECK ===")
                pad = 0.035 * coord_h
                float_tol = 0.00007 * coord_h

                def get_bvh(ci):
                    if ci not in bvh_cache:
                        sub = _build_component_bmesh(comps[ci])
                        bvh_cache[ci] = mathutils.bvhtree.BVHTree.FromBMesh(sub)
                        sub.free()
                    return bvh_cache[ci]

                def bb_near(a, b):
                    return not (
                        a[1] + pad < b[0]
                        or b[1] + pad < a[0]
                        or a[3] + pad < b[2]
                        or b[3] + pad < a[2]
                        or a[5] + pad < b[4]
                        or b[5] + pad < a[4]
                    )

                for i in range(1, len(comps)):
                    bvh_i = get_bvh(i)
                    intersects_any = False
                    best_host = 0
                    best_host_dist = 1e30
                    vs_i = comp_verts[i]
                    sample_vs = vs_i[:: max(1, len(vs_i) // 250)]

                    def _is_valid_host(j_idx):
                        if j_idx == 0:
                            return True
                        mj = comp_meta[j_idx]
                        # Allow solid & large non-flipped body hosts (e.g. head/boots), excluding flipped shells (#8) and tiny parts
                        return (
                            not mj["flipped"]
                            and mj["nm_gt2_edges"] == 0
                            and mj["faces"] >= max(3000, 3 * len(comps[i]))
                        )

                    # Prefer major solid overlapping/nearest component as host (never flipped shells or tiny buckles)
                    overlapping_hosts = []
                    for j in range(len(comps)):
                        if i == j or not bb_near(comp_bboxes[i], comp_bboxes[j]):
                            continue
                        bvh_j = get_bvh(j)
                        if bvh_i.overlap(bvh_j):
                            intersects_any = True
                            if _is_valid_host(j):
                                overlapping_hosts.append(j)
                            continue
                        if not _is_valid_host(j):
                            continue
                        d_min_j = min(bvh_j.find_nearest(v.co)[3] for v in sample_vs)
                        if d_min_j < best_host_dist:
                            best_host_dist = d_min_j
                            best_host = j

                    if overlapping_hosts:
                        # Prefer major body hosts (>=25k faces) among overlapping hosts, else largest overlapping host
                        major_ov = [j for j in overlapping_hosts if len(comps[j]) >= 25000]
                        cand_ov = major_ov if major_ov else overlapping_hosts
                        best_host = max(cand_ov, key=lambda j: len(comps[j]))
                        best_host_dist = 0.0
                    elif best_host_dist >= 1e29:
                        bvh_0 = get_bvh(0)
                        best_host_dist = min(bvh_0.find_nearest(v.co)[3] for v in sample_vs)
                        best_host = 0

                    core, depth = _local_host_core_and_depth(comp_verts[best_host], comp_bboxes[i])
                    comp_meta[i]["nearest_host_id"] = best_host + 1
                    comp_meta[i]["dist_to_host_mm"] = round(best_host_dist, 3)
                    comp_meta[i]["host_core_mm"] = core
                    comp_meta[i]["host_depth_mm"] = depth

                    if not intersects_any and len(comps[i]) < 50000 and best_host_dist > float_tol:
                        floating_found += 1
                        comp_meta[i]["floating"] = True
                        comp_meta[i]["floating_dist_mm"] = round(best_host_dist, 3)
                        bb = comp_bboxes[i]
                        print(
                            f"  FLOATING #{i+1:2d} (F={len(comps[i]):6d}): min_dist={best_host_dist:.3f} "
                            f"(nearest=#{best_host+1}) Z=[{bb[4]:+.2f},{bb[5]:+.2f}] X=[{bb[0]:+.2f},{bb[1]:+.2f}]"
                        )
                    elif (
                        comp_meta[i]["boundary_edges"] == 0
                        and not comp_meta[i]["floating"]
                        and len(comps[i]) >= 10000
                        and (
                            (not intersects_any and 0.25 < best_host_dist < 10.0)
                            or any(ng.get("normal_z", 0.0) < -0.5 for ng in comp_meta[i]["curved_ngons"])
                        )
                    ):
                        # Broad closed shell/cap hovering 0.25..10mm off host or carrying downward bottom N-gons
                        comp_meta[i]["tags"].append("SEATED_GAP_RISK")
                if floating_found == 0:
                    print(f"  No floating components detected (>{float_tol:.3f} & non-intersecting).")
                sub_rec.set_meta(floating_components=floating_found)

        # Print component summary
        multi_src = len(src_names) > 1
        for meta in comp_meta:
            if meta["tags"]:
                src_str = f" src={meta['src']}" if multi_src else ""
                bb = meta["bbox_mm"]
                print(
                    f"  #{meta['id']:2d} F={meta['faces']:7d} host=#{meta['nearest_host_id']:2d} "
                    f"Z=[{bb[4]:+.1f},{bb[5]:+.1f}]{src_str} | " + " | ".join(meta["tags"])
                )

        if not args.skip_self_inter:
            print("=== PER-COMPONENT SELF-INTERSECTION SUMMARY ===")
            print(
                f"  Internal non-adjacent self-intersections: {total_si_pairs} pair(s) / "
                f"{total_si_faces} face(s) across {len(si_reports)}/{len(comps)} component(s) "
                f"(cross-component Boolean overlaps intentionally excluded)."
            )
            si_reports.sort(key=lambda x: -x[0])
            for si_pairs, si_f_cnt, meta, clusters in si_reports:
                src_str = f" src={meta['src']}" if multi_src else ""
                cl_s = "; ".join(f"{cnt}f@({cx:+.1f},{cy:+.1f},{cz:+.1f})" for cnt, (cx, cy, cz) in clusters)
                print(
                    f"  SELF_INTER #{meta['id']:2d} (F={meta['faces']:7d}{src_str}): "
                    f"pairs={si_pairs}, faces={si_f_cnt} | hotspots: {cl_s}"
                )

        # Save v2 outputs (cache .blend, diagnosis.json, repair_plan.json) when --out-dir is given
        if args.out_dir:
            cache_path = os.path.join(args.out_dir, "components_cache.blend") if not args.no_cache else None
            if cache_path:
                with tlog.stage("diagnose", substage="save_cache_blend"):
                    _save_components_cache(comps, cache_path, work_h_mm)

            diag_json_path = os.path.join(args.out_dir, "diagnosis.json")
            diag_payload = {
                "version": 2,
                "input": args.input,
                "normalized_mm": normalized_mm,
                "target_height_mm": work_h_mm,
                "front_axis": args.front_axis,
                "source_objects": src_names,
                "totals": {
                    "verts": n_v,
                    "edges": n_e,
                    "faces": n_f,
                    "components": len(comps),
                    "boundary": b_all,
                    "non_manifold": nm_all,
                    "gt2_edges": gt2_all,
                    "wire": wire_all,
                    "ngons": ngon_all,
                    "internal_self_inter_pairs": total_si_pairs,
                    "internal_self_inter_faces": total_si_faces,
                    "floating_components": floating_found,
                },
                "components": comp_meta,
            }
            with open(diag_json_path, "w", encoding="utf-8") as df:
                json.dump(diag_payload, df, ensure_ascii=False, indent=2)

            plan_entries = [_suggest_plan_entry(m, work_h_mm) for m in comp_meta]
            review_ids = [e["id"] for e in plan_entries if e["status"] == "review_needed"]
            plan_json_path = os.path.join(args.out_dir, "repair_plan.json")
            plan_payload = {
                "version": 2,
                "input": args.input,
                "cache_blend": cache_path,
                "target_height_mm": work_h_mm,
                "front_axis": args.front_axis,
                "all_objects": bool(args.all_objects),
                "exclude_objects": args.exclude_objects,
                "review_needed_ids": review_ids,
                "components": plan_entries,
            }
            with open(plan_json_path, "w", encoding="utf-8") as pf:
                json.dump(plan_payload, pf, ensure_ascii=False, indent=2)

            print(f"Saved diagnosis: {diag_json_path}")
            print(
                f"Saved repair plan draft: {plan_json_path} "
                f"(auto={len(plan_entries)-len(review_ids)}, review_needed={len(review_ids)}: {review_ids})"
            )

        bm.free()
        top_rec.set_meta(
            verts=n_v,
            faces=n_f,
            components=len(comps),
            self_inter_pairs=total_si_pairs,
            floating_components=floating_found,
        )


if __name__ == "__main__":
    main()
