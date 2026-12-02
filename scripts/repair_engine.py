"""Manifest-driven surgical repair engine for blender-3dprint-repair v2.

Usage:
    blender --background --python-exit-code 1 --python repair_engine.py -- \
        --plan scratch/repair_plan.json \
        --output-stl out/model-已修复-1450mm.stl \
        [--output-blend out/model-已修复-1450mm.blend] \
        [--cache-blend scratch/components_cache.blend] \
        [--custom-hook scratch/custom_hooks.py] \
        [--preflight-only] \
        [--timing-log scratch/timing.jsonl]
"""
import argparse
import importlib.util
import json
import os
import sys
from collections import deque

import bmesh
import bpy
import mathutils
from mathutils import Vector

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from mesh_utils import clean_pinch_vertices_bmesh
from repair_ops import (
    assert_bmesh_watertight,
    op_cap_holes_fan,
    op_drop_nm_flap,
    op_orient_closed,
    op_poke_convex_caps,
    op_pre_triangulate_ngons,
    op_recess_cap_loop,
    op_replace_curved_visor,
    op_root_floating_part,
    op_seat_inner_wall_to_host,
    op_shift_bottom_ngons,
    op_solid_plug_to_host,
    op_solidify_thin_patch,
    op_subsurf_lowpoly,
)
from stl_harden import configure_mm_blend_scene, safe_triangulate_and_stl_harden
from timing_log import TimingLogger


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Execute a repair_plan.json manifest to produce a watertight native-mm STL.")
    p.add_argument("--plan", required=True, help="Path to repair_plan.json.")
    p.add_argument("--output-stl", required=True, help="Output native-mm binary .stl path.")
    p.add_argument("--output-blend", default=None, help="Optional output native-mm .blend path (omitted by default for speed).")
    p.add_argument("--cache-blend", default=None, help="Override path to components_cache.blend from diagnose_mesh.py.")
    p.add_argument("--input", default=None, help="Fallback input .obj/.stl/.blend if no cache_blend is available.")
    p.add_argument("--custom-hook", default=None, help="Optional Python file defining custom_fix(comp_id, bm, ctx, params).")
    p.add_argument("--report-out", default=None, help="Optional path for repair_report.json (default: sibling of --plan).")
    p.add_argument("--preflight-only", action="store_true", help="Run only Phase 2 surgical fixes + per-component preflight checks.")
    p.add_argument("--object-name", default=None, help="Optional mesh object name inside .blend.")
    p.add_argument("--timing-log", default=None, help="Optional UTF-8 JSONL timing log path (inside scratch/).")
    return p.parse_args(argv)


def _load_custom_hook(hook_path):
    if not hook_path:
        return None
    spec = importlib.util.spec_from_file_location("_repair_custom_hook", hook_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load custom hook module: {hook_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_components_from_cache(cache_blend_path):
    """Load pre-normalized, pre-split Comp_NNN objects from components_cache.blend (~1-2s)."""
    bpy.ops.wm.open_mainfile(filepath=cache_blend_path)
    comp_objs = []
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name.startswith("Comp_"):
            try:
                cid = int(o.name.split("_")[1])
                comp_objs.append((cid, o))
            except (IndexError, ValueError):
                pass
    comp_objs.sort(key=lambda t: t[0])
    if not comp_objs:
        raise RuntimeError(f"No Comp_NNN mesh objects found in cache '{cache_blend_path}'.")
    comp_bms = {}
    for cid, o in comp_objs:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.normal_update()
        comp_bms[cid] = bm
    return comp_bms


def _load_components_from_raw(input_path, target_h_mm, all_objects=False, exclude_objects=""):
    """Fallback loader when no components_cache.blend exists."""
    from diagnose_mesh import load_mesh_object

    obj, _ = load_mesh_object(input_path, None, all_objects=all_objects, exclude_objects=exclude_objects)
    bm_all = bmesh.new()
    bm_all.from_mesh(obj.data)
    xs = [v.co.x for v in bm_all.verts]
    ys = [v.co.y for v in bm_all.verts]
    zs = [v.co.z for v in bm_all.verts]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    minz = min(zs)
    sc = float(target_h_mm) / max(max(zs) - minz, 1e-9)
    for v in bm_all.verts:
        v.co.x = (v.co.x - cx) * sc
        v.co.y = (v.co.y - cy) * sc
        v.co.z = (v.co.z - minz) * sc
    bm_all.verts.index_update()
    bm_all.edges.index_update()
    bm_all.faces.index_update()
    bm_all.verts.ensure_lookup_table()
    bm_all.edges.ensure_lookup_table()
    bm_all.faces.ensure_lookup_table()
    bm_all.normal_update()

    vis = [False] * len(bm_all.faces)
    comps = []
    for i in range(len(bm_all.faces)):
        if vis[i]:
            continue
        q = deque([bm_all.faces[i]])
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

    comp_bms = {}
    for cid, fs in enumerate(comps, 1):
        sub = bmesh.new()
        vm = {}
        for f in fs:
            fvs = []
            for v in f.verts:
                nv = vm.get(v)
                if nv is None:
                    nv = sub.verts.new(v.co)
                    vm[v] = nv
                fvs.append(nv)
            sub.faces.new(fvs)
        sub.verts.index_update()
        sub.edges.index_update()
        sub.faces.index_update()
        sub.verts.ensure_lookup_table()
        sub.edges.ensure_lookup_table()
        sub.faces.ensure_lookup_table()
        sub.normal_update()
        comp_bms[cid] = sub
    bm_all.free()
    return comp_bms


def _count_internal_si(bm):
    """Fast internal non-adjacent self-intersection count for modified small/medium parts."""
    bvh = mathutils.bvhtree.BVHTree.FromBMesh(bm)
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    fverts = [tuple(v.index for v in f.verts) for f in bm.faces]
    pairs = 0
    for fi, fj in bvh.overlap(bvh):
        if fi >= fj:
            continue
        vi, vj = fverts[fi], fverts[fj]
        if len(vi) == 3 and len(vj) == 3:
            if vi[0] in vj or vi[1] in vj or vi[2] in vj:
                continue
        else:
            if not set(vi).isdisjoint(vj):
                continue
        pairs += 1
    return pairs


def _apply_action(cid, bm, act, ctx):
    """Dispatch a single JSON action dict onto component bmesh bm."""
    if isinstance(act, str):
        act = {"op": act}
    op = act.get("op", "keep")
    h_mm = ctx["target_height_mm"]
    comp_bms = ctx["comp_bms"]

    if op == "keep":
        return bm, []
    if op == "orient_closed":
        return op_orient_closed(bm)
    if op == "drop_nm_flap":
        return op_drop_nm_flap(bm, max_drop_ratio=act.get("max_drop_ratio", 0.15))
    if op == "cap_holes_fan":
        return op_cap_holes_fan(
            bm,
            max_loop_edges=act.get("max_loop_edges"),
            ref_center=act.get("ref_center"),
        )
    if op == "recess_cap_loop":
        return op_recess_cap_loop(
            bm,
            loop_index=act.get("loop_index", 0),
            target_point=act.get("target_point"),
            target_z=act.get("target_z"),
            scale_xy=act.get("scale_xy", 0.62),
            lerp_factor=act.get("lerp_factor"),
            min_loop_edges=act.get("min_loop_edges", 0),
            all_matching=act.get("all_matching", False),
        )
    if op == "solid_plug_to_host":
        return op_solid_plug_to_host(
            bm,
            host_core_pt=act["host_core"],
            lerp_factor=act.get("lerp_factor", 0.45),
            small_hole_max_edges=act.get("small_hole_max_edges", 48),
            ref_center=act.get("ref_center"),
        )
    if op == "solidify_thin_patch":
        return op_solidify_thin_patch(
            bm,
            ref_center=act["ref_center"],
            thickness_mm=act.get("thickness_mm"),
            host_depth_mm=act.get("host_depth_mm"),
            self_min_width_mm=act.get("self_min_width_mm"),
            h_mm=h_mm,
            mode=act.get("mode", "extrude"),
        )
    if op == "seat_inner_wall_to_host":
        host_id = int(act["host_id"])
        host_bm = comp_bms.get(host_id)
        if host_bm is None:
            raise ValueError(f"Component #{cid} seat_inner_wall_to_host references missing/dropped host #{host_id}")
        return op_seat_inner_wall_to_host(
            bm,
            host_bm=host_bm,
            host_core_pt=act["host_core"],
            proximity_mm=act.get("proximity_mm", 12.0),
            push_mm=act.get("push_mm"),
            embed_mm=act.get("embed_mm", 4.0),
            normal_dot_thresh=act.get("normal_dot_thresh", -0.45),
            z_start=act.get("z_start"),
            z_ramp=act.get("z_ramp", 20.0),
        )
    if op == "shift_bottom_ngons":
        return op_shift_bottom_ngons(
            bm,
            shift_vec=act["shift_vec"],
            normal_z_thresh=act.get("normal_z_thresh", -0.5),
        )
    if op == "root_floating_part":
        return op_root_floating_part(
            bm,
            host_core_pt=act["host_core"],
            host_depth_mm=act.get("host_depth_mm"),
            extrude_mm=act.get("extrude_mm"),
            h_mm=h_mm,
        )
    if op == "replace_curved_visor":
        return op_replace_curved_visor(
            bm,
            h_mm=h_mm,
            poly_deg=act.get("poly_deg", 3),
            step_mm=act.get("step_mm"),
            expand_mm=act.get("expand_mm"),
            back_thick_mm=act.get("back_thick_mm"),
            recess_mm=act.get("recess_mm"),
            front_axis=act.get("front_axis") or ctx["plan"].get("front_axis"),
        )
    if op == "subsurf_lowpoly":
        return op_subsurf_lowpoly(
            bm,
            host_core_pt=act["host_core"],
            extrude_mm=act.get("extrude_mm"),
            levels=act.get("levels", 3),
            h_mm=h_mm,
        )
    if op == "poke_convex_caps":
        return op_poke_convex_caps(bm, min_verts=act.get("min_verts", 16), h_mm=h_mm)
    if op == "pre_triangulate_ngons":
        return op_pre_triangulate_ngons(
            bm,
            skip_z0_base=act.get("skip_z0_base", True),
            base_tol_mm=act.get("base_tol_mm", 0.05),
        )
    if op == "custom":
        hook_mod = ctx.get("custom_hook")
        if hook_mod is None:
            raise RuntimeError(f"Component #{cid} uses op='custom' but no --custom-hook was provided.")
        fn_name = act.get("func", "custom_fix")
        fn = getattr(hook_mod, fn_name, None)
        if fn is None:
            raise RuntimeError(f"Custom hook function '{fn_name}' not found in {ctx.get('custom_hook_path')}")
        res = fn(cid, bm, ctx, act)
        if isinstance(res, tuple):
            return res
        return res, []

    raise ValueError(f"Unknown repair op '{op}' for component #{cid}")


def _run_manifold_union(target_obj, part_objs):
    col = bpy.data.collections.new("_UnionParts")
    bpy.context.scene.collection.children.link(col)
    for po in part_objs:
        for c in list(po.users_collection):
            c.objects.unlink(po)
        col.objects.link(po)

    bpy.ops.object.select_all(action="DESELECT")
    target_obj.select_set(True)
    bpy.context.view_layer.objects.active = target_obj
    mod = target_obj.modifiers.new(name="ManifoldUnion", type="BOOLEAN")
    mod.operation = "UNION"
    mod.operand_type = "COLLECTION"
    mod.collection = col
    mod.solver = "MANIFOLD"
    bpy.ops.object.modifier_apply(modifier="ManifoldUnion")

    for po in part_objs:
        bpy.data.objects.remove(po, do_unlink=True)
    bpy.data.collections.remove(col)


def main():
    args = parse_args()
    with open(args.plan, "r", encoding="utf-8") as f:
        plan = json.load(f)

    target_h_mm = float(plan["target_height_mm"])
    cache_blend = args.cache_blend or plan.get("cache_blend")
    raw_input = args.input or plan.get("input")
    custom_hook_path = args.custom_hook or plan.get("custom_hook")
    custom_hook = _load_custom_hook(custom_hook_path)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_stl)), exist_ok=True)
    if args.output_blend:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_blend)), exist_ok=True)
    report_path = args.report_out or os.path.join(os.path.dirname(os.path.abspath(args.plan)), "repair_report.json")
    tlog = TimingLogger(args.timing_log)

    with tlog.stage("repair", meta={"plan": args.plan, "target_h_mm": target_h_mm}) as top_rec:
        with tlog.stage("repair", substage="load_components") as sub_rec:
            if cache_blend and os.path.isfile(cache_blend):
                comp_bms = _load_components_from_cache(cache_blend)
                print(f"Loaded {len(comp_bms)} pre-split component(s) from cache: {cache_blend}")
                src_mode = "cache_blend"
            elif raw_input and os.path.isfile(raw_input):
                comp_bms = _load_components_from_raw(
                    raw_input,
                    target_h_mm,
                    all_objects=bool(plan.get("all_objects", False)),
                    exclude_objects=plan.get("exclude_objects", ""),
                )
                print(f"Loaded and split {len(comp_bms)} component(s) from raw input: {raw_input}")
                src_mode = "raw_input"
            else:
                raise FileNotFoundError(
                    f"Neither cache_blend ('{cache_blend}') nor raw input ('{raw_input}') exists."
                )
            sub_rec.set_meta(components=len(comp_bms), source=src_mode)

        plan_entries = {int(c["id"]): c for c in plan.get("components", [])}
        dropped_ids = []
        extra_bms = []
        preflight_warnings = []
        ctx = {
            "target_height_mm": target_h_mm,
            "comp_bms": comp_bms,
            "plan": plan,
            "custom_hook": custom_hook,
            "custom_hook_path": custom_hook_path,
        }

        with tlog.stage("repair", substage="surgical_component_fixes") as sub_rec:
            modified_cnt = 0
            for cid in sorted(comp_bms.keys()):
                entry = plan_entries.get(cid, {"id": cid, "actions": [{"op": "keep"}]})
                # Support both actions: [...] and single shorthand action: "drop"/"keep"
                actions = entry.get("actions")
                if actions is None:
                    single = entry.get("action", "keep")
                    actions = [{"op": single}] if isinstance(single, str) else [single]

                if any((a == "drop" or (isinstance(a, dict) and a.get("op") == "drop")) for a in actions):
                    print(f"Dropping #{cid:2d} ({entry.get('reason', 'plan drop')})...")
                    comp_bms[cid].free()
                    comp_bms[cid] = None
                    dropped_ids.append(cid)
                    continue

                is_noop = all((a == "keep" or (isinstance(a, dict) and a.get("op") == "keep")) for a in actions)
                bm = comp_bms[cid]
                pre_si = None
                if not is_noop:
                    modified_cnt += 1
                    print(f"Fixing #{cid:2d} ({[a.get('op') if isinstance(a, dict) else a for a in actions]})...")
                    if len(bm.faces) <= 150000:
                        pre_si = _count_internal_si(bm)
                    for act in actions:
                        bm, extras = _apply_action(cid, bm, act, ctx)
                        comp_bms[cid] = bm
                        for eb in extras:
                            extra_bms.append((f"#{cid}_extra_{len(extra_bms)+1}", eb))

                # Pre-union hard gate on EVERY kept component
                assert_bmesh_watertight(comp_bms[cid], f"#{cid}")
                if pre_si is not None and len(comp_bms[cid].faces) <= 150000:
                    post_si = _count_internal_si(comp_bms[cid])
                    if post_si > pre_si + 20:
                        msg = f"PREFLIGHT WARNING #{cid}: internal self-intersections increased {pre_si} -> {post_si}!"
                        print(f"  {msg}")
                        preflight_warnings.append(msg)

            for elbl, eb in extra_bms:
                assert_bmesh_watertight(eb, elbl)

            sub_rec.set_meta(
                modified_components=modified_cnt,
                dropped_components=len(dropped_ids),
                extra_solids=len(extra_bms),
                preflight_warnings=len(preflight_warnings),
            )

        if args.preflight_only:
            print(f"PREFLIGHT ONLY COMPLETE: all kept components watertight; dropped={dropped_ids}; warnings={len(preflight_warnings)}")
            for bm in comp_bms.values():
                if bm is not None:
                    bm.free()
            for _, eb in extra_bms:
                eb.free()
            return

        with tlog.stage("repair", substage="manifold_union_and_shell") as sub_rec:
            bpy.ops.wm.read_factory_settings(use_empty=(args.output_blend is None))
            for o in list(bpy.data.objects):
                bpy.data.objects.remove(o, do_unlink=True)

            objs_to_union = []
            for cid in sorted(comp_bms.keys()):
                bm = comp_bms[cid]
                if bm is None:
                    continue
                m = bpy.data.meshes.new(f"Part_{cid}")
                bm.to_mesh(m)
                bm.free()
                o = bpy.data.objects.new(f"Part_{cid}", m)
                bpy.context.scene.collection.objects.link(o)
                objs_to_union.append(o)
            for elbl, eb in extra_bms:
                m = bpy.data.meshes.new(elbl)
                eb.to_mesh(m)
                eb.free()
                o = bpy.data.objects.new(elbl, m)
                bpy.context.scene.collection.objects.link(o)
                objs_to_union.append(o)

            # Union secondary parts into the largest component
            objs_to_union.sort(key=lambda o: -len(o.data.polygons))
            main_obj = objs_to_union[0]
            pre_v = len(main_obj.data.vertices)
            if len(objs_to_union) > 1:
                _run_manifold_union(main_obj, objs_to_union[1:])
                post_v = len(main_obj.data.vertices)
                print(f"MANIFOLD union complete: main verts {pre_v} -> {post_v}")
                assert post_v != pre_v, (
                    f"MANIFOLD union silently no-oped! Verts stayed {pre_v}. "
                    "Inspect individual operands for internal chord collisions or degenerate geometry."
                )
            else:
                post_v = pre_v

            # Extract single largest outer shell (strips trapped disconnected interior cavities)
            bm_u = bmesh.new()
            bm_u.from_mesh(main_obj.data)
            bm_u.verts.index_update()
            bm_u.edges.index_update()
            bm_u.faces.index_update()
            bm_u.verts.ensure_lookup_table()
            bm_u.edges.ensure_lookup_table()
            bm_u.faces.ensure_lookup_table()

            vis_u = [False] * len(bm_u.faces)
            u_comps = []
            for i in range(len(bm_u.faces)):
                if vis_u[i]:
                    continue
                q = deque([bm_u.faces[i]])
                vis_u[i] = True
                fs = []
                while q:
                    f = q.popleft()
                    fs.append(f)
                    for e in f.edges:
                        for lf in e.link_faces:
                            if not vis_u[lf.index]:
                                vis_u[lf.index] = True
                                q.append(lf)
                u_comps.append(fs)
            u_comps.sort(key=lambda x: -len(x))
            print(f"Post-union shells: {len(u_comps)} (sizes={[len(c) for c in u_comps[:6]]})")
            if len(u_comps) > 1:
                drop_fs = [f for c in u_comps[1:] for f in c]
                bmesh.ops.delete(bm_u, geom=drop_fs, context="FACES")
                wires = [e for e in bm_u.edges if not e.link_faces]
                if wires:
                    bmesh.ops.delete(bm_u, geom=wires, context="EDGES")
                orph_vs = [v for v in bm_u.verts if not v.link_faces]
                if orph_vs:
                    bmesh.ops.delete(bm_u, geom=orph_vs, context="VERTS")

            zs_u = [v.co.z for v in bm_u.verts]
            h_u = max(zs_u) - min(zs_u) if zs_u else 0.0
            assert abs(h_u - target_h_mm) / max(target_h_mm, 1.0) < 0.05, (
                f"Post-union height {h_u:.2f}mm drifted >5% from target {target_h_mm:.2f}mm (possible MANIFOLD no-op!)."
            )
            cleaned_pinch = clean_pinch_vertices_bmesh(bm_u, sep_mm=0.008)
            if cleaned_pinch:
                print(f"Cleaned {cleaned_pinch} post-union pinch vertex(es).")

            bm_u.to_mesh(main_obj.data)
            bm_u.free()
            main_obj.data.update()
            out_name = args.object_name or os.path.splitext(os.path.basename(args.output_stl))[0]
            main_obj.name = out_name
            main_obj.data.name = out_name
            sub_rec.set_meta(post_union_verts=post_v, raw_shells=len(u_comps), final_faces=len(main_obj.data.polygons))

        with tlog.stage("repair", substage="stl_harden_and_export") as sub_rec:
            configure_mm_blend_scene(main_obj, target_height_mm=target_h_mm, center_xy=True, ground_z=True)
            bm_fin = bmesh.new()
            bm_fin.from_mesh(main_obj.data)
            sharp_deg = 35.0 if args.output_blend else None
            stats = safe_triangulate_and_stl_harden(
                bm_fin,
                unit="mm",
                mark_sharp_angle_deg=sharp_deg,
                min_vert_sep_mm=0.0012,
                fix_pinch_verts=True,
            )
            bm_fin.to_mesh(main_obj.data)
            bm_fin.free()
            main_obj.data.update()

            if args.output_blend:
                n_poly = len(main_obj.data.polygons)
                main_obj.data.polygons.foreach_set("use_smooth", [True] * n_poly)
                main_obj.data.update()
                bpy.context.preferences.filepaths.save_version = 0
                bpy.ops.wm.save_as_mainfile(filepath=args.output_blend)
                print(f"Saved BLEND: {args.output_blend} ({os.path.getsize(args.output_blend)} bytes)")

            bpy.ops.object.select_all(action="DESELECT")
            main_obj.select_set(True)
            bpy.context.view_layer.objects.active = main_obj
            bpy.ops.wm.stl_export(
                filepath=args.output_stl,
                export_selected_objects=True,
                ascii_format=False,
                global_scale=1.0,
                use_scene_unit=False,
            )
            stl_bytes = os.path.getsize(args.output_stl)
            print(f"Saved STL:   {args.output_stl} ({stl_bytes} bytes)")
            sub_rec.set_meta(verts=stats["verts"], faces=stats["faces"], stl_bytes=stl_bytes)

        report = {
            "version": 2,
            "plan": args.plan,
            "output_stl": args.output_stl,
            "output_blend": args.output_blend,
            "target_height_mm": target_h_mm,
            "dropped_ids": dropped_ids,
            "preflight_warnings": preflight_warnings,
            "stats": stats,
            "stl_bytes": stl_bytes,
        }
        with open(report_path, "w", encoding="utf-8") as rf:
            json.dump(report, rf, ensure_ascii=False, indent=2)
        print(f"Saved report: {report_path}")
        top_rec.set_meta(verts=stats["verts"], faces=stats["faces"], out_stl=args.output_stl)


if __name__ == "__main__":
    main()
