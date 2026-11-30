"""Read-only Blender headless topology diagnostic for 3D printing repair.

Usage:
    blender --background --python-exit-code 1 --python diagnose_mesh.py -- --input model.blend
    blender --background model.blend --python-exit-code 1 --python diagnose_mesh.py
"""
import argparse
import os
import sys
from collections import deque
import bpy
import bmesh
import mathutils
from mathutils import Vector

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
from timing_log import TimingLogger


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Diagnose mesh topology for 3D printing repair.")
    p.add_argument("--input", default=None, help="Path to .blend, .obj, or .stl (optional if .blend already loaded).")
    p.add_argument("--object", default=None, help="Specific mesh object name (defaults to largest mesh).")
    p.add_argument("--all-objects", action="store_true", help="Join all mesh objects (except --exclude-objects) for unified multi-object diagnosis.")
    p.add_argument("--exclude-objects", default="", help="Comma-separated object names to exclude with --all-objects (e.g. 'Text').")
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

    # Apply transforms on all mesh objects first so multi-object inventory reports world coordinates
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
        diam = ((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2) ** 0.5
        z_span = max(zs) - min(zs)
        cx, cy, cz = sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)
        loops.append((len(es), diam, z_span, (cx, cy, cz)))
    loops.sort(key=lambda x: -x[1])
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
    """Scan a single connected component for internal non-adjacent face self-intersections.

    Inter-component overlaps between distinct parts intended for Boolean union are NOT scanned here.
    Returns (si_pairs, affected_face_count, top_clusters, bvh_tree).
    """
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


def main():
    args = parse_args()
    tlog = TimingLogger(args.timing_log)

    with tlog.stage(
        "diagnose",
        meta={
            "input": args.input,
            "all_objects": args.all_objects,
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
            xs_all = [v.co.x for v in bm.verts]
            ys_all = [v.co.y for v in bm.verts]
            zs_all = [v.co.z for v in bm.verts]
            raw_h = max(max(zs_all) - min(zs_all), 1e-6)
            curved_tol = 0.0014 * raw_h  # scale-invariant (~2mm at 1.45m, ~0.42mm at 0.30m, unit-independent on mm exports)
            print(f"OBJECT: {obj.name} | dim=({max(xs_all)-min(xs_all):.4f}, {max(ys_all)-min(ys_all):.4f}, {raw_h:.4f})")
            if raw_h > 10.0:
                print(f"UNIT_HINT: Raw Z height is {raw_h:.2f} (>10) — likely already in mm (or cm). Normalize to exact target native millimeters (e.g. 300mm-2000mm+) in Phase 0.")
            else:
                print(f"UNIT_HINT: Raw Z height is {raw_h:.4f} (<=10) — likely in meters! Convert to target native millimeters (e.g. *1000 -> {raw_h*1000:.1f}mm) in Phase 0 so STL exports natively in mm for Magics/Bambu Studio.")
            print(f"BBOX: X=[{min(xs_all):.3f},{max(xs_all):.3f}] Y=[{min(ys_all):.3f},{max(ys_all):.3f}] Z=[{min(zs_all):.3f},{max(zs_all):.3f}]")
            print(f"TOTAL: V={n_v} E={n_e} F={n_f} | boundary={b_all} non_manifold={nm_all} >2faces={gt2_all} wire={wire_all} ngons={ngon_all}")

            # Extract connected components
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

                src_label = src_names[0]
                if src_layer is not None and len(src_names) > 1:
                    sids = sorted({f[src_layer] for f in fs if 0 <= f[src_layer] < len(src_names)})
                    if sids:
                        src_label = "+".join(src_names[s] for s in sids[:2])
                        if len(sids) > 2:
                            src_label += f"+{len(sids)-2}"

                vol = 0.0
                curved_ngons = []
                for f in fs:
                    v0 = f.verts[0].co
                    for k in range(1, len(f.verts) - 1):
                        vol += v0.dot(f.verts[k].co.cross(f.verts[k + 1].co)) / 6.0
                    if len(f.verts) >= 20:
                        c = f.calc_center_median()
                        n = f.normal
                        max_dev = max(abs((v.co - c).dot(n)) for v in f.verts) if n.length > 1e-6 else 0.0
                        if max_dev > curved_tol:
                            curved_ngons.append((len(f.verts), max_dev, f.calc_area()))

                # Check bowtie pinch boundary verts (degree > 2)
                vdeg = {}
                for e in b_edges:
                    for v in e.verts:
                        vdeg[v] = vdeg.get(v, 0) + 1
                pinch_cnt = sum(1 for d in vdeg.values() if d > 2)

                tags = []
                if gt2_edges:
                    subs = manifold_subregion_sizes(fs)
                    tags.append(f"NM>2({len(gt2_edges)}, subs={subs[:5]})")
                if b_edges:
                    loops = trace_loops(b_edges)
                    l_str = ", ".join(f"{ne}e/d={d:.3f}/dz={dz:.3f}" for ne, d, dz, _ in loops[:4])
                    if len(loops) > 4:
                        l_str += f" +{len(loops)-4}more"
                    tags.append(f"OPEN({len(b_edges)}e, {len(loops)} loops: {l_str})")
                if pinch_cnt:
                    tags.append(f"PINCH_VERTS({pinch_cnt})")
                # For closed shells, signed volume < 0 reliably detects inverted normals.
                # For open shells (especially far off-origin), origin-referenced volume is unreliable — use centroid radial dot!
                if not b_edges:
                    if vol < 0:
                        tags.append(f"FLIPPED(vol={vol:+.5f})")
                else:
                    c_comp = Vector((sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)))
                    dots = [
                        f.normal.dot((f.calc_center_median() - c_comp).normalized())
                        for f in fs
                        if (f.calc_center_median() - c_comp).length > 1e-6
                    ]
                    avg_out_dot = sum(dots) / len(dots) if dots else 0.0
                    if avg_out_dot < -0.15:
                        tags.append(f"FLIPPED(open, avg_out_dot={avg_out_dot:+.3f})")
                if curved_ngons:
                    curved_ngons.sort(key=lambda x: -x[1])
                    unit_lbl = "u" if raw_h > 10.0 else "mm"
                    mult = 1.0 if raw_h > 10.0 else 1000.0
                    ng_s = ", ".join(f"{nv}v/dev={dev*mult:.1f}{unit_lbl}" for nv, dev, _ in curved_ngons[:3])
                    tags.append(f"CURVED_NGON({ng_s})")
                if len(fs) <= 20 and b_edges:
                    tags.append("STRAY_CANDIDATE")
                elif 20 < len(fs) <= 500:
                    tags.append("LOW_POLY")

                comp_meta.append(
                    {
                        "idx": idx,
                        "n_faces": len(fs),
                        "vol": vol,
                        "bb": bb,
                        "src": src_label,
                        "tags": tags,
                    }
                )
            sub_rec.set_meta(verts=n_v, faces=n_f, components=len(comps), boundary=b_all, non_manifold=nm_all)

        # Per-component internal non-adjacent self-intersection scan (excludes intentional cross-part Boolean overlaps)
        bvh_cache = {}
        cached_faces = 0
        max_cache_faces = 2_500_000
        si_reports = []
        total_si_pairs = 0
        total_si_faces = 0
        if not args.skip_self_inter:
            with tlog.stage("diagnose", substage="component_self_inter") as sub_rec:
                bin_size = max(1e-4, 0.03 * raw_h)
                for ci, fs in enumerate(comps):
                    si_pairs, si_f_cnt, top_clusters, bvh_i = scan_component_self_inter(fs, bin_size)
                    if not args.skip_floating and len(comps) > 1 and (ci == 0 or cached_faces + len(fs) <= max_cache_faces):
                        bvh_cache[ci] = bvh_i
                        cached_faces += len(fs)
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

        multi_src = len(src_names) > 1
        for meta in comp_meta:
            if meta["tags"]:
                src_str = f" src={meta['src']}" if multi_src else ""
                bb = meta["bb"]
                print(
                    f"  #{meta['idx']:2d} F={meta['n_faces']:7d} vol={meta['vol']:+.5f} "
                    f"Z=[{bb[4]:+.3f},{bb[5]:+.3f}]{src_str} | " + " | ".join(meta["tags"])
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
                cl_s = "; ".join(
                    f"{cnt}f@({cx:+.2f},{cy:+.2f},{cz:+.2f})" for cnt, (cx, cy, cz) in clusters
                )
                print(
                    f"  SELF_INTER #{meta['idx']:2d} (F={meta['n_faces']:7d}{src_str}): "
                    f"pairs={si_pairs}, faces={si_f_cnt} | hotspots: {cl_s}"
                )

        # Floating component check (scale-invariant relative to raw_h!)
        floating_found = 0
        if not args.skip_floating and len(comps) > 1:
            with tlog.stage("diagnose", substage="floating_check") as sub_rec:
                print("=== FLOATING COMPONENT CHECK ===")
                pad = 0.035 * raw_h
                float_tol = 0.00007 * raw_h
                unit_lbl = "u" if raw_h > 10.0 else "mm"
                mult = 1.0 if raw_h > 10.0 else 1000.0

                def get_bvh(ci):
                    if ci not in bvh_cache:
                        sub = _build_component_bmesh(comps[ci])
                        bvh_cache[ci] = mathutils.bvhtree.BVHTree.FromBMesh(sub)
                        sub.free()
                    return bvh_cache[ci]

                def bb_near(a, b):
                    return not (
                        a[1] + pad < b[0] or b[1] + pad < a[0]
                        or a[3] + pad < b[2] or b[3] + pad < a[2]
                        or a[5] + pad < b[4] or b[5] + pad < a[4]
                    )

                for i in range(1, len(comps)):  # skip #1 (largest main body)
                    if len(comps[i]) >= 50000:
                        continue
                    bvh_i = get_bvh(i)
                    intersects_any = False
                    min_d = 1e30
                    nearest_j = -1
                    vs_i = comp_verts[i]
                    sample_vs = vs_i[:: max(1, len(vs_i) // 300)]
                    for j in range(len(comps)):
                        if i == j or not bb_near(comp_bboxes[i], comp_bboxes[j]):
                            continue
                        bvh_j = get_bvh(j)
                        if bvh_i.overlap(bvh_j):
                            intersects_any = True
                            break
                        for v in sample_vs:
                            _, _, _, d = bvh_j.find_nearest(v.co)
                            if d < min_d:
                                min_d = d
                                nearest_j = j
                    if not intersects_any:
                        if nearest_j == -1:
                            # Fallback: measure exact distance to main body (#1)
                            bvh_0 = get_bvh(0)
                            for v in sample_vs:
                                _, _, _, d = bvh_0.find_nearest(v.co)
                                if d < min_d:
                                    min_d = d
                                    nearest_j = 0
                        if min_d > float_tol:
                            floating_found += 1
                            bb = comp_bboxes[i]
                            print(
                                f"  FLOATING #{i+1:2d} (F={len(comps[i]):6d}): min_dist={min_d*mult:.3f}{unit_lbl} "
                                f"(nearest=#{nearest_j+1}) Z=[{bb[4]:+.3f},{bb[5]:+.3f}] X=[{bb[0]:+.3f},{bb[1]:+.3f}]"
                            )
                if floating_found == 0:
                    print(f"  No floating components detected (>{float_tol*mult:.3f}{unit_lbl} & non-intersecting).")
                sub_rec.set_meta(floating_components=floating_found)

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
