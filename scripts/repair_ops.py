"""Reusable surgical bmesh geometry operators for blender-3dprint-repair v2.

All operators accept and return native-millimeter bmeshes (1 Blender unit = 1 mm)
and enforce scale-proportional safety clamps so 300mm-2000mm+ sculptures stay watertight
without piercing opposite walls or trapping internal cavities.
"""
import math
from collections import deque

import bmesh
import bpy
from mathutils import Vector
import mathutils
import numpy as np

from mesh_utils import clean_pinch_vertices_bmesh


def compute_bmesh_stats(bm):
    """Return dict of topology counts and signed volume for a bmesh."""
    b_cnt = 0
    nm_e = 0
    gt2_e = 0
    w_cnt = 0
    for e in bm.edges:
        nf = len(e.link_faces)
        if nf == 0:
            w_cnt += 1
            nm_e += 1
        elif nf == 1:
            b_cnt += 1
            nm_e += 1
        elif nf > 2:
            gt2_e += 1
            nm_e += 1
    nm_v = sum(1 for v in bm.verts if not v.is_manifold)
    vol = 0.0
    for f in bm.faces:
        v0 = f.verts[0].co
        for k in range(1, len(f.verts) - 1):
            vol += v0.dot(f.verts[k].co.cross(f.verts[k + 1].co)) / 6.0
    return {
        "verts": len(bm.verts),
        "faces": len(bm.faces),
        "boundary": b_cnt,
        "non_manifold_edges": nm_e,
        "gt2_edges": gt2_e,
        "non_manifold_verts": nm_v,
        "wire": w_cnt,
        "vol": vol,
    }


def assert_bmesh_watertight(bm, label, fix_pinch=True):
    """Assert closed 2-manifold positive-volume bmesh, optionally detaching pinch verts first."""
    st = compute_bmesh_stats(bm)
    if fix_pinch and st["boundary"] == 0 and st["non_manifold_edges"] == 0 and st["non_manifold_verts"] > 0:
        fixed = clean_pinch_vertices_bmesh(bm, sep_mm=0.008)
        if fixed:
            bm.normal_update()
            st = compute_bmesh_stats(bm)
            print(f"  [{label}] Cleaned {fixed} pinch vertex(es) -> nm_v={st['non_manifold_verts']}")
    if st["boundary"] == 0 and st["non_manifold_edges"] == 0 and st["vol"] < 0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.normal_update()
        st = compute_bmesh_stats(bm)
    print(
        f"  [{label}] V={st['verts']} F={st['faces']} b={st['boundary']} "
        f"nm_e={st['non_manifold_edges']} nm_v={st['non_manifold_verts']} w={st['wire']} vol={st['vol']:.1f}"
    )
    assert (
        st["boundary"] == 0
        and st["non_manifold_edges"] == 0
        and st["wire"] == 0
        and st["vol"] > 0
    ), f"Pre-union gate FAILED for {label}: {st}"
    return st


def trace_boundary_loops(bm):
    """Return open boundary loops sorted largest-first as list of dicts."""
    b_edges = [e for e in bm.edges if e.is_boundary]
    if not b_edges:
        return []
    adj = {}
    for e in b_edges:
        adj.setdefault(e.verts[0], []).append(e)
        adj.setdefault(e.verts[1], []).append(e)
    seen = set()
    loops = []
    for e in b_edges:
        if e in seen:
            continue
        st = [e]
        seen.add(e)
        les = []
        lvs = set()
        while st:
            cur = st.pop()
            les.append(cur)
            for v in cur.verts:
                lvs.add(v)
                for ne in adj[v]:
                    if ne not in seen:
                        seen.add(ne)
                        st.append(ne)
        vlist = list(lvs)
        xs = [v.co.x for v in vlist]
        ys = [v.co.y for v in vlist]
        zs = [v.co.z for v in vlist]
        diam = math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)
        center = Vector((sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs)))
        loops.append(
            {
                "edges": les,
                "verts": vlist,
                "n_edges": len(les),
                "diam": diam,
                "z_span": max(zs) - min(zs),
                "center": center,
                "z_min": min(zs),
                "z_max": max(zs),
            }
        )
    loops.sort(key=lambda x: (-x["n_edges"], -x["diam"]))
    return loops


def separate_pinch_verts(bm):
    """Split boundary vertices with boundary degree > 2 (bowtie pinches) so Solidify/extrude stays manifold."""
    b_edges = [e for e in bm.edges if e.is_boundary]
    vdeg = {}
    for e in b_edges:
        for v in e.verts:
            vdeg[v] = vdeg.get(v, 0) + 1
    separated = 0
    for pv, d in list(vdeg.items()):
        if d > 2 and pv.is_valid:
            bmesh.utils.vert_separate(pv, [e for e in pv.link_edges if e.is_boundary])
            separated += 1
    if separated:
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
    return separated


def orient_outward_ref(bm, ref_center):
    """Recalculate normals consistently and flip shell if average radial dot against ref_center is negative."""
    ref = Vector(ref_center)
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()
    dots = []
    for f in bm.faces:
        d = f.calc_center_median() - ref
        if d.length > 1e-6:
            dots.append(f.normal.dot(d.normalized()))
    avg_dot = sum(dots) / len(dots) if dots else 1.0
    if avg_dot < 0.0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.normal_update()
    return avg_dot


def cap_loop_centroid_fan(bm, loop_edges, center_co=None):
    """Cap an open boundary loop with a pure centroid triangle fan matching adjacent face winding."""
    lvs = list({v for e in loop_edges for v in e.verts})
    if not lvs:
        return None
    if center_co is None:
        center_co = sum((v.co for v in lvs), Vector((0.0, 0.0, 0.0))) / len(lvs)
    else:
        center_co = Vector(center_co)
    cv = bm.verts.new(center_co)
    for e in loop_edges:
        if not e.is_valid or not e.link_faces:
            continue
        lf = e.link_faces[0]
        v0, v1 = e.verts[0], e.verts[1]
        matched = False
        for lp in lf.loops:
            if lp.vert == v0 and lp.link_loop_next.vert == v1:
                try:
                    bm.faces.new((v1, v0, cv))
                except ValueError:
                    pass
                matched = True
                break
            if lp.vert == v1 and lp.link_loop_next.vert == v0:
                try:
                    bm.faces.new((v0, v1, cv))
                except ValueError:
                    pass
                matched = True
                break
        if not matched:
            try:
                bm.faces.new((v0, v1, cv))
            except ValueError:
                pass
    return cv


def _extrude_loop_edges(bm, loop_edges):
    ret = bmesh.ops.extrude_edge_only(bm, edges=loop_edges)
    new_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    new_vset = set(new_verts)
    new_edges = [
        g
        for g in ret["geom"]
        if isinstance(g, bmesh.types.BMEdge) and g.verts[0] in new_vset and g.verts[1] in new_vset
    ]
    return new_verts, new_edges


def op_orient_closed(bm):
    """Ensure a closed shell has positive outward-facing signed volume."""
    st = compute_bmesh_stats(bm)
    if st["boundary"] == 0 and st["vol"] < 0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.normal_update()
    return bm, []


def op_drop_nm_flap(bm, max_drop_ratio=0.15):
    """Remove small internal lining flaps causing >2-face T-junctions without splitting the exterior shell."""
    gt2_edges = [e for e in bm.edges if len(e.link_faces) > 2]
    if not gt2_edges:
        return bm, []

    vis = set()
    subs = []
    for f in bm.faces:
        if f in vis:
            continue
        q = deque([f])
        vis.add(f)
        sfs = []
        while q:
            cur = q.popleft()
            sfs.append(cur)
            for e in cur.edges:
                if len(e.link_faces) != 2:
                    continue
                for lf in e.link_faces:
                    if lf not in vis:
                        vis.add(lf)
                        q.append(lf)
        subs.append(sfs)

    subs.sort(key=lambda x: -len(x))
    total_f = len(bm.faces)
    gt2_set = set(gt2_edges)
    to_delete = []
    # Never drop the largest exterior region (subs[0]); delete small subregions touching nm>2 edges
    for sfs in subs[1:]:
        touches_gt2 = any(e in gt2_set for f in sfs for e in f.edges)
        if touches_gt2 and len(sfs) <= max(50, int(total_f * max_drop_ratio)):
            to_delete.extend(sfs)

    if to_delete:
        bmesh.ops.delete(bm, geom=to_delete, context="FACES")
        wires = [e for e in bm.edges if not e.link_faces]
        if wires:
            bmesh.ops.delete(bm, geom=wires, context="EDGES")
        orphs = [v for v in bm.verts if not v.link_faces]
        if orphs:
            bmesh.ops.delete(bm, geom=orphs, context="VERTS")
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.normal_update()
    rem_gt2 = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    print(f"    [op_drop_nm_flap] subregions={[len(s) for s in subs[:6]]}, deleted={len(to_delete)}f, rem_gt2={rem_gt2}")
    return bm, []


def op_cap_holes_fan(bm, max_loop_edges=None, ref_center=None):
    """Cap open boundary loops with pure centroid fans (zero chord collisions)."""
    separate_pinch_verts(bm)
    if ref_center is not None:
        orient_outward_ref(bm, ref_center)
    loops = trace_boundary_loops(bm)
    capped = 0
    for lp in loops:
        if max_loop_edges is not None and lp["n_edges"] > max_loop_edges:
            continue
        cap_loop_centroid_fan(bm, lp["edges"])
        capped += 1
    bm.normal_update()
    print(f"    [op_cap_holes_fan] capped {capped}/{len(loops)} loop(s)")
    return bm, []


def op_recess_cap_loop(
    bm,
    loop_index=0,
    target_point=None,
    target_z=None,
    scale_xy=0.62,
    lerp_factor=None,
    min_loop_edges=0,
    all_matching=False,
):
    """Recess large/wavy open boundary loop(s) inward/upward inside torso or host and centroid-fan cap."""
    separate_pinch_verts(bm)
    loops = trace_boundary_loops(bm)
    if not loops:
        return bm, []
    if all_matching:
        chosen = [lp for lp in loops if lp["n_edges"] >= min_loop_edges]
    else:
        idx = min(max(0, int(loop_index)), len(loops) - 1)
        chosen = [loops[idx]] if loops[idx]["n_edges"] >= min_loop_edges else []

    for lp in chosen:
        les = lp["edges"]
        lvs = lp["verts"]
        hx = sum(v.co.x for v in lvs) / len(lvs)
        hy = sum(v.co.y for v in lvs) / len(lvs)
        new_vs, new_es = _extrude_loop_edges(bm, les)
        if target_z is not None:
            tz = float(target_z)
            sxy = float(scale_xy)
            for v in new_vs:
                v.co.x = hx + (v.co.x - hx) * sxy
                v.co.y = hy + (v.co.y - hy) * sxy
                v.co.z = tz
            cap_loop_centroid_fan(bm, new_es, Vector((hx, hy, tz)))
        elif target_point is not None:
            tp = Vector(target_point)
            lf = 0.40 if lerp_factor is None else float(lerp_factor)
            for v in new_vs:
                v.co = v.co.lerp(tp, lf)
            new_c = sum((v.co for v in new_vs), Vector((0.0, 0.0, 0.0))) / len(new_vs)
            cap_loop_centroid_fan(bm, new_es, new_c.lerp(tp, 0.35))
        else:
            # Default: pull 35% toward loop centroid & upward by 0.5 * z_span
            tz = lp["z_max"] + max(10.0, 0.3 * lp["z_span"])
            for v in new_vs:
                v.co.x = hx + (v.co.x - hx) * float(scale_xy)
                v.co.y = hy + (v.co.y - hy) * float(scale_xy)
                v.co.z = tz
            cap_loop_centroid_fan(bm, new_es, Vector((hx, hy, tz)))
    bm.normal_update()
    print(f"    [op_recess_cap_loop] recessed {len(chosen)} loop(s)")
    return bm, []


def op_solid_plug_to_host(bm, host_core_pt, lerp_factor=0.45, small_hole_max_edges=48, ref_center=None):
    """Plug open/flipped shell rims deep into the solid host core so Boolean union leaves zero internal air pockets."""
    host_core = Vector(host_core_pt)
    n_sep = separate_pinch_verts(bm)
    orient_outward_ref(bm, Vector(ref_center) if ref_center is not None else host_core)
    loops = trace_boundary_loops(bm)
    main_edges = loops[0]["n_edges"] if loops else 0
    plugged = 0
    fanned = 0
    for idx_lp, lp in enumerate(loops):
        # Never treat the sole or largest main rim as a minor pinhole!
        is_minor_pinhole = (
            len(loops) > 1
            and idx_lp > 0
            and lp["n_edges"] <= int(small_hole_max_edges)
            and lp["n_edges"] < 0.35 * main_edges
        )
        if is_minor_pinhole:
            cap_loop_centroid_fan(bm, lp["edges"])
            fanned += 1
        else:
            new_vs, new_es = _extrude_loop_edges(bm, lp["edges"])
            for v in new_vs:
                v.co = v.co.lerp(host_core, float(lerp_factor))
            cap_loop_centroid_fan(bm, new_es)
            plugged += 1
    bm.normal_update()
    print(
        f"    [op_solid_plug_to_host] pinch_sep={n_sep}, plugged_loops={plugged}, "
        f"fanned_small={fanned}, lerp={lerp_factor}"
    )
    return bm, []


def _radial_solidify_inward(bm, host_core, thickness_mm):
    """Build a radial-inward closed solid directly in bmesh (zero outward spikes over tucked-under creases)."""
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    orig_verts = list(bm.verts)
    orig_faces = list(bm.faces)
    b_edges = [e for e in bm.edges if e.is_boundary]

    inner_map = {}
    for v in orig_verts:
        d = host_core - v.co
        step = d.normalized() * thickness_mm if d.length > 1e-6 else Vector((0.0, 0.0, -thickness_mm))
        # Clamp so inner vertex never crosses past host_core
        if d.length > 1e-6 and step.length > 0.85 * d.length:
            step = d * 0.85
        inner_map[v] = bm.verts.new(v.co + step)

    for f in orig_faces:
        ivs = [inner_map[v] for v in reversed(f.verts)]
        try:
            bm.faces.new(ivs)
        except ValueError:
            pass

    for e in b_edges:
        if not e.link_faces:
            continue
        lf = e.link_faces[0]
        v0, v1 = e.verts[0], e.verts[1]
        i0, i1 = inner_map[v0], inner_map[v1]
        matched = False
        for lp in lf.loops:
            if lp.vert == v0 and lp.link_loop_next.vert == v1:
                try:
                    bm.faces.new((v1, v0, i0, i1))
                except ValueError:
                    pass
                matched = True
                break
            if lp.vert == v1 and lp.link_loop_next.vert == v0:
                try:
                    bm.faces.new((v0, v1, i1, i0))
                except ValueError:
                    pass
                matched = True
                break
        if not matched:
            try:
                bm.faces.new((v0, v1, i1, i0))
            except ValueError:
                pass

    bm.normal_update()
    return bm


def op_solidify_thin_patch(
    bm,
    ref_center,
    thickness_mm=None,
    host_depth_mm=None,
    self_min_width_mm=None,
    h_mm=1450.0,
    mode="extrude",
):
    """Orient thin open patch outward and solidify inward with strict double-clamp (host depth & self width)."""
    separate_pinch_verts(bm)
    orient_outward_ref(bm, ref_center)

    thick = float(thickness_mm) if thickness_mm is not None else max(1.5, min(10.0, 0.005 * float(h_mm)))
    if host_depth_mm is not None and float(host_depth_mm) > 0:
        thick = min(thick, 0.30 * float(host_depth_mm))
    if self_min_width_mm is not None and float(self_min_width_mm) > 0:
        thick = min(thick, 0.30 * float(self_min_width_mm))
    thick = max(0.5, thick)

    if mode == "radial":
        out_bm = _radial_solidify_inward(bm, Vector(ref_center), thick)
        print(f"    [op_solidify_thin_patch] radial inward thickness={thick:.2f}mm")
        return out_bm, []

    mesh = bpy.data.meshes.new("_tmp_sol")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("_tmp_sol", mesh)
    bpy.context.scene.collection.objects.link(obj)
    mod = obj.modifiers.new(name="Sol", type="SOLIDIFY")
    mod.solidify_mode = "EXTRUDE"
    mod.thickness = thick
    mod.offset = -1.0
    mod.use_rim = True
    mod.use_even_offset = False
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier="Sol")
    out_bm = bmesh.new()
    out_bm.from_mesh(obj.data)
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh)
    out_bm.normal_update()
    print(f"    [op_solidify_thin_patch] extrude inward thickness={thick:.2f}mm (use_even_offset=False)")
    return out_bm, []


def op_seat_inner_wall_to_host(
    bm,
    host_bm,
    host_core_pt,
    proximity_mm=12.0,
    push_mm=None,
    embed_mm=4.0,
    normal_dot_thresh=-0.45,
    z_start=None,
    z_ramp=20.0,
):
    """Smoothly seat inner-facing vertices of a wrapped band/strap into the adjacent host without step foldovers."""
    bm.normal_update()
    bvh_host = mathutils.bvhtree.BVHTree.FromBMesh(host_bm)
    hc = Vector(host_core_pt)
    prox = float(proximity_mm)
    thresh = float(normal_dot_thresh)
    seated = 0
    for v in bm.verts:
        if z_start is not None and v.co.z <= float(z_start):
            continue
        rad = v.co - hc
        if rad.length <= 1e-3:
            continue
        ndot = v.normal.dot(rad.normalized())
        if ndot >= thresh:
            continue
        loc, norm, _, d = bvh_host.find_nearest(v.co)
        if loc is None or d is None or d >= prox:
            continue
        # Only pull vertices outside the host surface, ramping smoothly by normal angle and z_ramp
        if (v.co - loc).dot(norm) >= 0.0:
            wz = min(1.0, (v.co.z - float(z_start)) / max(float(z_ramp), 1e-3)) if z_start is not None else 1.0
            wn = min(1.0, (thresh - ndot) / 0.25)
            target_push = float(push_mm) if push_mm is not None else min(prox, d + float(embed_mm))
            push = target_push * wz * wn
            if push > 0.01:
                v.co += (hc - v.co).normalized() * push
                seated += 1
    bm.normal_update()
    print(f"    [op_seat_inner_wall_to_host] smoothly seated {seated} inner verts (prox<{prox}mm, z_start={z_start})")
    return bm, []


def op_shift_bottom_ngons(bm, shift_vec, normal_z_thresh=-0.5):
    """Shift vertices of downward-facing N-gons (e.g. seated hat dome bottom) deeper into the host solid."""
    bm.normal_update()
    sv = Vector(shift_vec)
    bot_ngs = [f for f in bm.faces if len(f.verts) > 4 and f.normal.z < float(normal_z_thresh)]
    bot_vs = list({v for f in bot_ngs for v in f.verts})
    for v in bot_vs:
        v.co += sv
    bm.normal_update()
    print(f"    [op_shift_bottom_ngons] shifted {len(bot_vs)} verts across {len(bot_ngs)} N-gon(s) by {tuple(round(c,2) for c in sv)}")
    return bm, []


def op_root_floating_part(bm, host_core_pt, host_depth_mm=None, extrude_mm=None, h_mm=1450.0):
    """Root a floating exterior part (eye/button/badge) by extruding its entire back face into the host."""
    host_core = Vector(host_core_pt)
    # Cap tiny pinhole first if any
    for lp in trace_boundary_loops(bm):
        cap_loop_centroid_fan(bm, lp["edges"])
    bm.normal_update()
    st = compute_bmesh_stats(bm)
    if st["vol"] < 0:
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.normal_update()

    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    part_c = Vector((0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs))))
    to_host = host_core - part_c
    to_host_n = to_host.normalized() if to_host.length > 1e-6 else Vector((-1.0, 0.0, 0.0))

    depth = float(extrude_mm) if extrude_mm is not None else max(2.5, min(15.0, 0.008 * float(h_mm)))
    if host_depth_mm is not None and float(host_depth_mm) > 0:
        depth = min(depth, 0.30 * float(host_depth_mm))
    depth = max(2.0, depth)

    # Prefer a large single back N-gon facing the host (common on sculpted eyes/badges)
    back_ngons = [f for f in bm.faces if len(f.verts) >= 20 and f.normal.dot(to_host_n) > 0.25]
    if back_ngons:
        back_ng = max(back_ngons, key=lambda f: (len(f.verts), f.calc_area()))
        ex_dir = back_ng.normal.normalized()
        if ex_dir.dot(to_host_n) < 0:
            ex_dir = to_host_n
        ret = bmesh.ops.extrude_face_region(bm, geom=[back_ng])
        for g in ret["geom"]:
            if isinstance(g, bmesh.types.BMVert):
                g.co += ex_dir * depth
        if back_ng.is_valid:
            bmesh.ops.delete(bm, geom=[back_ng], context="FACES_ONLY")
        print(f"    [op_root_floating_part] extruded back N-gon ({len(back_ng.verts) if back_ng.is_valid else 'del'}v) by {depth:.2f}mm")
    else:
        # Select contiguous host-facing back face patch
        back_fs = [f for f in bm.faces if f.normal.dot(to_host_n) > 0.45]
        if not back_fs:
            ranked = sorted(bm.faces, key=lambda f: -f.normal.dot(to_host_n))
            back_fs = ranked[: max(1, len(ranked) // 4)]
        ret = bmesh.ops.extrude_face_region(bm, geom=back_fs)
        for g in ret["geom"]:
            if isinstance(g, bmesh.types.BMVert):
                g.co += to_host_n * depth
        valid_orig = [f for f in back_fs if f.is_valid]
        if valid_orig:
            bmesh.ops.delete(bm, geom=valid_orig, context="FACES_ONLY")
        print(f"    [op_root_floating_part] extruded {len(back_fs)} back faces by {depth:.2f}mm toward host")

    bm.normal_update()
    return bm, []


def op_replace_curved_visor(
    bm,
    h_mm=1450.0,
    poly_deg=3,
    step_mm=None,
    expand_mm=None,
    back_thick_mm=None,
    recess_mm=None,
    front_axis=None,
):
    """Replace front-facing high-curvature concave N-gon (e.g. goggle lens) with a smooth quad-grid solid."""
    from stl_harden import _concave_safe_triangulate_ngons

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()

    cand_ngons = [f for f in bm.faces if len(f.verts) >= 20]
    if not cand_ngons:
        return bm, []

    def _dev(f):
        n = f.normal
        if n.length < 1e-6:
            return 0.0
        c = f.calc_center_median()
        return max(abs((v.co - c).dot(n)) for v in f.verts)

    f_map = {"+X": Vector((1, 0, 0)), "-X": Vector((-1, 0, 0)), "+Y": Vector((0, 1, 0)), "-Y": Vector((0, -1, 0))}
    fwd = f_map.get(front_axis) if front_axis else None
    if fwd is not None:
        front_cands = [f for f in cand_ngons if f.normal.length > 1e-6 and f.normal.normalized().dot(fwd) > -0.1]
        pool = front_cands if front_cands else cand_ngons
    else:
        pool = cand_ngons

    front_ng = max(pool, key=lambda f: (len(f.verts), _dev(f)))
    # Pre-triangulate any other large N-gons (e.g. hidden back lens cap) cleanly
    other_ngons = [f for f in cand_ngons if f != front_ng and f.is_valid]
    if other_ngons:
        bmesh.ops.triangulate(bm, faces=other_ngons, quad_method="BEAUTY", ngon_method="BEAUTY")
        bm.normal_update()
    n_vec = front_ng.normal.normalized()
    origin = front_ng.calc_center_median().copy()
    ref_up = Vector((0.0, 0.0, 1.0)) if abs(n_vec.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    u_vec = ref_up.cross(n_vec).normalized()
    v_vec = n_vec.cross(u_vec).normalized()

    pts_3d = [lp.vert.co.copy() for lp in front_ng.loops]
    uvs = [((p - origin).dot(u_vec), (p - origin).dot(v_vec), (p - origin).dot(n_vec)) for p in pts_3d]
    us = np.array([t[0] for t in uvs], dtype=np.float64)
    vs_arr = np.array([t[1] for t in uvs], dtype=np.float64)
    ws = np.array([t[2] for t in uvs], dtype=np.float64)
    scale_uv = max(float(np.max(np.abs(us))), float(np.max(np.abs(vs_arr))), 1.0)
    un = us / scale_uv
    vn = vs_arr / scale_uv

    cols = []
    exps = []
    for deg in range(int(poly_deg) + 1):
        for a in range(deg, -1, -1):
            b = deg - a
            cols.append((un**a) * (vn**b))
            exps.append((a, b))
    A = np.column_stack(cols)
    coeffs, _, _, _ = np.linalg.lstsq(A, ws, rcond=None)
    res_max = float(np.max(np.abs(A @ coeffs - ws)))

    def eval_w(u_grid, v_grid):
        ug = u_grid / scale_uv
        vg = v_grid / scale_uv
        out = np.zeros_like(ug, dtype=np.float64)
        for c_val, (a, b) in zip(coeffs, exps):
            out = out + c_val * (ug**a) * (vg**b)
        return out

    # Estimate bezel local depth along n_vec to clamp recess & back_thick safely
    n_proj = [(v.co - origin).dot(n_vec) for v in bm.verts]
    bezel_depth = max(max(n_proj) - min(n_proj), 4.0)

    rec_mm = float(recess_mm) if recess_mm is not None else min(0.25 * bezel_depth, max(1.5, 0.002 * float(h_mm)))
    ret = bmesh.ops.extrude_face_region(bm, geom=[front_ng])
    for g in ret["geom"]:
        if isinstance(g, bmesh.types.BMVert):
            g.co -= n_vec * rec_mm
    if front_ng.is_valid:
        bmesh.ops.delete(bm, geom=[front_ng], context="FACES_ONLY")
    bm.normal_update()

    step = float(step_mm) if step_mm is not None else max(0.8, min(3.0, 0.0017 * float(h_mm)))
    exp_mm = float(expand_mm) if expand_mm is not None else min(4.0, 0.003 * float(h_mm))
    back_mm = float(back_thick_mm) if back_thick_mm is not None else min(0.50 * bezel_depth, max(2.5, 0.003 * float(h_mm)))

    umin, umax = float(np.min(us)) - exp_mm - step, float(np.max(us)) + exp_mm + step
    vmin, vmax = float(np.min(vs_arr)) - exp_mm - step, float(np.max(vs_arr)) + exp_mm + step
    nu = max(4, int(math.ceil((umax - umin) / step)))
    nv = max(4, int(math.ceil((vmax - vmin) / step)))

    uc = umin + (np.arange(nu) + 0.5) * step
    vc = vmin + (np.arange(nv) + 0.5) * step
    UU, VV = np.meshgrid(uc, vc, indexing="ij")
    px = UU.ravel()
    py = VV.ravel()

    m = len(us)
    inside = np.zeros(len(px), dtype=bool)
    min_dist2 = np.full(len(px), np.inf, dtype=np.float64)
    for k in range(m):
        u0, v0 = us[k], vs_arr[k]
        u1, v1 = us[(k + 1) % m], vs_arr[(k + 1) % m]
        cond = (v0 > py) != (v1 > py)
        denom = v1 - v0
        x_int = u0 + (py - v0) * (u1 - u0) / (denom if abs(denom) > 1e-12 else 1e-12)
        inside ^= cond & (px < x_int)
        du, dv = u1 - u0, v1 - v0
        seg_l2 = du * du + dv * dv
        if seg_l2 > 1e-12:
            t = np.clip(((px - u0) * du + (py - v0) * dv) / seg_l2, 0.0, 1.0)
            dx = px - (u0 + t * du)
            dy = py - (v0 + t * dv)
            d2 = dx * dx + dy * dy
        else:
            d2 = (px - u0) ** 2 + (py - v0) ** 2
        min_dist2 = np.minimum(min_dist2, d2)

    active = (inside | (min_dist2 <= exp_mm**2)).reshape((nu, nv))

    # Largest 4-connected component
    vis_g = np.zeros_like(active, dtype=bool)
    best_comp = []
    for i in range(nu):
        for j in range(nv):
            if active[i, j] and not vis_g[i, j]:
                q = deque([(i, j)])
                vis_g[i, j] = True
                comp = []
                while q:
                    ci, cj = q.popleft()
                    comp.append((ci, cj))
                    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ni, nj = ci + di, cj + dj
                        if 0 <= ni < nu and 0 <= nj < nv and active[ni, nj] and not vis_g[ni, nj]:
                            vis_g[ni, nj] = True
                            q.append((ni, nj))
                if len(comp) > len(best_comp):
                    best_comp = comp
    grid = np.zeros_like(active, dtype=bool)
    for ci, cj in best_comp:
        grid[ci, cj] = True

    # Eliminate 2x2 diagonal checkerboard pinch corners
    changed = True
    while changed:
        changed = False
        for i in range(nu - 1):
            for j in range(nv - 1):
                a, b, c, d = grid[i, j], grid[i + 1, j], grid[i, j + 1], grid[i + 1, j + 1]
                if a and d and not b and not c:
                    grid[i + 1, j] = True
                    changed = True
                elif b and c and not a and not d:
                    grid[i, j] = True
                    changed = True

    visor_bm = bmesh.new()
    u_nodes = umin + np.arange(nu + 1) * step
    v_nodes = vmin + np.arange(nv + 1) * step
    UN, VN = np.meshgrid(u_nodes, v_nodes, indexing="ij")
    WN = eval_w(UN, VN)

    front_v = {}
    back_v = {}

    def get_pair(ni, nj):
        key = (ni, nj)
        fv = front_v.get(key)
        if fv is None:
            p_base = origin + u_vec * float(UN[ni, nj]) + v_vec * float(VN[ni, nj]) + n_vec * float(WN[ni, nj])
            fv = visor_bm.verts.new(p_base)
            bv = visor_bm.verts.new(p_base - n_vec * back_mm)
            front_v[key] = fv
            back_v[key] = bv
        return front_v[key], back_v[key]

    for i in range(nu):
        for j in range(nv):
            if not grid[i, j]:
                continue
            f00, b00 = get_pair(i, j)
            f10, b10 = get_pair(i + 1, j)
            f11, b11 = get_pair(i + 1, j + 1)
            f01, b01 = get_pair(i, j + 1)
            visor_bm.faces.new((f00, f10, f11, f01))
            visor_bm.faces.new((b00, b01, b11, b10))
            if i == 0 or not grid[i - 1, j]:
                visor_bm.faces.new((f01, b01, b00, f00))
            if i == nu - 1 or not grid[i + 1, j]:
                visor_bm.faces.new((f10, b10, b11, f11))
            if j == 0 or not grid[i, j - 1]:
                visor_bm.faces.new((f00, b00, b10, f10))
            if j == nv - 1 or not grid[i, j + 1]:
                visor_bm.faces.new((f11, b11, b01, f01))

    visor_bm.normal_update()
    bmesh.ops.recalc_face_normals(visor_bm, faces=list(visor_bm.faces))
    visor_bm.normal_update()
    _concave_safe_triangulate_ngons(bm)
    print(
        f"    [op_replace_curved_visor] deg={poly_deg}, rim={len(pts_3d)}v, fit_max_err={res_max:.2f}mm, "
        f"grid={nu}x{nv} (step={step:.2f}mm), visor_F={len(visor_bm.faces)}"
    )
    return bm, [visor_bm]


def op_subsurf_lowpoly(bm, host_core_pt, extrude_mm=None, levels=3, h_mm=1450.0):
    """Root a low-poly visible part inward along (host_core - base_center) and apply Catmull-Clark SUBSURF."""
    host_core = Vector(host_core_pt)
    loops = trace_boundary_loops(bm)
    if loops:
        base_lp = loops[0]
        base_c = base_lp["center"]
        # Correct inward vector: from base toward host body center!
        in_dir = host_core - base_c
        in_dir = in_dir.normalized() if in_dir.length > 1e-6 else Vector((0.0, 0.0, -1.0))
        ext_mm = float(extrude_mm) if extrude_mm is not None else max(3.0, min(18.0, 0.010 * float(h_mm)))
        new_vs, new_es = _extrude_loop_edges(bm, base_lp["edges"])
        for v in new_vs:
            v.co += in_dir * ext_mm
        cap_loop_centroid_fan(bm, new_es)
        for lp in loops[1:]:
            cap_loop_centroid_fan(bm, lp["edges"])
        orient_outward_ref(bm, base_c)
    else:
        op_orient_closed(bm)

    # Poke only tip/end N-gons, keeping body quads intact for Catmull-Clark!
    tip_ngs = [f for f in bm.faces if len(f.verts) > 4]
    if tip_ngs:
        bmesh.ops.poke(bm, faces=tip_ngs)

    mesh = bpy.data.meshes.new("_tmp_subsurf")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("_tmp_subsurf", mesh)
    bpy.context.scene.collection.objects.link(obj)
    mod = obj.modifiers.new("Sub", "SUBSURF")
    mod.subdivision_type = "CATMULL_CLARK"
    mod.levels = int(levels)
    mod.render_levels = int(levels)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier="Sub")
    out_bm = bmesh.new()
    out_bm.from_mesh(obj.data)
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(mesh)
    out_bm.normal_update()
    print(f"    [op_subsurf_lowpoly] levels={levels} -> V={len(out_bm.verts)} F={len(out_bm.faces)}")
    return out_bm, []


def _face_is_strictly_convex(f):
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


def op_poke_convex_caps(bm, min_verts=16, h_mm=1450.0, keep_z0_concave=True):
    """Pre-poke strictly convex planar circular caps before MANIFOLD union (avoids chord slivers)."""
    bm.normal_update()
    plan_tol = 0.0002 * float(h_mm)
    to_poke = []
    for f in bm.faces:
        if len(f.verts) < int(min_verts):
            continue
        n = f.normal
        if n.length < 1e-6:
            continue
        c = f.calc_center_median()
        max_dev = max(abs((v.co - c).dot(n)) for v in f.verts)
        if max_dev > plan_tol:
            continue
        if _face_is_strictly_convex(f):
            to_poke.append(f)
    if to_poke:
        bmesh.ops.poke(bm, faces=to_poke)
        bm.normal_update()
        print(f"    [op_poke_convex_caps] poked {len(to_poke)} convex planar cap(s)")
    return bm, []


def op_pre_triangulate_ngons(bm, skip_z0_base=True, base_tol_mm=0.05):
    """Pre-triangulate curved/complex N-gons cleanly before MANIFOLD union (optionally preserving Z=0 concave soles)."""
    from stl_harden import _concave_safe_triangulate_ngons

    if not skip_z0_base:
        _concave_safe_triangulate_ngons(bm)
        return bm, []

    # Check if this component has any flat Z=0 concave N-gon; if not, triangulate all N-gons directly
    has_z0_ngon = any(
        len(f.verts) > 4 and all(abs(v.co.z) <= base_tol_mm for v in f.verts)
        for f in bm.faces
    )
    if not has_z0_ngon:
        _concave_safe_triangulate_ngons(bm)
    else:
        # Triangulate only non-Z=0 N-gons
        bm.normal_update()
        non_base = [
            f for f in bm.faces
            if len(f.verts) > 4 and not all(abs(v.co.z) <= base_tol_mm for v in f.verts)
        ]
        if non_base:
            bmesh.ops.triangulate(bm, faces=non_base, quad_method="BEAUTY", ngon_method="BEAUTY")
            bm.normal_update()
    return bm, []
