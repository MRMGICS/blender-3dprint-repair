# Blender 3D Print Repair — Pitfall Cookbook & Geometry Recipes

Battle-tested engineering recipes and Blender 4.5+/5.x pitfalls distilled from real multi-million-face character mesh repairs.

---

## 1. Geometry Repair Recipes

### 1.1 `nm>2` (3-Face T-Junction) Without Splitting the Outer Shell
**Symptom**: A main garment/body shell has hundreds or thousands of edges with `len(e.link_faces) == 3` along a hem or seam.
**Trap**: Splitting the mesh along `nm>2` edges into separate objects (`sub0`, `sub1`, `sub2`) and voxel-remeshing `sub1` leaves a visible slit and seam line on the exterior.
**Fix**: Partition faces via BFS across `len(e.link_faces) == 2` edges *inside the same `bmesh`*, identify the tiny internal lining/flap subregion (`sub2`, typically `< 5%` of faces), and `bmesh.ops.delete(bm, geom=sub2_faces, context="FACES")`. The two exterior regions remain seamlessly stitched and `nm>2` drops straight to `0`.

### 1.2 Inward-Upward Recess Cap for Wavy/Sloping Large Openings
**Symptom**: A jacket hem or skirt has a large open boundary loop whose Z height varies significantly (e.g., 10–15 cm higher at the crotch than at the sides/back).
**Trap**: Capping directly with `bmesh.ops.triangle_fill` stretches a taut flat sheet outside the body across the space between the legs (crotch webbing).
**Fix**:
```python
ret = bmesh.ops.extrude_edge_only(bm, edges=hem_edges)
new_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
new_vset = set(new_verts)
new_edges = [
    g for g in ret["geom"]
    if isinstance(g, bmesh.types.BMEdge) and g.verts[0] in new_vset and g.verts[1] in new_vset
]
for v in new_verts:
    v.co.x = hx + (v.co.x - hx) * 0.65
    v.co.y = hy + (v.co.y - hy) * 0.65
    v.co.z = safe_interior_z  # well inside torso, above crotch!
cv = bm.verts.new(Vector((hx, hy, safe_interior_z)))
# Add centroid-fan triangles matching edge winding of e.link_faces[0]
```

### 1.3 Flipped Thin Curved Shells, Bowtie Pinch Vertices, Narrow Strips & Tucked-Under Folds
**Symptom**: An open curved surface patch (e.g., chin/muzzle, zipper strip, or boot strap) has negative volume / red face orientation, and Solidify either puffs **outward**, self-intersects on narrow ribbons (inducing post-union `nm=1`), shoots sharp miter spikes out of folded creases, or traps narrow Gate 1C cavities behind seated shells.
**Traps**:
1. Entering `0.04 m` (4 cm) instead of `0.004 m` (4 mm).
2. Running `SOLIDIFY` with `offset=-1.0` while normals are inverted pushes the shell **outward** instead of inward.
3. A boundary vertex with degree `> 2` (bowtie pinch where two boundary loops touch) extrudes into a non-manifold edge under Solidify.
4. **Over-thick Solidify on narrow strips (e.g., 11 mm zipper strip solidified to 12 mm)**: Even if `< 30%` of the host torso depth, solidifying thicker than `~30%` of the strip's **own narrow width** causes the strip to fold through itself and trigger `nm=1` during `MANIFOLD` union!
5. **Fixed-thickness radial solidify on seated thin shells (e.g., dog muzzle over head)**: Leaves narrow 1–5 mm air gaps between muzzle back and head cheek -> Gate 1C failure!
6. **`use_even_offset=True` miter spikes & tucked-under creases**: On sharp corners or tucked-under folds, normal-based `SOLIDIFY` with `use_even_offset=True` shoots outward spikes.

**Fix** (built into `repair_ops.py`):
1. **Seated shells resting on a solid host** (muzzle/chin, collar, nose, hat dome, boot straps/buckles): Prefer **`op_solid_plug_to_host`** (split `deg > 2` pinch verts, orient outward, cap tiny pinholes, extrude main open rims deep into `host_core_pt` and centroid-fan cap) — embeds 100% solid into the host with zero Gate 1C air pockets!
2. **Narrow free strips/ribbons** (`op_solidify_thin_patch`): Split pinch verts, orient outward, and **double-clamp thickness to `<= min(30% host_depth, 30% self_min_width)`** with `offset=-1.0, use_even_offset=False` (or `mode="radial"` for tucked-under folds).

### 1.4 High-Curvature Concave N-gons (Ski Goggle Lens / Curved Visor)
**Symptom**: A single N-gon with 100–500 vertices bends significantly out of plane (`> 0.0014 * H`).
**Traps**:
- Direct triangulation creates huge flat diagonal creases.
- `triangle_fill` + `subdivide_edges` + unweighted Laplacian smoothing creates skinny, non-uniform triangles around concave notches (e.g. nose bridge), producing wavy scalloped bumps along the rim.

**Fix — Parametric Uniform Quad Visor Embedded in Bezel (`H`-Proportional, `H` in mm)**:
1. Call `bm.normal_update()` first! Identify `front_ng` (`f.normal` pointing outward).
2. Build local orthonormal frame `(origin, u_vec, v_vec, n_vec)` and fit a smooth degree-2 or degree-3 bivariate polynomial $w(u, v) = \sum_{a+b \le 3} c_{ab} (u/s)^a (v/s)^b$ via `numpy.linalg.lstsq` (normalize `u, v` by `scale_uv` for numerical stability).
3. Recess the original `front_ng` backward (`-0.004 * H * n_vec`) via `extrude_face_region` + delete `front_ng` (`FACES_ONLY`) and triangulate all N-gons so the original bezel stays closed and hidden behind the new visor.
4. Generate a uniform 2D grid (`step = max(0.8, min(3.0, 0.0017 * H))` mm) in `(u, v)`. Keep cells whose centers are inside the ordered 2D boundary polygon (vectorized ray casting) OR within `~0.003 * H` outside it (clamped inside the bezel wall thickness so it never pokes outside).
5. Keep ONLY the largest 4-connected component of grid cells, AND eliminate 2×2 diagonal checkerboard pinches (`[[1,0],[0,1]]` / `[[0,1],[1,0]]`) by filling one adjacent 0-cell so boundary loops have zero degree-4 pinch corners.
6. Build a closed solid `bmesh` (front vertices on `w_poly(u, v)`, back vertices at `-0.008 * H * n_vec`, plus perimeter quad walls), verify `b=0, nm=0, vol>0`, and union with the bezel via `MANIFOLD`.

### 1.5 Floating Exterior Parts (Eyes, Buttons, Badges) vs Genuine Unwanted Debris
**Symptom**: A small part floats slightly off the body surface (`min_dist > 0.00007 * H`). `MANIFOLD` union keeps it as a disconnected shell, and post-union single-shell cleanup deletes it!
**Trap**:
- Extruding only a small pinhole on the part creates a thin pin while leaving the perimeter floating.
- Extruding a fixed `12–15 mm` on a `350 mm` sculpture can pierce straight through the opposite side of a thin head/limb!
**Fix**:
- First verify whether the floating piece is a **real feature** (eyes, buttons, emblems) or **unwanted modeling trash** (leftover boolean scrap, stray internal block).
- For real features: cap any small pinhole, orient faces outward, locate the **entire back face** facing the host body, extrude it inward by `min(max(2.5, 0.008 * H), 0.30 * host_local_depth)` mm along its back normal via `extrude_face_region`, delete the original interior dividing face (`context="FACES_ONLY"`), triangulate, and verify `b=0, nm=0, vol>0`.
- For confirmed unwanted fragments (`F > 20`): drop them intentionally in the repair script and pass `--allow-dropped "<comp_id>"` to `verify_and_compare.py` so Gate 2 logs `DROPPED_ALLOWED` instead of raising an unexpected-loss error.

### 1.6 Low-Poly Faceted Visible Parts (Tails, Small Accessories)
**Symptom**: A visible part has very few faces (`< 500`, e.g., 12-sided base) and shows hard polygonal facets that would show up after exhibition-scale 3D printing.
**Fix** (built into `repair_ops.op_subsurf_lowpoly`):
1. Extrude the open base loop inward by `max(3.0, min(18.0, 0.010 * H))` mm along `(body_center - base_center).normalized()` (from base **toward** host body interior!) so Catmull-Clark shrinkage never pulls the base out of the body.
2. Cap the extruded base loop, `bmesh.ops.poke` any tip N-gon, **keep body quads intact** (do NOT triangulate before subdivision, and NEVER decimate afterward!), apply `SUBSURF` (`subdivision_type="CATMULL_CLARK"`, `levels=3`), then triangulate and verify manifoldness.

### 1.7 Concave Boolean N-gons & Large Convex Circular Caps (Bambu Studio Black Hairline Fix)
**Symptom**: A flat circular cap (e.g., ski pole top cap, cylinder end) notched by an intersecting part (e.g., a thumb) passes Gate 1 (`b=0, nm=0, dup32=0, vol>0`) and Gate 2/3 BVH distance checks (`dn ≈ 0.007 mm`), yet displays a **sharp straight black Z-fighting hairline** in both Blender and Bambu Studio (and long parallel smooth-shading stripes in Blender).
**Root Cause**:
1. Pre-union `BEAUTY` ear-clipping on a 512-vertex flat circle creates extreme chord slivers (`AR > 50,000:1`, `52 mm × 0.001 mm`), causing Blender smooth-shading streaks.
2. `MANIFOLD` Boolean cutting a circle with an intersecting solid outputs a **concave crescent/Pac-Man N-gon**.
3. Blindly running `bmesh.ops.poke` on a concave N-gon connects the centroid across the concave notch, **folding inverted-normal triangles (`dot = -1.000`) coplanarly back over the top surface** (`sd ≈ 0.000 mm`, `same_side = True`).
**Fix**:
1. **Pre-union**: Use `bmesh.ops.poke` on **convex circular planar caps** (`verts >= 32, dev < 0.0002 * H`) BEFORE `MANIFOLD` union to create uniform radial pie-slice triangles; keep `BEAUTY` ear-clipping for **concave** planar N-gons (e.g., flat boot soles).
2. **Post-union (`stl_harden.py`)**: Classify every `>4`-vert N-gon by checking `(v_cur - v_prev).cross(v_next - v_cur).dot(n) < -1e-10` along `f.loops`:
   - **Concave N-gons**: Triangulate via **vertex-disjoint batching** with dynamic pre-existing chord check using `bmesh.ops.triangulate(..., ngon_method="BEAUTY")` (never folds over notches, runs in ~10–15 batches / < 2s on 2M+ face meshes!).
   - **Convex N-gons**: Safe to `bmesh.ops.poke` (center strictly interior, zero chord collisions).
3. **Viewport shading**: Mark edges with dihedral angle `> 35°` as sharp (`e.smooth = False`) in `stl_harden.py` before saving `.blend` (zero geometry/STL change).
4. **Detection (`verify_and_compare.py` Gate 1B)**: Automatically detects coplanar 180° foldover edges (`dot < -0.9999`, `|sd0|, |sd1| < 0.01 mm`, `same_side == True`), renders a Bambu-equivalent **Flat-Shaded close-up (`qa_foldover_flat.png`)**, and hard-fails on any major visible foldover (`L > 5 mm * scale_f` or `A > 1.5 mm² * scale_f²`).

### 1.8 Capping Open Shells Seated on Solid Hosts (Avoiding Semi-Enclosed Internal Cavities)
**Symptom**: A repaired STL passes `b=0, nm=0, comps=1` and looks flawless outside, yet **Bambu Studio** warns `"1 unsupported overhang region"` even with automatic Tree Support enabled — and slicing preview around the hat/head seam reveals a flat `~35 cm²`, `1–5 mm` tall air pocket trapped under the hat!
**Root Cause**:
- When an open shell seated on a solid host (e.g., knitted beanie hat sitting on top of a solid head + headband) has its bottom loop recessed **upward** into the hat dome (away from the head), it leaves a thin horizontal air gap between the head crown and the hat cap.
- If even a few rim vertices sit `0.2–0.3 mm` proud of the headband, a microscopic slit connects that internal air pocket to outside air — so single-shell extraction (`comps == 1`) **cannot** remove it, while Tree Support **cannot** grow into a 360°-boxed `1–4 mm` internal chamber!
**Fix**:
1. Whenever an open shell rests directly on a larger solid host (hat on head, helmet, collar/cuff over torso/arm), extrude its open boundary loop **inward and downward into the solid host core** (e.g., `v.co = v.co.lerp(host_core_pt, 0.45)`, verified strictly negative signed distance inside the host) and centroid-fan cap there. After `MANIFOLD` union, shell + host fuse 100% solid with zero air gap.
2. For thin curved overlays solidified onto a host (`radial_solidify_inward`), measure median distance `p50_dist` to the host and ensure `thickness > p50_dist` (while `<= 30%` of host depth) so no thin air pocket remains behind the overlay.
3. Always rely on `verify_and_compare.py` **Gate 1C (Internal Cavity Scan)** to automatically catch any 360°-boxed narrow internal air pocket before exporting to slicers.

---

## 2. Blender 4.5+/5.x `bmesh`, Boolean & STL Pitfalls

1. **New `BMVert` has `.index == -1` (and avoid `setdefault` eager eval!)**:
   - When copying faces into a new `bmesh`, NEVER map `v_map[v.index]` unless you ran `bm.verts.index_update()` first. Key by `BMVert` directly, and **NEVER write `v_map.setdefault(v, sub.verts.new(v.co))`** — Python evaluates `sub.verts.new(v.co)` BEFORE calling `setdefault`, creating 3×–4× orphaned unreferenced vertices! Always write:
     ```python
     nv = v_map.get(v)
     if nv is None:
         nv = sub.verts.new(v.co)
         v_map[v] = nv
     ```
2. **Always call `bm.normal_update()` before reading `f.normal`**:
   - Newly constructed `bmesh` faces have `f.normal == (0, 0, 0)` until `bm.normal_update()` runs!
3. **`triangle_fill` can pass `b=0, nm=0` yet fail Blender 5.x `MANIFOLD` Boolean**:
   - On wavy 3D loops, `bmesh.ops.triangle_fill` may fill only half the edges, OR even when `b=0, nm=0` in `bmesh`, it can introduce internal chord/edge collisions across boundary vertices that cause Blender 5.x `MANIFOLD` to reject the object (`Cannot execute, object(s) ... have non-manifold geometry`).
   - **Fix**: For small/hidden holes, prefer a **pure centroid fan** (`cap_loop_centroid_fan` inserting a fresh centroid vertex `cv` with winding matching `e.link_faces[0]` — guaranteed zero chord collisions with existing mesh edges!). If using `triangle_fill`, roll back ALL created faces on any defect and fall back to pure centroid fan.
4. **Never call `bmesh.ops` per-face in a Python loop or pass millions of edges to `dissolve_degenerate`**:
   - Calling `bmesh.ops.triangulate(bm, faces=[f])` inside a `for f in ngons` loop on a 2M+ face `bmesh` rescans the mesh on every call and hangs for >5 minutes! Always group independent faces into **vertex-disjoint batches** (~10 calls total, <2s).
   - Similarly, filter before `dissolve_degenerate`: `short_e = [e for e in bm.edges if e.calc_length() < 1e-6]`.
5. **`extrude_face_region` keeps the original face**:
   - Extruding a single face on a closed mesh leaves the original face behind as an internal non-manifold wall! Always remove it with `if orig_f.is_valid: bmesh.ops.delete(bm, geom=[orig_f], context="FACES_ONLY")`.
6. **`MANIFOLD` Boolean silent no-op**:
   - If ANY object in a Collection Boolean is rejected by `MANIFOLD`, Blender prints a `WARNING` and returns the target mesh **completely unchanged** (no Python exception, and `b=0, nm=0` still passes!). Always assert post-union bounding-box height / vertex count actually reflects the full merged model.
7. **Why a watertight `.blend` can still export a broken or Z-fighting `.stl`**:
   - `MANIFOLD` boolean outputs concave & convex N-gons and adjacent quads whose triangulation diagonals collide with existing edges (`nm > 0`, duplicate triangles), while blind `poke` on concave N-gons creates coplanar 180° folded overlaps (`dot = -1.000`, visible as black hairlines in Bambu Studio).
   - Binary STL quantizes vertices to `float32`, so vertices within `~1e-7` get welded on STL import, creating degenerate/duplicate triangles and boundary holes (`io.stl: Removed N degenerate/duplicate triangles`).
   - **Solution**: Run `scripts/stl_harden.py` (concave-safe vertex-disjoint `BEAUTY` ear-clipping for concave N-gons, `poke` for convex N-gons and colliding quads, `triangulate` for safe quads, micron nudge for `float32` collisions and `< 1e-11` sliver triangles, `35°` sharp-edge marking) before saving `.blend` and exporting `.stl`, then verify via `verify_and_compare.py` (Gates 1, 1B, 2, 3, 4).
8. **Blender 4.2+/5.x STL Operators & CLI Flags**:
   - Use `bpy.ops.wm.stl_export(..., global_scale=1.0, use_scene_unit=False)` and `bpy.ops.wm.stl_import` (`export_mesh.stl` was removed).
   - Pass `--python-exit-code 1` to headless Blender so Python tracebacks actually return non-zero exit code to PowerShell.
   - On Windows PowerShell 5.1, chain commands with `; if ($LASTEXITCODE -eq 0) { ... }` (not `&&`).
   - Add `os.path.dirname(os.path.abspath(__file__))` to `sys.path` before importing sibling helper modules in Blender scripts.
9. **Why Meter-Scale STL Breaks in Materialise Magics (Inch Mis-Detection & Vertex Welding)**:
   - **Symptom**: A verified watertight single-shell STL (`b=0, nm=0, comps=1`) exported in meters (`Z = 1.45`) imports cleanly into Bambu Studio, yet explodes inside **Materialise Magics** into hundreds of noise shells (`330 shells`), bad edges (`150`), inverted normals (`345`), and dense black crease bands — with Magics displaying `Z = 36.830 mm` and tens of thousands of triangles missing!
   - **Root Cause**: STL stores unitless floats (`1.45`). Magics assumes industrial STL units are `mm` and auto-prompts Inch conversion (`1.45 × 25.4 = 36.83 mm`), shrinking a `1450 mm` statue **39.37×**! Dense folds whose edges were `~0.2–1.0 mm` collapse to `< 0.01 mm` (over 1.1 million edges!), triggering Magics' fixed import vertex-welding tolerance (`0.005–0.01 mm`) and crushing the mesh *at import time* (scaling back up afterward cannot recover crushed vertices!).
   - **Fix**: Standardize **BOTH `.blend` and `.stl` on native millimeters (`1 Blender unit = 1 mm`, e.g., `Z = 0..1450`)**:
     1. Build the final `.blend` in a UI scene (`read_factory_settings(use_empty=False)` with default `Cube`/`Camera`/`Light` removed) and call `configure_mm_blend_scene(obj, target_height_mm=H)` from `scripts/stl_harden.py` (`METRIC / MILLIMETERS / scale_length=0.001`, all `VIEW_3D` `clip_start=1.0`, `clip_end=max(100000.0, 50.0*H)`, `grid_scale=0.001`, centered initial view).
     2. Harden with `safe_triangulate_and_stl_harden(bm, unit="mm")` (nudge `~0.022 mm`, `area_tol=1e-5 mm²`) and export binary STL with `global_scale=1.0, use_scene_unit=False`.
     3. Verify with `verify_and_compare.py --stl-unit mm --target-height-mm <H>` (sets `cam_data.clip_end >= 25 * r_h` and hard-fails if anyone accidentally exports a `<= 10` meter-scale STL!).

10. **Concave N-gon Chord-Splitting (`concave_poke = 0`) & Flat `Z=0` Base `-Z` Normal Protection**:
    - **Trap A (`concave_poke` foldovers)**: Even with vertex-disjoint batching, earlier `BEAUTY` passes on adjacent N-gons can introduce a pre-existing chord edge between two vertices of a giant post-Boolean concave N-gon (e.g. a `937v` notched ring or coplanar `Z=0` base); falling back to `bmesh.ops.poke()` immediately folds giant coplanar 180° triangles across the concave notch.
    - **Trap B (`Z=0` base flip & `-0.007 mm` dip)**: Nudging a `float32`-degenerate triangle on the flat `Z=0` build-plate base along an arbitrary normal can push a vertex to `Z = -0.007 mm`; clamping `z = 0` afterward without checking cyclic orientation flips thin base triangles to `+Z` (`dot = -1.000`).
    - **Fix (built into `scripts/stl_harden.py`)**:
      1. Process concave N-gons **largest-first**, and whenever a concave N-gon has chord edges, run `bmesh.ops.subdivide_edges(bm, edges=chords, cuts=1)` to break the chords instead of falling back to `poke()` (`concave_poke == 0`).
      2. For any degenerate or upward-facing (`cr.z >= 0`) triangle on the `Z=0` base, keep cyclic vertex order `(va, vb, v_opp)` on the longest edge `va -> vb` and project `v_opp` strictly `nudge` onto the outward `-Z` side via `Vector((0, 0, -1)).cross(ed_n)` with `z = 0.0` (guaranteed `Z_min == 0.000000 mm` and `n.z < 0`).

11. **Native-mm `< 0.001 mm` Non-Edge Vertex Proximity & Materialise Magics Noise Shells**:
    - **Symptom**: Even at native mm scale (`Z = 291.44 mm`) with `b=0, nm=0, comps=1, dup32=0`, Materialise Magics reports `V = V_blender - 1` (1 vertex welded on import!), `2 shells (1 noise shell)`, `1 inverted normal`, and blank volume/area.
    - **Root Cause**: Binary STL has no vertex-index table; Magics welds vertices closer than `~0.00003–0.0005 mm` on import. A single non-edge vertex pair `0.000024 mm` (24 nm) apart gets welded into a pinch, splitting off a microscopic inverted noise triangle.
    - **Fix (built into `scripts/stl_harden.py`, ~2–3s)**: Run a `KDTree` proximity pass separating all vertex pairs `< 0.0012 mm` (keeping `dz = 0` on `Z=0` base), skipping full `KDTree` rebuilds once `close_pairs == 0` so multi-round base checks stay instant. `verify_and_compare.py` Gate 1B audits `pairs < 0.001 mm` and `nm_verts == 0`.

12. **Million-Face Whole-Mesh `EXACT` Boolean OOM (~25 GB RAM) & Late Self-Intersection Rework**:
    - **Symptom**: Discovering 2,000+ non-adjacent self-intersecting triangle pairs only *after* exporting the first merged STL triggers hours of rework; attempting to clear a handful of remaining seam intersections (e.g., 65 pairs) by running an `EXACT` Boolean self-intersection pass across an entire 1.59M-triangle mesh spikes Blender private RAM to **~25 GB**, stalls for tens of minutes, and still re-opens holes requiring re-capping.
    - **Root Cause**: `EXACT` Boolean uses arbitrary-precision exact arithmetic across every overlapping bounding box in the whole mesh — its memory and CPU cost explodes super-linearly with global triangle count, even when the actual defect occupies `< 0.01%` of the surface.
    - **Fix**:
      1. **Diagnose upfront (Phase 1)**: Run `scripts/diagnose_mesh.py` (internal per-component self-intersection scan is ON by default) so pre-existing self-intersections in individual parts (e.g. tight fabric folds) are visible within seconds before any merge.
      2. **Respect downstream boundary**: For Bambu Studio and `blender-3dprint-split`, do not risk tearing sculpted folds just to drive benign raw-fold self-intersections to 0. If the model must enter strict zero-intersection **`blender-3dprint-hollow`**, running Materialise Magics 29's fast intersecting-triangle fix on the watertight native-mm STL is typically 10×–50× faster and safer than Blender `EXACT`.
      3. **Short-circuit failed QA**: Rely on `verify_and_compare.py` `--no-render` during iterative local fixes and its automatic fail-fast skip of panoramic renders on numeric failure.

13. **Concave N-gon Pass-Limit Truncation (`passes=15`) & Post-Magics Non-Manifold Pinch Vertices (`nm_v > 0`)**:
    - **Trap A (`passes=15` poke fallback)**: On large Boolean unions producing 20,000+ N-gons, a fixed 15-pass loop does not finish all concave N-gons; falling back to `bmesh.ops.poke()` immediately spawns dozens of 180° coplanar foldover spikes!
      - **Fix (built into v2 `stl_harden.py`)**: Track only the active `>4`-vert N-gon list with per-face `f.normal_update()`, converge up to `max_passes=250`, and NEVER fall back to `poke()` on concave N-gons (`concave_poke == 0`).
    - **Trap B (Magics Overlapping Triangles vs `nm_v > 0`)**: Materialise Magics 29 flags near-parallel close folds (within distance tolerance) as "Overlapping Triangles" even when exact geometric `BVHTree.overlap == 0` (so `hollow_stl.py` accepts them!). However, Magics' intersecting-triangle repair occasionally leaves 1–5 **non-manifold multi-fan pinch vertices (`nm_v > 0`)** that fail `v.is_manifold` in `hollow_stl.py` and `split.py`.
      - **Fix (built into v2 `mesh_utils.clean_pinch_vertices_bmesh` & `stl_harden.py`)**: Automatically detaches multi-fan pinch vertices onto separate copies nudged `~0.008 mm` toward each fan's centroid (`nm_v -> 0`, `b=0, nm_e=0, BVH_overlap=0`). Run `stl_harden.py --input magics.stl --output-stl clean.stl --no-recenter --unit mm` in ~5–10s!
