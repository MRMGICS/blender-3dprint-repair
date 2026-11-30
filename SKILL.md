---
name: blender-3dprint-repair
description: >-
  End-to-end Blender headless workflow for diagnosing, surgically repairing, and verifying 3D models
  (.obj/.stl/.blend) into 100% watertight, manifold, staircase-free 3D-printable meshes.
  Use whenever the user asks to fix/repair/inspect a 3D model for 3D printing (3D打印模型修复、补洞、
  封闭水密、非流形修复、法线反转、消除锯齿、面错乱修复、OBJ/STL/BLEND 可打印检查或修复前后对比),
  or troubleshoots Blender import scale/origin/visibility and Voxel Remesh artifacts.
---

# Blender 3D Print Model Repair Workflow

Turn messy multi-part or high-poly `.obj` / `.stl` / `.blend` meshes into a **single watertight, manifold, smooth, staircase-free 3D-printable solid** using Blender 4.5+/5.x headless Python scripts and automated geometric + visual QA gates.

## Core Principles

1. **Target Domain & Single-Object Scope**: Optimized for **exhibition & mall display sculptures (展览展示 / 商场美陈)** ranging from **`300 mm` to `2000+ mm` (`0.3 m – 2.0 m+`)**, operating on **single-object** models whose internal parts may consist of multiple disconnected face shells.
2. **Native Millimeter Standard (Default for `.blend` AND `.stl`)**:
   - **Always work and export in native millimeters (`1 Blender unit = 1 mm`, e.g., `Z = 0.0 .. 1450.0`)** with Blender `unit_settings` set to `METRIC` / `MILLIMETERS` / `scale_length = 0.001` via `configure_mm_blend_scene()` from `scripts/stl_harden.py`.
   - **Why**: STL carries no unit metadata; Materialise Magics misreads meter-scale numbers (e.g., `1.45`) as **inches (`1.45 × 25.4 = 36.83 mm`)**, shrinking a 1.45 m statue ~40× and triggering default import vertex welding (`0.005–0.01 mm`) that crushes dense folds into hundreds of noise shells and bad edges! Storing native mm in BOTH `.blend` and `.stl` guarantees zero popups in Magics & Bambu Studio, and ensures manual Blender `File → Export → STL` (default `Scale = 1.0`) also outputs exact 1:1 mm.
3. **Never overwrite source files**: Always write outputs to new files (e.g., `<name>-已修复-<height_mm>mm.blend` and `.stl`). Put all temporary scripts and verification renders in the conversation's `scratch/` directory, never inside the user's model folder.
4. **Strict Surface Quality — NEVER Decimate & NEVER Wrap/Voxel-Remesh**:
   - **Never decimate (`DECIMATE`)**: Exhibition/display prints require ultra-smooth curved surfaces for sanding/painting at meter scale; reducing polygon count degrades surface smoothness and visual quality.
   - **Never run whole-model Voxel Remesh or Wrap Remesh**: Wrapping/voxelizing coarsens crisp details, creates staircasing, hollows flipped shells, and ruins smooth curves. Always split into connected face components, fix only broken parts surgically, and fuse with Blender's `MANIFOLD` Boolean solver.
5. **Scale-Proportional Geometry Parameters (`H`-Adaptive in mm)**: Never hardcode fixed depths/thicknesses for a single model size. Scale all extrusion depths, solidify thicknesses, grid steps, and QA tolerances proportionally to target model height `H` (in **millimeters**, e.g., `350 mm – 2000+ mm`) so a `350 mm` maquette and a `1800 mm` display statue are both safe (never poking through opposite walls!).
6. **Never trust a single metric or matte render alone**: Run all automated QA gates (Gate 1 STL re-import watertightness + native-mm guard + `nm_verts == 0`, Gate 1B coplanar foldover + Magics `< 0.001 mm` proximity check, Gate 1C internal enclosed-cavity Z-ray scan, Gate 1D non-adjacent self-intersection audit [`info` default / `--strict-self-inter` for SLA/Magics zero-intersection tier], Gate 2 hard-asserting forward anti-missing-part BVH, Gate 3 reverse anti-webbing/protrusion BVH, and Stage 4A/4B visual review judging true geometry by `*_flat.png` slicer views) before delivering. Numeric gates evaluate BEFORE panoramic renders so failures skip panoramic views and output only targeted diagnostic close-ups.

---

## Phase 0: Intake, Delivery Tier, Native-mm Normalization & Viewport Setup

Before repairing, confirm user preferences (if not already stated):
- **Target print height** (expressed in mm or m, converted to native **mm**, e.g., `1450 mm` / `1.45 m`, `350 mm` / `0.35 m`) and **desired export formats** (default: native-mm `.blend` + native-mm binary `.stl`).
- **Delivery quality tier** (only clarify if SLA / Materialise Magics strict zero-intersection is mentioned):
  - **FDM / General Slicer (Default)**: Single watertight manifold solid, zero Magics weld noise shells (`< 0.001 mm`), zero coplanar foldovers, zero trapped cavities, zero missing features. Reports pre-existing raw self-intersections upfront without performing risky full-mesh fold reconstruction unless they hurt appearance or Boolean stability.
  - **SLA / Magics Zero-Intersection (`--strict-self-inter`)**: Enforces `non_adj_pairs == 0` in Gate 1D; fix affected components/seams locally before final merge.

Common Blender import & mm-unit traps to handle automatically (or explain if the user is operating UI):
- **OBJ must be Imported, not Opened**: `File → Import → Wavefront (.obj)` (`bpy.ops.wm.obj_import`), not `File → Open` (`.blend` only).
- **Invisible / clipped model at native mm scale**: Blender's default 3D viewport has `clip_end = 1000` units, which clips any `>1000 mm` (`>1 m`) sculpture! Always build the final `.blend` inside a factory UI scene (`read_factory_settings(use_empty=False)` with default `Cube`/`Camera`/`Light` removed) and call `configure_mm_blend_scene(obj, target_height_mm=H)` from `scripts/stl_harden.py` — it automatically sets `METRIC / MILLIMETERS / scale_length=0.001`, sets `clip_start = 1.0`, `clip_end >= 100000.0`, `overlay.grid_scale = 0.001`, and frames the full sculpture centered in all `VIEW_3D` workspaces!
- **Standard final normalization**: Uniformly scale to exact target Z height in **native mm** (e.g., `1450.0`), center X/Y at `0`, seat feet/base flat on `Z = 0` (build-plate ready), and apply all transforms (`location=(0,0,0), rotation=(0,0,0), scale=(1,1,1)`).

Locate the Blender CLI (e.g., `blender` on `PATH`; on Windows `C:\Program Files\Blender Foundation\Blender <version>\blender.exe` or running `Get-Process blender`; on macOS `/Applications/Blender.app/Contents/MacOS/Blender`). Always check `BOOLEAN_SOLVERS` includes `'MANIFOLD'` (Blender 4.5+/5.x).

---

## Phase 1: Automated Read-Only Topology Diagnosis

Run the reusable diagnostic script [scripts/diagnose_mesh.py](./scripts/diagnose_mesh.py) first (writes zero files):

```powershell
& "<blender>" --background --python-exit-code 1 --python "<skill_dir>/scripts/diagnose_mesh.py" -- --input "<model_path>" --timing-log "<scratch_dir>/timing.jsonl"
```

- **Multi-object files (`.obj` / `.blend`)**: `diagnose_mesh.py` automatically prints an inventory of all `MESH` objects and flags 2D flat annotation planes (e.g., `Text` `[2D_FLAT_PLANE]`). If the model spans multiple body objects, confirm with the user which helper/annotation objects to drop, then re-run with `--all-objects --exclude-objects "<drop_list>"` so cross-object overlaps do not produce false `FLOATING` alerts; component rows also retain their source object name (`src=<obj_name>`).
- **Upfront per-component self-intersection scan (Default ON)**: `diagnose_mesh.py` automatically scans every connected component *internally* for non-adjacent self-intersecting face pairs and prints component ID, source object, pair/face count, and Top 3 spatial hotspots (`SELF_INTER(...)`). Intentional cross-component overlaps between distinct parts awaiting Boolean union are excluded. Pass `--skip-self-inter` only when doing an ultra-fast topology-only check on extreme meshes.

Review the component table it prints to classify every defect upfront:
- **`SELF_INTER(pairs=N, faces=M)`**: Internal non-adjacent face self-intersections inside a single component. Triage BEFORE Boolean union: leave benign micro-folds alone for FDM default delivery (unless they visibly tear geometry or block `MANIFOLD`), or isolate and repair ONLY the affected component(s) before merging when delivering to SLA / `--strict-self-inter`.
- **`nm>2` edges (>2 faces sharing an edge)**: Usually an internal lining flap creating a T-junction along a seam.
- **Open boundary loops (`boundary > 0`)**: Note loop diameter, Z-span (wavy vs planar), and boundary vertex degrees (`deg > 2` = bowtie pinch vertices!).
- **Inverted shells (`FLIPPED`)**: Closed shells use `vol < 0`; open shells (especially far off-origin) use centroid radial dot (`avg_out_dot < -0.15`), never raw origin-referenced volume.
- **High-curvature N-gons (`verts >= 20`, `max_dev_from_plane > 2 mm`)**: Curved lenses/visors that become ugly flat triangular facets on triangulation/STL export.
- **Floating components (`FLOATING: min_dist > 0.1 mm`)**: Eyes, buttons, or badges hovering just off the main body that WILL be deleted by post-union single-shell cleanup unless rooted first!
- **Low-poly visible parts (`20 < F <= 500`)**: Faceted accessories (tails, straps) that benefit from Catmull-Clark subdivision.
- **Tiny open stray fragments (`F <= 20` and `boundary > 0`)**: Debris safe to drop after verifying location.

---

## Phase 2: Scale-Proportional Per-Component Surgical Repair Matrix (`H` in mm)

Let `H` be the model's height in **native millimeters** (normalize to target `H ∈ [300, 2000+]` mm first in Phase 0, and **always clamp any inward extrusion/solidify thickness to `<= 30%` of the host part's local thickness** so small `300–500 mm` models never pierce opposite walls!):

| Defect Pattern | Do NOT Do | Surgical Fix (`H`-Proportional, `H` in mm) |
| :--- | :--- | :--- |
| **`nm>2` 3-face T-junction** (e.g., inner lining flap on jacket hem) | Split continuous outer shell into separate pieces or voxel-remesh a rim | Partition across `len(e.link_faces) == 2`; **delete ONLY the small internal lining flap**, keeping the exterior shell continuous (`nm>2` drops to `0`) |
| **Open shell seated on a solid host** (e.g., beanie/hat dome over head, helmet, sleeve cuff) | Recess cap *upward* away from the host (traps a semi-enclosed air gap connected by a rim slit -> Bambu Studio unsupported-overhang error & internal stringing!) | **Plug downward/inward into the solid host core**: `extrude_edge_only` on the open rim, lerp extruded verts `~0.45×` toward the host interior center (buried deep inside the host solid!), then centroid-fan cap so Boolean union fuses hat + host 100% solid |
| **Wavy/sloping large open loop over open air** (e.g., jacket bottom hem above crotch) | Flat `triangle_fill` directly across the hem (creates stretched webbing between legs!) | **Inward-upward recess cap**: `extrude_edge_only`, scale inward (`~0.65×`) and shift up inside the torso above the crotch (`~0.08 * H` above loop top, or seated cleanly inside pelvis solid), then centroid-fan cap |
| **Small/hidden open hole** (e.g., boot strap slot, ear base, nose back) | Mix partial `triangle_fill` with centroid fan, or assume `triangle_fill` `b=0, nm=0` always passes `MANIFOLD` | Prefer a **pure centroid fan** (`cap_loop_centroid_fan`, fresh center vertex matching adjacent `e.link_faces[0]` winding) so new edges can never form internal chord collisions rejected by Blender 5.x `MANIFOLD`; if using `triangle_fill`, verify `MANIFOLD` acceptance or roll back to pure centroid fan |
| **Flipped thin curved overlay** (e.g., chin/mouth shell, boot straps) | Solidify before checking normals, without splitting degree-4 pinch verts, too thin (`< p50_dist` to host, leaving an internal gap!), or blindly run normal-based `SOLIDIFY` (`use_even_offset=True`) over tucked-under creases | 1) Split `deg > 2` boundary verts via `bmesh.utils.vert_separate`; 2) Orient outward via reference-center normal dot product; 3) Choose thickness `> p50_dist` to host surface (clamped `<= 30%` host depth) so the inner wall embeds fully inside the host; if the shell has **tucked-under lip/nose folds** (where `-normal` points outward!), build a **radial-inward solid** (`radial_solidify_inward` offsetting every inner vertex directly toward the host interior center) instead of normal-based `SOLIDIFY`; otherwise apply inward `SOLIDIFY` (`offset=-1.0`, `use_even_offset=False` to prevent corner miter spikes) |
| **High-curvature concave N-gon** (e.g., ski goggle lens) | Triangulate directly or `triangle_fill` + unweighted Laplacian (causes wavy rim!) | Recess original N-gon `~0.004 * H` backward inside bezel (clamped `<= 25%` bezel thickness); fit degree-2/3 polynomial to boundary; generate a **uniform regular quad-grid solid** (grid step `clamp(0.0017 * H, 0.8, 3.0)` mm) expanded `~0.003 * H` into the solid bezel + `~0.008 * H` thick back (clamped `<= 50%` bezel depth), remove 2×2 corner pinches, union with bezel |
| **Large planar convex vs concave N-gons** (e.g., circular cup/pole caps vs flat `Z=0` base soles, `verts >= 32`, `dev < 0.0002 * H`) | Ear-clip (`BEAUTY`) convex discs OR giant coplanar `Z=0` concave bases before Boolean (creates `50,000:1+` chord slivers), OR blindly `poke` post-Boolean concave N-gons | Pre-triangulate ONLY **convex circular** planar caps with `bmesh.ops.poke` **before** `MANIFOLD` union (clean radial pie-slices); leave **large concave planar N-gons** (`Z=0` bases) intact for `MANIFOLD` and let upgraded `stl_harden.py` triangulate post-union concave N-gons via chord-splitting + largest-first `BEAUTY` |
| **Floating exterior part** (e.g., eyes hovering off face) | Union as-is and strip non-largest shells (deletes the part!) | Extrude the part's **entire back face** (not just a corner pinhole!) `clamp(0.008 * H, 2.5, 15.0)` mm (and `<= 30%` head/body depth) inward along its back normal; delete internal dividing face (`FACES_ONLY`) |
| **Hollow joint/collar gap** | Leave floating or over-inflate exterior | Measure inner clearance radius (`5%` quantile × `~0.72`) and add a smooth closed internal bridge cylinder buried inside both joining parts |
| **Low-poly faceted visible part** (e.g., 181-face tail) | Leave faceted, decimate, or triangulate quads before subdividing | Extrude base `clamp(0.010 * H, 3.0, 18.0)` mm inward into parent body, cap base, `poke` tip N-gon only (keep quads!), apply Catmull-Clark `SUBSURF` (`levels=3`) |

**Pre-union hard gate**: Assert `boundary == 0`, `non_manifold == 0`, `wire == 0`, `vol > 0` on EVERY part before entering Phase 3. Never apply `DECIMATE` to the merged output.

> For detailed `bmesh` code recipes (e.g., `nm>2` BFS partitioning, radial-inward solidify, polynomial quad visor) and Blender 4.5+/5.x `MANIFOLD` / `float32` pitfalls, read [references/pitfall-cookbook.md](./references/pitfall-cookbook.md).

---

## Phase 3: `MANIFOLD` Boolean Union, Native-mm Scene Setup & `float32` STL Hardening

1. **Collection `MANIFOLD` Union, Anti-OOM Rule & Silent No-Op Guard**:
   - Put secondary parts in a temporary collection and apply a `BOOLEAN` modifier (`operation='UNION'`, `operand_type='COLLECTION'`, `solver='MANIFOLD'`) on the largest part.
   - **Anti-OOM Rule — NEVER run whole-mesh `EXACT` Boolean self-intersection on high-poly (million-face) models**: Running `EXACT` Boolean across an entire 1M+ triangle mesh can spike private RAM to **25 GB+**, stall for tens of minutes, and re-open manifold holes. Always isolate defects to individual components or local seam neighborhoods first (verifying each local edit via fast numeric checks or targeted `--closeup-only` Flat views). Only consider whole-mesh `EXACT` Boolean if defects are globally unisolatable across the entire shell, and explicitly log the reason and memory headroom first.
   - **Critical**: Blender's `MANIFOLD` modifier prints a `WARNING` and **silently no-ops** without throwing if any operand fails! Always verify post-union bounding-box height / vertex count actually changed (e.g., matches full model height `H` in mm), plus `boundary == 0` and `non_manifold == 0`.
2. **Single Outer Shell Extraction**:
   - After confirming all floating exterior parts were rooted in Phase 2, keep only the single largest face-connected shell to strip trapped interior air pockets that confuse slicers.
3. **Native-mm Normalization, Grounding & Blender UI Viewport Setup**:
   - Ensure the final `.blend` uses a UI-complete factory scene (`read_factory_settings(use_empty=False)` with default objects removed) and call `configure_mm_blend_scene(obj, target_height_mm=H)` from [scripts/stl_harden.py](./scripts/stl_harden.py): uniformly scales to exact `H` (mm), centers X/Y at `0`, seats `Z_min = 0`, applies transforms, configures `METRIC / MILLIMETERS / scale_length=0.001`, and sets `VIEW_3D` `clip_start=1.0`, `clip_end >= 100000.0`, `grid_scale=0.001`, and centered initial viewport framing.
4. **Concave-Safe, Collision-Free Triangulation & `float32` STL Hardening (Mandatory before STL export!)**:
   - Binary STL quantizes vertices to `float32` and welds identical coordinates on import, which turns Boolean N-gons and micro-coincident seam vertices into boundary/non-manifold holes even when `.blend` reports `b=0, nm=0`!
   - **Critical**: Never blindly `poke` all post-union N-gons! A Boolean cut on a flat disc (e.g., thumb intersecting a ski pole cap) creates a **concave N-gon**; poking it folds fan triangles across the concave notch back onto the same plane (`dot = -1.000`), producing a 2-manifold yet visually defective black Z-fighting hairline in Bambu Studio!
   - Import and run `safe_triangulate_and_stl_harden(bm, unit="mm")` from [scripts/stl_harden.py](./scripts/stl_harden.py) BEFORE saving `.blend` (with `bpy.context.preferences.filepaths.save_version = 0` to avoid `.blend1` clutter) and calling `bpy.ops.wm.stl_export(..., ascii_format=False, global_scale=1.0, use_scene_unit=False)`. It automatically splits chord edges on concave N-gons before largest-first vertex-disjoint `BEAUTY` ear-clipping (`concave_poke = 0`), prevents quad chord collisions, nudges `float32` duplicates/slivers while keeping `Z = 0` base triangles strictly flat (`Z_min == 0.000 mm`) with outward `-Z` normals, runs a fast `KDTree` pass separating `< 0.0012 mm` vertex pairs (preventing Materialise Magics implicit-weld noise shells), and marks sharp edges (`> 35°`) for streak-free `.blend` viewport shading.

---

## Phase 4: 4 Automated QA Gates & Visual Inspection Loop

Run the reusable verifier & renderer [scripts/verify_and_compare.py](./scripts/verify_and_compare.py) with `--stl-unit mm --target-height-mm <mm>` (pass `--python-exit-code 1` so failures stop immediately):

```powershell
& "<blender>" --background --python-exit-code 1 --python "<skill_dir>/scripts/verify_and_compare.py" -- `
  --orig "<original_model>" --stl "<repaired_stl>" --out-dir "<scratch_dir>" `
  --stl-unit mm --target-height-mm <millimeters> --timing-log "<scratch_dir>/timing.jsonl"
```
*(For multi-object `--orig` files, add `--join-orig-objects --exclude-orig-objects "Text"`. Add `--strict-self-inter` when delivering SLA / Magics zero-intersection models. During rapid mid-repair iterations, pass `--no-render` for fast pure-numeric checks.)*

Verify ALL gates pass before delivering to the user:

1. **Gate 1, Gate 1B, Gate 1C & Gate 1D — Independent STL Re-Import Watertightness, Anti-Foldover/Magics Proximity, Internal Cavity & Self-Intersection Audit**:
   - **Gate 1**: Re-imported `.stl` in a factory-empty Blender scene must produce **0 `io.stl` warnings** (zero degenerate/duplicate triangles removed), `boundary == 0`, `non_manifold == 0`, `nm_verts == 0`, `wire == 0`, `comps == 1`, `vol > 0`, native millimeter scale (`Z > 10`, preventing Magics Inch mis-detection!), and exact height/grounding (`< 1.0 mm` error; `Z_min == 0.000 mm`).
   - **Gate 1B (Anti-Foldover / Magics Proximity Gate)**: Scans every manifold edge for zero-thickness **coplanar 180° foldovers** (`dot < -0.9999`, opposite vertices coplanar `< 0.01 mm`, projected on the same side of the edge) that stay 2-manifold yet render as black Z-fighting seams in Bambu Studio. Auto-renders a **Flat-Shaded (Bambu Studio-equivalent)** close-up (`qa_foldover_flat.png`) on the worst foldover and **hard-fails** on any major foldover (`L > 5 mm * scale_f` or `A > 1.5 mm² * scale_f²`; use `--allow-foldovers` only if visually confirmed benign). Also logs extreme long slivers (`AR > 5000`, `L > 10 mm * scale_f`), auto-renders `qa_sliver_flat.png`, and checks `pairs < 0.001 mm` (warns if `> 0`, which can cause Materialise Magics to weld a noise shell on import).
   - **Gate 1C (Enclosed Narrow Internal Cavity Scan, `< 0.5 s`)**: Casts vertical Z-rays across the model's XY footprint to detect 360°-boxed narrow internal air pockets (`open_rays == 0`, `0.05 < gap_h < 12 mm`, contiguous area `>= max(250, 600 * scale_f) mm²`) that stay part of `comps == 1` via a hairline rim slit yet cause un-supportable overhang warnings and internal stringing in Bambu Studio! **Hard-fails** unless `--allow-cavities` is passed for an intentional hollow chamber.
   - **Gate 1D (Non-Adjacent Self-Intersection Audit — Tiered)**: Runs automatically in `info` mode (reports `non_adj_pairs`, `affected_faces`, and Top 5 spatial clusters without blocking FDM delivery; pass `--skip-self-inter` to skip, or `--check-self-inter` to also render `qa_self_inter_flat.png`). When **`--strict-self-inter`** is set (SLA / Magics zero-intersection delivery), any `non_adj_pairs > 0` triggers a **hard-fail**, skips all 10 panoramic views, and renders ONLY `qa_self_inter_flat.png` to pinpoint the worst cluster.
   - **Fail-Fast Render Short-Circuit**: All numeric gates (1, 1B, 1C, 1D, 2, 3) are evaluated **before** full panoramic rendering. If ANY numeric gate fails, `verify_and_compare.py` skips all 10 panoramic views, emits ONLY targeted diagnostic Flat close-ups (`qa_foldover_flat.png` / `qa_self_inter_flat.png` / `qa_sliver_flat.png` / `--closeup`), and exits non-zero.
2. **Gate 2 — Hard-Asserting Forward Anti-Missing-Part Check (`Original → Repaired`) & Extra-Debris Whitelist**:
   - `verify_and_compare.py` scales tolerances automatically to target physical height and **hard-fails (`AssertionError`, exit code 1)** if ANY component with `F > 20` disappears!
   - **How to handle genuine unwanted fragments/debris**:
     - Tiny open stray slivers (`F <= 20` and `boundary > 0`) are auto-classified as `DROPPED_STRAY` and logged without failing.
     - If a larger component (`F > 20`) fails Gate 2, inspect its printed XYZ bounding box and side-by-side renders:
       - If it is a real feature (eyes, buttons, clasps, hair strands) → root it into the parent body and re-run!
       - If it is genuinely unwanted modeling junk (e.g., leftover boolean cutter, internal scrap sphere, floating modeling trash — confirm visually or with the user if ambiguous) → explicitly pass `--allow-dropped "<id1>,<id2>"` to `verify_and_compare.py` to whitelist ONLY those verified junk IDs.
3. **Gate 3 — Reverse Anti-Webbing / Anti-Protrusion BVH Check (`Repaired → Original`)**:
   - Threshold scales automatically with physical height. Review all points protruding beyond threshold and inspect `qa_max_protrusion.png` to confirm no unintended external webbing/bulge exists.
4. **Gate 4 — Two-Stage Omnidirectional Visual Review & On-Demand Macro Close-Ups (`read_file` on renders or dedicated reviewer subagent)**:
   - **Stage 4A — Full-Coverage Panoramic Sweep**:
     - **360° side-by-side comparisons** (`compare_front.png`, `compare_34.png` [front-left], `compare_34_right.png` [front-right], `compare_back.png` — Left = Before, Right = After) checking every feature on BOTH sides of the character (eyes, eyebrows, nose, mouth, ears, accessories, held props, hem, boots, tail).
     - **Low underside blind spots** (`qa_low_rear.png`, `qa_low_front.png`) specifically for crotch/skirt webbing, chin/collar gaps, and underside defects.
     - **High 45° top-down oblique blind spots** (`qa_high_front.png`, `qa_high_back.png`) specifically for upward-facing flat caps (ski pole caps, hat crown, goggle top rim, boot uppers, shoulder tops).
     - **Glossy MatCap reflection** (`qa_top_front_glossy.png`) to catch subtle rim waves or creases that matte clay shading hides.
     - **Auto-targeted Flat-Shaded close-ups** (`qa_foldover_flat.png`, `qa_sliver_flat.png`, whenever generated by Gate 1B) to confirm zero slicer-visible black hairlines or coplanar overlaps.
   - **Stage 4B — Mandatory Zoom-In Re-Inspection & Fast Iteration Discipline**:
     - **Smooth vs Flat judging rule**: Raw `.stl` files cannot carry sharp-edge flags, so `*_smooth.png` and smooth panoramic views naturally show vertex-normal interpolation "stepping" across sharp ~90° Boolean creases even when the geometry is spotless. Always judge true 3D-printable geometry by comparing **`*_flat.png` (Bambu Studio slicer shading)** against **`*_orig_flat.png`**!
     - **Fast iteration discipline**: While iterating on a localized fix (e.g., adjusting one cap, seam, or visor), use `--no-render` for pure-numeric gate verification or pass explicit exterior viewing directions `dx,dy,dz` in `--closeup-only --closeup-compare` to inspect ONLY the modified zone (~3–5s) instead of re-reviewing all 10+ panoramic views on every intermediate tweak; run the full panoramic sweep once all numeric gates (1, 1B, 1C, 1D, 2, 3) are green.
     - **Stage Timing Log (Optional, `scratch/` only)**: Pass `--timing-log "<scratch_dir>/timing.jsonl"` to `diagnose_mesh.py`, `stl_harden.py`, `verify_and_compare.py` (and import `TimingLogger` in custom `scratch/repair_*.py` scripts) to record flushed UTF-8 JSONL `start`/`end` stage timings with timezone-aware timestamps, monotonic durations (cross-midnight safe), retry attempts, and failure exit codes. Never write timing logs into the user's model output directory. Summarize anytime with `python "<skill_dir>/scripts/timing_log.py" summarize --log "<scratch_dir>/timing.jsonl"`.
     - Whenever Stage 4A spots **ANY** ambiguous dark line, tiny seam jaggedness, contact stippling, reflection anomaly, or small accessory/prop detail that is too small to judge reliably in full-body views, **do NOT pass blindly** — immediately run `verify_and_compare.py` in fast **`--closeup-only` mode** targeting those exact coordinates in STL units (`mm` for native-mm STLs; `--closeup` is repeatable; format `"[label=]x,y,z[,dist[,dx,dy,dz]]"`, automatically outputs both Smooth and Bambu-style Flat close-ups; add `--orig ... --closeup-compare` for a pixel-matched original Flat view):
       ```powershell
       & "<blender>" --background --python-exit-code 1 --python "<skill_dir>/scripts/verify_and_compare.py" -- `
         --stl "<repaired_stl>" --out-dir "<scratch_dir>" --closeup-only `
         --closeup "pole_cap=6.5,376.8,504.5,160,0.8,0.5,0.3"
       ```
     - Re-inspect the resulting `closeup_<label>_flat.png` (vs `*_orig_flat.png`) before issuing `PASS`.

If ANY gate fails or ANY visual defect appears, fix the root cause in the repair script, regenerate, and re-run Phase 4 until all gates and renders are spotless.

---

## Bundled Resources

- [references/pitfall-cookbook.md](./references/pitfall-cookbook.md) — Battle-tested `bmesh` geometry recipes and Blender 4.5+/5.x `MANIFOLD` / `float32` / `EXACT` OOM pitfalls.
- [scripts/diagnose_mesh.py](./scripts/diagnose_mesh.py) — Read-only per-component topology, internal self-intersection hotspot, curved N-gon, pinch-vertex, and floating-part diagnostic.
- [scripts/stl_harden.py](./scripts/stl_harden.py) — Concave-safe N-gon triangulation, `float32` collision/sliver & Magics proximity hardening, native-mm scene setup, and binary STL exporter.
- [scripts/verify_and_compare.py](./scripts/verify_and_compare.py) — Multi-gate QA verifier (STL re-import + native-mm guard, 180° foldover/Magics check, internal cavity scan, tiered self-intersection Gate 1D, bidirectional BVH diff, fail-fast targeted + omnidirectional MatCap/Flat renders).
- [scripts/timing_log.py](./scripts/timing_log.py) — Zero-dependency UTF-8 JSONL stage timing module and CLI summarizer (`scratch/` only, cross-midnight monotonic duration, crash/interrupt detection).
