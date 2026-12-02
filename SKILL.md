---
name: blender-3dprint-repair
description: >-
  End-to-end Blender headless workflow (v2 manifest engine) for diagnosing, surgically repairing,
  and verifying 3D models (.obj/.stl/.blend) into 100% watertight, manifold, staircase-free,
  native-millimeter 3D-printable STL meshes. Use whenever the user asks to fix/repair/inspect a
  3D model for 3D printing (3D打印模型修复、补洞、封闭水密、非流形修复、法线反转、消除锯齿、面错乱修复、
  OBJ/STL/BLEND 可打印检查、Magics 导出捏合顶点清理或修复前后对比).
---

# Blender 3D Print Model Repair Workflow (v2 Engine)

Turn messy multi-part or high-poly `.obj` / `.stl` / `.blend` meshes into a **single watertight, manifold, smooth, staircase-free, native-millimeter binary `.stl`** (plus minimal 2×2 QA contact sheets) using Blender 4.5+/5.x headless Python scripts and a reusable JSON-manifest repair engine.

## Core Principles

1. **Direct-Through Factory Default**: Run the full 4-step pipeline end-to-end without stopping unnecessarily; pause to ask the user only for genuine business/design ambiguities (e.g., whether to drop a helper object like `Text` or a pedestal).
2. **Default Deliverables (Native-mm `.stl` + 2×2 Contact Sheets)**:
   - Always export **native millimeters (`1 unit = 1 mm`, e.g., `Z = 0..1450`)** grounded at `Z = 0` and centered on `X/Y = 0`.
   - **Default output**: `<name>-已修复-<H>mm.stl` + `qa_compare_2x2.png` + `qa_inspect_2x2.png` + `qa_summary.json`.
   - **`.blend` is opt-in (`--output-blend`)**: Skip writing a 100MB+ `.blend` and 6M-edge sharp-angle marking unless the user explicitly asks for `.blend`.
   - **Magics-safe by default**: Fast NumPy 8-shift spatial grid hardening keeps `< 0.0012 mm` vertex separation and `nm_verts == 0` (~2s on 2M+ verts) so outputs import cleanly into Bambu Studio, `blender-3dprint-split`, AND Materialise Magics 29 with zero noise shells.
3. **Never Overwrite Source Files & Isolate Scratch**: Always write new outputs; put `components_cache.blend`, `diagnosis.json`, `repair_plan.json`, `repair_report.json`, and `timing.jsonl` in `scratch/`.
4. **Never Decimate & Never Whole-Model Voxel/Wrap Remesh**: Exhibition/mall sculptures (`300–2000+ mm`) require ultra-smooth surfaces. Always fix broken components surgically via `repair_ops.py` + `MANIFOLD` Boolean union.
5. **Manifest-First — Never Hand-Write 800-Line Scripts or Dozens of `inspect_*.py` Scripts**:
   - Parse the input `.obj` **once** in Phase 1 (`components_cache.blend`).
   - Edit `repair_plan.json` to tune only `review_needed` components; invoke `repair_engine.py` (use a small `--custom-hook` callback ONLY if a component genuinely needs bespoke logic outside the 12 built-in operators).
6. **Strict Visual Context Budget (`<= 5` Images per Run)**:
   - Inspect **`diag_overview_2x2.png` (1)** + **`qa_compare_2x2.png` & `qa_inspect_2x2.png` (2)** + at most 1–2 diagnostic close-ups if a gate flags an issue. Never dump 10–30 loose PNGs into the main agent context!
7. **Self-Intersection & Downstream Handoff Boundary**:
   - Do **NOT** run whole-mesh `EXACT` Boolean (25GB+ OOM) or destroy sculpted garment folds to force pre-existing raw-fold self-intersections to 0.
   - `repair` guarantees: single watertight manifold solid (`b=0, nm_e=0, nc_e=0, nm_v=0, zero_area=0, pairs<0.001mm=0`), zero internal cavities, zero newly introduced foldovers, and minimal self-intersection delta.
   - Ready immediately for **Bambu Studio** and **`blender-3dprint-split`**. If `qa_summary.json` shows pre-existing sculpted-fold self-intersections (`non_adj_pairs > 0`) and the model is heading to **`blender-3dprint-hollow`**, guide the user to run Materialise Magics 29's quick intersecting-triangle fix (followed by `stl_harden.py --no-recenter` in ~5s if Magics leaves `nm_v > 0`).

---

## Phase 0: Locate Blender 4.5+/5.x (Automatic)

Always locate Blender via [scripts/blender_locator.py](./scripts/blender_locator.py) (checks `BLENDER_EXE`, `PATH`, `C:/D:/E:` common install folders, registry, and `.lnk` shortcuts):

```powershell
$blender = python "<skill_dir>/scripts/blender_locator.py" --check-manifold
```

Confirm target print height `H` in **mm** (e.g., `1450`), output directory, and scratch directory before running Phase 1.

---

## Phase 1: Single-Pass Diagnosis, Cache & `repair_plan.json` Draft

Run [scripts/diagnose_mesh.py](./scripts/diagnose_mesh.py) once (~20–30s):

```powershell
& $blender --background --python-exit-code 1 --python "<skill_dir>/scripts/diagnose_mesh.py" -- `
  --input "<model_path>" --target-height-mm <H> --out-dir "<scratch_dir>" `
  --timing-log "<scratch_dir>/timing.jsonl"
```

*(For multi-object files containing helper planes like `Text [2D_FLAT_PLANE]`, confirm what to exclude and re-run with `--all-objects --exclude-objects "Text"`.)*

This single pass writes 4 reusable artifacts into `<scratch_dir>/`:
- `components_cache.blend` — normalized native-mm `Comp_001..Comp_NNN` (reused by both `repair_engine.py` and `verify_and_compare.py`, so the `.obj` is never parsed again!).
- `diagnosis.json` — per-component bounding box, local width, nearest host ID, safe `host_core_mm` & `host_depth_mm`, open loops, pinch verts, curved N-gons, convex caps, floating distance, and internal self-intersection hotspots.
- `repair_plan.json` — pre-filled surgical repair manifest where ~85–90% of routine components are already `status: "auto"` and only tricky boundary components are tagged `status: "review_needed"`.
- `diag_overview_2x2.png` — 4-angle (`FRONT`, `BACK`, `LEFT`, `RIGHT`) Workbench overview sheet.

---

## Phase 2: Review `diag_overview_2x2.png` & Tune `repair_plan.json`

1. Read **`diag_overview_2x2.png`** (1 image) to verify the model's front axis (`+X`/`-X`/`+Y`/`-Y`) and overall anatomy.
2. Read `repair_plan.json` (and inspect only the `review_needed` component entries in `diagnosis.json`).
3. Verify/tune each `review_needed` component using the built-in operators in [scripts/repair_ops.py](./scripts/repair_ops.py):

| Operator (`op`) | When to Use | Key Parameters & Safety Rules |
| :--- | :--- | :--- |
| `keep` / `orient_closed` | Already clean watertight component (or closed inverted shell) | — |
| `drop` | Tiny open stray (`F <= 20`) or confirmed modeling junk | Auto-recorded in `repair_report.json` for Gate 2 |
| `drop_nm_flap` | `nm>2` 3-face T-junction internal lining flap | `max_drop_ratio` (default `0.15`); keeps exterior continuous |
| `cap_holes_fan` | Small/hidden open holes (`diam < 0.04*H`) | Pure centroid fan (`max_loop_edges`); zero chord collisions |
| `recess_cap_loop` | Wavy/sloping large open hem over air (jacket hem, skirt, sleeve) | `loop_index`, `scale_xy` (`~0.60`), `target_z` (above crotch inside torso!) OR `target_point` + `lerp_factor` |
| `solid_plug_to_host` | **Preferred for open/flipped shells seated on a solid host** (hat, muzzle/chin, collar, nose, boot straps/buckles) | `host_core`, `lerp_factor` (`0.30–0.55`), `small_hole_max_edges` (`48`); embeds deep in host -> **zero Gate 1C air pockets!** |
| `solidify_thin_patch` | Narrow thin open strips/ribbons NOT suitable for solid-plug | `ref_center`, `thickness_mm`, `host_depth_mm`, `self_min_width_mm`, `mode` (`"extrude"` / `"radial"`). **Auto double-clamped `<= min(30% host_depth, 30% self_width)`!** |
| `seat_inner_wall_to_host` | Closed strap/band hovering 1–12 mm off host (prevents Gate 1C strap pocket without foldover cliffs) | `host_id`, `host_core`, `proximity_mm` (`12.0`), `embed_mm` (`4.0`), optional `z_start`/`z_ramp` for smooth cuff transition |
| `shift_bottom_ngons` | Seated dome bottom N-gon hovering above host cuff | `shift_vec` (`[dx, dy, dz]`) |
| `root_floating_part` | Floating real exterior part (eyes, buttons, badges) | `host_core`, `host_depth_mm`, `extrude_mm`; extrudes entire back face inward & deletes dividing wall |
| `replace_curved_visor` | High-curvature concave N-gon (ski goggle lens / visor) | `poly_deg` (`3`), `step_mm`, `expand_mm`, `back_thick_mm`, `front_axis` (auto-inherited from plan; pre-triangulates back N-gons automatically) |
| `subsurf_lowpoly` | Faceted visible low-poly part (tail, strap, `20 < F <= 500`) | `host_core`, `levels` (`3`), `extrude_mm`; roots along `(host_core - base_center)` & keeps quads |
| `poke_convex_caps` | Convex circular planar caps (`verts >= 16`) | Run pre-union for clean radial pie-slices (leaves concave `Z=0` soles untouched) |
| `pre_triangulate_ngons` | Complex non-`Z=0` N-gons before Boolean | Unlimited concave-safe `BEAUTY` (`skip_z0_base=true`) |
| `custom` | Rare bespoke fix (<1% cases) | Pass `--custom-hook custom.py` defining `custom_fix(cid, bm, ctx, params)` |

> For detailed engineering recipes and Blender 4.5+/5.x pitfalls, read [references/pitfall-cookbook.md](./references/pitfall-cookbook.md).

---

## Phase 3: Execute `repair_engine.py` (Pre-Flight + `MANIFOLD` Union + Hardening)

Run [scripts/repair_engine.py](./scripts/repair_engine.py) (~40–70s on a 2.6M-face model):

```powershell
& $blender --background --python-exit-code 1 --python "<skill_dir>/scripts/repair_engine.py" -- `
  --plan "<scratch_dir>/repair_plan.json" `
  --output-stl "<out_dir>/<name>-已修复-<H>mm.stl" `
  --timing-log "<scratch_dir>/timing.jsonl"
```

*(Add `--output-blend "<out_dir>/<name>-已修复-<H>mm.blend"` ONLY if the user requested a `.blend`. Use `--preflight-only` to validate all per-component fixes in ~5s before full union if iterating on a tricky part.)*

What `repair_engine.py` enforces automatically:
1. Loads `components_cache.blend` in ~1–2s.
2. Applies all component ops and runs the **pre-union hard gate** (`b=0, nm_e=0, w=0, vol>0`) + per-component self-intersection jump warning on every modified part.
3. Runs `MANIFOLD` collection union with silent no-op guard, extracts the single largest outer shell, and detaches any non-manifold pinch vertices (`nm_v`).
4. Runs upgraded `safe_triangulate_and_stl_harden` (active-set unlimited concave-safe N-gon triangulation with `concave_poke == 0`, NumPy vectorized float32/sliver hardening, ~2s NumPy `< 0.0012 mm` Magics weld guard, exact `Z = 0.000 mm` grounding) and writes `repair_report.json`.

---

## Phase 4: Fast 4-Gate QA & 2×2 Contact-Sheet Verification

Run [scripts/verify_and_compare.py](./scripts/verify_and_compare.py) reusing the cache and reports (~25–40s):

```powershell
& $blender --background --python-exit-code 1 --python "<skill_dir>/scripts/verify_and_compare.py" -- `
  --orig-cache "<scratch_dir>/components_cache.blend" `
  --stl "<out_dir>/<name>-已修复-<H>mm.stl" `
  --repair-report "<scratch_dir>/repair_report.json" `
  --diagnosis "<scratch_dir>/diagnosis.json" `
  --out-dir "<out_dir>/qa" --front-axis "+X" `
  --stl-unit mm --target-height-mm <H> `
  --timing-log "<scratch_dir>/timing.jsonl"
```

*(Use `--no-render` for fast ~15s numeric-only loops when iterating on Gate 1B/1C/2 fixes. Add `--strict-self-inter` only when verifying strict zero-intersection delivery.)*

Review results before delivering:
1. **Numeric Gates (`qa_summary.json`)**:
   - **Gate 1**: Independent STL re-import `b=0, nm_e=0, nc_e=0, nm_v=0, w=0, comps=1, exact_zero_area=0, vol>0`, native mm height (`< 1 mm` error), `Z_min == 0.000 mm`.
   - **Gate 1B**: `pairs<0.001mm == 0` (Magics safe), `major_new_foldovers == 0` (pre-existing sculpted folds on the original mesh are automatically classified `PRE_EXISTING_FOLDOVER` without false-failing!).
   - **Gate 1C**: `major_cavities == 0` (no trapped narrow internal air pockets).
   - **Gate 1D**: Reports total `non_adj_pairs` split into `cross_pairs` vs `coplanar_pairs`, net delta vs original `diagnosis.json`, and exact `downstream_readiness` for Bambu Studio / `split` / `hollow`.
   - **Gate 2 & 3**: Zero unexpected missing parts; check `max_prot_mm` for webbing/bulges.
2. **Visual QA (Read 2 Contact Sheets)**:
   - Read **`qa_compare_2x2.png`** (Front, 3/4 Left, 3/4 Right, Back — Before vs After) and **`qa_inspect_2x2.png`** (Low Front, Low Rear, High 45°, Glossy MatCap).
   - Only if an ambiguous anomaly appears in a contact sheet, run `--closeup-only --closeup-compare` on that specific coordinate and judge true geometry by **`*_flat.png` vs `*_orig_flat.png`**.

---

## Standalone Post-Magics Pinch Cleanup Utility

If the user runs a repaired STL through Materialise Magics 29 to clear pre-existing sculpted-fold intersections and Magics introduces non-manifold pinch vertices (`nm_v > 0`) or zero-area triangles before `blender-3dprint-hollow` / `blender-3dprint-split`, clean it in ~5–10s without changing coordinates:

```powershell
& $blender --background --python-exit-code 1 --python "<skill_dir>/scripts/stl_harden.py" -- `
  --input "<magics_fixed.stl>" --output-stl "<clean_for_hollow.stl>" --no-recenter --post-magics --unit mm
```

---

## Bundled Resources

- [scripts/blender_locator.py](./scripts/blender_locator.py) — Cross-platform Blender 4.5+/5.x executable & `MANIFOLD` locator.
- [scripts/diagnose_mesh.py](./scripts/diagnose_mesh.py) — Single-pass topology diagnosis, `components_cache.blend` builder, `diagnosis.json`, `repair_plan.json` draft, and 2×2 overview renderer.
- [scripts/repair_ops.py](./scripts/repair_ops.py) — 12+ battle-tested reusable surgical `bmesh` operators.
- [scripts/repair_engine.py](./scripts/repair_engine.py) — Manifest-driven repair engine with per-component pre-flight checks, `MANIFOLD` union, shell extraction, and STL hardening.
- [scripts/stl_harden.py](./scripts/stl_harden.py) — Active-set concave-safe N-gon triangulator (`concave_poke=0`), NumPy float32/Magics proximity hardener, and non-manifold pinch-vertex cleaner.
- [scripts/verify_and_compare.py](./scripts/verify_and_compare.py) — Fast cache-aware 4-gate QA verifier, pre-existing foldover filter, `qa_summary.json` generator, and zero-dep 2×2 contact-sheet renderer.
- [scripts/mesh_utils.py](./scripts/mesh_utils.py) — NumPy topology/proximity hashing, pinch-vertex detacher, and built-in Image+NumPy contact-sheet stitcher.
- [scripts/timing_log.py](./scripts/timing_log.py) — Zero-dependency UTF-8 JSONL stage timing logger & CLI summarizer.
- [references/pitfall-cookbook.md](./references/pitfall-cookbook.md) — Engineering recipes and Blender 4.5+/5.x / Magics pitfalls.
