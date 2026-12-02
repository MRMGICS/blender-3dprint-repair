# blender-3dprint-repair (v2)

End-to-end **Blender 4.5+/5.x headless manifest-driven repair engine** for turning multi-part `.obj` / `.stl` / `.blend` meshes (exhibition & display sculptures, `300–2000+ mm`) into **100% watertight, manifold, staircase-free, native-millimeter binary `.stl`** files with zero external Python dependencies.

## Core Capabilities

- **Single-Pass Diagnosis & Cache (`diagnose_mesh.py`)**: Parses the input once into `components_cache.blend`, writes `diagnosis.json` + auto-classified `repair_plan.json`, and renders a 4-angle `diag_overview_2x2.png`.
- **Reusable Surgical Engine (`repair_ops.py` + `repair_engine.py`)**: 12+ scale-proportional `bmesh` operators (T-junction flap removal, host solid-plug, double-clamped strip solidify, floating-part rooting, polynomial quad visor, Catmull-Clark low-poly subsurf, convex-cap pre-poke, etc.) with per-component pre-flight validation and `MANIFOLD` Boolean union.
- **Fast NumPy Hardening (`stl_harden.py` + `mesh_utils.py`)**: Active-set concave-safe N-gon triangulation (`concave_poke == 0`), ~2s NumPy 8-shift spatial hash for Materialise Magics `< 0.0012 mm` vertex weld protection, and automatic non-manifold pinch-vertex (`nm_v`) cleanup (also usable standalone on post-Magics STLs).
- **Minimal 2×2 Contact-Sheet QA (`verify_and_compare.py`)**: Reuses `components_cache.blend`, auto-exempts pre-existing sculpted tight folds, emits `qa_summary.json` with downstream readiness (`Bambu Studio` / `split` / `hollow`), and stitches `qa_compare_2x2.png` + `qa_inspect_2x2.png` using Blender built-in Image + NumPy (zero Pillow dependency).

## Quick Pipeline Usage

```powershell
# 0. Locate Blender 4.5+/5.x automatically
$blender = python scripts/blender_locator.py --check-manifold

# 1. Diagnose + build component cache + repair_plan.json draft + overview sheet
& $blender --background --python-exit-code 1 --python scripts/diagnose_mesh.py -- `
  --input model.obj --target-height-mm 1450 --out-dir scratch/ --timing-log scratch/timing.jsonl

# 2. (Review diag_overview_2x2.png & tune review_needed entries in scratch/repair_plan.json)

# 3. Execute surgical repair engine -> native-mm binary STL (add --output-blend if .blend needed)
& $blender --background --python-exit-code 1 --python scripts/repair_engine.py -- `
  --plan scratch/repair_plan.json --output-stl out/model-repaired-1450mm.stl `
  --timing-log scratch/timing.jsonl

# 4. Run 4-gate QA -> qa_summary.json + qa_compare_2x2.png + qa_inspect_2x2.png
& $blender --background --python-exit-code 1 --python scripts/verify_and_compare.py -- `
  --orig-cache scratch/components_cache.blend --stl out/model-repaired-1450mm.stl `
  --repair-report scratch/repair_report.json --diagnosis scratch/diagnosis.json `
  --out-dir out/qa --stl-unit mm --target-height-mm 1450 --timing-log scratch/timing.jsonl
```

## Directory Structure

```text
blender-3dprint-repair/
├── SKILL.md                      # Main workflow instructions for coding agents
├── README.md                     # Quick usage & architecture overview
├── LICENSE
├── references/
│   └── pitfall-cookbook.md       # Battle-tested geometry recipes & Blender/Magics pitfalls
└── scripts/
    ├── blender_locator.py        # Automatic Blender 4.5+/5.x & MANIFOLD discovery
    ├── mesh_utils.py             # NumPy topology/proximity hash, pinch cleaner, 2x2 stitcher
    ├── repair_ops.py             # 12+ reusable surgical bmesh operators
    ├── repair_engine.py          # Manifest-driven Phase 2-3 repair & export engine
    ├── diagnose_mesh.py          # Single-pass diagnosis, cache builder & plan draft generator
    ├── stl_harden.py             # Concave-safe triangulation, Magics hardening & pinch cleanup
    ├── verify_and_compare.py     # Fast 4-gate verifier, qa_summary.json & 2x2 contact sheets
    └── timing_log.py             # UTF-8 JSONL stage timing logger & CLI summarizer
```
