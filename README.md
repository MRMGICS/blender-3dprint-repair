# blender-3dprint-repair

End-to-end headless Blender workflow (Agent Skill) for diagnosing, surgically repairing, and verifying 3D models (`.obj` / `.stl` / `.blend`) into 100% watertight, manifold, staircase-free 3D-printable solids.

面向展陈与商场美陈级高精度 3D 打印（`0.3 m` – `2.0 m+`）的 Blender 无头自动化网格修复与质检 Agent Skill：按连通壳外科手术式修复、杜绝整体体素重网格（Voxel Remesh）与抽稀（Decimate），通过 `MANIFOLD` 布尔合并与 `float32` STL 加固，并执行 4 道全自动几何与多视角渲染质检门禁。

---

## Features / 核心特性

- **Surgical per-component repair / 分壳外科手术式修复**：不抽稀、不整体 Voxel Remesh，保留高精度曲面与锐利细节。
- **Scale-proportional (`H`-adaptive) parameters / 尺度自适应参数**：所有倒角、加厚、网格步长与质检阈值按目标高度 `H` 自适应缩放，避免小尺寸模型内穿模。
- **`float32` STL hardening / 二进制 STL 防焊接加固**：凹/凸 N-gon 分类安全三角化（避免凹面 `poke` 产生 Bambu Studio 180° 共面黑线）+ 微米级 `float32` 碰撞/退化面抖动消除。
- **4 Automated QA Gates / 4 道全自动质检门禁**：
  1. **Gate 1 & 1B**：空白场景重导入 STL 零警告水密检查 + 180° 共面折痕（Z-fighting hairline）与极端细长三角片检测。
  2. **Gate 2**：正向 BVH 防丢件硬断言（支持显式 `--allow-dropped` 废件白名单）。
  3. **Gate 3**：反向 BVH 防拉膜/异常凸起检查。
  4. **Gate 4**：360° 前后左右对比图 + 仰视/俯视盲区 + 光泽 MatCap + 按需微距特写（Smooth & Bambu Flat）。

---

## Requirements / 环境要求

- **Blender 4.5+ or 5.x**（需内置 `MANIFOLD` Boolean 求解器）
- 仅使用 Blender 内置 Python 标准库及 `bpy` / `bmesh` / `mathutils`，**无需额外 `pip install`**。

---

## Installation / 安装方式

### Via `npx skills` (Recommended / 推荐)
```bash
npx skills add MRMGICS/blender-3dprint-repair
```

### Via `git clone`
```bash
git clone https://github.com/MRMGICS/blender-3dprint-repair.git ~/.agents/skills/blender-3dprint-repair
```
（安装到你所用 AI Coding Agent 的全局或项目 `skills` 目录后，即可通过 `/blender-3dprint-repair` 或自然语言触发。）

---

## Scripts Quick Usage / 脚本命令行用法

### 1. Topology Diagnosis (Read-only) / 拓扑体检（只读）
```bash
blender --background --python-exit-code 1 --python scripts/diagnose_mesh.py -- --input model.obj
```

### 2. Concave-Safe Triangulation & Native-mm STL Hardening / 安全三角化与原生毫米 STL 加固
```bash
blender --background --python-exit-code 1 --python scripts/stl_harden.py -- \
  --input repaired.blend --target-height-mm 1450 \
  --output-blend repaired-1450mm.blend --output-stl repaired-1450mm.stl
```

### 3. 4-Gate Verification & Omnidirectional QA Render / 4 门禁质检与多视角渲染
```bash
blender --background --python-exit-code 1 --python scripts/verify_and_compare.py -- \
  --orig model.obj --stl repaired-1450mm.stl --out-dir ./qa_out \
  --stl-unit mm --target-height-mm 1450
```

快速微距特写模式（坐标单位与 STL 一致，输出 Smooth 与 Bambu Flat 对比）：
```bash
blender --background --python-exit-code 1 --python scripts/verify_and_compare.py -- \
  --stl repaired-1450mm.stl --out-dir ./qa_out --closeup-only --closeup "detail=6.5,376.8,504.5,160"
```

---

## Repository Structure / 目录结构

```text
blender-3dprint-repair/
├── SKILL.md                        # Agent Skill 主指令工作流 (Phases 0–4)
├── README.md                       # 项目说明
├── LICENSE                         # MIT 协议
├── .gitignore
├── references/
│   └── pitfall-cookbook.md         # bmesh 修复配方与 Blender 4.5+/5.x 避坑手册
└── scripts/
    ├── diagnose_mesh.py            # 只读拓扑与浮空件诊断脚本
    ├── stl_harden.py               # 凹/凸 N-gon 安全三角化与 float32 STL 加固模块
    └── verify_and_compare.py       # 4 门禁自动质检与多视角/微距渲染脚本
```

## License

[MIT](./LICENSE)
