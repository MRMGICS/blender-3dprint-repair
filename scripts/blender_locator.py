"""Cross-platform Blender 4.5+/5.x executable locator with MANIFOLD solver check.

Importable as a module:
    from blender_locator import find_blender

Or runnable standalone:
    python blender_locator.py [--min-version 4.5] [--check-manifold]
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _version_tuple(version_str):
    m = re.search(r"Blender\s+(\d+)\.(\d+)(?:\.(\d+))?", version_str or "")
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def _path_version_hint(path_str):
    m = re.search(r"Blender[\s_\-]*(\d+)\.(\d+)(?:\.(\d+))?", path_str, re.IGNORECASE)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))
    return (0, 0, 0)


def _extract_lnk_blender_paths(lnk_path):
    """Extract blender(.exe) paths from a Windows .lnk binary without COM/PowerShell."""
    found = []
    try:
        data = Path(lnk_path).read_bytes()
    except OSError:
        return found
    pat_ascii = re.compile(rb"[A-Za-z]:\\[^\x00<>|\"?*]{1,220}blender(?:-launcher)?\.exe", re.IGNORECASE)
    for m in pat_ascii.finditer(data):
        try:
            p = m.group(0).decode("ascii", errors="ignore")
            found.append(p)
        except Exception:
            pass
    try:
        text_u16 = data.decode("utf-16-le", errors="ignore")
        for m in re.finditer(r"[A-Za-z]:\\[^\x00<>|\"?*]{1,220}blender(?:-launcher)?\.exe", text_u16, re.IGNORECASE):
            found.append(m.group(0))
    except Exception:
        pass
    resolved = []
    for raw in found:
        p = Path(raw)
        if p.name.lower() == "blender-launcher.exe":
            sib = p.with_name("blender.exe")
            if sib.is_file():
                resolved.append(str(sib))
        elif p.is_file():
            resolved.append(str(p))
    return resolved


def _windows_candidates():
    cands = []
    # Common installation folders across drives
    local_app = os.environ.get("LOCALAPPDATA", "")
    patterns = [
        r"C:\Program Files\Blender Foundation\Blender*\blender.exe",
        r"C:\Program Files\Blender*\blender.exe",
        r"D:\Software\Blender*\blender.exe",
        r"D:\Software\Blender Foundation\Blender*\blender.exe",
        r"D:\Program Files\Blender*\blender.exe",
        r"D:\Program Files\Blender Foundation\Blender*\blender.exe",
        r"D:\Blender*\blender.exe",
        r"E:\Software\Blender*\blender.exe",
        r"E:\Blender*\blender.exe",
    ]
    if local_app:
        patterns.append(os.path.join(local_app, "Programs", "Blender*", "blender.exe"))
        patterns.append(os.path.join(local_app, "Programs", "Blender Foundation", "Blender*", "blender.exe"))
    for pat in patterns:
        cands.extend(glob.glob(pat))

    # Windows registry lookup
    try:
        import winreg

        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            for sub in (
                r"SOFTWARE\BlenderFoundation",
                r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
                r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall",
            ):
                try:
                    with winreg.OpenKey(hive, sub) as k:
                        n_sub, _, _ = winreg.QueryInfoKey(k)
                        for i in range(n_sub):
                            try:
                                sk_name = winreg.EnumKey(k, i)
                                with winreg.OpenKey(k, sk_name) as sk:
                                    for val_name in ("InstallLocation", "DisplayIcon"):
                                        try:
                                            val, _ = winreg.QueryValueEx(sk, val_name)
                                            if not isinstance(val, str) or "blender" not in val.lower():
                                                continue
                                            cleaned = val.strip().strip('"').split(",")[0]
                                            p = Path(cleaned)
                                            if p.is_dir():
                                                exe = p / "blender.exe"
                                                if exe.is_file():
                                                    cands.append(str(exe))
                                            elif p.name.lower() == "blender-launcher.exe":
                                                exe = p.with_name("blender.exe")
                                                if exe.is_file():
                                                    cands.append(str(exe))
                                            elif p.name.lower() == "blender.exe" and p.is_file():
                                                cands.append(str(p))
                                        except OSError:
                                            pass
                            except OSError:
                                pass
                except OSError:
                    pass
    except ImportError:
        pass

    # Desktop & Start Menu .lnk shortcuts
    shortcut_dirs = [
        Path.home() / "Desktop",
        Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / "Desktop",
        Path(os.environ.get("APPDATA", "")) / r"Microsoft\Windows\Start Menu\Programs",
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / r"Microsoft\Windows\Start Menu\Programs",
    ]
    for sdir in shortcut_dirs:
        if not sdir.is_dir():
            continue
        for lnk in sdir.rglob("*Blender*.lnk"):
            cands.extend(_extract_lnk_blender_paths(lnk))
    return cands


def _probe_blender(exe_path, check_manifold=False):
    try:
        r = subprocess.run(
            [exe_path, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if r.returncode != 0:
            return None
        ver = _version_tuple(r.stdout + "\n" + r.stderr)
        if check_manifold:
            r2 = subprocess.run(
                [
                    exe_path,
                    "--background",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python-expr",
                    "import bpy; s=[i.identifier for i in bpy.types.BooleanModifier.bl_rna.properties['solver'].enum_items]; assert 'MANIFOLD' in s",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if r2.returncode != 0:
                return None
        return ver
    except Exception:
        return None


def find_blender(explicit_path=None, min_version=(4, 5, 0), check_manifold=False):
    """Return (executable_path, version_tuple) for the newest compatible Blender installation."""
    raw = []
    if explicit_path:
        raw.append(explicit_path)
    for env_key in ("BLENDER_EXE", "BLENDER_PATH"):
        ev = os.environ.get(env_key)
        if ev:
            raw.append(ev)
    which_b = shutil.which("blender")
    if which_b:
        raw.append(which_b)

    if sys.platform.startswith("win"):
        raw.extend(_windows_candidates())
    elif sys.platform == "darwin":
        raw.extend(glob.glob("/Applications/Blender*.app/Contents/MacOS/Blender"))
        raw.extend(glob.glob(str(Path.home() / "Applications/Blender*.app/Contents/MacOS/Blender")))
    else:
        for p in ("/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender"):
            if os.path.isfile(p):
                raw.append(p)

    # Deduplicate while preserving priority, then sort non-explicit candidates by version hint descending
    seen = set()
    ordered = []
    for idx, item in enumerate(raw):
        if not item:
            continue
        p = Path(item)
        if p.is_dir():
            p = p / ("blender.exe" if sys.platform.startswith("win") else "blender")
        if p.name.lower() == "blender-launcher.exe":
            p = p.with_name("blender.exe")
        if not p.is_file():
            continue
        norm = str(p.resolve())
        key = norm.lower() if sys.platform.startswith("win") else norm
        if key in seen:
            continue
        seen.add(key)
        ordered.append((idx == 0 and bool(explicit_path), _path_version_hint(norm), norm))

    ordered.sort(key=lambda t: (t[0], t[1]), reverse=True)

    for _, _, exe in ordered:
        ver = _probe_blender(exe, check_manifold=check_manifold)
        if ver is not None and ver >= min_version:
            return exe, ver

    raise FileNotFoundError(
        f"No Blender >= {'.'.join(map(str, min_version))} executable found. "
        "Install Blender 4.5+/5.x or set BLENDER_EXE / pass --blender explicitly."
    )


def _main():
    p = argparse.ArgumentParser(description="Locate Blender 4.5+/5.x executable.")
    p.add_argument("--blender", default=None, help="Optional explicit blender executable path.")
    p.add_argument("--min-version", default="4.5", help="Minimum version (default: 4.5).")
    p.add_argument("--check-manifold", action="store_true", help="Verify MANIFOLD Boolean solver support.")
    args = p.parse_args()
    parts = [int(x) for x in args.min_version.split(".")]
    while len(parts) < 3:
        parts.append(0)
    exe, ver = find_blender(args.blender, min_version=tuple(parts[:3]), check_manifold=args.check_manifold)
    print(exe)
    sys.stderr.write(f"Found Blender {ver[0]}.{ver[1]}.{ver[2]}: {exe}\n")


if __name__ == "__main__":
    _main()
