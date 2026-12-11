#!/usr/bin/env python3
"""Environment preflight checker for the `splat-to-blender` skill package.

Verifies availability of ffmpeg, ffprobe, pycolmap, numpy/scipy/PIL/matplotlib,
Brush headless CLI (`brush` / `brush-cli`), and Blender 5.2+.
Supports env overrides: SPLAT_SFM_PYTHON, BRUSH_BIN, BLENDER_BIN.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def find_blender(override: Optional[str] = None) -> Optional[str]:
    for cand in [override, os.environ.get("BLENDER_BIN"), shutil.which("blender")]:
        if cand and Path(cand).is_file():
            return str(Path(cand).resolve())
    sys_name = platform.system()
    if sys_name == "Darwin":
        mac = Path("/Applications/Blender.app/Contents/MacOS/Blender")
        if mac.is_file():
            return str(mac)
    elif sys_name == "Linux":
        for cand in ("/snap/bin/blender", "/usr/local/bin/blender"):
            if Path(cand).is_file():
                return cand
    elif sys_name == "Windows":
        base = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Blender Foundation"
        if base.is_dir():
            for exe in sorted(base.glob("Blender */blender.exe"), reverse=True):
                if exe.is_file():
                    return str(exe)
    return None


def find_brush(override: Optional[str] = None) -> Optional[str]:
    for cand in [override, os.environ.get("BRUSH_BIN")]:
        if cand and Path(cand).is_file():
            return str(Path(cand).resolve())
    for name in ("brush", "brush-cli"):
        found = shutil.which(name)
        if found:
            return str(Path(found).resolve())
    cargo_bin = Path.home() / ".cargo" / "bin"
    for name in ("brush", "brush-cli", "brush.exe", "brush-cli.exe"):
        cand = cargo_bin / name
        if cand.is_file():
            return str(cand.resolve())
    return None


def find_sfm_python(override: Optional[str] = None) -> str:
    # NEVER call .resolve() on Python venv binaries: uv/venv symlinks depend on
    # their symlink location to locate pyvenv.cfg and venv site-packages.
    skill_dir = Path(__file__).resolve().parent.parent
    auto_venvs = [
        skill_dir / ".venv" / "bin" / "python",
        skill_dir.parent.parent / ".venv" / "bin" / "python",
        Path.cwd() / ".venv" / "bin" / "python",
        skill_dir / ".venv" / "Scripts" / "python.exe",
        skill_dir.parent.parent / ".venv" / "Scripts" / "python.exe",
        Path.cwd() / ".venv" / "Scripts" / "python.exe",
    ]
    for cand in [override, os.environ.get("SPLAT_SFM_PYTHON"), *[str(p) for p in auto_venvs]]:
        if cand:
            expanded = os.path.abspath(os.path.expanduser(cand))
            if os.path.isfile(expanded):
                return expanded
    return os.path.abspath(sys.executable)


def _probe_version(cmd: list[str]) -> tuple[bool, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        out = (proc.stdout or proc.stderr).strip().splitlines()
        return proc.returncode == 0, (out[0] if out else "")
    except Exception as exc:
        return False, str(exc)


def run_doctor(
    sfm_python: Optional[str] = None,
    brush_bin: Optional[str] = None,
    blender_bin: Optional[str] = None,
) -> Dict[str, Any]:
    py = find_sfm_python(sfm_python)
    brush = find_brush(brush_bin)
    blender = find_blender(blender_bin)
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")

    checks: Dict[str, Dict[str, Any]] = {}

    if ffmpeg:
        ok, ver = _probe_version([ffmpeg, "-version"])
        checks["ffmpeg"] = {"ok": ok, "path": ffmpeg, "version": ver}
    else:
        checks["ffmpeg"] = {"ok": False, "path": None, "hint": "Install ffmpeg and add to PATH."}

    checks["ffprobe"] = {
        "ok": bool(ffprobe),
        "path": ffprobe,
        "hint": None if ffprobe else "Install ffmpeg/ffprobe.",
    }

    py_probe = subprocess.run(
        [
            py,
            "-c",
            (
                "import json, importlib; mods=['pycolmap','numpy','scipy','PIL','matplotlib']; "
                "res={}; "
                "exec('''for m in mods:\n try:\n  mod=importlib.import_module(m)\n  res[m]=getattr(mod,'__version__','ok')\n except Exception as e:\n  res[m]=f'MISSING: {e}' '''); "
                "print(json.dumps(res))"
            ),
        ],
        capture_output=True,
        text=True,
    )
    if py_probe.returncode == 0:
        pkg_status = json.loads(py_probe.stdout.strip())
        missing = [k for k, v in pkg_status.items() if str(v).startswith("MISSING:")]
        checks["python_packages"] = {
            "ok": len(missing) == 0,
            "python": py,
            "packages": pkg_status,
            "hint": None if not missing else f"Install missing packages: pip install -r requirements.txt ({missing})",
        }
    else:
        checks["python_packages"] = {
            "ok": False,
            "python": py,
            "error": py_probe.stderr.strip(),
            "hint": "Set SPLAT_SFM_PYTHON to a Python 3.11+ venv with requirements.txt installed.",
        }

    if brush:
        ok, ver = _probe_version([brush, "--version"])
        if not ok:
            ok, ver = _probe_version([brush, "--help"])
        checks["brush"] = {"ok": ok, "path": brush, "version": ver}
    else:
        checks["brush"] = {
            "ok": False,
            "path": None,
            "hint": "Build ArthurBrussee/brush (`cargo build --release -p brush-cli`) and set BRUSH_BIN or add to PATH.",
        }

    if blender:
        ok, ver = _probe_version([blender, "--version"])
        checks["blender"] = {"ok": ok, "path": blender, "version": ver}
    else:
        checks["blender"] = {
            "ok": False,
            "path": None,
            "hint": "Install Blender 5.2+ LTS and set BLENDER_BIN or add `blender` to PATH.",
        }

    all_ok = all(item["ok"] for item in checks.values())
    next_actions = [
        f"{name}: {info['hint']}"
        for name, info in checks.items()
        if not info["ok"] and info.get("hint")
    ]
    return {"all_ok": all_ok, "checks": checks, "next_actions": next_actions}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight check for splat-to-blender skill dependencies.")
    parser.add_argument("--sfm-python", default=None)
    parser.add_argument("--brush-bin", default=None)
    parser.add_argument("--blender-bin", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    report = run_doctor(args.sfm_python, args.brush_bin, args.blender_bin)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for name, info in report["checks"].items():
            mark = "OK  " if info["ok"] else "FAIL"
            detail = info.get("version") or info.get("packages") or info.get("path") or info.get("hint")
            print(f"[{mark}] {name}: {detail}")
            if not info["ok"] and info.get("hint"):
                print(f"       -> {info['hint']}")
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
