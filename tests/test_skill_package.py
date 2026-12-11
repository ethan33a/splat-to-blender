"""Portable smoke & integration tests for the public `splat-to-blender` GitHub repository."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = REPO_ROOT / "skills" / "splat-to-blender"
SCRIPTS_DIR = SKILL_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))


def test_skill_frontmatter_and_layout() -> None:
    skill_md = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    assert skill_md.startswith("---\n")
    fm = skill_md.split("---", 2)[1]
    assert re.search(r"^name:\s*splat-to-blender\s*$", fm, re.MULTILINE)
    assert re.search(r"^description:", fm, re.MULTILINE)
    assert re.search(r"^license:\s*MIT\s*$", fm, re.MULTILINE)

    required_scripts = [
        "doctor.py",
        "run_splat_pipeline.py",
        "ply_tomography.py",
        "query_views.py",
        "scene_helpers.py",
        "material_and_fixture_helpers.py",
        "furniture_templates.py",
        "assemble_scene.py",
        "bvh_audit.py",
        "physics_audit.py",
        "coverage_audit.py",
        "render_matched_view.py",
        "edge_compare.py",
        "timeline_audit.py",
    ]
    for name in required_scripts:
        assert (SCRIPTS_DIR / name).is_file(), f"Missing script: {name}"


def test_zero_private_paths_in_repo() -> None:
    forbidden = re.compile(
        r"/Volumes/[^/\s]+|/Users/[a-zA-Z0-9._-]+/|/home/[a-zA-Z0-9._-]+/|[A-Za-z]:\\Users\\"
    )
    text_exts = {".py", ".md", ".json", ".sh", ".yml", ".yaml", ".toml", ".txt", ".mdc"}
    hits = []
    for p in REPO_ROOT.rglob("*"):
        if ".git" in p.parts or ".venv" in p.parts or "__pycache__" in p.parts:
            continue
        if p.is_file() and p.suffix in text_exts:
            if p.name == "test_skill_package.py":
                continue
            content = p.read_text(encoding="utf-8", errors="ignore")
            if forbidden.search(content):
                hits.append(str(p.relative_to(REPO_ROOT)))
    assert hits == [], f"Private paths detected in public repo: {hits}"


def test_claude_plugin_and_agent_manifests_valid() -> None:
    mp = json.loads((REPO_ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    pl = json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert mp["plugins"][0]["name"] == "splat-to-blender"
    assert "./skills/splat-to-blender" in pl["skills"]
    assert (REPO_ROOT / "AGENTS.md").is_file()
    assert (REPO_ROOT / "CLAUDE.md").is_file()
    assert (REPO_ROOT / ".cursor" / "rules" / "splat-to-blender.mdc").is_file()


def test_doctor_json_schema() -> None:
    import doctor

    rep = doctor.run_doctor()
    assert isinstance(rep["all_ok"], bool)
    assert isinstance(rep["checks"], dict)
    assert isinstance(rep["next_actions"], list)
    for key in ("ffmpeg", "ffprobe", "python_packages", "brush", "blender"):
        assert key in rep["checks"]


def test_timeline_audit_selects_endpoints_and_gaps() -> None:
    from timeline_audit import select_timeline_indices

    frames = [{"file_path": f"images/frame_{n:04d}.jpg"} for n in (list(range(1, 20)) + list(range(30, 45)))]
    idxs = select_timeline_indices(frames, num_frames=8)
    assert idxs[0] == 0
    assert idxs[-1] == len(frames) - 1
    assert 18 in idxs or 19 in idxs


def test_blender_templates_and_cross_assembly_bvh(tmp_path: Path) -> None:
    import doctor

    blender = doctor.find_blender(os.environ.get("BLENDER_BIN"))
    if not blender:
        pytest.skip("Blender not installed in this environment")

    blend_path = tmp_path / "verify_v19.blend"
    build_py = tmp_path / "build.py"
    out_json = tmp_path / "bvh.json"
    build_py.write_text(
        f"""
import sys, bpy
sys.path.insert(0, {str(SCRIPTS_DIR)!r})
import scene_helpers as sh
import furniture_templates as ft

bpy.ops.wm.read_factory_settings(use_empty=True)
col = sh.get_or_create_collection("02_Seating")
ft.make_baby_grand_piano("Piano", (-5.0, 0.0, 0.0), col=col)
ft.make_c_side_table("SideTable", (5.0, 0.0, 0.0), leg_side="-X", col=col)
ft.make_front_load_washer("Washer", (9.0, 0.0, 0.0), col=col)
ft.make_modern_toilet("Toilet", (13.0, 0.0, 0.0), col=col)
ft.make_multi_seat_sofa("Sofa", (0.0, 0.0, 0.0), width=3.0, depth=1.5, height=1.4, col=col)
# Intentional intra-collection interference to verify cross-assembly gate catches it
sh.make_beveled_panel("BadTable_Leg", (0.0, -0.5, 0.4), (0.3, 0.8, 0.8), col=col)
bpy.ops.wm.save_as_mainfile(filepath={str(blend_path)!r})
""",
        encoding="utf-8",
    )
    p1 = subprocess.run([blender, "--background", "--python-exit-code", "1", "--python", str(build_py)], capture_output=True, text=True, timeout=60)
    assert p1.returncode == 0, p1.stderr[-500:]

    p2 = subprocess.run(
        [
            blender, "--background", str(blend_path), "--python-exit-code", "1",
            "--python", str(SCRIPTS_DIR / "bvh_audit.py"), "--",
            "--mode", "cross-assembly", "--min-overlap", "2", "--strict",
            "--out-json", str(out_json),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p2.returncode == 1
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["overlap_pairs"] >= 1
    assert any(o["scope"] == "intra-col" and "BadTable_Leg" in (o["a"], o["b"]) for o in rep["overlaps"])
