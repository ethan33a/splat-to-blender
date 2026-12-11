#!/usr/bin/env bash
# One-command environment bootstrap for `splat-to-blender`.
# Creates a local `.venv` with required Python packages and runs `doctor.py`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKILL_DIR="$REPO_ROOT/skills/splat-to-blender"
VENV_DIR="$REPO_ROOT/.venv"

echo "[setup] Repo root: $REPO_ROOT"

if command -v uv >/dev/null 2>&1; then
  echo "[setup] Creating .venv with uv..."
  uv venv "$VENV_DIR" --python 3.12 || uv venv "$VENV_DIR"
  uv pip install --python "$VENV_DIR/bin/python" -r "$SKILL_DIR/requirements.txt"
else
  PY_BIN="$(command -v python3 || true)"
  if [[ -z "$PY_BIN" ]]; then
    echo "[setup] ERROR: python3 (3.11+) is required." >&2
    exit 1
  fi
  echo "[setup] Creating .venv with $PY_BIN..."
  "$PY_BIN" -m venv "$VENV_DIR"
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/python" -m pip install -r "$SKILL_DIR/requirements.txt"
fi

echo ""
echo "[setup] Running preflight doctor check..."
"$VENV_DIR/bin/python" "$SKILL_DIR/scripts/doctor.py" || {
  echo ""
  echo "[setup] Python environment is ready at: $VENV_DIR/bin/python"
  echo "[setup] Install any remaining external binaries shown above (ffmpeg, brush-cli, Blender 5.2+),"
  echo "[setup] then re-run: $VENV_DIR/bin/python $SKILL_DIR/scripts/doctor.py"
  exit 0
}
