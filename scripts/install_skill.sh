#!/usr/bin/env bash
# Install the `splat-to-blender` skill into your AI agent's skills directory.
#
# Usage:
#   ./scripts/install_skill.sh --agent claude        # ~/.claude/skills/splat-to-blender
#   ./scripts/install_skill.sh --agent codex         # ~/.agents/skills/splat-to-blender
#   ./scripts/install_skill.sh --agent antigravity   # ~/.gemini/config/skills/splat-to-blender
#   ./scripts/install_skill.sh --agent cursor        # ~/.cursor/skills/splat-to-blender
#   ./scripts/install_skill.sh --agent all           # All of the above
#   ./scripts/install_skill.sh --target /path/to/dir # Custom directory (copies skill folder)
#   ./scripts/install_skill.sh --agent claude --link # Symlink instead of copy
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$REPO_ROOT/skills/splat-to-blender"
AGENT=""
TARGET=""
MODE="copy"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --agent) AGENT="${2:-}"; shift 2 ;;
    --target) TARGET="${2:-}"; shift 2 ;;
    --link) MODE="link"; shift ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

install_one() {
  local dest_parent="$1"
  local dest="$dest_parent/splat-to-blender"
  mkdir -p "$dest_parent"
  rm -rf "$dest"
  if [[ "$MODE" == "link" ]]; then
    ln -s "$SRC" "$dest"
    echo "[install_skill] Linked $dest -> $SRC"
  else
    cp -R "$SRC" "$dest"
    find "$dest" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
    echo "[install_skill] Installed to $dest"
  fi
}

if [[ -n "$TARGET" ]]; then
  install_one "$TARGET"
  exit 0
fi

case "$AGENT" in
  claude)      install_one "$HOME/.claude/skills" ;;
  codex)       install_one "$HOME/.agents/skills" ;;
  antigravity) install_one "$HOME/.gemini/config/skills" ;;
  cursor)      install_one "$HOME/.cursor/skills" ;;
  all)
    install_one "$HOME/.claude/skills"
    install_one "$HOME/.agents/skills"
    install_one "$HOME/.gemini/config/skills"
    install_one "$HOME/.cursor/skills"
    ;;
  *)
    echo "Specify --agent <claude|codex|antigravity|cursor|all> or --target <dir>." >&2
    exit 2
    ;;
esac
