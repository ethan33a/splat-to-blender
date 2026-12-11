# CLAUDE.md

See [AGENTS.md](./AGENTS.md) and the full Agent Skill specification in [`skills/splat-to-blender/SKILL.md`](./skills/splat-to-blender/SKILL.md).

## Quick Bootstrap for Claude Code
1. Check dependencies first:
   ```bash
   python3 skills/splat-to-blender/scripts/doctor.py --json
   ```
2. If Python dependencies are not yet installed, run `./scripts/setup.sh`.
3. Follow the 5-Gate Strict QA workflow in `skills/splat-to-blender/SKILL.md` for every video/photo-to-Blender reconstruction task, writing all generated scene assets to a user-specified external directory (outside this repository).
