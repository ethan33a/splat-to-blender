# `splat-to-blender` — 视频与 3D 高斯泼溅转可编辑 Blender 场景（Agent Skill）

<p align="center">
  <a href="./README.md">English</a> | <strong>中文文档</strong>
</p>

> **专为 AI 编程智能体（Antigravity · Claude Code · Codex · Cursor · OpenCode）打造。**  
> 只需给你的 Agent 一段手机实拍 `.mp4` 或多视角照片，它就能自动跑通 **3D 高斯泼溅（`pycolmap` + `Brush`）**、对照高清原帧解剖细节、调用**参数化高频家具模板库**与程序化 PBR（**零投影重影**）构建 **100% 独立可编辑的 Blender 5.2+ Cycles/AgX 场景**，并通过 **5 道确定性严格门禁**验收交付。

![4 个同运镜左右对比展示总览](./assets/demos/all_4_demos_overview.jpg)

---

## 4 个同运镜左右对比展示 Demo

> **左侧**：真实原视频 / 实拍照片 &nbsp;|&nbsp; **右侧**：100% 独立可编辑 Blender 5.2 模型（完全同步原机位运镜）  
> 点击下方任意海报查看完整左右对比 MP4（H.264 `yuv420p`，单条 2–5 MB）。

| Demo 1 — Mip-NeRF 360 `room`（大客厅标杆） | Demo 2 — Mip-NeRF 360 `counter`（精细台面） |
| :---: | :---: |
| [![Demo 1 海报](./assets/demos/demo_01_mipnerf360_room_poster.jpg)](./assets/demos/demo_01_mipnerf360_room.mp4) | [![Demo 2 海报](./assets/demos/demo_02_mipnerf360_counter_poster.jpg)](./assets/demos/demo_02_mipnerf360_counter.mp4) |
| **参数化 S 形弧线三角钢琴**（7 组八度黑白键+踏板支架）、**真 2 腿 C 形悬臂茶几**（沙发侧零干涉）、开放书架与松木地板 · `293 网格` · **`0` 跨家具干涉 · `0` 物理违规** · [观看 MP4 (4.0 MB)](./assets/demos/demo_01_mipnerf360_room.mp4) | **双源互补去反光伪影**：64 段平滑 `EdgeSplit` 中空不锈钢碗与干净台面硬表面 · `40 网格` · **`98.7%` 3DGS 覆盖 · `0` 干涉 · `0` 物理违规** · [观看 MP4 (3.8 MB)](./assets/demos/demo_02_mipnerf360_counter.mp4) |

| Demo 3 — 手机竖屏实拍 Loft 公寓（单条 MP4 走拍） | Demo 4 — 手机实拍三室两厅+玄关（多房间走拍） |
| :---: | :---: |
| [![Demo 3 海报](./assets/demos/demo_03_loft_studio_mp4_poster.jpg)](./assets/demos/demo_03_loft_studio_mp4.mp4) | [![Demo 4 海报](./assets/demos/demo_04_compact_2br_mp4_poster.jpg)](./assets/demos/demo_04_compact_2br_mp4.mp4) |
| **无缝一体开槽下沉水槽**、精准双联 86 插座、**滚筒洗衣机模板**、齐墙内嵌背光展示柜、橡木地板与千鸟格纹理 · `156 网格` · **`0` 凸出穿墙 · `0` 干涉 · `0` 物理违规** · [观看 MP4 (5.0 MB)](./assets/demos/demo_03_loft_studio_mp4.mp4) | **单条实拍还原三室+玄关走廊**：主卧真实东墙床头与南墙深窗台、薄荷绿地铁砖浴室（**落地裙边马桶模板**、磨砂玻璃门、7 折浴帘、弯管花洒）、厨房洞洞板与洗衣机 · `166 网格` · **`0` 干涉 · `0` 物理违规** · [观看 MP4 (2.0 MB)](./assets/demos/demo_04_compact_2br_mp4.mp4) |

---

## 30 秒让你的 Agent 用起来

本仓库遵循开放 **Agent Skills 规范**（`skills/splat-to-blender/SKILL.md`），内置各大 Agent 平台原生配置：

### 方式 A — 通用 Skills CLI（Antigravity / Claude Code / Codex / Cursor / OpenCode）
```bash
npx skills add ethan33a/splat-to-blender
```

### 方式 B — Claude Code 原生插件市场
```text
/plugin marketplace add ethan33a/splat-to-blender
/plugin install splat-to-blender
```

### 方式 C — 克隆后一键配置环境 + 安装 Skill
```bash
git clone https://github.com/ethan33a/splat-to-blender.git
cd splat-to-blender

# 1. 一键创建本地 .venv 安装 pycolmap 等依赖并跑环境自检
./scripts/setup.sh

# 2. 一键将 Skill 安装到你的 Agent（支持 claude | codex | antigravity | cursor | all）
./scripts/install_skill.sh --agent all
```

### 外部运行依赖
- **Blender 5.2+ LTS**（加入 `PATH`，或 macOS `/Applications/Blender.app`，或设置环境变量 `BLENDER_BIN`）
- **`ffmpeg` 与 `ffprobe`**（加入 `PATH`）
- **Python 3.11+**（运行 `./scripts/setup.sh` 自动安装 `pycolmap`、`numpy`、`scipy`、`Pillow`、`matplotlib`）
- **[`ArthurBrussee/brush`](https://github.com/ArthurBrussee/brush)**（`brush-cli`，Apache-2.0，跨平台 Metal / Vulkan / CUDA 3DGS 训练器）：
  ```bash
  git clone https://github.com/ArthurBrussee/brush.git && cd brush
  cargo build --release -p brush-cli
  # 将 target/release/brush-cli 放入 PATH（或 ~/.cargo/bin），或 export BRUSH_BIN=/path/to/brush-cli
  ```

运行机器可读的环境自检（Agent 友好 JSON）：
```bash
.venv/bin/python skills/splat-to-blender/scripts/doctor.py --json
```

---

## 给 Agent 的直接指令模板

装好 Skill 后，直接把下面这句话发给你的 Agent：

> 请使用 `splat-to-blender` skill，把 `./my_room_tour.mp4` 重建为可编辑的 Blender 5.2 场景并输出到 `./output/my_room`。先运行 `doctor.py --json` 自检环境，使用 `furniture_templates.py` 与 `scene_helpers.py` 模块化编写 `parts/*.py`（默认零投影重影），并且必须全部通过 5 道严格 QA 门禁（`coverage_audit`、`bvh_audit --mode cross-assembly`、`physics_audit`、`edge_compare`、`timeline_audit`）后才算完成。

---

## 核心特性一览

1. **双源互补（3DGS 几何标尺 + 高清原帧细节真值）**：用 `pycolmap` + RANSAC 地板自动调平 + `Brush` 3DGS 量尺寸、查漏件、抓凸出；用无畸变原帧解剖家具结构并做 1-px 边缘对齐；最终交付 100% 独立可编辑的 Blender 网格（支持随时隐藏/移动家具、换材质、改打光）。
2. **参数化高频家具模板库（`furniture_templates.py`）**：内置三角钢琴、2 腿 C 形悬臂茶几、滚筒洗衣机、多座圆角沙发、落地裙边一体马桶、斜吸油烟机，按实测包围盒与朝向一键实例化，彻底告别“方块拼钢琴/四腿茶几撞沙发”。
3. **5 道严格自动化门禁**：
   - **Gate 1（双向 3DGS 覆盖与凸出审计）**：`coverage_audit.py --strict`
   - **Gate 2（全场景跨家具干涉检测）**：`bvh_audit.py --mode cross-assembly --strict`（连同集合内不同家具之间的穿模也一并拦截）
   - **Gate 3（物理重力接地与静力稳定）**：`physics_audit.py --strict`（拦截悬空、重心悬挑倾覆）
   - **Gate 4（4 象限 + 单物体 ROI 1-px 边缘对齐）**：`render_matched_view.py` + `edge_compare.py`
   - **Gate 5（全时序首尾与断链边界帧视觉对照）**：`timeline_audit.py`

## 开源协议
本项目基于 [MIT License](./LICENSE) 开源。
