# RevoBench (Open-Source Subset)

> **Note / 说明**: This repository (`DavidLXu/RevoBench`) is currently an **open-source subset** of **[`BrainCoTech/RevoBench`](https://github.com/BrainCoTech/RevoBench)**, showcasing the **4-RevoTron Bimanual Mahjong Visuotactile Studio**, **Blind Tactile Mahjong Read ("盲摸紅中")**, **Blender Cycles studio rendering pipeline**, and the earlier **4-RevoTron Mahjong Shuffling** demo.  
> 本仓库目前仅作为 [`BrainCoTech/RevoBench`](https://github.com/BrainCoTech/RevoBench) 的一个**开源子集**，集中收录四机 RevoTron 双臂麻将理牌、官方 60 Hz 多指视触觉（RGB / 深度图 / HydroShear 力场）提取与自适应悬浮 HUD、盲摸雕刻「紅中」特写以及 Blender Cycles 影棚渲染与剪辑脚本。

---

## Featured Demo Videos

- **36 s Director's Cut (1280×720 @ 24 fps, H.264 + AAC)** — 4-RevoTron bimanual mahjong draw & escort + 6 s blind tactile "中" read & 114° reveal climax + progressive rack-focus `RevoBench` cinema outro:
  - [`media/RevoTron_Mahjong_Tactile_DirectorCut_36s.mp4`](media/RevoTron_Mahjong_Tactile_DirectorCut_36s.mp4)
- **30 s Bimanual Mahjong Visuotactile Studio Film (1280×720 @ 24 fps)**:
  - [`media/RevoTron_Mahjong_Tactile_Studio_30s.mp4`](media/RevoTron_Mahjong_Tactile_Studio_30s.mp4)
- **6 s Blind Tactile Mahjong Read ("盲摸紅中" + 114° Reveal, 1280×720 @ 24 fps)**:
  - [`media/RevoTron_Blind_Tactile_Read_Zhong_HUD_6s.mp4`](media/RevoTron_Blind_Tactile_Read_Zhong_HUD_6s.mp4)

## Keyframe Previews

| 1-Column Slide-In (Orbit Contact) | 2-Column Opposing Pinch (`R-INDEX + R-THUMB`) | 3-Column Simultaneous Grasp (`R-INDEX + R-MIDDLE + R-THUMB`) |
| :---: | :---: | :---: |
| ![1-Column Orbit](media/keyframes_tactile/01_1col_orbit_index.jpg) | ![2-Column Pinch](media/keyframes_tactile/02_2col_east_index_thumb.jpg) | ![3-Column Grasp](media/keyframes_tactile/03_3col_line_index_middle_thumb.jpg) |

| Blind Tactile Read of Carved "中" (`R-INDEX + L-THUMB + L-INDEX`) | 114° Reveal Hold (`L-THUMB + L-INDEX`) | Rack-Focus `RevoBench` Outro |
| :---: | :---: | :---: |
| ![Blind Read Zhong](media/keyframes_tactile/04_3col_blind_read_zhong.jpg) | ![Reveal Zhong](media/keyframes_tactile/05_2col_blind_read_reveal.jpg) | ![Cinema Outro](media/keyframes_tactile/06_cinema_outro_revobench.jpg) |

---

## Technical Highlights

1. **100% Real Official Visuotactile Sensing (Zero Synthetic Signals)**:
   - Evaluated directly with RevoBench's unmodified `NestedTactileSensor + optical_geometry` (`ClosedMeshDepth`, `RevoTacExRgbAdapter` GPU-Taxim RGB, and continuous 60 Hz `RevoCurvedHydroShearAdapter` 100-marker force field).
   - Includes exact opposing thumb (`+X` exposed silicone pad) calibration alignment during extraction so both thumb and opposing index/middle fingertips produce synchronized real optical depth and radial HydroShear vectors across all 5 filmed grasp events (Events 0, 1, 6, 11, 15).
2. **Blind Tactile Mahjong Read ("盲摸紅中")**:
   - Procedural **watertight 3D recessed-carved crimson "中" tile mesh** (`39,522` vertices, `79,040` triangles, `0.75 mm` recessed stroke depth + `0.45 mm` beveled walls).
   - Bimanual collision-free tripod hold (`left_thumb`, `left_index`, `left_middle`, verified `>= +2.97 mm` inter-finger clearance) while `right_index_DIP_Link` blindly strokes the hidden underside, developing the carved "中" profile at `240×320` optical resolution (`peak_depth = 1.447 mm`, `26,444` active pixels, `1.817 mm` HydroShear displacement) before a 114° reveal flip.
3. **Adaptive Sliding 0–3 Column Visuotactile HUD & Cinema Post**:
   - Automatically hides when no fingertip has active readings (full unobstructed cinema) and glides smoothly in from the right edge whenever 1, 2, or 3 fingers make physical contact, dynamically expanding/contracting between 1, 2, and 3 columns with anti-flicker hysteresis.
   - Velocity-gated soft silicone-on-porcelain foley (zero constant servo hum, zero `> 1.2 kHz` hiss) and progressive rack-focus bokeh `RevoBench` title outro.
4. **Blender Cycles Studio Pipeline**:
   - Full procedural Blender Cycles rendering scripts for both the 30 s four-robot studio film and the 6 s macro blind-read hero shot (Metal/CUDA GPU, AgX tone mapping, studio softboxes, felt micro-fiber bump, walnut rails, and carved ceramic tile shaders).

---

## Repository Structure

```text
.
├── README.md
├── mahjong_tactile_studio/
│   ├── simulation/
│   │   ├── demo_mahjong_draw.py               # 4-RevoTron bimanual draw & left-hand escort simulation
│   │   ├── extract_tactile_replay.py          # Official 60 Hz NestedTactileSensor + optical_geometry extractor
│   │   ├── build_engraved_zhong_tile.py       # Watertight 3D recessed-carved crimson '中' mesh builder
│   │   ├── generate_blind_read_shot.py        # Bimanual IK + 240x320 ClosedMeshDepth / Taxim RGB / HydroShear
│   │   └── extract_blind_read_left_tactile.py # Left-hand holding multi-finger tactile extractor (6s shot)
│   ├── blender/
│   │   ├── studio.py                          # Blender Cycles studio scene, materials, lighting & cameras (30s)
│   │   ├── timeline.py                        # 30s multi-shot camera edit timeline
│   │   ├── blender_run.py                     # Headless Cycles batch renderer
│   │   ├── edit.py / edit_run.py              # Synchronized contact-foley ffmpeg assembly
│   │   ├── save_scene.py / finish_project.py  # Packed .blend scene & audio strip scripts
│   │   ├── render_pass.py / packed_render.py  # Multi-pass & packed render helpers
│   │   ├── add_title_edit.py                  # Early title overlay helper
│   │   └── render_blind_read_blender.py       # Blender Cycles macro renderer for 6s carved '中' blind-read shot
│   ├── hud_and_post/
│   │   ├── render_tactile_hud.py              # Adaptive sliding 0-3 column HUD compositor (30s film)
│   │   ├── composite_blind_read_hud.py        # Adaptive 2-3 column bimanual HUD + foley + 36s Director's Cut
│   │   └── render_cinema_outro.py             # Progressive rack-focus bokeh + centered large 'RevoBench' outro
│   └── manifests/
│       ├── tactile_manifest.json              # 5-event 60 Hz official visuotactile summary
│       └── blind_read_manifest.json           # 6s blind-read IK & optical readout metrics
├── media/
│   ├── RevoTron_Mahjong_Tactile_DirectorCut_36s.mp4
│   ├── RevoTron_Mahjong_Tactile_Studio_30s.mp4
│   ├── RevoTron_Blind_Tactile_Read_Zhong_HUD_6s.mp4
│   ├── keyframes_tactile/
│   ├── revotron_mahjong_demo.mp4              # Earlier 28s 4-RevoTron mahjong shuffling demo
│   ├── overview_only.mp4                      # Earlier 18s shuffling overview
│   └── keyframes/                             # Shuffling keyframes
├── demo_mahjong_shuffle.py                    # Earlier 4-RevoTron mahjong shuffling demo script
└── manifest.json                              # Shuffling run metrics
```

---

## Earlier Demo: 4-RevoTron Mahjong Shuffling

Also preserved in this repository is the earlier **144-tile 4-RevoTron physical mahjong shuffling demo** (`demo_mahjong_shuffle.py`, `manifest.json`):

- Full HD Demo (28 s, 1280×720 @ 30 fps): [`media/revotron_mahjong_demo.mp4`](media/revotron_mahjong_demo.mp4)
- Overview Only (18 s, 1280×720 @ 30 fps): [`media/overview_only.mp4`](media/overview_only.mp4)

| Overview (t = 12 s) | Multi-Hand Contact Close-Up | Two-Hand Macro Contact |
| :---: | :---: | :---: |
| ![Overview](media/keyframes/step0720_overview.jpg) | ![Contact Close-Up](media/keyframes/step0720_close1.jpg) | ![Two-Hand Macro](media/keyframes/step0720_close2.jpg) |

---

## Requirements

The simulation and official tactile extraction scripts (`mahjong_tactile_studio/simulation/*` and `demo_mahjong_shuffle.py`) run inside a configured [`BrainCoTech/RevoBench`](https://github.com/BrainCoTech/RevoBench) Isaac Sim 5.1 / Isaac Lab environment with RevoTron MT assets. The Blender Cycles studio scripts (`mahjong_tactile_studio/blender/*`) require Blender 4.x/5.x (Metal/CUDA GPU), and the HUD/outro scripts (`mahjong_tactile_studio/hud_and_post/*`) require Python 3 with `numpy`, `scipy`, `Pillow`, `matplotlib`, and `ffmpeg`.

---

## License

This repository is licensed under the [Apache License 2.0](LICENSE).
