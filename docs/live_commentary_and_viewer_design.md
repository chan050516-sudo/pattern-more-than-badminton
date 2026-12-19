# 离线编译 + 实时同步解说播放器与确定性策略引擎设计备忘

- **状态**：设计已冻结，排期锁定在 **Phase 3 收官阶段（Tier 1 + Tier 2 核心验收完成后）**
- **定位**：作为 `match_tactical_ir.json`（v3.1.1）的纯只读下游消费者，零改动上游感知/建模架构。

---

## 1. 核心架构原则与防坑红线

1. **离线编译 + 前端零延迟同步渲染（严禁端侧边播边推）**
   - 在本机 RTX 2050 (4GB VRAM) 下，边播 720p/30fps 视频边跑 `TrackNetV3 + YOLOv8-Pose + BiGRU` 必然卡顿。
   - 正确范式：后端离线跑完管线，输出原始 `.mp4` + `segments.json` + `match_tactical_ir.json` + `tactical_patterns.json` + 轻量化 `viz_tracks`；前端播视频时仅做零延迟查表绘制，保证 30/60fps 丝滑播放、任意拖动、0.25x 慢放与单帧步进。
2. **确定性滑动窗口规则引擎（严禁前端实时调 LLM）**
   - 避免秒级延迟与幻觉污染，守住 v3.1“可审计、零幻觉、事实与推断隔离”底线。
   - 策略引擎优先作为纯 Python 模块实现于 **Stage 4**，输出带证据链（关联 `rally_id`、`stroke_index` 范围及底层观测数值）的 `tactical_patterns.json`，前端直接消费。
3. **不确定性一等公民与显式熔断（`Pattern Suppressed`）**
   - 若滑动窗口内混入任意 1 拍 `inference_status == "ABSTAIN"` 或 `audit.requires_human_review == true`，右侧策略流必须**显式降级/灰显**（例如：`Pattern Suppressed: 第 8 拍轨迹缺失，当前战术链条中断`），严禁跳过缺失拍强行拼凑解说词。
4. **两项前端实现避坑细节**
   - **帧同步 API**：使用现代浏览器原生的 **`video.requestVideoFrameCallback`**（直接获取精确 `metadata.mediaTime`）配合 `pts` 二分查表，替代易出现 ±1–2 帧抖动的 `requestAnimationFrame + video.currentTime`。
   - **逐帧轨迹体积控制**：禁止将 34,000+ 帧的完整浮点骨骼/轨迹塞进单个 80–150 MB 大 JSON；导出紧凑整数坐标的 `viz_tracks` 并按回合/镜次分片懒加载（整场压缩后控制在 ~4–6 MB）。

---

## 2. 确定性解说级策略谱系（基于 v3.1.1 Tactical IR）

严格区分“纯几何/动力学即可高置信度推演（Layer A）”与“必须依赖 Phase 2 球种/属性分类器（Layer B）”两层，杜绝拿脆弱启发式冒充球种分类。

### Layer A：仅凭 Phase 1 已落地的 v3.1.1 几何/动力学字段即可稳推（7 类）

| 策略/状态标签 | 核心依赖字段（v3.1.1 IR） | 触发条件与门控 | 解说式呈现示例 |
| :--- | :--- | :--- | :--- |
| **1. 前后场/大范围拉吊撕扯** (`Front-Back Stretch` / `Cross-Court Pull`) | `estimated_interception_zone`, `shot_direction`, `opponent_displacement_m` | 连续 2–3 拍出现 `front_* ↔ back_*` 交替或 `cross_court`，且 `opponent_displacement_m > 3.5m`（`anchor_uncertainty_flag == false`） | “P1 连续 3 拍前后场大范围拉吊，P2 单拍跑动达 4.2m” |
| **2. 节奏骤变与高速平抽快打** (`Tempo Acceleration / Flat Exchange`) | `stroke_to_stroke_interval_sec`, `shuttle_2d_launch_angle_deg`, `contact_height_rel` | 连续 ≥3 拍间隔 `< 0.55s` 且发射角 `∈ [-15°, +20°]` | “双方进入高速平抽快打，节奏提速至 0.43s/拍” |
| **3. 深高球压底线与降速喘息** (`High Clear / Deep Reset`) | `shuttle_exited_top_frame`, `shuttle_2d_launch_angle_deg`, `stroke_to_stroke_interval_sec` | `shuttle_exited_top_frame == true` 或发射角 `> +45°` 且间隔 `> 1.1s` | “深高球出顶框压底线，强行降速争取回位时间” |
| **4. 主动下压态 vs 被动救球态** (`Initiative / Pressure State`) | `contact_height_rel`, `shuttle_2d_launch_angle_deg`, `hitter_speed_at_hit_mps`, `distance_to_geometric_center_m` | 主动：`above_shoulder` + 发射角 `< -18°` + 速度 `< 2.0 m/s`；被动：`below_hip` + 速度 `> 2.5 m/s` + 偏离中心 `> 2.2m` | “主动权倾斜：P1 连续高点下压，P2 被迫低点高速救球（3.4 m/s）” |
| **5. 反手半区定向施压** (`Backhand-Side Pinning`) | `pipeline_metadata.players[opp].handedness`, `estimated_interception_zone` | 连续 ≥2 拍打入对手反手侧（右手选手 `*_left`，左手选手 `*_right`） | “持续锁定 P2 反手底线区域（已连压 2 拍）” |
| **6. 对手重心急停折返** (`Opponent Momentum Reversal`) | `opponent_vel_pre_hit_mps`, `opponent_vel_post_hit_mps`, `anchor_uncertainty_flag` | 前后速度矢量夹角 `> 120°` 且模长均 `> 1.5 m/s`（仅 `anchor_uncertainty_flag == false`） | “对手来球瞬间急停反向折返（重心反转 142°）”（只报物理折返，不夸大为假动作） |
| **7. 回合体能负荷与控场对比** (`Live Rally Load`) | 当前回合累计 `opponent_displacement_m`、拍数、`distance_to_geometric_center_m` | 回合内实时确定性累加 | “第 14 拍长多拍消耗：P1 累计跑动 18.4m vs P2 29.7m” |

### Layer B：需等 Phase 2（Stage 3 因子化球种 + 原生属性 + 可靠性路由）就位后解锁（5 类）

1. **杀上网连贯（`Smash-and-Follow`）**：`smash` → 对手 `lift/net` → 本方前场 `rush/net`。
2. **拉吊突击（`Clear-Drop-Smash Setup`）**：`clear`/`drop` 调动后突施 `smash`。
3. **网前搓勾压制迫起球（`Net Dominance → Forced Lift`）**：连续 `net` 球逼迫对手起高球 `lift`。
4. **头顶绕头强攻 vs 反手被动过渡**：依赖 Stage 3 原生训练的 `is_aroundhead` 与 `is_backhand` 属性头。
5. **可靠性路由实时播报（项目核心差异化）**：高速丢球时实时显示 `Route: POSE_ONLY (Confidence Down-weighted)` 或 `ABSTAIN → Pattern Suppressed`。

---

## 3. 前端 React + Canvas 只读播放器交互设计（5 项进阶体验）

整体布局：**左侧 `<video>` + 透明 `<canvas>` 叠加层**，**右侧三联看板（当前拍状态卡 + 2D 单打俯视雷达 + 解说策略流）**。

1. **精华连播回合时间轴（Rally Timeline Scrubber）**
   - 进度条下方绘制回合色块轨：灰段 = Stage 0 过滤掉的回放/死球；绿/黄/红刻度点 = `ACCEPTED` / `pose_only` / `ABSTAIN & REVIEW`。
   - 提供“**跳过死球与回放**”开关，一键只看有效对抗回合。
2. **可点击回溯的证据链审计抽屉（Audit Inspector）**
   - 点击右侧任意解说策略卡片，自动高亮对应拍次、跳转至起始拍精确 `PTS`，并展开所依赖的底层 `observed` / `analytics` 原始数值与 `action_probs` Top-3 概率条。
3. **2D 单打雷达增强：3 秒移动足迹尾迹 + 双向回合跑动条**
   - 雷达顶部显示双方本回合累计跑动距离对比条（如 `P1 14.2m | P2 24.8m`）；雷达内叠加最近 3 秒球员足迹拖尾与击球方向箭头。
4. **不确定性视觉语言（Uncertainty-First UI）**
   - 羽毛球三态轨迹：亮绿实线（`OBSERVED`）、琥珀虚线（`INTERPOLATED`）、断空红圈（`UNKNOWN`）。
   - 起跳/遮挡帧（`anchor_uncertainty_flag == true`）：2D 雷达锚点外圈扩散为半透明虚线光晕圆。
5. **双模式一键切换（解说视图 vs 审计视图）**
   - **解说视图**：隐藏杂乱骨骼，仅留极简球场线 + 球路残影 + 2D 雷达 + 解说策略流（演示观感极清爽）。
   - **审计视图**：展开骨骼关键点、置信度数值、冲突 flag、`action_probs` 分布与键盘 `← / →` 单帧步进核验。

---

## 4. 排期约束（为何严格置于 Phase 2 之后）

- **Phase 2（当前最高优先级）**：全力攻坚多场 ShuttleSet 扩展、Match-level/LOPO 防泄漏切分、递进式球种/属性分类消融、可靠性路由与 Selective Risk-Coverage 曲线。在此之前不写 React，防止 UI 细节吞噬核心研究精力，同时避免因缺少球种分类与可靠性路由而导致前端展示空心化。
- **Phase 3（收官落地）**：
  1. 在 Stage 4 引擎中同时实现条件战术转移矩阵、客观空间三指标与上述确定性滑动窗口策略模块（产出 `tactical_patterns.json`）；
  2. 导出精简分片 `viz_tracks`；
  3. 仅用 2–3 天套上纯只读 React + Canvas 播放器外壳，实现零返工、端到端可审计的演示收官。
