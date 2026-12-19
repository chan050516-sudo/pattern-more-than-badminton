# 项目书（v3.1.1 增量修订版）：BWF 单打单目转播视频战术编译系统
**Badminton Tactical Intelligence: From Monocular Broadcast Video to Auditable Stroke-Level Analytics**

> **v3.1.1 契约增量补丁（完全向后兼容 v3.1）**：在保持五阶段架构与 Tier 1/2/3 范围冻结不变的前提下，为 `match_tactical_ir.json` 补齐 4 组高价值低成本字段——① 选手持久身份、换边与惯用手（`players` / `hitter_player_id`）；② 轻量回合语境（`rally_context`，比分/胜负仅留空位，不引入 OCR 硬依赖）；③ 免费 2D 几何观测与窗口平滑动力学量（`contact_height_rel`、`shuttle_2d_launch_angle_deg`、`shuttle_exited_top_frame` 及 `analytics` 下的 `shot_direction`、速度矢量）；④ `inferred` 完整概率分布（`action_probs`、`prediction_entropy`、`top1_top2_margin`），以支撑 Phase 2 Risk-Coverage 调优与 Phase 3 跨局选手统计。

---

## 1. 项目定位、核心命题与实用价值

### 1.1 核心定位
本项目是一套**面向 BWF 职业单打转播流的单目视频战术编译器（Broadcast-to-Tactical-IR Compiler）**。

> **核心工程与研究命题**  
> 能否仅凭未经预剪辑的普通单目 BWF 转播录像，自动重建结构化、可审计、允许拒识的逐拍战术事件序列（Tactical IR），并通过显式建模视觉感知不确定性，防止底层误差静默污染下游战术统计？

### 1.2 实用价值与应用场景
1. **压缩职业赛事的人工采集成本（“自动化一审 + 人工二审”）**：现有国家队与学术级战术平台高度依赖专业人员耗时数小时手工逐拍标注。本系统自动完成清晰回合的结构化提取，仅将低置信度或触发规则冲突的片段推入人工复核队列，大幅压缩建库成本。
2. **构建可审计的战术事实源**：面向高水平竞训情报分析、体育数据服务商或专业战术复盘创作者。视觉感知与战术计算彻底解耦后，下游可随时重算指标、跨比赛对比选手，并将每一条战术结论精确回溯至原始视频时间戳（PTS）。
3. **可迁移的 AI 系统工程范式**：整套 `非破坏性镜次过滤 → 三态视觉感知 → 概率事件检测与规则校验 → 三层领域 IR → 序列战术分析` 架构，可直接迁移至网球、乒乓球、壁球等固定机位隔网运动。

---

## 2. 相关工作与竞品差异化定位

本项目不宣称“首次自动分析羽毛球”或“首次融合骨骼与球轨迹”，核心差异化在于补齐现有学术研究与商业工具之间的工程断层：

| 方案 / 产品 | 现有能力与局限 | 本项目的明确差异化 |
| :--- | :--- | :--- |
| **Weeratunga et al. (CVPRW 2017)** | 固定机位下提取球员九宫格走位，经 9 维向量空间模型归类为 10 种移动模式；**无球追踪、无姿态、无击球事件与球种语义**。 | 从“纯足迹走位”升级为“逐拍击球事件 + 对手空间响应 + 序列转移”。 |
| **Hawk-Eye 等多机位光学系统** | 多台高速工业相机 3D 重建，精度极高，但硬件昂贵且数据封闭。 | 仅需公开单目 BWF 转播视频，零硬件部署成本。 |
| **ShuttleSet / CoachAI (2023)** | 具备高质量逐拍结构化数据与国家队级可视化平台，但**上游依赖昂贵的人工逐拍标注**。 | 打通从原始转播视频到结构化 Tactical IR 的自动化编译上游。 |
| **TemPose 等双流动作识别研究** | 已验证骨骼姿态与球轨迹融合对球种分类有效，但聚焦封闭分类精度，缺少端到端转播清洗与误差透传治理。 | 重点解决**端到端级联误差归因、三态轨迹管理、可靠性路由与选择性拒识**。 |
| **Badminton Sensei 等消费级 App** | 面向业余用户的手机端侧追踪与认球工具。 | 放弃业余手机端内卷，锁死 BWF 职业转播域，输出可审计的数据契约与序列战术分布。 |

---

## 3. Project Scope 与分级交付边界

为避免范围蔓延（Scope Creep），严格按三个层级切分功能，**Tier 3 在 Prototype 验收前一律冻结**：

* **Tier 1：MVP Core（系统能否成立与跑通）**
  * Stage 0：BWF 主机位镜次筛选与去回放（非破坏性索引）
  * Stage 1：单打球场校准（`5.18m × 13.4m`）、双人追踪与地面锚点估计、羽毛球三态追踪
  * Stage 2：概率击球事件检测与规则冲突校验
  * 数据契约：带 `PTS` 时间基准的三层 `Tactical IR`（Pydantic 强校验）
  * 基础验证：`Oracle Hit + Oracle Position` vs `End-to-End` 误差传导评测、可审计 Debug Video
* **Tier 2：Research Core（项目的技术壁垒与研究价值）**
  * 因子化球种预测（保留原始 18 类至 7–8 核心大类映射 + 原生 `is_backhand` / `is_aroundhead` 属性）
  * 递进式建模与消融（`手工特征+传统ML → Pose-only BiGRU → Trajectory-only BiGRU → Dual-stream BiGRU → 轻量 Transformer`）
  * 可靠性路由（Reliability Routing）与选择性预测评测（Selective Risk-Coverage Curve）
  * Stage 4：基于 `interception_zone` 的条件战术转移矩阵与客观空间三指标
* **Tier 3：Deferred（明确冻结，v2 再议）**
  * 精确 3D 羽毛球落点预测与 3D 球速重建
  * `is_jump` 高精度独立分类模型（缺乏可靠真值监督）
  * 情境化最优回位模型（复杂 `Recovery Efficiency`）
  * 潜在欺骗性战术模式检测（基于对手重心急停折返 + 需独立手工标注验证集）
  * 全自动动态 Homography、双打适配、复杂 Web 前端、LLM 自然语言战报

---

## 4. 输入定义与输出数据契约

### 4.1 输入定义（Input Specification）

| 属性 | 规格要求 | 说明 |
| :--- | :--- | :--- |
| **视频来源** | BWF 官方单打赛事完整转播或单局录像（MP4 / MKV, H.264） | 允许包含导播切镜、慢放回放、过渡动画、局间擦地与鹰眼挑战动画 |
| **分辨率与帧率** | 最低 720p（1280×720），30fps 或 60fps | 必须支持从封装容器读取真实 `PTS` 与 `time_base`，兼容 29.97fps 与 VFR |
| **有效分析机位** | **仅限 BWF 标准固定后场高位主视角** | 非主机位与回放由 Stage 0 自动屏蔽，严禁人工预剪辑 |
| **比赛类型** | **仅限单打（1v1）** | 场上有效对抗人数恒为 2 人 |

### 4.2 输出定义（Output Specification）

1. **非破坏性镜次索引（`segments.json`）**
   永不剪裁原视频以保证帧号与真值对齐，仅输出逻辑区间索引：
   ```json
   {
     "shot_id": 42,
     "start_frame": 18240,
     "end_frame": 18890,
     "start_pts": 608.608,
     "end_pts": 630.296,
     "view_label": "LIVE_MAIN_CAM",
     "is_replay": false,
     "is_in_play": true,
     "keep_for_pipeline": true,
     "flags": []
   }
   ```

2. **三层解耦战术中间表示（`match_tactical_ir.json`，v3.1.1 向后兼容 v3.1）**
   遵循**“事实不可被推断覆盖，推断不可冒充战术结论”**原则。管线版本、校准参数与选手持久元信息（含惯用手）统一记录在顶层 `pipeline_metadata`；单拍事件强制隔离 `rally_context`（可选回合语境）/ `observed`（原始可观测事实）/ `inferred`（模型推断与完整概率分布）/ `analytics`（确定性空间与窗口平滑动力学衍生量）/ `audit`（规则冲突与复核标记），所有可能失效的观测或推断属性显式支持 `UNKNOWN` 或 `None`：
   ```json
   {
     "pipeline_metadata": {
       "schema_version": "3.1.1",
       "match_id": "bwf_2023_example_ms",
       "time_base": "1/90000",
       "court_dimensions_m": [5.18, 13.40],
       "players": {
         "P1": {"name": "Player One", "handedness": "R"},
         "P2": {"name": "Player Two", "handedness": "L"}
       },
       "models": {
         "pose": "yolov8m-pose",
         "shuttle": "tracknetv3_calibrated_v1",
         "stroke_classifier": "dual_bigru_v1"
       },
       "homography_calibration_version": "game1_manual_4pt_v1"
     },
     "events": [
       {
         "rally_id": 12,
         "rally_status": "COMPLETE",
         "stroke_index": 5,
         "rally_context": {
           "game_number": 1,
           "is_rally_ending_stroke": false,
           "score_before": null,
           "score_after": null,
           "rally_winner": null
         },
         "timing": {
           "hit_frame": 1482,
           "pts": 4449000,
           "timestamp_sec": 49.433,
           "input_frame_range": [1467, 1497]
         },
         "observed": {
           "hitter_candidate": "player_bottom",
           "hitter_player_id": "P1",
           "hitter_court_anchor_m": [1.45, 11.20],
           "opponent_court_anchor_m": [3.05, 3.80],
           "anchor_uncertainty_flag": false,
           "shuttle_state_at_hit": "OBSERVED",
           "shuttle_observed_ratio_window": 0.84,
           "pose_confidence_mean": 0.91,
           "observed_2d_motion_px_per_frame": 18.4,
           "contact_height_rel": "above_shoulder",
           "shuttle_2d_launch_angle_deg": -28.5,
           "shuttle_exited_top_frame": false,
           "estimated_interception_zone": "front_right"
         },
         "inferred": {
           "canonical_action": "drop",
           "raw_18_class_top1": "drop",
           "action_confidence": 0.87,
           "action_probs": {
             "serve": 0.0,
             "clear": 0.02,
             "smash": 0.08,
             "drop": 0.87,
             "drive_push": 0.01,
             "lift": 0.01,
             "net": 0.01,
             "rush": 0.0
           },
           "prediction_entropy": 0.51,
           "top1_top2_margin": 0.79,
           "inference_status": "ACCEPTED",
           "modality_route": "dual_stream",
           "execution": {
             "is_backhand": false,
             "is_aroundhead": true
           }
         },
         "analytics": {
           "opponent_displacement_m": 4.12,
           "distance_to_geometric_center_m": 1.35,
           "stroke_to_stroke_interval_sec": 0.82,
           "shot_direction": "cross_court",
           "hitter_speed_at_hit_mps": 0.65,
           "opponent_vel_pre_hit_mps": [0.40, -0.25],
           "opponent_vel_post_hit_mps": [1.85, 1.10]
         },
         "audit": {
           "rule_conflict_flags": [],
           "requires_human_review": false
         }
       }
     ]
   }
   ```

3. **可审计战术报表（CSV + 静态图表）**：过滤高风险与冲突事件后的球种分布、基于 `estimated_interception_zone` 的条件战术转移矩阵（附样本支撑数 Support Count）以及客观空间三指标汇总。
4. **可审计调试视频（`annotated_debug.mp4`）**：左侧叠加单打边线、双人骨骼、按颜色区分三态的羽毛球轨迹、击球标签与冲突告警；右侧同步渲染 **2D 单打标准球场俯视雷达（`5.18m × 13.4m`）**。

---

## 5. 系统架构与核心方法（五阶段解耦流水线）

### Stage 0：转播镜次过滤与去回放（Broadcast Shot & View Gate）
* **镜头边界切分**：使用 `PySceneDetect`（内容帧差/色彩直方图）或轻量模型 `TransNetV2` 识别硬切与渐变转场，并从解封装层提取每段精确的 `PTS` 与帧范围。
* **目标机位判定**：以参考主机位帧为基准，结合局部特征匹配、场地颜色与边线几何对称性筛选标准后场高位视角，剔除斜侧副机位、贴网特写与观众席。
* **自动去回放与死球过滤**：融合三类信号拦截回放——BWF 过渡动画夹心（Stinger Sandwich）、直播比分牌 ROI 区域缺失/变化检测、低分辨率感知哈希/光流重复度保险；并通过场地掩码排除擦地工闯入与局间休息，段首尾保留 1–2 秒缓冲帧。
* **回合中途切镜处置**：若有效回合被导播硬切打断，**绝不强行拼接**，直接标记 `CAMERA_CUT_MID_RALLY` 与 `INCOMPLETE_RALLY`。
* **职责边界**：Stage 0 只负责判定镜头是否属于目标机位与有效比赛段；当前镜头是否仍适用既有的单应性矩阵 $H$，交由 Stage 1 检验。

### Stage 1：单打空间校准、地面锚点估计与三态球追踪
* **单打几何校准与漂移校验**：严格采用 **单打有效尺寸 `5.18m × 13.4m`**（识别单打内边线，而非 `6.1m` 双打外线）。Prototype 阶段在单局首帧手动/半自动点选 4 角点计算单应性矩阵 $H$；在后续镜头段复用 $H$ 前，通过静态场线对齐度校验是否存在轻微 Zoom/Pan 偏移，若偏移超阈值则触发告警或重新校准。
* **球员位置双变量解耦（修正物理定义）**：
  * `body_position_2d`：使用 **YOLOv8-Pose** 提取的 17 个 COCO 图像空间关键点，仅用于动作与姿态建模。
  * `court_anchor_position`：用于 2D 球场平面投影的地面锚点估计——结合 **Bounding Box 底边中点、可见脚踝区域、多帧时序平滑与地面接触状态估计** 映射至球场平面，严禁直接拿髋/膝/踝联合平滑当真实地面点。当球员处于明显起跳、滑步或下肢严重遮挡时，显式输出 `UNKNOWN` 或置 `anchor_uncertainty_flag = true`。
* **羽毛球三态追踪（增加跨击球窗禁插约束）**：采用 **TrackNetV3** 提取球坐标与置信度，并通过人工核验子集校准置信度阈值后再打标：
  * `OBSERVED`：满足校准置信度阈值与最大瞬时物理位移约束的真实检出点；
  * `INTERPOLATED`：仅限极短遮挡窗口（不超过 4 帧）的局部修复点，且**增加硬约束：凡跨越潜在击球事件窗口的缺失区间，严禁插值**（防止抹平触球瞬间的速度方向折点）；
  * `UNKNOWN`：长时丢失、出画或跨越击球窗的缺失段，显式留空，严禁用简化抛物线强行补全。

### Stage 2：概率击球事件检测与确定性规则校验
* **概率候选打分**：融合羽毛球速度方向夹角突变、加速度极值、球与球员手腕距离极小值等特征，输出击球候选帧及置信度。
* **去僵硬化规则校验层（Validator）**：**废除固定 `0.45s` 硬时间间隔与强制交替覆写逻辑**。规则层仅负责发现矛盾并写入 `rule_conflict_flags`（如连续同人击球、击球瞬间球态为 `UNKNOWN`、时间间隔突破物理极限），触发 `requires_human_review = true`，绝不伪造“看似合理”的错误归属。
* **接球区近似替代落点**：明确承认单目缺乏高度信息且球员常在球落地前截击，使用下一拍对手接触球前的锚点区域作为 **`estimated_interception_zone`**，不将其包装为精确落点。

### Stage 3：因子化球种预测与可靠性路由
* **修正后的因子化本体（Ontology）**：
  * **主动作头**：保留 ShuttleSet 原始 18 类标签到 **7–8 个标准战术大类**（`Serve`、`Clear`、`Smash`、`Drop`、`Drive/Push`、`Lift`、`Net`、`Rush`）的显式映射表——`rush` 回归主动作头，严禁用手写规则循环定义 `rush`。训练采用 Class-Weighted Loss / Focal Loss。
  * **执行属性头**：仅基于 ShuttleSet 原生标注训练 `is_backhand` 与 `is_aroundhead`（不默认互斥），遮挡或低置信度时允许输出 `UNKNOWN`。
* **递进式建模顺序（防过拟合有限比赛数）**：
  1. `Handcrafted Features + Logistic Regression / LightGBM / Random Forest`（强基线）
  2. `Pose-only BiGRU`（以髋部归一化骨骼序列）
  3. `Trajectory-only BiGRU`（仅使用 `OBSERVED` 帧的 2D 相对位移与曲率特征，不强换算 3D 球速）
  4. `Dual-stream BiGRU`
  5. `Lightweight Transformer`（仅在证明优于 BiGRU 时采用）
* **可靠性路由与选择性拒识（Selective Prediction）**：基于 `shuttle_observed_ratio_window`、轨迹时序一致性与 `pose_confidence_mean` 动态路由——双模态达标走 `dual_stream`；球轨迹缺失降级至 `pose_only` 并下调置信度；双模态均不可靠或模型分歧过大时触发 **`ABSTAIN`（拒识）**，并要求同时汇报 **Risk-Coverage 曲线**（防止靠拒识 80% 刷高剩余准确率）。

### Stage 4：可解释战术统计引擎
纯确定性读取 `match_tactical_ir.json`，默认过滤 `requires_human_review = true`、`INCOMPLETE_RALLY` 与 `ABSTAIN` 事件后计算：
1. **条件战术转移矩阵**：计算 $P(\text{Return Action, Interception Zone} \mid \text{Incoming Action, Receiving Zone})$，附带样本支撑数（Support Count）。
2. **客观空间三指标（去过度因果命名）**：
   * `Opponent Displacement`：对手相邻两拍锚点位置之间的欧氏距离；
   * `Distance_to_Geometric_Center`：对手在下一拍来球瞬间，其锚点位置偏离单打几何中心的距离（不预设为“最优回位偏差”）；
   * `Stroke-to-Stroke Interval`：相邻两拍击球时间间隔（包含球飞行时间与对手移动准备时间，不冒充纯神经反应时间）。

---

## 6. 数据集与防泄漏评测体系

### 6.1 数据集选型与监督边界

| 数据集 | 实际提供的监督信号 | 明确缺失（需管线提取或独立核验） | 用途 |
| :--- | :--- | :--- | :--- |
| **ShuttleSet（KDD '23）** | 44 场 BWF 单打（104 局、3,685 回合、36,492 拍）逐拍人工记录：击球帧、18 类球种、`backhand`、`aroundhead`、`landing_height`、击球/接球站位 | **无逐帧羽毛球坐标**、无逐帧骨骼关键点 | Stage 0 保留率核验、Stage 2 击球评测、Stage 3 分类训练与 Oracle 基准 |
| **TrackNetV3 公开权重与人工核验子集** | 预训练权重 + 从目标 BWF 视频中抽样人工核验的小规模逐帧子集 | 无战术标签 | 羽毛球三态追踪推理与置信度阈值校准 |
| **BWF 独立外部留出集（2–3 场）** | 从 YouTube 选取不在 ShuttleSet 列表内的 2–3 场 BWF 单打录像 | 需抽样人工核验关键回合 | **初步跨比赛验证（Preliminary Cross-Match Verification）**，诚实声明 2–3 场不足以宣称全量跨场馆泛化 |

### 6.2 防泄漏切分与误差归因纪律
* **严禁按单拍随机切分**：强制执行 **按比赛切分（Match-level Split）**，并在核心分类实验中补充 **Leave-One-Player-Out（留一选手测试）**。
* **标签双汇报**：在 Oracle 模式下，同时报告 **原始 18 类** 与 **合并 7–8 类** 的 Macro-F1，证明合并规则透明且未掩盖关键战术区别。
* **务实两档误差归因**：鉴于 ShuttleSet 缺乏逐帧球坐标真值，MVP 对比 **`Oracle Hit + Oracle Position`（测分类与战术上限）** 与 **`End-to-End`（测全自动系统）** 两档成绩，另在人工核验子集上单独汇报 TrackNet 检出精度。

---

## 7. 技术栈选型

* **视频解封装与基础视觉**：Python 3.10+、PyAV / FFmpeg（精确读取 `PTS` 与 `time_base`）、OpenCV、PySceneDetect（备选 TransNetV2）
* **感知与推理**：PyTorch、ONNX Runtime、Ultralytics（`YOLOv8-Pose`）、`TrackNetV3`
* **特征建模与统计**：Scikit-learn / LightGBM（传统基线）、PyTorch（BiGRU / 轻量 Transformer）、NumPy、SciPy、Pandas
* **数据契约与交付**：Pydantic v2（强校验 `segments.json` 与 `match_tactical_ir.json`）、JSON / DuckDB、Matplotlib / Seaborn、纯 CLI 交付

---

## 8. 分阶段研发路线与 Phase 0 止损门控

不预设未经实测验证的硬性 F1 承诺或激进周数，采用**阶段出口门控驱动**。第一阶段的核心锚点为：**先把 1 场完整 BWF 单打比赛编译正确，再扩展至批量自动化。**

| 阶段 | 建议周期 | 核心任务 | 出口门控（Exit Gate） |
| :--- | :--- | :--- | :--- |
| **Phase 0：Feasibility Audit（最高优先级）** | 3–5 天 | 1. **数据可得性与 `PTS` 对齐审计**：获取 1 场与 ShuttleSet 标注严格匹配的 BWF 720p/30fps 视频，读取真实 `PTS`，抽检 20 个 `hit_frame` 出图确认零帧漂移；<br>2. **建立小型人工核验集**：对该场 5–10 个回合人工核验球可见性与锚点位置；<br>3. **裸跑 TrackNetV3 与 YOLOv8-Pose**：统计真实 `OBSERVED` 比例与 `5.18m × 13.4m` 锚点抖动；<br>4. **单回合贯通**：将 1 个完整回合编译为合法的 v3.1 `match_tactical_ir.json`。 | **Go / No-Go 决策**：至少 1 场比赛完成帧号零偏移对齐，获得真实 TrackNet 检出率与锚点误差基线，且成功产出 1 个合法回合 IR。未通过则立即调整数据方案或止损。 |
| **Phase 1：单场完整编译（Tier 1 闭环）** | 2 周 | 实现 Stage 0 镜次与回放过滤（评测 `False Exclusion Rate` 与 `Stroke Frame Retention`）、Stage 1 锚点估计与三态球轨迹（含跨击球窗禁插约束）、Stage 2 概率 Hit Detection 与冲突校验。 | 完成 **1 场完整 BWF 单打比赛** 的端到端编译，产出带人工核验记录、冲突标记与 Debug Video 的 `match_tactical_ir.json`。 |
| **Phase 2：递进分类与可靠性消融（Tier 2）** | 3 周 | 扩展至 ShuttleSet 多场比赛，按 Match-level 与 LOPO 切分，依次训练 `传统 ML → 单流/双流 BiGRU → 轻量 Transformer` 及原生 `backhand/aroundhead`；完成 `Oracle` vs `End-to-End` 对比与 **Risk-Coverage 曲线**评测。 | 产出完整消融表、原始 18 类 vs 合并类成绩、以及可靠性路由在轨迹缺失下的定量增益证据。 |
| **Phase 3：战术引擎与外部验证交付** | 1–2 周 | 实现 Stage 4 条件战术转移矩阵与客观空间三指标；在 2–3 场独立 BWF 录像上完成初步外部验证；整理完整技术复盘报告与失败案例库。 | 单条 CLI 一键复现全管线，交付完整代码库、评测脚本与失效边界文档。 |

---

## 9. Prototype 交付标准与验收指标

1. **一键可复现 CLI 管线**：输入原始未剪辑的 BWF 单打 `.mp4` 视频，零崩溃输出通过 Pydantic v2 强校验的 `segments.json`、`match_tactical_ir.json`、战术报表（CSV/图）及 `annotated_debug.mp4`。
2. **Stage 0 过滤定量指标**：完整汇报 `Rally Retention Rate`、`Stroke Frame Retention`、`Invalid Segment Filtering`、`False Exclusion Rate`（核心指标，严格控制有效击球误删）及实际 `Compute Reduction`。
3. **误差传导与选择性预测评测（`eval.py`）**：
   * 同时汇报 `Oracle Hit + Oracle Position` 与 `End-to-End` 两套指标，明确量化上游感知误差对下游分类与战术转移矩阵的衰减幅度；
   * 完整绘制 **Selective Risk-Coverage 曲线**，定量证明隔离 `ABSTAIN` 与 `requires_human_review = true` 事件后，核心准确率与下游战术分布保真度（对比真值分布的 L1/KL 误差）在合理覆盖率下获得显著改善。
4. **诚实的失效边界文档（README / Report）**：明确展示至少 3 类真实崩溃切片（如高速平抽丢球、起跳锚点漂移、回合中途导播切镜、LED 广告牌干扰）及其在 `audit.rule_conflict_flags` 中的拦截表现。

---

## 10. 核心工程风险与止损措施

| 风险项 | 潜在失败表现 | 缓解与止损策略 |
| :--- | :--- | :--- |
| **ShuttleSet 视频源不可得或帧漂移** | 找不到与标注完全匹配的原始 BWF 视频版本，或因 29.97fps/剪辑差异导致标注错位 | 列为 **Phase 0 第一项 Go/No-Go 审计**，强制基于真实 `PTS` 抽帧核验，未对齐前绝不启动后续开发。 |
| **高速平抽与复杂背景导致球轨迹崩盘** | TrackNetV3 在杀球/白线/滚动 LED 处大面积丢失，触发高比例 `UNKNOWN` | 通过跨击球窗禁插防止制造假物理轨迹；启用可靠性路由降级至 `Pose-only` 或显式 `ABSTAIN`，并把真实丢失边界作为系统评测结论如实呈现。 |
| **有限比赛数导致的模型过拟合** | 44 场比赛的选手动作高度重复，复杂模型在随机切分下虚高、遇新比赛崩盘 | 强制 Match-level 与 LOPO 切分，坚持从手工特征 + 传统 ML 起步做基线，只有新模型在跨比赛测试中稳定增益才予保留。 |
| **单局中途微缩放/摇镜破坏固定 $H$** | 沿用首帧单应性矩阵导致后半局 2D 锚点整体偏移 | 在 Stage 1 加入镜头段级场线对齐度校验，检测到偏移超阈值即打标告警或触发重新校准。 |