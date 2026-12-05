# Hybrid-SORT 设计说明（`src/algos/motion/hybridsort/`）

> 对应实现：`HybridSortTracker`（`HybridSortTracker.h/.cpp`），注册名 `TrackerType::HybridSort`。
> 原论文：*Hybrid-SORT: Weak Cues Matter for Online Multi-Object Tracking*
> （Yang et al., AAAI 2024），[arXiv:2308.00783](https://arxiv.org/abs/2308.00783)。
> 官方实现：[ymzis69/HybridSORT](https://github.com/ymzis69/HybridSORT)（本实现为纯运动版本，不含 Re-ID 分支）。

## 1. 动机

纯 IoU 关联在两类场景下会退化：相机运动导致框整体平移/缩放，以及目标快速运动导致
相邻帧 IoU 骤降。Hybrid-SORT 的主张是：**弱线索（weak cues）同样有信息量**——
框的高宽重叠关系、框角的运动方向、轨迹自身的置信度变化，都能在 IoU 失效时提供关联依据。

## 2. 三个弱线索

### HMIoU — Height-Modulated IoU（高度调制 IoU）

```
hmiou(a,b) = (纵向重叠 / 纵向并集) * IoU(a,b)
```

同一水平位置但尺度不同的两个框，IoU 可能不低，但纵向重叠比很小，HMIoU 会显著压低得分，
从而抑制"相机缩放 / 尺度突变"带来的误关联。该值**故意不做截断**：没有纵向重叠时为负，
自然被后续的 HMIoU 门限拒绝。

### Robust OCM — 四角速度方向一致性

OC-SORT 的 OCM 只用框中心一个方向；Hybrid-SORT 改为跟踪**四个框角**
（左上、左下、右上、右下）的速度方向，并在最近 `delta_t = 3` 帧的观测上累加：

```
angle_cost = Σ_corner (π/2 − |arccos(v_corner · dir(obs(t−δ) → det)|) / π) * inertia * det_score
```

- `v_corner`：由 `STrack::updateWeakCues()` 维护，`delta_t` 帧内每有一条历史观测就累加一次
  单位方向向量；窗口内没有任何观测时退化为"最近一次观测 → 本次观测"；
  轨迹尚无观测历史时为 0（此时角度代价自然为 0，不产生惩罚）。
- `dir(...)` 的基准观测来自 `STrack::kPreviousObservation()`（优先 `delta_t` 帧前，
  否则取更近的观测）。基准绝不能是 Kalman 预测框，否则得到的是新息残差而非位移。
- 权重固定 `inertia = 0.05`（官方默认），再乘以候选检测的置信度。
- 官方 `valid_mask`（无历史观测则不惩罚）在本实现中体现为 `kPreviousObservation()`
  返回 `nullptr` 时直接返回 0。

### TCM — Tracklet Confidence Modeling（轨迹置信度建模）

对轨迹的检测置信度序列跑一个二阶常速度滤波器
（`F = [[1,1],[0,1]]`，`H = [1,0]`，`R = 10`，`Q = diag(1, 1e-4)`，初值 `P = diag(10, 10000)`），
得到"该轨迹此刻应该有多高的检测分"，与候选检测的分数差作为代价项：

- 第一阶段用滤波值 `clip(confidence, track_thresh, 1.0)`：
  `score = hmiou + angle_cost − |det_score − kalman_score| * TCM_first_step_weight`
- BYTE 阶段用两次观测分数的线性外推
  `clip(last − (prev − last), 0.1, track_thresh)`（丢失过则退化为 `clip(last, 0.1, track_thresh)`）：
  `score = hmiou − |det_score − simple_score| * TCM_byte_step_weight`

分数越接近预测，关联越可信。权重固定为官方 MOT17/MOT20 默认值 `1.0 / 1.0`
（DanceTrack 官方用 `1.5 / 1.0`）。

## 3. 每帧流程

```
1. 过滤检测: isValidDetection 且 prob > track_thresh      → det_stracks（高分组）
             isValidDetection 且 0.1 < prob <= track_thresh → det_low_stracks（低分组）
2. 池化: tracked ∪ lost → 逐个 predict() + predictWeakCues()
3. 阶段一: 高分检测 × 全池
        score = hmiou + angle_cost − score_dif * 1.0
        无约束匈牙利 → 再用 hmiou >= iou_threshold 过滤（未通过的回到未匹配集合）
4. 阶段二（BYTE）: 低分检测 × 阶段一剩余未匹配轨迹
        score = hmiou − score_dif_two_score * 1.0
        同样"无约束分配 + HMIoU 门限过滤"
5. 阶段三（OCR）: 仍剩余的高分检测 × 仍剩余轨迹的 lastObservation()（非预测框）
        score = hmiou，无约束分配 + 门限过滤
6. 匹配对: Tracked → update()；Lost → reActivate()；随后 updateWeakCues() + recordObservation()
7. 未匹配 Tracked → markAsLost() 进丢失池
8. 未匹配高分组检测 → activate() 建新轨迹
9. 丢失池中 frame_id 差 > max_age → markAsRemoved
10. min_hits 门限过滤后返回 tracked 集合
```

`min_hits` 门限语义与 Sort / OC-Sort 完全一致（`hit_streak >= min_hits`，
或全局 `frame_id_ <= min_hits` 时无条件输出）。

## 4. 配置项（`TrackerConfig` 中实际读取）

| 字段 | 用途 |
|---|---|
| `track_thresh` | 高/低分检测分界（官方 `tools/demo_track.py` 传 `det_thresh=args.track_thresh`，语义一致） |
| `match_thresh` | 换算为 HMIoU 门限：`iou_threshold = 1 − match_thresh`（默认 0.8 → 0.2；官方 exp 用 0.25（MOT17/20）或 0.15（DanceTrack）） |
| `max_age` | 丢失轨迹存活帧数 |
| `min_hits` | 输出门限（默认 3，0 = 关闭） |

以下官方超参在本实现中**固定为官方默认值**，未暴露到 `TrackerConfig`（避免公共 API 膨胀）：
`inertia = 0.05`、`delta_t = 3`、`TCM_first_step_weight = 1.0`、
`TCM_byte_step_weight = 1.0`、低分检测下界 `0.1`。需要调参时改
`HybridSortTracker.cpp` 顶部的匿名命名空间常量即可。

外观相关字段（`appearance_thresh` / `feature_budget` 等）在本算法中忽略。

## 5. 与官方实现的差异

| 项 | 官方 | 本实现 |
|---|---|---|
| 高分分界 | `det_thresh = args.track_thresh` | 直接 `track_thresh`（一致） |
| 输出框 | `last_observation`（注释说明与 KF 框无显著差异） | Kalman 后验框（与本库其它算法一致） |
| 门限方向 | 相似度 `hmiou >= iou_threshold`（`iou_thresh` 独立超参） | 复用 `match_thresh`：`1 − match_thresh` |
| 轨迹内部状态 | 单个 9 维 KF（状态里含置信度） | 8 维运动 KF + 独立的 2 维置信度滤波器（`STrack::WeakCues`） |
| Re-ID 分支 | 可选（`hybird_sort_with_reid`） | 未实现，纯运动 |
| 分配快捷路径 | 门限矩阵是唯一 1-1 映射时跳过匈牙利 | 始终走 `linearAssignment`（结果等价） |
