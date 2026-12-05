# DeepOC-SORT 设计说明（`src/algos/motion/deepocsort/`）

> 对应实现：`DeepOCSortTracker`（`DeepOCSortTracker.h/.cpp`），注册名 `TrackerType::DeepOCSort`。
> 原论文：*Deep OC-SORT: Multi-Pedestrian Tracking by Adaptive Re-Identification*
> （Maggiolino et al., ICIP 2023），[arXiv:2302.11813](https://arxiv.org/abs/2302.11813)。
> 官方实现：[GerardMaggiolino/Deep-OC-SORT](https://github.com/GerardMaggiolino/Deep-OC-SORT)（`trackers/ocsort_embedding/`）。

## 1. 动机

OC-SORT 用「以观测为中心」的三个机制（OCM 动量、OCR 重更新、ORT 保留丢失轨迹）
解决卡尔曼滤波在遮挡/非线性运动下漂移的问题，但关联代价里**只有几何**。
DeepOC-SORT 在同一个单阶段关联里再融进一路 Re-ID 相似度，并让这一路的权重
**随歧义程度自适应**：外观线索明确时它能纠错，不明确时它自动让位给几何。

## 2. 单阶段关联代价

官方把三项**相似度**直接相加，再取负交给 LAP 最大化：

```
sim = iou + angle_diff_cost + emb_cost
```

### 2.1 OCM（Observation-Centric Momentum）

- 参考观测 `previous_obs` = 轨迹在 `delta_t = 3` 帧之前的观测（没有则取最近一次）；
  `STrack::kPreviousObservation(frame_id_, kDeltaT)` 正是这个语义。
- 轨迹自身速度方向 = 「`delta_t` 帧前的观测 → 最近一次观测」的单位向量。
  官方在 `update()` 里把它缓存成 `self.velocity`；本实现按同样的定义在关联时
  现算（两条观测都在 `STrack` 上），因此不需要额外状态。
- 候选方向 = 「`previous_obs` → 检测框」的单位向量；两者夹角余弦裁剪到 `[-1, 1]`，
  `diff_angle = arccos(cos)`，再映射成奖励 `(pi/2 - |diff_angle|) / pi` ∈ `[0, 0.5]`
  （方向一致得 0.5，完全反向得 0）。
- 最终 `angle_diff_cost = valid_mask * reward * inertia * det.prob`，
  `inertia = 0.2`。没有观测的轨迹 `valid_mask = 0`，不产生奖励。
  注意这一项是**奖励**（加到相似度上），和 `OCSortTracker` 里作为**惩罚**的
  `momentumCost`（`(1 - cos) * 0.5`）方向相反，公式也不同。

### 2.2 自适应 Re-ID 权重

`emb_cost = dets_embs @ trk_embs.T`，是**余弦相似度**（不是距离）。
`FeatureMetric::smoothCosineSimilarity` 提供它：轨迹侧用 EMA 平滑后的嵌入，
检测侧用本帧原始嵌入。

1. `iou <= 0` 的配对先把 `emb_cost` 置 0 —— 框完全不重叠时外观不参与；
2. 再做 `compute_aw_max_metric`：对每一行、每一列分别取最大与次大值，
   `factor = 1 - max(second/first - bottom, 0) / (1 - bottom)`（`first == 0` 时为 0），
   `bottom = aw_param = 0.5`；
3. 最终权重 = `w_association_emb * row_factor * col_factor`，`w_association_emb = 0.75`。

含义：最优候选并不明显优于次优时（`second/first` 接近 1），该行/列的外观贡献被
压到接近 0；只有「一边倒」的线索才会被放大。行、列因子都从**原始**相似度算出，
再相乘。

### 2.3 匹配与门限

- 快捷路径：若 `iou > iou_threshold` 的布尔矩阵每行、每列都至多一个 1，
  直接取这些配对，跳过 LAP（官方如此）。注意快捷路径判的是**原始 IoU**，
  LAP 优化的却是**融合相似度**，所以 `matchSimilarity()` 把这两个矩阵分开传。
- 否则对 `-sim` 做 LAP（不设代价上限），再按 `iou < iou_threshold` 逐对过滤。
- `iou_threshold = 1 - TrackerConfig::match_thresh`（官方默认 0.3，
  对应 `match_thresh = 0.7`）。

## 3. OCR 第二轮

第一轮剩下的检测与轨迹，用轨迹的**最近一次原始观测**（`lastObservation()`，
不是卡尔曼预测框）再匹配一次：

```
iou_left  = IoU(left_dets, last_observations)
emb_left  = left_dets_embs @ left_trks_embs.T     # 不加权、不按 IoU 置零
cost      = -(iou_left + emb_left)
```

只有 `iou_left.max() > iou_threshold` 时才跑；这一轮官方**没有**快捷路径，
直接 LAP，再按 `iou_left < iou_threshold` 过滤。

## 4. 嵌入的置信度自适应 EMA

```
trust       = (det.prob - det_thresh) / (1 - det_thresh)
dets_alpha  = alpha_fixed_emb + (1 - alpha_fixed_emb) * (1 - trust)
track.emb   = normalize(alpha * track.emb + (1 - alpha) * det.emb)
```

`alpha_fixed_emb = 0.95`。检测越不可信，`alpha` 越接近 1，新观测对轨迹嵌入的影响越小。
实现复用 `STrack::updateSmoothFeature(feature, alpha)`（BoT-Sort 已引入）。
新建轨迹的嵌入直接取该检测的嵌入。

## 5. 相机运动补偿（GMC）

与 BoT-Sort 共用同一个入口，但**顺序和范围**按 DeepOC-SORT 官方：

```cpp
motrack::Affine affine;
tracker.setMotionCompensation(affine);   // 本次 update() 之前调用
```

- 官方在 `predict()` **之前**对所有轨迹做 `apply_affine_correction`；
- 它同时变换卡尔曼状态**和**原始观测（`last_observation` 与用于速度估计的
  `observations`），因为 OCM / OCR 都是拿观测去比的。`STrack::applyAffineToObservations()`
  做这件事，`applyAffine()` 保持 BoT-Sort 的语义（只动状态）。
- 用完即清（`has_motion_ = false`），调用方必须每帧重新设置。

## 6. 输出约定

单池（`trackers_`），没有 tracked / lost 分池：未匹配的轨迹 `markAsLost()`
（对应官方的 `update(None)` 冻结），留在池里直到 `time_since_update > max_age`。
输出门限与官方一致：

```
time_since_update < 1 && (hit_streak >= min_hits || frame_count <= min_hits)
```

## 7. 与 `TrackerConfig` 的映射

| `TrackerConfig` | 官方参数 | 默认 |
| --- | --- | --- |
| `track_thresh` | `det_thresh` | 0.5（官方 0.6） |
| `match_thresh` | `1 - iou_threshold` | 0.8 → IoU 0.2（官方 0.3） |
| `max_age` | `max_age` | 30 |
| `min_hits` | `min_hits` | 3 |
| `feature_budget` | `embedding_off` | 非 0 即启用外观 |

`high_thresh` / `appearance_thresh` / `lambda_weight` **不读**：官方只用一个检测门限，
外观也不设独立门限（它作为相似度直接加进代价）。
DeepOC-SORT 专属常量写死在 `.cpp` 的匿名 namespace 里：`delta_t = 3`、
`inertia = 0.2`、`w_association_emb = 0.75`、`alpha_fixed_emb = 0.95`、`aw_param = 0.5`。

## 8. 已知边界

- **卡尔曼参数化不同**：官方默认 `new_kf = True`，状态是 `[x, y, w, h]` 且过程/观测噪声
  随框尺寸变化；本仓库的 `KalmanFilter` 固定为 `[cx, cy, a, h]` + 常数噪声权重，
  无法在不改动公共滤波器的前提下切换，因此沿用现有滤波器。
- **冻结语义略弱**：官方冻结时把速度整体置零，本仓库 `STrack::predict()` 只对非
  Tracked 轨迹清零高度速度分量（`mean_[7]`）。
- **输出框用卡尔曼状态**，官方用 `last_observation[:4]`。官方注释明确说两者
  「没有显著差别」，这里与仓库其它算法保持一致。
- **OCR 轮遵守 label 规则**：官方 MOT17 是单类，OCR 直接比框；本实现在 OCR 里
  保留 `calcIouDistance` 的「label 不同不配对」约定，避免跨类串号。
- `asso_func` 只实现默认的 `iou`，未提供 `giou` / `ciou` / `diou` / `ct_dist`。
- `update_public`（KITTI / BDD100K 的公开检测 + 类别）与 Head Padding 未实现。
