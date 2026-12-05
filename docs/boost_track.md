# BoostTrack 设计说明（`src/algos/motion/boosttrack/`）

> 对应实现：`BoostTrackTracker`（`BoostTrackTracker.h/.cpp`），注册名 `TrackerType::BoostTrack`。
> 原论文：*BoostTrack: Boosting the Similarity Measure and Detection Confidence for
> Multi-Object Tracking*（Stanojević & Todorović, Machine Vision and Applications 2024），
> [DOI:10.1007/s00138-024-01531-5](https://doi.org/10.1007/s00138-024-01531-5)；
> 扩展论文：*BoostTrack++: Using Tracklet Information to Detect More Objects in
> Multiple Object Tracking*（同一作者），[arXiv:2408.13003](https://arxiv.org/abs/2408.13003)。
> 本实现按 **BoostTrack++ 的默认设置**（`use_rich_s` / `use_sb` / `use_vt` 全开）。
> 官方实现：[vukasin-stanojevic/BoostTrack](https://github.com/vukasin-stanojevic/BoostTrack)（`tracker/boost_track.py`、`tracker/assoc.py`、`default_settings.py`）。

## 1. 动机

BoT-SORT 之后的关联代价仍以 IoU 为主，而 IoU 在两种情况下不可靠：框尺寸突变、
以及新出现的目标（检测分数低于门限，被直接丢掉）。BoostTrack 的做法是

1. 把关联代价换成 **IoU + 马氏距离 + 形状 + Re-ID** 的加权融合，并且每一项都被
   **轨迹置信度**（tracklet confidence）门控；
2. 在按门限筛检测**之前**，用两个「置信度增强」把检测分数抬起来：
   **DLO** 救「和已有轨迹高度吻合但分数低」的检测，**DUO** 救「没有任何轨迹能解释
   但分数低」的检测。

## 2. 置信度增强（在 `det_thresh` 过滤之前）

两个增强都需要**全部**检测，所以 `update()` 先把合法检测收进 `dets`（可改分数），
另建一份 `det_geometry`（只提供框与 label），增强完再按门限筛出 `det_stracks`。

### 2.1 轨迹置信度

官方 `get_confidence(coef = 0.9)`，`n = 7`：

```
age < 7            -> 0.9 ** (7 - age)
age >= 7           -> 0.9 ** (time_since_update - 1)
```

`age = frame_id - start_frame_id`，`time_since_update = frame_id - last_update_frame`。
年轻轨迹和「已经在滑行」的轨迹都被降权。

### 2.2 DLO（Detection-Likelihood-Observation）

```
sbiou  = soft_biou(dets, tracks)          # 框按 (1 - track_conf) 各自外扩
mhd    = MhDist_similarity(mahalanobis)   # 逐轨迹对检测做 softmax
shape  = shape_similarity(dets, tracks)
S      = (mhd + shape + sbiou) / 3        # use_rich_s = True
```

- **soft BIoU**：`k1 = 0.25`（检测侧）、`k2 = 0.5`（轨迹侧），两边的框都按
  `(1 - track_conf)` 外扩，交并比用外扩后的面积算。轨迹越不可信，匹配越宽松。
- **MhDist_similarity**：马氏距离先在 `13.2767`（4 自由度卡方 99% 分位）处截断，
  再 `exp(limit - d)` 并**按轨迹（列）**做 softmax，超限的项置 0。
- **shape_similarity**：官方默认 `s_sim_corr = False`，两处都用
  `max(det_w, trk_w)` 作分母 —— 即 `exp(-(|dw-tw| + |dh-th|) / max(dw, tw))`。
  修正版（第二项改用 `max(dh, th)`）在官方里放在一个默认关闭的开关后面，
  本实现按默认行为走。

然后两步改分数（顺序与官方一致，后者能看到前者改过的分数）：

```
# soft boost (use_sb)
det.prob = max(det.prob, 0.65 * det.prob + 0.35 * max_over_tracks(S) ** 1.5)

# varying threshold (use_vt)
limit_t  = max(0.95 - (time_since_update_t - 1) * 0.0075, 0.8)
det.prob = max(det.prob, det_thresh + 1e-5)     # 若存在 t 使 S[:, t] > limit_t
```

`0.0075 = (0.95 - 0.8) / 20`。轨迹滑行越久，它需要达到的相似度越低。

### 2.3 DUO（Detection-Unmatched-Observation）

`frame_count > 1` 时才生效：

1. 候选 = `min_over_tracks(mahalanobis) > 13.2767` **且** `det.prob < det_thresh`
   的检测 —— 也就是「没有任何轨迹能解释」的低分检测；
2. 候选之间两两算 IoU（去掉对角线），`max > 0.3` 的视为**成簇**；
3. 不成簇的候选直接保留；成簇的候选，只有当它是**所在簇里分数最高**的那个才保留
   （簇 = 与它互相重叠的其它成簇候选 + 它自己）；
4. 保留的候选分数被抬到 `det_thresh + 1e-4`。

作用：目标刚出现、检测器还没给高分时，把它抬过门限，让它能建新轨迹；
而同一位置的一堆重复低分框只留一个。

## 3. 关联代价

```
iou   = IoU(dets, predicted_tracks)
conf  = det.prob * track_conf        # iou < iou_threshold 的配对置 0
sim   = iou
      + 0.50 * conf * iou            # lambda_iou
      + 0.25 * mhd_similarity        # lambda_mhd
      + 0.25 * conf * shape          # lambda_shape
      + 3.00 * emb_similarity        # lambda_emb = (1 + 0.5 + 0.25 + 0.25) * 1.5
```

`emb_similarity` 是余弦**相似度**（`FeatureMetric::smoothCosineSimilarity`），
`feature_budget == 0` 时整项关闭。

匹配与门限：

- 快捷路径：`(sim > iou_threshold)` 每行每列至多一个 1 时直接取（官方这里判的是
  **融合后的** `cost_matrix`，与 DeepOC-SORT 判原始 IoU 不同）；
- 否则对 `-sim` 做 LAP；
- 逐对过滤：`iou >= iou_threshold`，**或**（启用外观时）
  `iou >= iou_threshold / 2 && emb_similarity >= 0.75`。
  也就是外观足够强时，几何门限可以放宽一半。

## 4. 嵌入更新

与 DeepOC-SORT 共用同一个置信度自适应 EMA：

```
trust      = (det.prob - det_thresh) / (1 - det_thresh)
dets_alpha = 0.95 + 0.05 * (1 - trust)
```

注意 `det.prob` 是**增强之后**的分数，所以被 DLO/DUO 抬起来的检测会得到更低的
`alpha`，其外观对轨迹嵌入的影响更小。

## 5. 相机运动补偿（GMC）

官方用 ECC 估计帧间仿射，并在 `predict()` **之前**对所有轨迹做 `camera_update`。
本仓库没有 OpenCV，仍由调用方给仿射矩阵，入口与 BoT-Sort / DeepOC-Sort 相同：

```cpp
motrack::Affine affine;
tracker.setMotionCompensation(affine);   // 本次 update() 之前调用
```

`STrack::applyAffine()` 变换整个卡尔曼状态（比官方只改前 4 维更完整），
`applyAffineToObservations()` 同步变换观测历史。用完即清，每帧需重新设置。

## 6. 输出约定

单池（`trackers_`），未匹配轨迹 `markAsLost()` 后留在池里直到
`time_since_update > max_age`。输出门限与官方一致：

```
time_since_update < 1 && (hit_streak >= min_hits || frame_count <= min_hits)
```

官方在返回数组里额外带一列 `get_confidence()`；本仓库的 `Track` 没有这个字段，
轨迹置信度只用于关联代价内部，`Track::object.prob` 仍然是检测分数
（被增强过的那个）。

## 7. 与 `TrackerConfig` 的映射

| `TrackerConfig` | 官方参数 | 默认 |
| --- | --- | --- |
| `track_thresh` | `det_thresh` | 0.5（官方 MOT17 为 0.6） |
| `match_thresh` | `1 - iou_threshold` | 0.8 → IoU 0.2（官方 0.3） |
| `max_age` | `max_age` | 30（官方按序列帧率 ×2，不足 30 取 30） |
| `min_hits` | `min_hits` | 3 |
| `feature_budget` | `use_embedding` | 非 0 即启用外观 |

`high_thresh` / `appearance_thresh` / `lambda_weight` **不读**：官方只有一个检测门限，
外观作为相似度直接加权进代价，没有独立门限。
BoostTrack 专属常量写死在 `.cpp` 的匿名 namespace 里：`lambda_iou = 0.5`、
`lambda_mhd = 0.25`、`lambda_shape = 0.25`、`alpha_fixed_emb = 0.95`、
soft boost `alpha = 0.65`、varying threshold `0.95 → 0.8 / 20 步`、
DUO 簇门限 `0.3`、马氏门限 `13.2767`。

## 8. 已知边界

- **卡尔曼滤波不同**：官方 `tracker/kalmanfilter.py` 用 `[x, y, h, a]` 状态 +
  `ConstantNoise`（`R = diag(1, 1, 10, 0.01)`），且 `update()` 接收检测置信度。
  本仓库沿用公共 `KalmanFilter`（`[cx, cy, a, h]` + 随框高缩放的噪声），
  马氏距离因此用本仓库自己的观测映射，量纲自洽但数值与官方不可直接对比。
- **未实现** `min_box_area` 与 `aspect_ratio_thresh` 过滤（官方在 `main.py` 里做，
  不在 tracker 类内）。
- **未实现** `use_rich_s = False`（退化成纯 IoU 的 S）与 `use_dlo_boost` /
  `use_duo_boost` / `use_sb` / `use_vt` 的开关：三者全部按官方默认开启。
- `get_mh_dist_matrix` 假设协方差是对角的（官方注释亦如此），本实现直接取
  `cov(k, k)` 并对 0 取 `1e-6` 下限，避免数值退化把 NaN 带进代价矩阵。
- 官方 `shape_similarity` 的默认版本分母用错（两处都用宽度），这里照抄默认行为；
  想用修正版需自行改 `shapeSimilarity()`。
