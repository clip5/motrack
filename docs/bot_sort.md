# BoT-SORT 设计说明（`src/algos/motion/botsort/`）

> 对应实现：`BoTSortTracker`（`BoTSortTracker.h/.cpp`），注册名 `TrackerType::BoTSort`。
> 原论文：*BoT-SORT: Robust Associations Multi-Pedestrian Tracking*
> （Aharon et al., 2022），[arXiv:2206.14651](https://arxiv.org/abs/2206.14651)。
> 官方实现：[NirAharon/BoT-SORT](https://github.com/NirAharon/BoT-SORT)。

## 1. 动机

ByteTrack 的两阶段关联在"检测框质量差"或"相机在动"两种情况下会退化：前者让高/低分
分堆失去意义，后者让 IoU 直接失效（同一个目标在相邻两帧的框根本不重叠）。BoT-SORT
在 ByteTrack 的骨架上加了三件事：**相机运动补偿（GMC）**、**Re-ID 门控的融合代价**、
以及把低分检测继续留在第二阶段关联。

## 2. 相机运动补偿（GMC）

仓库不依赖 OpenCV，所以仿射矩阵由**调用方**逐帧算好传进来：

```cpp
motrack::Affine affine;   // x' = a11*x + a12*y + tx ; y' = a21*x + a22*y + ty
tracker.setMotionCompensation(affine);   // 在本次 update() 之前调用
```

`BoTSortTracker::update()` 里的顺序与官方一致：

1. 池内轨迹（`tracked` + `lost`）先 `predict()`；
2. 再对池内轨迹 **和** unconfirmed 轨迹调用 `STrack::applyAffine()` ——
   unconfirmed 不做 `predict()`（官方也是如此），但同样需要变换；
3. 用完即清（`has_motion_ = false`），所以调用方必须每帧重新设置。

`applyAffine` 直接变换整个 Kalman 状态，而不是只挪框：`R8x8 = kron(I4, R)` 作用到
`mean`，平移只加在前两维（`cx, cy`），协方差做 `R8x8 · P · R8x8ᵀ`。速度分量同样被旋转，
这一点和官方 `gmc.apply` 完全一致。

## 3. 关联代价

### 第一阶段（高分检测）

```
iou_cost = 1 - IoU                                   # calcIouDistance
fused    = 1 - (1 - iou_cost) * det.prob             # fuse_score
emb      = cosine_distance(track.smooth_feat, det) / 2
emb      = 1.0   if emb > appearance_thresh or iou_cost > proximity_thresh
cost     = min(fused, emb)
```

- `proximity_thresh = 0.5` 用的是 **fuse_score 之前的原始 IoU 距离**（官方实现如此）：
  几何上离得太远的配对不允许靠外观"救回来"，否则 Re-ID 会把跨画面的目标接起来。
- 外观项只能把代价**压低**（`min`），不能把几何上很近的配对**抬高**。所以它的作用是
  在 IoU 失效但还没完全失效时提供正确的那个候选，而不是否决错误候选。
- 轨迹侧用 EMA 平滑后的嵌入（`STrack::updateSmoothFeature`，`alpha = 0.9`，每次更新后
  L2 归一化）；检测侧用本帧特征（检测 STrack 创建时即写入 `smoothFeature()`）。
  `feature_budget == 0` 时整条外观通路关闭，退化成 "ByteTrack + fuse_score"。
- 门限 `config_.match_thresh`（官方 `match_thresh`，默认 0.8）。

### 第二阶段（BYTE，低分检测）

只用 IoU，门限固定 `0.5`，**不更新特征**（官方创建低分检测时就不带 embedding）。
只有第一阶段没匹配上的 **Tracked** 轨迹参加；Lost 轨迹留在丢失池里。

### unconfirmed 阶段

用与第一阶段相同的融合代价，门限固定 `0.7`；没匹配上的 unconfirmed 直接
`markAsRemoved()`。剩下的高分检测若 `prob >= config_.high_thresh` 则 `activate()`。

## 4. 输出约定

官方 BoT-SORT 返回**全部** `tracked_stracks`，包含本帧刚激活、尚未确认的轨迹（官方
代码里 `is_activated` 过滤是被注释掉的）。本实现保持一致，所以没有 `min_hits` 门。
这意味着 `Tracker::update()` 会返回 `b_activated == false` 的轨迹，
`test/run_mot.py` 也因此不再按 `b_activated` 过滤（各算法自己决定输出契约）。

## 5. 与 `TrackerConfig` 的映射

| `TrackerConfig` | 官方参数 | 默认 |
| --- | --- | --- |
| `track_thresh` | `track_high_thresh` | 0.5（官方 0.6） |
| `high_thresh` | `new_track_thresh` | 0.6（官方 0.7） |
| `match_thresh` | `match_thresh` | 0.8 |
| `max_age` | `track_buffer` | 30 |
| `appearance_thresh` | `appearance_thresh` | 0.3（官方 0.25） |
| `feature_budget` | `with_reid` | 非 0 即启用外观 |

BoT-Sort 专属、且没有暴露到公共配置的门限写死在 `.cpp` 的匿名 namespace 里：
`track_low_thresh = 0.1`、`proximity_thresh = 0.5`、`smooth_alpha = 0.9`、
BYTE 门限 `0.5`、unconfirmed 门限 `0.7`。

## 6. 已知边界

- 没有实现官方的 `min_box_area` 过滤（面积过小的框在官方里会被丢弃）。
- 官方在 `mot20` 模式下会跳过 `fuse_score`；本实现始终启用。
- GMC 完全依赖调用方：不给 `setMotionCompensation()` 就等价于固定相机。
