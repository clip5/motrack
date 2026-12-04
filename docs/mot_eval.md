# MOT 评测通路（MOTA / IDF1 / HOTA）

对应脚本：`test/mot_eval.py`（指标 + CLI）、`test/run_mot.py`（检测 → 跟踪 → 打分）、
`test/make_synthetic_mot.py`（合成序列生成）。

## 快速开始

```bash
# 1. 生成合成序列（固定种子，可复现）
/usr/bin/python3 test/make_synthetic_mot.py --out /tmp/syn

# 2. 跑全部算法并打分（需先构建带 python 绑定的库，见下方"环境前提"）
cd test && /usr/bin/python3 run_mot.py --seq /tmp/syn --algo all --eval \
    --build-dir ../build-py-eval --out /tmp/syn/out

# 3. 直接对已有的 gt / 结果文件打分
/usr/bin/python3 test/mot_eval.py --gt /tmp/syn/gt/gt.txt \
    --pred /tmp/syn/out/ByteTrack.txt --seq-length 150

# 4. 指标自检（匈牙利 vs 暴力枚举、完美跟踪、注入 ID 切换/漏检）
/usr/bin/python3 test/mot_eval.py --selftest
```

`--gt` / `--pred` 可重复，按出现顺序配对；多于一对时会额外输出 `COMBINED` 行。

## 指标定义

三个指标逐行移植自 [TrackEval](https://github.com/JonathonLuiten/TrackEval)
（`trackeval/metrics/clear.py`、`identity.py`、`hota.py`），只是把
`scipy.optimize.linear_sum_assignment` 换成了本文件自带的匈牙利实现
（最短增广路，支持矩形矩阵；`--selftest` 会与暴力枚举逐一比对最优值）。

| 指标 | 来源 | 说明 |
|---|---|---|
| `MOTA` | CLEAR | `(TP − FP − IDSW) / (TP + FN)`，IoU 门限 0.5；关联时优先延续上一帧的匹配（惩罚 IDSW），其次最大化 IoU |
| `IDSW` | CLEAR | 某 gt id 再次出现时匹配到的 tracker id 与上次不同即计一次 |
| `IDF1` | Identity | 全局（跨帧）id 分配后的 `IDTP / (IDTP + 0.5·IDFP + 0.5·IDFN)` |
| `HOTA` | HOTA | 19 个 alpha（0.05…0.95）上 `sqrt(DetA · AssA)` 的平均 |
| `DetA` / `AssA` | HOTA | 检测准确度 / 关联准确度，用于定位 HOTA 掉分的原因 |

多序列合并与官方 `combine_sequences` 一致：整数项求和后重算；
`AssA` / `AssRe` / `AssPr` / `LocA` 按 `HOTA_TP` 加权平均。

## 已知边界

- **未实现 MOTChallenge 预处理**：官方评测会先用 distractor 类
  （`person_on_vehicle` / `static_person` / `distractor` / `reflection`）和
  `zero_marked` 标记过滤 gt 与预测，本实现**不做**这一步。
  因此在真实 MOT17 / MOT20 序列上的分数**不能与官方榜单对比**，
  只能用于同一套脚本下各算法之间的横向比较。
- 只算 MOTA / IDF1 / HOTA（及其支撑项），不算 MT / PT / ML / Frag / LocA。
- 检测框按 xywh 解析，兼容 7 列（det）与 9/10 列（gt / 结果）格式。

## 环境前提

- 解释器用 `/usr/bin/python3`（3.10，自带 numpy）。仓库里的 `pymotrack*.so` 是 cp310，
  其它 conda env（3.12）导不进来；机器上**没有 scipy**，所以分配算法是自己实现的。
- `run_mot.py` 会用 `ctypes.CDLL(..., RTLD_GLOBAL)` 预加载 `libmotrack.so`，
  不需要手动设置 `LD_LIBRARY_PATH`。
- `TrackerConfig` 的 pybind 绑定只有默认构造，脚本里一律用属性赋值，不能用 kwargs。
- 构建 python 绑定需要 `Python.h`。本机未安装 `python3.10-dev`，可这样绕开（不装系统包）：

  ```bash
  apt-get download libpython3.10-dev && dpkg-deb -x libpython3.10-dev_*.deb /tmp/pydev
  cmake -S . -B build-py-eval -DWITH_PYTHON=true -DPYTHON_EXECUTABLE=/usr/bin/python3.10 \
        -DCMAKE_CXX_FLAGS="-I/tmp/pydev/usr/include -I/tmp/pydev/usr/include/python3.10"
  cmake --build build-py-eval -j8 --target pymotrack
  ```

  （仓库自带的 `build-py/` 缓存指向已不存在的旧源码目录，需要新建目录。）

## 合成序列说明

`make_synthetic_mot.py` 写出的 gt 每一帧都存在（遮挡期间 gt 仍在，只是没有检测），
因此跟踪器必须跨遮挡保持 ID 才能拿到高分。可调项：目标数 / 帧数 / 速度 / 框抖动 /
漏检率 / 误检率 / 遮挡事件数与长度 / 交叉事件数 / 随机种子（默认固定）。

同时会写出 `det/feat.txt`：`frame,det_index,f1..fN`，按 `det.txt` 的行序一一对应。
每个 gt 目标有一个固定的基向量，每帧加噪声后 L2 归一化；误检用随机向量。
维度用 `--feat-dim`（默认 32），噪声幅度用 `--feat-noise`（默认 0.15）。
它只是为了让外观通路（DeepSort / JDE / BoT-Sort）能被评测到，**不是**真实 Re-ID 特征。

`run_mot.py` 默认读取 `<seq>/det/feat.txt`；`--no-feat` 关掉，`--feat` 指定别的文件。
注意 `calcIouDistance` 对 **label 不同**的框直接返回代价 1.0，而 `run_mot.py` 把所有
检测的 label 都置 0，所以合成序列里外观是唯一可用的区分线索。
