<div align="center">
<h2>motrack</h2>

<p><b>纯 C++11 多目标跟踪 — Sort / ByteTrack / OC-Sort / Hybrid-Sort / BoT-Sort / DeepOC-Sort / BoostTrack / DeepSORT / JDE 统一框架。零外部下载，可嵌入，可交叉编译。</b></p>

<p>
  <a href="https://arxiv.org/abs/1602.00763">SORT</a> ·
  <a href="https://arxiv.org/abs/2110.06864">ByteTrack</a> ·
  <a href="https://arxiv.org/abs/2203.14360">OC-SORT</a> ·
  <a href="https://arxiv.org/abs/2308.00783">Hybrid-SORT</a> ·
  <a href="https://arxiv.org/abs/2206.14651">BoT-SORT</a> ·
  <a href="https://arxiv.org/abs/2302.11813">Deep-OC-SORT</a> ·
  <a href="https://doi.org/10.1007/s00138-024-01531-5">BoostTrack</a> ·
  <a href="https://arxiv.org/abs/1703.07402">DeepSORT</a> ·
  <a href="https://arxiv.org/abs/1909.12605">JDE</a>
</p>

<p align="center">
  <img src="assets/motrack.gif" alt="motrack 演示：YOLO 检测结果跨帧跟踪" width="560"/>
</p>

<p>
  <i>YOLO26 + motrack 在示例视频上的效果 — ID 稳定，带运动轨迹。</i>
</p>

<p>
  <a href="#编译"><img alt="build" src="https://img.shields.io/badge/build-cmake-blue"></a>
  <a href="#交叉编译"><img alt="platform" src="https://img.shields.io/badge/target-rv1106-orange"></a>
  <a href="README.md"><img alt="docs" src="https://img.shields.io/badge/docs-English-success"></a>
</p>
</div>

此仓库提供了 C++ 多目标跟踪库 motrack，内置可插拔的跟踪算法 —— **Sort、
ByteTrack、OC-Sort、Hybrid-Sort、BoT-Sort、DeepOC-Sort、BoostTrack、DeepSort、JDE** —— 并附带 Python 绑定，且便于跨平台编译。

**亮点**

- 🧩 **单头文件公开 API**（`Motrack.h`）— 统一的 `Tracker` 门面，pimpl 隐藏内部实现，Eigen 不会泄漏到使用方的构建中。
- 🔀 **算法可插拔** — `TrackerType::Sort / ByteTrack / OCSort / HybridSort / BoTSort / DeepOCSort / BoostTrack / DeepSort / JDE`；按关联方式分目录放置在 `src/algos/`（设计文档见 `docs/`）。
- 🧪 **经过测试** — 功能测试（ID 稳定性/遮挡/重建）与压力测试覆盖所有算法，含 ASan/UBSan 检查。
- 🪶 **仅 C++11** — Eigen 3.3.9 随仓库内置，configure 阶段不拉取任何外部资源，交叉编译完全封闭。
- 🐍 **可选 Python 绑定** — 正常的 CMake 构建即可产出 pip 可安装的 wheel（`pymotrack`）。
- 🎯 **自带 YOLO 演示** — `test/demo_yolo.py` 支持视频/图片目录/摄像头输入，输出标注 MP4 和 MOT 结果。

> **外观算法需要嵌入** —— `TrackerType::DeepSort` 与 `TrackerType::JDE` 依赖 `Object::feature` 做关联。请用 Re-ID 头填充它（同一次运行内所有框维度一致），否则它们会退化到 IoU 兜底轮，表现等同纯运动算法。其余算法会忽略 `feature`。

### 编译
要编译该项目，请按照以下步骤操作：
```bash
mkdir build && cd build && cmake ..
make -j4 install
```
如果需要构建Python库，请使用`-DWITH_PYTHON=true`选项。

### 交叉编译
如对于rv1106的编译，请使用：
```bash
cmake -DCMAKE_TOOLCHAIN_FILE=../toolchain/rv1106.toolchain.cmake ..
```

### 依赖项
无需单独下载；依赖项已嵌入项目中：
- Eigen 3.3.9
- pybind11-2.10.4（可选）

### 示例用法
```cpp
#include "Motrack.h"
#include <iostream>
int main(int argc, char* argv[])
{
    motrack::Tracker tracker(motrack::TrackerType::ByteTrack);
    for (int i = 0; i < 20; i++)
    {
        std::vector<motrack::Object> objects;
        objects.push_back({0.9, 0, {100+i*10, 100, 50, 50}});
        std::vector<motrack::Track> tracks = tracker.update(objects);
    }
    return 0;
}
```

一个参数即可切换算法：

```cpp
motrack::TrackerConfig config;          // 所有算法共用
config.max_age = 30;
motrack::Tracker ocsort(motrack::TrackerType::OCSort, config);  // 遮挡鲁棒
```

BoT-Sort、DeepOC-Sort、BoostTrack 还支持逐帧传入相机运动变换（由调用方计算，例如
OpenCV ECC / ORB 特征匹配 —— motrack 本身不引入任何依赖）：

```cpp
motrack::Tracker botsort(motrack::TrackerType::BoTSort, config);
motrack::Affine affine;                 // 把上一帧坐标映射到当前帧
affine.tx = 12.0f;                      // 相机向右平移 12px
botsort.setMotionCompensation(affine);  // 每次 update() 前调用
// 对 Sort / ByteTrack / OCSort / HybridSort 而言 setMotionCompensation 是空操作
auto tracks = botsort.update(objects);
```

### Python wheel 包

启用 `-DWITH_PYTHON=true` 后，构建过程会额外在 `build/dist/` 下产出一个可通过
pip 直接安装的 wheel：

```bash
mkdir build && cd build
cmake -DWITH_PYTHON=true ..
make -j4                                              # 同时生成 .so 与 wheel
pip install dist/pymotrack-*.whl                      # 安装为 `pymotrack`
```

生成的 wheel 会带上当前 Python / 平台 tag（例如
`pymotrack-2.0.0a0-cp310-cp310-linux_x86_64.whl`），并以包的形式重新导出与
in-tree `.so` 完全相同的 API：

```python
import pymotrack as mt

tracker = mt.Tracker(mt.TrackerType.ByteTrack, mt.TrackerConfig(max_age=30))
tracks = tracker.update([
    mt.Object(prob=0.9, label=0, rect=mt.Rect(100, 100, 50, 50)),
])
```

如需自定义版本号，在 configure 阶段传入 `-DMOTRACK_WHEEL_VERSION=x.y.z`。

### YOLO + 跟踪示例（`test/demo_yolo.py`）

`test/demo_yolo.py` 使用现成的 YOLO 检测器出框，将结果送入
`pymotrack`，并把 ID 与轨迹绘制到输出 MP4。支持三种输入源：视
频文件、逐帧图片目录、以及摄像头设备号。

`assets/demo.mp4` 是仓库自带的一小段样例视频，用于快速跑通脚本。YOLO 权重
**不随仓库分发**，请自行按需下载任意 `ultralytics` 兼容的权重，例如：

```bash
# ultralytics 首次使用时会自动下载：
python -c "from ultralytics import YOLO; YOLO('yolo11s.pt')"
# 或者手动拉取：
wget https://github.com/ultralytics/assets/releases/download/v8.2.0/yolo11s.pt
```

依赖：先按上一节完成 Python 模块的构建，然后安装
`pip install ultralytics opencv-python`（或者直接安装上面产出的 wheel）。运行
时需要在 `test/` 目录里执行，脚本会通过 `../build` 加载刚编出来的 `.so`：

```bash
cd test
python demo_yolo.py \
    --source  ../assets/demo.mp4 \
    --weights yolo11s.pt \
    --out     ./output/demo.mp4
```

常用参数（完整列表见 `demo_yolo.py --help`）：

- `--classes 0 2 5` —— 要保留的 COCO 类别 id（默认 `0` = person；留空表示全部）。
- `--conf 0.25` / `--nms_iou 0.7` / `--imgsz 640` —— YOLO 的置信度 / NMS / 输入尺寸。
- `--track_thresh` / `--high_thresh` / `--match_thresh` / `--max_age` —— 原样
  透传给跟踪器，默认值与 C++ 侧一致。
- `--results out.txt` —— 额外输出 MOT 格式的结果文件。
- `--show` —— 同时打开一个 cv2 实时窗口（按 `q` / `Esc` 退出）。

### 参考

每个算法一行，给出论文与参考实现；完整引用见 [`docs/`](docs/) 下对应的算法文档。

| 算法 | 论文 | 实现 |
| --- | --- | --- |
| SORT | [arXiv:1602.00763](https://arxiv.org/abs/1602.00763) | [abewley/sort](https://github.com/abewley/sort) |
| ByteTrack | [arXiv:2110.06864](https://arxiv.org/abs/2110.06864) | [ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack) |
| OC-SORT | [arXiv:2203.14360](https://arxiv.org/abs/2203.14360) | [noahcao/OC_SORT](https://github.com/noahcao/OC_SORT) |
| Hybrid-SORT | [arXiv:2308.00783](https://arxiv.org/abs/2308.00783) | [ymzis69/HybridSORT](https://github.com/ymzis69/HybridSORT) |
| BoT-SORT | [arXiv:2206.14651](https://arxiv.org/abs/2206.14651) | [NirAharon/BoT-SORT](https://github.com/NirAharon/BoT-SORT) |
| Deep-OC-SORT | [arXiv:2302.11813](https://arxiv.org/abs/2302.11813) | [GerardMaggiolino/Deep-OC-SORT](https://github.com/GerardMaggiolino/Deep-OC-SORT) |
| BoostTrack | [DOI](https://doi.org/10.1007/s00138-024-01531-5) · [BoostTrack++](https://arxiv.org/abs/2408.13003) | [vukasin-stanojevic/BoostTrack](https://github.com/vukasin-stanojevic/BoostTrack) |
| DeepSORT | [arXiv:1703.07402](https://arxiv.org/abs/1703.07402) | [nwojke/deep_sort](https://github.com/nwojke/deep_sort) |
| JDE | [arXiv:1909.12605](https://arxiv.org/abs/1909.12605) | [Zhongdao/Towards-Realtime-MOT](https://github.com/Zhongdao/Towards-Realtime-MOT) |

C++ 侧最初参照 [ByteTrack-cpp](https://github.com/Vertical-Beach/ByteTrack-cpp) 实现。
