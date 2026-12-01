# Edge NN in C++17: from PyTorch training to an INT8 inference engine and a Qt demo

A tiny 1D CNN detects rotating-machine faults (normal, imbalance, misalignment, bearing fault)
from a 0.25 s vibration window. It is trained in PyTorch, BatchNorm is folded into the
convolutions, and the weights are exported to a small binary format. A **dependency-free C++17
inference engine** loads them and runs the network in FP32 or with **post-training INT8
quantization** (per-channel weights, statically calibrated activations, int32 accumulation),
the scheme NPUs and TensorRT use. A **Qt 6** desktop app shows the signal and the model output
live, and the same network is exported to **ONNX** as the entry point for Jetson (TensorRT) and
NPU toolchains (RKNN).

![Qt demo](docs/gui.png)

*The screenshot shows a real, borderline mistake: a `normal` window classified as `imbalance`
at 51% vs 48%. That is exactly the confusion pair the evaluation below predicts.*

Stack: C++17 (STL only), CMake + Ninja, QMake, Qt 6 Widgets, PyTorch, ONNX / ONNX Runtime,
pytest. Built and tested with MinGW-w64 GCC 13.1 on Windows.

## Key results

All numbers come from this repository: `python train.py`, then `enn_cli eval` and `enn_cli bench`.

| Metric | Value |
|---|---|
| Parameters (PyTorch, with BN) / after BN folding | 2,532 / 2,420 |
| Test accuracy, 2,000 windows, FP32 (PyTorch = C++) | 87.1% |
| Test accuracy, C++ INT8 engine (MaxAbs calibration, 200 windows) | 87.3% |
| FP32 vs INT8 prediction agreement | 99.55% |
| Max \|C++ FP32 − PyTorch\| logit difference (64 windows) | 3.8e-6 |
| Max \|ONNX Runtime − PyTorch\| logit difference | 3.8e-6 |
| Weight storage FP32 → INT8 | 9,680 B → 2,840 B (3.4× smaller) |
| Latency per window, single thread, x86 laptop (mean / p50) | FP32 87.6 / 85.7 µs, INT8 117.3 / 111.3 µs |

Confusion matrix (FP32, rows = true class):

| | normal | imbalance | misalignment | bearing_fault |
|---|---|---|---|---|
| **normal** | 390 | 60 | 11 | 39 |
| **imbalance** | 72 | 416 | 3 | 9 |
| **misalignment** | 23 | 1 | 472 | 4 |
| **bearing_fault** | 26 | 8 | 2 | 464 |

**Reading the numbers.**
- *Accuracy is deliberately not 100%.* Normal and imbalance machines differ only in the
  amplitude of the 1× component, and the generator multiplies every window by an unknown
  sensor gain (0.7–1.3). The two amplitude ranges therefore overlap, and no classifier can
  separate them perfectly. An early version without gain and with low noise scored 100%,
  which made the task meaningless.
- *INT8 is smaller but not faster on a desktop CPU.* The scalar int8 loop converts every
  operand to int32. It also quantizes the input of every layer, and modern x86 cores are very
  fast at FP32. The speedup of INT8 comes from hardware that executes int8 dot products
  natively: NPUs, Jetson Tensor Cores, ARM `SDOT`, x86 VNNI. What this engine shows is that
  the INT8 math keeps the accuracy, so the model is ready for such hardware.

## How it works

```
python train.py
  ├─ synthetic vibration data (src/data.py) ─► VibNet (Conv-BN-ReLU-Pool x2, Conv-BN-ReLU, GAP, Linear)
  ├─ fold BatchNorm into conv weights (src/export.py) ─► check with a NumPy forward pass
  ├─ artifacts/model.enn      ◄── C++ engine input
  ├─ artifacts/model.onnx     ◄── ONNX Runtime check; TensorRT / RKNN entry point
  └─ artifacts/testset.bin, reference.bin, metrics.json

cpp/  (C++17, STL only)
  enn::Model::load(.enn) ─► Layer hierarchy (Conv1d, ReLU, MaxPool1d, GlobalAvgPool, Linear)
  enn::quantize_int8(model, calibration) ─► QConv1d / QLinear (int8 weights, int32 accumulators)
  enn_cli   info | eval | bench | gen
  enn_tests hand-computed layer tests + PyTorch parity + INT8 accuracy budget
  enn_gui   Qt 6 demo (CMake target and gui/gui.pro for qmake)
```

## Run it

```powershell
# 1. Python side (any env with torch; ONNX packages optional)
pip install -r requirements.txt
python train.py               # ~20 s on CPU, writes artifacts/
python -m pytest -q           # 4 tests

# 2. C++ side (Windows, Qt MinGW kit). Builds engine, CLI, tests and the Qt demo.
.\build.ps1 -QtDir C:\Qt\6.8.3\mingw_64 -MinGW C:\Qt\Tools\mingw1310_64

cpp\build\enn_cli.exe eval  artifacts\model.enn artifacts\testset.bin
cpp\build\enn_cli.exe bench artifacts\model.enn --iters 5000
cpp\build\enn_cli.exe gen   artifacts\model.enn 3 --noise 0.5
cpp\build\enn_gui.exe
```

Linux and Jetson (no Qt needed for the engine):

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure
```

QMake build of the demo: `cd cpp/gui && qmake gui.pro && make` (`mingw32-make` on Windows).

## Path to real edge hardware

These steps are not done in this repository, and no hardware was available. This is the
intended route:

- **NVIDIA Jetson:** `trtexec --onnx=artifacts/model.onnx --int8` or the TensorRT C++ API.
  Calibration would reuse the C++ calibration set idea (`IInt8EntropyCalibrator2`).
- **Rockchip NPU** (e.g. RK3588 on Forlinx boards): `rknn-toolkit2`
  `load_onnx → build(do_quantization=True, dataset=calib.txt) → export_rknn`, then the
  `rknn_api` C runtime on the board.
- **This engine as-is:** it compiles anywhere with a C++17 compiler (`aarch64-linux-gnu-g++`,
  for example), because it has no dependencies.

## Repository layout

| Path | What it is |
|---|---|
| `src/data.py` | Vibration signal generator (4 classes; physics in the docstring) |
| `src/model.py` | VibNet, 2.5k parameters |
| `src/export.py` | BN folding, `.enn` writer and reader, NumPy reference forward pass |
| `train.py` | Train, evaluate, export `.enn` / ONNX / test set / reference logits |
| `cpp/include/enn/*.hpp`, `cpp/src/*.cpp` | Engine: tensor, layers, model loader, INT8 quantization, data readers, C++ signal generator |
| `cpp/tools/enn_cli.cpp` | CLI: info, eval, bench, gen |
| `cpp/tests/test_enn.cpp` | 11 tests, registered with CTest |
| `cpp/gui/` | Qt 6 demo; `gui.pro` for qmake |
| `TUTORIAL_RU.md` | Study guide in Russian |
| `CODE_WALKTHROUGH_RU.md` | File-by-file code and algorithm walkthrough in Russian |
