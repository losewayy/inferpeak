# inferpeak

面向 CUDA、Vulkan 与 CPU 的跨后端 Roofline 与微架构硬件测速工具。

[English](README.md) | 简体中文

`inferpeak` 用于实测 GPU/CPU 的显存与内存带宽、L2 缓存拐点、算子启动延迟与峰值算力，导出绑定物理卡 UUID 的硬件画像（`device_profile.cuda.json` / `device_profile.vulkan.json`），为 [fusionrt](https://github.com/losewayy/fusionrt) 的分层与 MoE 调度以及 [kernprobe](https://github.com/losewayy/kernprobe) 的算子 Roofline 分析提供真实物理参数。

## 核心能力

- **访存与缓存阶梯探测**：覆盖 H2D / D2H / D2D 传输带宽、L1/L2 缓存阶梯实测拐点、单 Kernel 启动底噪与 CUDA Graph 回放开销。
- **多精度算力与量化核标定**：实测 `FP32`、`FP16`/`BF16`、`FP8`、`FP4`、`INT8`、Vulkan 协同矩阵、量化 GEMV/MMQ 拐点，以及 CPU 内存与 AVX GEMV 吞吐。
- **多格式导出与会话估算**：支持导出 `inferpeak.json`、独立 HTML 报告与按后端隔离的校准档案（`--profile-dir`），另提供 `inferpeak estimate --gguf <path>` 单会话显存/时间估值及 DiT 单步 Roofline 追踪（[docs/dit-roofline.md](docs/dit-roofline.md)）。

## 编译与快速使用

需要 CMake 3.24+ 与 C++20 编译器；CUDA（默认 `native`）与 Vulkan（`VULKAN_SDK` + `glslc`）为可选项。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 双后端独立画像导出

指定单后端配合 `--profile-dir`，可分别生成互不覆盖的 `device_profile.cuda.json` 与 `device_profile.vulkan.json`：

```bash
# 导出 CUDA 硬件画像
./build/inferpeak --backend cuda --device 0 --calibrate --profile-dir ./build --json inferpeak.json

# 按实测画像静态估算 GGUF 模型资源需求
./build/inferpeak estimate --gguf /path/to/model.gguf --profile ./build/device_profile.cuda.json
```

在同时存在核显与独立 NVIDIA 显卡的 Windows 环境下，运行 Vulkan 前建议通过 `VK_DRIVER_FILES` 固定 NVIDIA ICD，以免误选核显：

```powershell
$env:VK_DRIVER_FILES = 'C:\Windows\System32\DriverStore\FileRepository\nvtfi.inf_amd64_207c3c72885a8afe\nv-vk64.json'
.\build\inferpeak.exe --backend vulkan --list-devices
.\build\inferpeak.exe --backend vulkan --vulkan-device 0 --calibrate --profile-dir .\build --json bench_report.json
```

多卡环境下需传入筛选后的 `--device` / `--vulkan-device` 编号；程序在采样前会明确打印选中的物理设备名称与 UUID。

## 实测参考（RTX 5070 Ti Laptop GPU）

| 后端 | 物理设备 / UUID | 实测峰值带宽 | 峰值算力 | 启动延迟下限 | 导出文件 |
|---|---|---:|---:|---:|---|
| CUDA (`sm_120`) | RTX 5070 Ti Laptop (`584fd09f-...`) | `645.6 GB/s` | `FP16 55.06` / `FP8 222.18` / `FP4 389.67 TFLOP/s` | `10.20 us`（Graph `0.45 us`） | `device_profile.cuda.json` |
| Vulkan (NVIDIA ICD) | RTX 5070 Ti Laptop (`584fd09f-...`) | `625.7 GB/s` | `FP16 Coop 13.59` / `INT8 Coop 19.15 TFLOP/s` | `73.60 us` | `device_profile.vulkan.json` |

## 说明与边界

- 设备不支持的硬件特性（如部分核显缺少协同矩阵）在 JSON 中输出为 `null`，不做推测外推。
- `inferpeak estimate` 基于无投机解码的单会话与均匀 MoE 路由假设建立静态上/下界。
- Vulkan 队列缺少硬件时间戳时自动采用 submit-to-fence 计时口径。

## 生态项目

- [fusionrt](https://github.com/losewayy/fusionrt) · [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) · [fusionrt-ui](https://github.com/losewayy/fusionrt-ui) · [kernprobe](https://github.com/losewayy/kernprobe)

## License

MIT（见 [LICENSE](LICENSE)）
