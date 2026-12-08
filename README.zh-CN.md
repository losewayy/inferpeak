# inferpeak

用于实测 GPU 与 CPU 显存带宽、缓存容量与计算吞吐（覆盖 CUDA、Vulkan 与 CPU）的 C++20 硬件测速工具（WIP）。

[English](README.md) | 简体中文

这是一个个人早期研究工具，主要在 Windows（`sm_120` CUDA 与 Vulkan）上测试使用，用来给 [fusionrt](https://github.com/losewayy/fusionrt) 与 [kernprobe](https://github.com/losewayy/kernprobe) 提供真实设备校准档案（`device_profile.json`）。

## 关联项目（均处于 WIP 开发阶段）

- [fusionrt](https://github.com/losewayy/fusionrt)：读取 `device_profile.json` 指导调度的大语言模型推理引擎。
- [kernprobe](https://github.com/losewayy/kernprobe)：差分数值检验与算子 Roofline 归因工具。
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT)：基于 `fusionrt_ops` 的 ComfyUI 节点扩展。

## 功能范围

- **硬件微基准**：测量 H2D / D2H / D2D 传输带宽与启动延迟、L2 缓存容量拐点、kernel 启动开销，以及各类 GEMM / GEMV 实测吞吐（`FP16`、`INT8`、`DP4A`、`Q4`/`Q8` 冷读带宽，并可选通过 `--mmq-measurements` 接入 fusionrt MMQ 实测选路）。
- **档案导出**：输出 `inferpeak.json`、独立 HTML 报告，以及绑定显卡 UUID 的硬件画像（`--export-profile` 输出 `device_profile.json`，`--profile-dir` 按后端分别输出 `device_profile.cuda.json` / `device_profile.vulkan.json`）。
- **GGUF 负载估算**：单会话显存占用、带宽与算力下界估算（`inferpeak estimate --gguf <path>`），包含 KV 分页、GDN 状态以及混合 CPU/GPU MoE 的跨总线传输开销。

## 编译与运行

需要 CMake 3.24+ 与 C++20 编译器。CUDA（默认 `native`，可用 `-DCMAKE_CUDA_ARCHITECTURES=...` 指定或 `-DINFERPEAK_ENABLE_CUDA=OFF` 关闭）与 Vulkan（`VULKAN_SDK` 与 `glslc`）为可选项。CPU 后端在系统与硬件支持 AVX2 / FMA / F16C 时自动派发 SIMD 核函数。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

常用示例：

```bash
./build/inferpeak --backend cuda --device 0 --calibrate --profile-dir ./build --json inferpeak.json
./build/inferpeak --backend vulkan --vulkan-device 0 --calibrate --profile-dir ./build --json bench_report.json
./build/inferpeak estimate --gguf /path/to/model.gguf --profile ./build/device_profile.cuda.json
```

指定单个后端并传入已有目录 `--profile-dir`，可分别生成
`device_profile.cuda.json` 和 `device_profile.vulkan.json`，避免后跑的一方覆盖先跑的档案。发现多张卡时，需用
`--device` 或 `--vulkan-device` 指定设备。Windows 双显卡环境下只让 Vulkan 加载 NVIDIA 独显 ICD（避免误选核显）：

```powershell
$env:VK_DRIVER_FILES = 'C:\Windows\System32\DriverStore\FileRepository\nvtfi.inf_amd64_207c3c72885a8afe\nv-vk64.json'
.\build\inferpeak.exe --backend vulkan --list-devices
.\build\inferpeak.exe --backend vulkan --vulkan-device 0 --calibrate --profile-dir .\build
```

设备编号以设置 `VK_DRIVER_FILES` 后的枚举结果为准，CUDA 与 Vulkan 编号可能不同。
采样前会打印选中的 Vulkan 物理设备；在实测 RTX 5070 Ti Laptop GPU 上双后端均绑定同一硬件 UUID（CUDA：`645.6 GB/s` / FP16 `55.06 TFLOP/s` / FP4 `389.67 TFLOP/s`；Vulkan：`625.7 GB/s` / FP16 Coop `13.59 TFLOP/s` / INT8 Coop `19.15 TFLOP/s`）。

## 说明与限制

- 设备不支持的指标（例如部分集成显卡无法支持的协同矩阵类型）会在 JSON 中写为 `null`，不做推测外推。
- `inferpeak estimate` 默认按无投机解码的单会话与均匀 MoE 路由建立静态估计，运行时动态缓存接纳不计入该静态估值。
- Vulkan 队列不支持硬件时间戳时自动退回 submit-to-fence 计时；集成显卡下的 `pcie_*` 字段反映的是经共享系统内存的搬运耗时。

## License

MIT（见 [LICENSE](LICENSE)）
