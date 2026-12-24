# inferpeak

面向 CUDA、Vulkan 与 CPU 的跨后端 Roofline 与微架构硬件测速工具。

[English](README.md) | 简体中文

`inferpeak` 实测设备的显存与内存带宽、L1/L2 缓存阶梯拐点、Kernel 启动下限及峰值算力，输出绑定物理卡 UUID 的校准档案（`device_profile.cuda.json` / `device_profile.vulkan.json`），直接驱动 [fusionrt](https://github.com/losewayy/fusionrt/blob/main/README.zh-CN.md) 的分层卸载与 [kernprobe](https://github.com/losewayy/kernprobe/blob/main/README.zh-CN.md) 的算子 Roofline 归因。

```mermaid
flowchart LR
    P["inferpeak --backend cuda --device 0 --calibrate"] --> C["--profile-dir ./build<br/>device_profile.cuda.json"]
    P --> R["--json build/inferpeak.json<br/>--html build/inferpeak.html"]
    C --> E["inferpeak estimate --gguf model.gguf --profile ..."]
    C --> F["fusionrt 成本模型 / kernprobe"]
```

## 快速上手

以下命令从仓库根目录运行。校准 CUDA 需要 CUDA 工具包和受支持的显卡。`--profile-dir` 要求输出目录已经存在，每次只为一个后端的一台设备导出校准文件。要同时保留 CUDA 和 Vulkan 档案，请分别运行两次。示例使用单配置构建，Visual Studio 多配置构建请改用 `.\build\Release\inferpeak.exe`。

```bash
# 编译与测试（CMake 3.24+，C++20；CUDA 与 Vulkan 可选）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure

# 标定 CUDA 并导出至 device_profile.cuda.json
./build/inferpeak --backend cuda --device 0 --calibrate --profile-dir ./build --json build/inferpeak.json --html build/inferpeak.html

# 基于实测画像估算 GGUF 单会话显存与耗时
./build/inferpeak estimate --gguf /path/to/model.gguf --profile ./build/device_profile.cuda.json --vram-reserve-mb 0
```

运行 FusionRT 时用 `--profile ./build/device_profile.cuda.json` 指定同一份档案。分析算子时运行 `python -m kernprobe roofline --profile ./build/device_profile.cuda.json --trace ops.json --backend cuda`。切换工作目录后请使用绝对路径。按后端导出不会覆盖旧的 `device_profile.json`，FusionRT 在每个搜索目录内优先选择对应后端的文件。比较引擎版本时，A/B 两侧应显式指定同一份档案。

### Windows 双显卡锁定 NVIDIA Vulkan 独显

存在核显时，通过 `VK_DRIVER_FILES` 限定 NVIDIA ICD 后再执行 `--list-devices` 与 `--calibrate`，配合 `--profile-dir` 即可分别保存两份档案。请将 `<nvidia_icd_dir>` 替换为已安装的驱动目录名，按设备列表选择编号：

```powershell
$env:VK_DRIVER_FILES = "$env:SystemRoot\System32\DriverStore\FileRepository\<nvidia_icd_dir>\nv-vk64.json"
.\build\inferpeak.exe --backend vulkan --list-devices
.\build\inferpeak.exe --backend vulkan --vulkan-device 0 --calibrate --profile-dir .\build --json .\build\bench_report.json
```

## 实测画像参考（RTX 5070 Ti Laptop GPU）

![RTX 5070 Ti 双后端硬件画像对比](docs/profile_rtx5070ti.svg)

[分析 DiT 去噪单步耗时](docs/dit-roofline.zh-CN.md)介绍如何将模型实测结果与校准上限对比。缺少测量值时，报告可能显示 `null`，校准档案中的可选字段也可能直接省略。Vulkan 缺少硬件队列时间戳时，改为测量从提交到栅栏发出信号的耗时。

`device_profile.v1` 和 `estimate` 中的 `vram_total_mb`、`host_ram_mb` 都表示**物理总容量**。操作系统、桌面和驱动程序会占用部分资源，因此实际可用容量和 Windows WDDM 的实时预算可能更低。估算时可以给 `inferpeak estimate` 传入 `--vram-reserve-mb <MiB>` 和 `--ram-reserve-mb <MiB>`，分别预留显存和内存，默认均为 `0`。

## `device_profile.v1` 字段及用途

| 类别 | 字段 | 用途 |
| --- | --- | --- |
| 设备标识与物理容量 | `schema_version`, `generated_at`, `device_name`, `device_index`, `device_uuid`, `backend`, `compute_capability`, `sm_count`, `vram_total_mb`, `host_ram_mb` | FusionRT 设备匹配与权重放置、`estimate` 的物理容量估算 |
| 带宽与缓存层级 | `measured_hbm_bw_gbps`, `measured_vram_copy_bw_gbps`, `measured_l2_bw_gbps`, `empirical_l1_kb`, `empirical_l2_bytes`, `reported_l2_bytes`, `heuristic_l2_bytes`, `l2_size_bytes`, `l2_size_heuristic`, `l2_size_empirical`, `l2_size_source` | FusionRT 成本模型与 `kernprobe` 的 Roofline 分析 |
| 算力上限 | `measured_fp16_tc_tflops`, `measured_int8_tc_tflops`, `measured_fp32_tflops`, `measured_bf16_tc_tflops`, `measured_fp8_tc_tflops`, `measured_fp4_tc_tflops`, `measured_dp4a_tops`（未测量时省略）, `measured_dp4a_gemv_gbps` | FusionRT 成本模型、`estimate` 和 `kernprobe` 的 Roofline 分析 |
| 启动、主机、PCIe 与存储 | `launch_floor_us`, `graph_replay_us`, `recommend_cuda_graph`, `cpu_ddr_bw_gbps`, `cpu_q4_gemv_gbps`, `pcie_h2d_gbps`, `pcie_d2h_gbps`, `pcie_latency_us`, `pcie_h2d_latency_us`, `pcie_d2h_latency_us`, `pcie_latency_source` (`cuda_event`, `vulkan_timestamp`, `host_fence` 或 `mixed`), `storage` | FusionRT 卸载与计算图决策、`estimate`；`pcie_latency_source` 标明各后端的计时方式 |
| 校准与 MMQ 调优 | `calibrated`, `preferred_gemv_warps`, `preferred_gemv_rows_per_warp`, `preferred_mmq_tile_m`, `preferred_mmq_tile_n`, `preferred_vk_gemv_rows`, `vk_supports_int_dot`, `mmq_crossover_m`, `mmq_implementation`, `mmq_measurements` | FusionRT 运行时内核选择 |
| 显示别名 | `empirical_l2_cliff_bytes`, `optimal_gemv_geometry` | 仅供 `kernprobe` 工作台展示 |

对于可能重叠的资源开销与串行依赖，可用 `inferpeak/bounds.py` [离线计算任务的严格耗时下界与校准参考值](docs/bounds.zh-CN.md)。

还可以[预测调度策略的耗时，计算资源分配的可行范围](docs/objective.zh-CN.md)。`inferpeak/objective.py` 和 `inferpeak/split.py` 是实验性的离线工具，尚未接入运行时调度。

## 生态项目

[fusionrt](https://github.com/losewayy/fusionrt/blob/main/README.zh-CN.md) · [fusionrt WebUI](https://github.com/losewayy/fusionrt/tree/main/webui) · [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT/blob/main/README.zh-CN.md) · [kernprobe](https://github.com/losewayy/kernprobe/blob/main/README.zh-CN.md)

## 许可证

MIT（见 [LICENSE](LICENSE)）
