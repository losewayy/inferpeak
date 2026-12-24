# inferpeak

Cross-backend Roofline and microarchitecture hardware profiler for CUDA, Vulkan, and CPU.

English | [简体中文](README.zh-CN.md)

`inferpeak` measures real device memory bandwidth, L1/L2 cache transition cliffs, kernel launch floors, and compute ceilings. It exports UUID-bound calibration files (`device_profile.cuda.json`, `device_profile.vulkan.json`) that guide [fusionrt](https://github.com/losewayy/fusionrt) memory placement and [kernprobe](https://github.com/losewayy/kernprobe) roofline analysis.

```mermaid
flowchart LR
    P["inferpeak --backend cuda --device 0 --calibrate"] --> C["--profile-dir ./build<br/>device_profile.cuda.json"]
    P --> R["--json build/inferpeak.json<br/>--html build/inferpeak.html"]
    C --> E["inferpeak estimate --gguf model.gguf --profile ..."]
    C --> F["fusionrt cost_model / kernprobe"]
```

## Quick Start

Run these commands from the repository root. CUDA calibration requires the CUDA Toolkit and a supported GPU. `--profile-dir` writes a profile for one device on one backend to an existing directory. Run CUDA and Vulkan separately to keep both profiles. The examples use a single-config build. With a Visual Studio multi-config build, use `.\build\Release\inferpeak.exe`.

```bash
# Build (CMake 3.24+, C++20; CUDA and Vulkan optional)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure

# Calibrate CUDA and save to device_profile.cuda.json
./build/inferpeak --backend cuda --device 0 --calibrate --profile-dir ./build --json build/inferpeak.json --html build/inferpeak.html

# Estimate single-session VRAM and latency on a GGUF file (optional reserve for OS/WDDM budget)
./build/inferpeak estimate --gguf /path/to/model.gguf --profile ./build/device_profile.cuda.json --vram-reserve-mb 0
```

Pass the same file to FusionRT with `--profile ./build/device_profile.cuda.json` and to `python -m kernprobe roofline --profile ./build/device_profile.cuda.json --trace ops.json --backend cuda`. Use an absolute path when switching directories. Exporting a backend-specific file leaves any older `device_profile.json` in place. FusionRT checks the backend-specific file before the legacy filename in each search directory. Pin the same file on both sides of an engine A/B run.

### Pinning Vulkan to a discrete GPU on Windows

If an integrated GPU is also present, filter Vulkan ICDs with `VK_DRIVER_FILES` before listing devices or calibrating `device_profile.vulkan.json` so `--profile-dir` keeps both profiles separate. Substitute the installed ICD directory and use the index shown by `--list-devices`:

```powershell
$env:VK_DRIVER_FILES = "$env:SystemRoot\System32\DriverStore\FileRepository\<nvidia_icd_dir>\nv-vk64.json"
.\build\inferpeak.exe --backend vulkan --list-devices
.\build\inferpeak.exe --backend vulkan --vulkan-device 0 --calibrate --profile-dir .\build --json .\build\bench_report.json
```

## Reference Profile (RTX 5070 Ti Laptop GPU)

![Dual-backend calibration ceilings on RTX 5070 Ti Laptop GPU](docs/profile_rtx5070ti.svg)

See [Profile a DiT denoising step](docs/dit-roofline.md) to compare a model step with measured ceilings. Missing measurements may appear as `null` in reports or be omitted from optional profile fields. Vulkan times submissions until the fence signals when hardware queue timestamps are unavailable.

`vram_total_mb` and `host_ram_mb` in `device_profile.v1` and `estimate` represent **static physical capacities**, not live OS or Windows WDDM usable budgets after desktop/driver reserve. Pass `--vram-reserve-mb <MiB>` / `--ram-reserve-mb <MiB>` to `inferpeak estimate` (default `0`) when modeling reserved headroom.

## `device_profile.v1` Field Consumers

| Group | Fields | Consumer |
| --- | --- | --- |
| Identity & static capacity | `schema_version`, `generated_at`, `device_name`, `device_index`, `device_uuid`, `backend`, `compute_capability`, `sm_count`, `vram_total_mb`, `host_ram_mb` | FusionRT runtime matching/placement & `estimate` (static physical capacity) |
| Bandwidth & cache hierarchy | `measured_hbm_bw_gbps`, `measured_vram_copy_bw_gbps`, `measured_l2_bw_gbps`, `empirical_l1_kb`, `empirical_l2_bytes`, `reported_l2_bytes`, `heuristic_l2_bytes`, `l2_size_bytes`, `l2_size_heuristic`, `l2_size_empirical`, `l2_size_source` | FusionRT cost model & `kernprobe` roofline |
| Compute ceilings | `measured_fp16_tc_tflops`, `measured_int8_tc_tflops`, `measured_fp32_tflops`, `measured_bf16_tc_tflops`, `measured_fp8_tc_tflops`, `measured_fp4_tc_tflops`, `measured_dp4a_tops` (omitted when unmeasured), `measured_dp4a_gemv_gbps` | FusionRT cost model, `estimate`, & `kernprobe` roofline |
| Launch, host, PCIe & storage | `launch_floor_us`, `graph_replay_us`, `recommend_cuda_graph`, `cpu_ddr_bw_gbps`, `cpu_q4_gemv_gbps`, `pcie_h2d_gbps`, `pcie_d2h_gbps`, `pcie_latency_us`, `pcie_h2d_latency_us`, `pcie_d2h_latency_us`, `pcie_latency_source` (`cuda_event`, `vulkan_timestamp`, `host_fence`, or `mixed`), `storage` | FusionRT offload/graph heuristics & `estimate`; `pcie_latency_source` documents timer scope across backends |
| Calibration & MMQ tuning | `calibrated`, `preferred_gemv_warps`, `preferred_gemv_rows_per_warp`, `preferred_mmq_tile_m`, `preferred_mmq_tile_n`, `preferred_vk_gemv_rows`, `vk_supports_int_dot`, `mmq_crossover_m`, `mmq_implementation`, `mmq_measurements` | FusionRT runtime kernel selection |
| Display aliases | `empirical_l2_cliff_bytes`, `optimal_gemv_geometry` | `kernprobe` workbench display metadata only |

For overlapping resource demands and serial dependencies, [compare a workload against strict and calibrated time bounds](docs/bounds.md) offline (`inferpeak/bounds.py` is the core utility).

The [policy forecasts and allocation constraints](docs/objective.md) tools (`inferpeak/objective.py`, `inferpeak/split.py`) are experimental offline scenario utilities and are not wired into runtime policy.

## Ecosystem

[fusionrt](https://github.com/losewayy/fusionrt) · [fusionrt WebUI](https://github.com/losewayy/fusionrt/tree/main/webui) · [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) · [kernprobe](https://github.com/losewayy/kernprobe)

## License

MIT ([LICENSE](LICENSE))
