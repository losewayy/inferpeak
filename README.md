# inferpeak

Cross-backend Roofline and microarchitecture hardware profiler for CUDA, Vulkan, and CPU.

English | [简体中文](README.zh-CN.md)

`inferpeak` measures real device memory bandwidth, cache transition cliffs, kernel launch overhead, and compute ceilings, exporting UUID-bound hardware calibration profiles (`device_profile.cuda.json`, `device_profile.vulkan.json`) used by [fusionrt](https://github.com/losewayy/fusionrt) for layer/MoE scheduling and [kernprobe](https://github.com/losewayy/kernprobe) for operator roofline analysis.

## Capabilities

- **Memory & Cache Probes**: Sweeps H2D/D2H/D2D transfers, L1/L2 cache ladders to pinpoint effective L2 capacity, single-launch overhead, and CUDA Graph replay floor.
- **Compute & Quantized Kernel Ceilings**: Profiles `FP32`, `FP16`/`BF16`, `FP8`, `FP4`, `INT8`, Vulkan cooperative matrices, quantized GEMV/MMQ sweep curves, and host CPU DDR/AVX GEMV throughput.
- **Profile Export & Session Estimator**: Emits `inferpeak.json`, standalone HTML reports, and per-backend JSON profiles (`--profile-dir`). Includes `inferpeak estimate --gguf <path>` for static session memory/latency bounds and DiT step roofline tracing ([docs/dit-roofline.md](docs/dit-roofline.md)).

## Build & Quick Start

Requires CMake 3.24+ and a C++20 compiler. CUDA (`native` by default) and Vulkan (`VULKAN_SDK` + `glslc`) are optional.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Dual-backend calibration

Pass `--profile-dir` with a single backend to write `device_profile.cuda.json` and `device_profile.vulkan.json` side by side without overwriting:

```bash
# CUDA profile
./build/inferpeak --backend cuda --device 0 --calibrate --profile-dir ./build --json inferpeak.json

# GGUF single-session memory and compute estimate
./build/inferpeak estimate --gguf /path/to/model.gguf --profile ./build/device_profile.cuda.json
```

On Windows systems with an integrated GPU alongside a discrete NVIDIA GPU, restrict Vulkan loader ICD discovery with `VK_DRIVER_FILES` so the discrete GPU is benchmarked:

```powershell
$env:VK_DRIVER_FILES = 'C:\Windows\System32\DriverStore\FileRepository\nvtfi.inf_amd64_207c3c72885a8afe\nv-vk64.json'
.\build\inferpeak.exe --backend vulkan --list-devices
.\build\inferpeak.exe --backend vulkan --vulkan-device 0 --calibrate --profile-dir .\build --json bench_report.json
```

Use `--device` / `--vulkan-device` with the post-filter index; `inferpeak` prints the chosen physical adapter before sampling.

## Reference Profile (RTX 5070 Ti Laptop GPU)

| Backend | Adapter / UUID | Peak BW | Peak Compute | Launch Floor | Profile Output |
|---|---|---:|---:|---:|---|
| CUDA (`sm_120`) | RTX 5070 Ti Laptop (`584fd09f-...`) | `645.6 GB/s` | `FP16 55.06` / `FP8 222.18` / `FP4 389.67 TFLOP/s` | `10.20 us` (Graph `0.45 us`) | `device_profile.cuda.json` |
| Vulkan (NVIDIA ICD) | RTX 5070 Ti Laptop (`584fd09f-...`) | `625.7 GB/s` | `FP16 Coop 13.59` / `INT8 Coop 19.15 TFLOP/s` | `73.60 us` | `device_profile.vulkan.json` |

## Notes

- Unsupported hardware capabilities (e.g., cooperative matrix shapes absent on integrated GPUs) are recorded as JSON `null` rather than extrapolated.
- `inferpeak estimate` models non-speculative single sessions with uniform MoE routing.
- Vulkan falls back to submit-to-fence timing when queue hardware timestamps are unavailable.

## Related projects

- [fusionrt](https://github.com/losewayy/fusionrt) · [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) · [fusionrt-ui](https://github.com/losewayy/fusionrt-ui) · [kernprobe](https://github.com/losewayy/kernprobe)

## License

MIT ([LICENSE](LICENSE))
