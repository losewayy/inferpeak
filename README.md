# inferpeak

Cross-backend Roofline and microarchitecture hardware profiler for CUDA, Vulkan, and CPU.

English | [简体中文](README.zh-CN.md)

`inferpeak` measures real device memory bandwidth, L1/L2 cache transition cliffs, kernel launch floors, and compute ceilings—exporting UUID-bound calibration files (`device_profile.cuda.json`, `device_profile.vulkan.json`) that guide [fusionrt](https://github.com/losewayy/fusionrt) memory placement and [kernprobe](https://github.com/losewayy/kernprobe) roofline analysis.

```mermaid
flowchart LR
    P["inferpeak --calibrate --profile-dir ./out"] --> C["device_profile.cuda.json<br/>device_profile.vulkan.json"]
    P --> R["inferpeak.json + HTML Roofline Report"]
    C --> E["inferpeak estimate --gguf model.gguf"]
    C --> F["fusionrt cost_model / kernprobe"]
```

## Quick Start

```bash
# Build (CMake 3.24+, C++20; CUDA and Vulkan optional)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Calibrate CUDA and save to device_profile.cuda.json
./build/inferpeak --backend cuda --device 0 --calibrate --profile-dir ./build --json inferpeak.json

# Estimate single-session VRAM and latency on a GGUF file
./build/inferpeak estimate --gguf /path/to/model.gguf --profile ./build/device_profile.cuda.json
```

Pass the same file to FusionRT with `--profile ./build/device_profile.cuda.json` and to `python -m kernprobe roofline --profile ./build/device_profile.cuda.json --trace ops.json --backend cuda`. Use an absolute path when switching directories. Exporting a backend-specific file leaves any older `device_profile.json` in place. FusionRT checks the backend-specific file before the legacy filename in each search directory. Pin the same file on both sides of an engine A/B run.

### Pinning Vulkan to a discrete GPU on Windows

If an integrated GPU is also present, filter Vulkan ICDs with `VK_DRIVER_FILES` before listing devices or calibrating `device_profile.vulkan.json` so `--profile-dir` keeps both profiles cleanly separated:

```powershell
$env:VK_DRIVER_FILES = 'C:\Windows\System32\DriverStore\FileRepository\<nvidia_icd_dir>\nv-vk64.json'
.\build\inferpeak.exe --backend vulkan --list-devices
.\build\inferpeak.exe --backend vulkan --vulkan-device 0 --calibrate --profile-dir .\build --json bench_report.json
```

## Reference Profile (RTX 5070 Ti Laptop GPU)

![Dual-backend calibration ceilings on RTX 5070 Ti Laptop GPU](docs/profile_rtx5070ti.svg)

Also supports DiT denoising-step roofline profiling ([docs/dit-roofline.md](docs/dit-roofline.md)). Unsupported metrics emit `null` rather than guesses, and Vulkan uses submit-to-fence timing when hardware queue timestamps are absent.

For overlapping resource demands and serial dependencies, [compare a workload against strict and calibrated time bounds](docs/bounds.md) offline.
Use [policy forecasts and allocation constraints](docs/objective.md) to compare speculative policies or rule out infeasible work splits.

## Ecosystem

[fusionrt](https://github.com/losewayy/fusionrt) · [fusionrt WebUI](https://github.com/losewayy/fusionrt/tree/main/webui) · [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) · [kernprobe](https://github.com/losewayy/kernprobe)

## License

MIT ([LICENSE](LICENSE))
