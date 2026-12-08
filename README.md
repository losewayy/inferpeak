# inferpeak

Experimental C++20 hardware profiler for measuring GPU and CPU memory bandwidth, cache sizes, and compute throughput across CUDA, Vulkan, and CPU (WIP).

English | [简体中文](README.zh-CN.md)

This is an early personal research tool used to collect `device_profile.json` calibrations for [fusionrt](https://github.com/losewayy/fusionrt) and [kernprobe](https://github.com/losewayy/kernprobe), primarily tested on Windows (`sm_120` CUDA and Vulkan).

## Related projects (all WIP)

- [fusionrt](https://github.com/losewayy/fusionrt): LLM inference engine consuming `device_profile.json`.
- [kernprobe](https://github.com/losewayy/kernprobe): Differential testing and operator roofline inspection tool.
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT): ComfyUI node extension built on `fusionrt_ops`.

## Scope

- **Hardware probes**: Memory transfer (H2D/D2H/D2D), L2 transition probing, kernel launch overhead, and measured GEMM/GEMV throughput (`FP16`, `INT8`, `DP4A`, `Q4`/`Q8` cold bandwidth, optional fusionrt MMQ calibration via `--mmq-measurements`).
- **Profile export**: Writes `inferpeak.json`, standalone HTML reports, and UUID-bound `device_profile.json`.
- **Diffusion step roofline**: Profiles a single PyTorch/ComfyUI denoiser evaluation against measured CUDA ceilings. See [Diffusion step profiling](docs/dit-roofline.md).
- **GGUF estimation**: Single-session memory, bandwidth, and compute bound estimation (`inferpeak estimate --gguf <path>`), including KV pages, GDN states, and hybrid CPU/GPU MoE transfer overhead.

## Build and run

Requires CMake 3.24+ and a C++20 compiler. CUDA (`native` by default, or `-DCMAKE_CUDA_ARCHITECTURES=...` / `-DINFERPEAK_ENABLE_CUDA=OFF`) and Vulkan (`VULKAN_SDK` + `glslc`) are optional. CPU kernels dispatch AVX2 / FMA / F16C when supported by host and OS.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Examples:

```bash
./build/inferpeak --backend cuda --quick --json inferpeak.json --profile-dir ./build
./build/inferpeak --backend vulkan --vulkan-device 1 --calibrate --profile-dir ./build --json bench_report.json
./build/inferpeak estimate --gguf /path/to/model.gguf --profile ./build/device_profile.cuda.json
```

Use `--profile-dir` with one backend and an existing directory to keep separate
profiles, such as `device_profile.cuda.json` and `device_profile.vulkan.json`.
When more than one device is visible, select an index with `--device` or
`--vulkan-device` instead of exporting an ambiguous profile. On Windows, a
PowerShell example for NVIDIA Vulkan is:

```powershell
$env:VK_DRIVER_FILES = 'C:\path\to\nv-vk64.json'
.\build\inferpeak.exe --backend vulkan --list-devices
.\build\inferpeak.exe --backend vulkan --vulkan-device 0 --calibrate --profile-dir .\build
```

Use the index reported after setting `VK_DRIVER_FILES`; it need not match the
CUDA index. The CLI prints which physical Vulkan adapter it benchmarks.

## Notes and limits

- Unavailable hardware metrics (such as unsupported cooperative matrix types on integrated GPUs) are emitted as JSON `null` rather than extrapolated values.
- `inferpeak estimate` models a non-speculative single session and uniform MoE routing; runtime dynamic cache admission depends on trace history and is outside the static estimate.
- Vulkan transfer timings use submit-to-fence fallback when queue timestamps are unavailable; `pcie_*` counters on integrated GPUs reflect shared-memory transfers.

## License

MIT ([LICENSE](LICENSE))
