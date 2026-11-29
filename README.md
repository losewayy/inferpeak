# inferpeak

Experimental C++20 CLI for measuring GPU and CPU memory bandwidth, cache sizes, and compute throughput (CUDA, Vulkan, CPU).

This is an early personal research project. I use it to collect empirical device profiles for [fusionrt](https://github.com/losewayy/fusionrt) and [kernprobe](https://github.com/losewayy/kernprobe).

## Scope

- Microbenchmarks for memory transfer, cache hierarchy, kernel launch overhead, and GEMM/GEMV shapes.
- Exports JSON/HTML reports and a simple `device_profile.json` file.
- Basic GGUF memory and bandwidth ceiling estimation (`inferpeak estimate --gguf <path>`).

## Build

Requires CMake 3.24+ and a C++20 compiler. With MSVC, configure from an initialized x64 developer shell. The CPU backend starts on the baseline ISA and dispatches its SIMD kernels when the CPU provides AVX2, FMA and F16C and the OS enables AVX register state.

CUDA requires a toolkit with C++20 support and a compatible driver and GPU. The build targets the GPUs visible at configuration time (`native`). For cross-building or building without a visible GPU, pass an explicit target such as `-DCMAKE_CUDA_ARCHITECTURES=120`, or disable CUDA with `-DINFERPEAK_ENABLE_CUDA=OFF`. Vulkan requires its SDK and `glslc`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

```bash
./build/inferpeak --backend cuda --quick --json inferpeak.json --export-profile device_profile.json
```

Mostly tested on Windows with CUDA (`sm_120`) and Vulkan.

Use `inferpeak --backend vulkan --device 1 --calibrate --export-profile device_profile.json --json bench_report.json` to run only the short profile probes and keep their benchmark measurements. `--probe-profile device_profile.json` is shorthand for `--calibrate --export-profile device_profile.json`. A normal run with `--export-profile` also records these races and fills in short probes for omitted suites. `inferpeak estimate --profile device_profile.json` reads an existing profile.

CUDA selects a Q4 GEMV layout from the cold timing race and records the Q8 layout race alongside it. Use `--mmq-measurements` with a production FusionRT tuned MMQ race to include measured candidates in a CUDA profile. Inferpeak checks the source GPU UUID and resolves stable geometry keys to the versioned numeric IDs accepted by FusionRT. Vulkan selects the lowest-median Q4 rows-per-workgroup layout, using packed integer dot products when available. The crossover is the first tested batch where tiled GEMM is faster, or zero when no measured point wins or cooperative GEMM is unavailable. The CUDA Graph recommendation compares eager submission and graph replay over the same 1,000 no-op nodes.

Vulkan transfer bandwidth uses one-way staged copies of 64 MiB (or the largest available smaller size). Upload and download each record a 4 KiB GPU time, with submit-to-fence timing on queues without usable timestamps. The legacy transfer latency field carries the mean of the two. On integrated GPUs, the `pcie_*` fields describe copies through shared system memory. Cooperative matrix throughput is zero when the required types are unavailable, including on the Radeon 610M proprietary driver where the reported support causes a crash.

The CUDA model estimate describes a single-session trunk without speculative decoding. It includes KV page reservations, page tables and persistent decode buffers. Transient prefill scratch and memory already occupied by other processes can further reduce available capacity. Hybrid decode assumes uniform expert placement and routing. It charges three device-to-host copies on every partially resident layer and a host-to-device result copy when a cold expert runs. The estimate adds GPU, transfer and CPU times serially, using 4 KiB timings as transfer startup estimates when available. Cache admissions depend on the route history and are outside this estimate. Prefill assumes causal text attention and uses the FP16 ceiling for CUDA online GQA on eligible layers from 512 tokens, including the F16-cache requirement at head width 512.

Each device's benchmark summary and exported profile come from the same measurements. L2 capacity records whether it came from a ladder transition, a device-reported size, or a heuristic. Heuristic capacity is shown for context. Cold-read and device-copy eligibility use only the backend's working-set minimum and a reported cache size when available. DP4A compute throughput in TOP/s and cold GEMV bandwidth in GB/s are separate measurements. An unavailable benchmark ceiling is emitted as JSON `null`.

## License

MIT ([LICENSE](LICENSE))
