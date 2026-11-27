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

Use `--probe-profile device_profile.json` for standalone CUDA or CPU calibration. Use `--export-profile device_profile.json` to export measurements from the requested benchmark suites. `inferpeak estimate --profile device_profile.json` reads an existing profile.

The CUDA model estimate describes a single-session trunk without speculative decoding. It includes KV page reservations, page tables and persistent decode buffers. Transient prefill scratch and memory already occupied by other processes can further reduce available capacity.

## License

MIT ([LICENSE](LICENSE))
