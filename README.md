# inferpeak

Experimental C++20 CLI for measuring GPU and CPU memory bandwidth, cache sizes, and compute throughput (CUDA, Vulkan, CPU).

This is an early personal research project. I use it to collect empirical device profiles for [fusionrt](https://github.com/losewayy/fusionrt) and [kernprobe](https://github.com/losewayy/kernprobe).

## Scope

- Microbenchmarks for memory transfer, cache hierarchy, kernel launch overhead, and GEMM/GEMV shapes.
- Exports JSON/HTML reports and a simple `device_profile.json` file.
- Basic GGUF memory and bandwidth ceiling estimation (`inferpeak estimate --gguf <path>`).

## Build

Requires CMake 3.24+ and a C++20 compiler (CUDA and Vulkan are optional and auto-detected).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

```bash
./build/inferpeak --backend cuda --quick --json inferpeak.json --export-profile device_profile.json
```

Mostly tested on Windows with CUDA (`sm_120`) and Vulkan.

## License

MIT ([LICENSE](LICENSE))
