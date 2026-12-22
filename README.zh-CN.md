# inferpeak

面向 CUDA、Vulkan 与 CPU 的跨后端 Roofline 与微架构硬件测速工具。

[English](README.md) | 简体中文

`inferpeak` 实测设备的显存与内存带宽、L1/L2 缓存阶梯拐点、Kernel 启动下限及峰值算力，输出绑定物理卡 UUID 的校准档案（`device_profile.cuda.json` / `device_profile.vulkan.json`），直接驱动 [fusionrt](https://github.com/losewayy/fusionrt) 的分层卸载与 [kernprobe](https://github.com/losewayy/kernprobe) 的算子 Roofline 归因。

```mermaid
flowchart LR
    P["inferpeak --calibrate --profile-dir ./out"] --> C["device_profile.cuda.json<br/>device_profile.vulkan.json"]
    P --> R["inferpeak.json + HTML Roofline 报告"]
    C --> E["inferpeak estimate --gguf model.gguf"]
    C --> F["fusionrt 成本模型 / kernprobe"]
```

## 快速上手

```bash
# 编译与测试（CMake 3.24+，C++20；CUDA 与 Vulkan 可选）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# 标定 CUDA 并导出至 device_profile.cuda.json
./build/inferpeak --backend cuda --device 0 --calibrate --profile-dir ./build --json inferpeak.json

# 基于实测画像估算 GGUF 单会话显存与耗时
./build/inferpeak estimate --gguf /path/to/model.gguf --profile ./build/device_profile.cuda.json
```

运行 FusionRT 时用 `--profile ./build/device_profile.cuda.json` 指定同一份档案。分析算子时运行 `python -m kernprobe roofline --profile ./build/device_profile.cuda.json --trace ops.json --backend cuda`。切换工作目录后请使用绝对路径。按后端导出不会覆盖旧的 `device_profile.json`，FusionRT 在每个搜索目录内优先选择对应后端的文件。比较引擎版本时，A/B 两侧应显式指定同一份档案。

### Windows 双显卡锁定 NVIDIA Vulkan 独显

存在核显时，通过 `VK_DRIVER_FILES` 限定 NVIDIA ICD 后再执行 `--list-devices` 与 `--calibrate`，配合 `--profile-dir` 即可互不覆盖地生成双后端画像：

```powershell
$env:VK_DRIVER_FILES = 'C:\Windows\System32\DriverStore\FileRepository\<nvidia_icd_dir>\nv-vk64.json'
.\build\inferpeak.exe --backend vulkan --list-devices
.\build\inferpeak.exe --backend vulkan --vulkan-device 0 --calibrate --profile-dir .\build --json bench_report.json
```

## 实测画像参考（RTX 5070 Ti Laptop GPU）

![RTX 5070 Ti 双后端硬件画像对比](docs/profile_rtx5070ti.svg)

另支持 DiT 去噪单步 Roofline 采集（[docs/dit-roofline.md](docs/dit-roofline.md)）；硬件不支持的指标在 JSON 中记录为 `null` 不做推测，Vulkan 无硬件时间戳时回退至 submit-to-fence 计时。

对于可能并行的多项资源开销和串行依赖，可[离线计算任务的严格耗时下界与校准参考值](docs/bounds.md)。
还可以[比较投机策略的预计耗时，计算资源分配的可行范围](docs/objective.md)，提前排除超出时间预算的方案。

## 生态项目

[fusionrt](https://github.com/losewayy/fusionrt) · [fusionrt WebUI](https://github.com/losewayy/fusionrt/tree/main/webui) · [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT) · [kernprobe](https://github.com/losewayy/kernprobe)

## License

MIT（见 [LICENSE](LICENSE)）
