# 扩散模型单步 Roofline 分析

[English](dit-roofline.md) | 简体中文

先用原生 CUDA 工具校准硬件，再到已经能运行模型的 Python 环境里分析单步耗时。无需额外编译 C++ 扩展或为特定模型写配置。Python 入口要求 PyTorch 支持 CUDA 活动分析（Kineto/CUPTI）和 CUDA UUID，已验证的版本为 PyTorch 2.11。两个环境中的 CUDA 设备编号可以不同，UUID 必须一致。

在 inferpeak 仓库根目录用 PowerShell 执行以下命令。示例使用单配置构建和编号为 0 的 CUDA 设备。若用 Visual Studio 多配置构建，请改用 `.\build\Release\inferpeak.exe`。

```powershell
.\build\inferpeak.exe --backend cuda --device 0 --calibrate --export-profile build/device_profile.cuda.json
python -m inferpeak.dit run --help
```

校准会测量 GPU 显存读取带宽（`measured_hbm_bw_gbps`，也适用于 GDDR）、锁页内存到显卡的传输带宽（H2D）以及 Tensor Core 稠密矩阵乘法（GEMM）的算力上限。浮点探针运行 4096³ GEMM，采用 cuBLASLt 启发式候选中实测最快的结果。累加用 FP32，FP8 使用 E4M3 和张量级缩放，FP4 使用 NVFP4 E2M1 和每 16 个元素一组的缩放。不支持的精度没有上限数据。校准与单步分析时请让其他 GPU 计算保持空闲，这些数字是实测参考值，与规格表峰值有别。

## PyTorch 或 ComfyUI

假设已预热 PyTorch 模型，并备好一个步骤的输入：

```python
import torch
from inferpeak.dit import format_table, measure_step

with torch.inference_mode():
    result, report = measure_step(
        lambda: model(latents, timestep, **conditioning),
        "build/device_profile.cuda.json",
        device=latents.device,
        trace_path="build/step-trace.json",  # optional Chrome trace
    )
print(format_table(report))
```

工具只执行一次传入的函数，原样返回它的输出。如果要测完整求解器步骤，也可以把整步放入函数。使用独立命令行时，先提供一个工厂函数，由它加载模型与输入，并返回无需参数的单步函数。把工厂所在模块加入 `PYTHONPATH` 后运行：

```powershell
python -m inferpeak.dit run --factory my_workload:make_step --profile build/device_profile.cuda.json --json build/step.json
```

在 ComfyUI 节点或运行器里使用时，将本仓库根目录加入 `PYTHONPATH`。根据运行器的工作目录调整校准文件与输出路径，或改用绝对路径。将返回的 `MODEL` 交给采样器：

```python
from inferpeak.dit import with_comfyui_roofline

profiled_model = with_comfyui_roofline(
    model, "build/device_profile.cuda.json",
    evaluation=1, json_path="build/step.json",
)
# Return (profiled_model,) from a node with a MODEL output.
```

这里的 `evaluation=1` 表示第二次调用。适配器克隆模型补丁管理器（patcher），只采集从零开始计数的指定一次 `PREDICT_NOISE` 调用，包括其中的条件批次和 CFG。一次评估未必覆盖完整求解器步骤，有些求解器每步会调用多次去噪器。返回的克隆只采集一次，不会重放采样过程。测量不包括模型加载、所选评估前已发起的卸载或 VAE 解码。

只有当追踪记录能将某项 CUDA 活动关联到本次调用内的启动操作或算子时，才计入本次调用。其他流上的工作可能在调用返回后才完成。对于所选设备上无法关联的活动，报告会单列事件数以及活动区间并集的时长。标注为 `fusionrt::linear`、`fusionrt::attention`、`fusionrt::attention_int8_qk_fp8_pv` 的 FusionRT 黑盒区间计入对应类别的耗时，但不推测运算量或字节数。混合精度注意力的计时包含输入打包与归约。

## 如何阅读报告

- **GPU ms** 是该类别在各条流上的 CUDA 内核与拷贝活动区间并集的时长。总 CUDA 活跃时间也按并集计算。各类别耗时及其占总测量时间的比例可能重叠。查看 `category_overlap_ms` 和 `wall_minus_gpu_active_ms` 可了解重叠时长及未被 GPU 活动覆盖的时间。另列的 CUDA 事件跨度只测调用流，不等于所有流的工作时长之和。
- **Linear GEMM** 包含即时执行的线性层和矩阵乘法内核，也包括能识别的带缩放矩阵乘法。**Self/Cross Attention** 汇总 SDPA 和可识别的融合注意力，JSON 中列出 Q 和 KV 长度，不根据序列是否等长猜测是自注意力还是交叉注意力。SDPA 内的算子归入 SDPA，矩阵乘法不会重复计算。**Host-to-Device Offload** 包含观察到的全部 H2D DMA，传输内容未必是权重。主机端拷贝 API 耗时单列。仅当后续主机同步依赖流、事件或阻塞式 ATen 拷贝时，才把等待与 DMA 重叠的时间计为拷贝等待。
- **TFLOP/s** 是算法运算量除以该类别的 GPU 活跃时间。GEMM 每批按 `2*M*N*K` 计，SDPA 按 QKᵀ 和 PV 的稠密等效运算量计，不含 softmax。掩码或稀疏注意力的实际运算量可能更少。混合精度下，**% TC** 将各精度按实测 GEMM 上限推算的理想耗时相加，再与该类别实际耗时比较。
- **GB/s** 对 H2D 使用 PCIe 有效载荷，其他类别则按输入输出张量的逻辑流量估算。该估计未直接测量显存流量，也没有计入缓存命中、分块重复读取或工作区访问。Roofline 拐点分析比较模型推算的计算与访存耗时，不使用硬件计数器。占时最多的类别依然可能远低于模型估算的上限。
- 黑盒内核或编译后的内核可以计时，但未必能确定形状或精度。工具识别明确标注的 SDPA 区间和具名注意力内核，不把缺少语义标注的任意 einsum/BMM 序列视作注意力。运算量未知或缺少上限时，JSON 对应字段为 `null`，不代表速率为零。CUDA Graph 重放可能缺少算子归属。采集形状时可能暂时持有张量引用，请预留显存。一次仅用一个进程分析一张 CUDA 设备，不要嵌套使用分析器。

## 单独测试注意力

`attention` 用随机输入按指定形状执行稠密、非因果 SDPA，命令行无需指定模型名称。为避免长序列产生平方级中间存储，仅允许融合后端。JSON 记录各次耗时和实际内核名称。这些测试只测注意力，不涵盖完整模型和卸载耗时。

```powershell
$py = 'python'
& $py -m inferpeak.dit attention --profile build/device_profile.cuda.json --heads 56 --head-dim 128 --length 22000 --dtype bf16 --warmup 3 --samples 5 --json build/dit-h3.json
& $py -m inferpeak.dit attention --profile build/device_profile.cuda.json --heads 32 --head-dim 64 --length 8000 --dtype fp16 --warmup 3 --samples 5 --json build/dit-sol-vae.json
```

### RTX 5070 Ti Laptop 验证结果

测试环境为 Windows WDDM、`sm_120`，原生分析工具用 CUDA 13.4 与 VS 2026 Build Tools 编译，ComfyUI 虚拟环境使用 PyTorch 2.11.0+cu130。原生校准测得显存带宽 622.85 GB/s、锁页 H2D 带宽 14.34 GB/s，FP16、BF16、FP8、FP4 算力分别为 54.83、55.89、224.44、392.81 TFLOP/s。追踪记录显示两组形状均使用 PyTorch 节省显存的 CUTLASS 融合 SDPA 后端。

| 注意力形状（批大小 1） | GPU 耗时（5 次中位数，ms） | 实测 TFLOP/s | 占实测 Tensor Core 峰值 | 诊断 |
| --- | ---: | ---: | ---: | --- |
| MiniMax-H3：H=56，D=128，L=22000，BF16 | 620.04 | 22.38 | 40.04% | 位于拐点的计算受限侧，低于模型上限 |
| Sol VAE：H=32，D=64，L=8000，FP16 | 19.38 | 27.05 | 49.33% | 位于拐点的计算受限侧，低于模型上限 |

表中数字只对应一次注意力调用，不能代表完整模型的单步耗时或 VAE 解码耗时。
