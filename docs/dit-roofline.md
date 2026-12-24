# Diffusion step roofline

English | [简体中文](dit-roofline.zh-CN.md)

Use the native CUDA profiler to measure the hardware, then run the step analyzer in the Python environment that already runs the model. No C++ extension or model-specific configuration is required. The Python entry point needs PyTorch with CUDA activity profiling (Kineto/CUPTI) and CUDA UUID support; the tested version is PyTorch 2.11. The UUID must match even if the CUDA ordinal differs between environments.

Run the following from the inferpeak checkout in PowerShell. The example uses a single-config build and CUDA device 0. With a Visual Studio multi-config build, use `.\build\Release\inferpeak.exe`.

```powershell
.\build\inferpeak.exe --backend cuda --device 0 --calibrate --export-profile build/device_profile.cuda.json
python -m inferpeak.dit run --help
```

Calibration measures GPU DRAM read bandwidth (`measured_hbm_bw_gbps`, including GDDR devices), pinned H2D bandwidth, and dense Tensor Core GEMM ceilings. The floating-point probes time the best of the available cuBLASLt heuristic candidates for a 4096³ GEMM (FP32 accumulation; E4M3 with tensorwide scales and NVFP4 E2M1 with block-16 scales for FP8 and FP4). Unsupported precisions have no ceiling. Run calibration and the step with other GPU compute idle; these are measured references, not spec-sheet peaks.

## PyTorch or ComfyUI

Given a warmed PyTorch model and one step's inputs:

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

The callable is executed once and its output is returned unchanged. It can also enclose a complete solver step if that is the desired scope. For a standalone CLI, expose a factory that loads the model and inputs and returns the zero-argument step callable. Put the factory module on `PYTHONPATH` and run:

```powershell
python -m inferpeak.dit run --factory my_workload:make_step --profile build/device_profile.cuda.json --json build/step.json
```

For a ComfyUI node or runner, put this checkout on `PYTHONPATH`. Adjust the profile and output paths relative to the runner’s working directory or use absolute paths. Pass the returned `MODEL` to the sampler:

```python
from inferpeak.dit import with_comfyui_roofline

profiled_model = with_comfyui_roofline(
    model, "build/device_profile.cuda.json",
    evaluation=1, json_path="build/step.json",
)
# Return (profiled_model,) from a node with a MODEL output.
```

Here `evaluation=1` selects the second invocation. The adapter clones the patcher and captures exactly one zero-based `PREDICT_NOISE` invocation (including its conditioning batches/CFG). An evaluation is not necessarily a whole solver step: some solvers call the denoiser more than once per step. The wrapper is one-shot for the returned clone and does not replay the sample. It does not include model loading, offloads launched before the chosen evaluation, or VAE decode.

CUDA activity is included when the trace links it to a launch or operator inside the measured invocation. Work on side streams can finish after the invocation returns. The report gives an event count and interval union for activity on the selected device that could not be linked to the invocation. Opaque FusionRT scopes labeled `fusionrt::linear`, `fusionrt::attention`, and `fusionrt::attention_int8_qk_fp8_pv` contribute category time without an assumed FLOP or byte count. The mixed attention scope includes its input packing and reductions.

## Read the report

- **GPU ms** is the union of CUDA kernel/copy activity intervals for the category, across streams. The total CUDA-active time is a union too. Category times and their percentages of profiled wall time can overlap; use `category_overlap_ms` and `wall_minus_gpu_active_ms` to see overlap and unaccounted wall time. The separate CUDA-event span is on the calling stream and is not the sum of work on all streams.
- **Linear GEMM** includes eager linear/matmul kernels, including recognized scaled matmul. **Self/Cross Attention** groups SDPA and identifiable fused attention; it shows Q/KV lengths in JSON rather than guessing self/cross semantics from equal sequence lengths. An SDPA range owns its nested ops so its matmuls aren't counted again. **Host-to-Device Offload** includes all observed H2D DMA (not necessarily weights). Host copy API time is reported separately. Copy wait counts only the overlap with DMA when a later host synchronization has a stream, event, or blocking ATen copy dependency.
- **TFLOP/s** is algorithmic work divided by category GPU-active time: GEMM counts `2*M*N*K` per batch and SDPA counts the dense equivalent of QKᵀ and PV, not softmax. Masked/sparse attention can execute less than its dense-equivalent FLOP count. For mixed precisions, **% TC** compares the sum of the ideal times at the respective measured GEMM ceilings to the actual category time.
- **GB/s** uses PCIe payload for H2D; elsewhere it estimates logical input/output tensor traffic. It is not measured DRAM traffic and does not account for cache hits, repeated tiled reads or workspace traffic. The ridge diagnosis compares modeled compute and memory times, not hardware counters. A category can be the largest time consumer while still running far below its modeled roof.
- Opaque or compiled kernels can be timed but may have no attributable shape or precision. Explicit SDPA scopes and named attention kernels are recognized; arbitrary decomposed einsum/BMM sequences without a semantic scope are not assumed to be attention. Unknown work or a missing ceiling yields JSON `null`, not a rate of zero. CUDA graph replays may lack operator attribution. Shape collection can retain tensor references temporarily; allow VRAM headroom. Profile a single CUDA device from one process, with no nested profiler.

## Synthetic attention

`attention` runs random dense, noncausal SDPA at the supplied shape; the CLI does not encode model names. It allows only fused backends to avoid quadratic materialization at long lengths. The JSON records sample times and actual kernel names. These runs isolate attention; they do not measure a full model or its offload time.

```powershell
$py = 'python'
& $py -m inferpeak.dit attention --profile build/device_profile.cuda.json --heads 56 --head-dim 128 --length 22000 --dtype bf16 --warmup 3 --samples 5 --json build/dit-h3.json
& $py -m inferpeak.dit attention --profile build/device_profile.cuda.json --heads 32 --head-dim 64 --length 8000 --dtype fp16 --warmup 3 --samples 5 --json build/dit-sol-vae.json
```

### RTX 5070 Ti Laptop validation

Windows WDDM, `sm_120`, CUDA 13.4 / VS 2026 Build Tools for the native profiler, PyTorch 2.11.0+cu130 in the ComfyUI venv. The native reference measured 622.85 GB/s DRAM and 14.34 GB/s pinned H2D; FP16/BF16/FP8/FP4 measured 54.83/55.89/224.44/392.81 TFLOP/s. Both shapes used PyTorch's fused memory-efficient CUTLASS SDPA backend (as observed in the trace).

| Attention shape (batch 1) | GPU ms (median of 5) | Achieved TFLOP/s | % measured TC peak | Diagnosis |
| --- | ---: | ---: | ---: | --- |
| MiniMax-H3 shape: H=56, D=128, L=22000, BF16 | 620.04 | 22.38 | 40.04% | Compute side of the modeled ridge; below roof |
| Sol VAE shape: H=32, D=64, L=8000, FP16 | 19.38 | 27.05 | 49.33% | Compute side of the modeled ridge; below roof |

These are single attention-call measurements, not full-model step or VAE decode measurements.
