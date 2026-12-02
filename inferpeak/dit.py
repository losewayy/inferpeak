"""Single-step diffusion roofline; run ``python -m inferpeak.dit --help``."""

import argparse
from collections import defaultdict
from gzip import open as gzip_open
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter
from uuid import UUID

from ._dit_trace import ATTENTION, ELEMENTWISE, LINEAR, OFFLOAD, OTHER, STEP_SCOPE, observations, union_us

CATEGORIES = (LINEAR, ATTENTION, OFFLOAD, ELEMENTWISE, OTHER)


def _positive(value):
    return value if type(value) in (int, float) and isfinite(value) and value > 0 else None


def _uuid(value):
    try:
        return str(UUID(str(value).lower().removeprefix("gpu-")))
    except ValueError:
        return None


def _read_profile(profile, props):
    if not isinstance(profile, dict):
        profile = json.loads(Path(profile).read_text(encoding="utf-8-sig"))
    if not isinstance(profile, dict) or profile.get("schema_version") != "device_profile.v1" or profile.get("backend") != "cuda":
        raise ValueError("expected a CUDA inferpeak device_profile.v1 (use --export-profile)")
    uuid = _uuid(getattr(props, "uuid", None))
    if not uuid or uuid != _uuid(profile.get("device_uuid")):
        raise ValueError("CUDA UUID mismatch or unavailable; export a profile for the same physical GPU and use PyTorch with CUDA UUID support")
    return {
        "device_uuid": uuid,
        "generated_at": profile.get("generated_at"),
        "hbm_gbps": _positive(profile.get("measured_hbm_bw_gbps")),
        "pcie_h2d_gbps": _positive(profile.get("pcie_h2d_gbps")),
        "tensor_core_tflops": {p: _positive(profile.get(f"measured_{p}_tc_tflops")) for p in ("fp16", "bf16", "fp8", "fp4")},
    }


def _summarize(category, ops, ceilings, wall_ms):
    gpu_ms = union_us(interval for op in ops for interval in op.gpu) / 1000
    all_flops = bool(ops) and all(op.work.flops is not None for op in ops)
    all_bytes = bool(ops) and all(op.work.logical_bytes is not None for op in ops)
    flops = sum(op.work.flops for op in ops) if all_flops else None
    size = sum(op.work.logical_bytes for op in ops) if all_bytes else None
    tc = ceilings["tensor_core_tflops"]
    bw = ceilings["pcie_h2d_gbps" if category == OFFLOAD else "hbm_gbps"]
    tflops = flops / (gpu_ms * 1e9) if flops is not None and gpu_ms else None
    gbps = size / (gpu_ms * 1e6) if size is not None and gpu_ms else None
    compute_ms = (sum(op.work.flops / (tc[op.work.precision] * 1e9) for op in ops)
                  if all_flops and all(tc.get(op.work.precision) for op in ops) else None)
    bandwidth_ms = size / (bw * 1e6) if size is not None and bw else None
    compute_pct = 100 * compute_ms / gpu_ms if compute_ms is not None and gpu_ms else None
    bw_pct = 100 * bandwidth_ms / gpu_ms if bandwidth_ms is not None and gpu_ms else None
    copy_wait_ms = sum(op.host_copy_wait_us for op in ops) / 1000
    if not ops:
        diagnosis = "not observed"
    elif category == OFFLOAD:
        diagnosis = "PCIe + host wait" if copy_wait_ms else "PCIe transfer"
    elif compute_ms is not None and bandwidth_ms is not None:
        if 0.8 * bandwidth_ms <= compute_ms <= 1.25 * bandwidth_ms:
            diagnosis = "near modeled ridge"
        else:
            diagnosis = "compute side of ridge" if compute_ms > bandwidth_ms else "memory side of ridge"
        if max(compute_pct, bw_pct) < 50:
            diagnosis += "; below roof"
    elif category == ELEMENTWISE:
        diagnosis = "logical traffic only" if size is not None else "incomplete traffic estimate"
    else:
        diagnosis = "no comparable roof"

    signatures = defaultdict(list)
    for op in ops:
        signatures[op.name, op.work.precision, tuple(op.work.shape.items())].append(op)
    details = []
    for (name, precision, shape), calls in signatures.items():
        work = calls[0].work
        details.append({
            "name": name, "precision": precision, "shape": dict(shape), "count": len(calls),
            "gpu_active_ms": union_us(i for call in calls for i in call.gpu) / 1000,
            "flops": sum(call.work.flops for call in calls) if work.flops is not None else None,
            "bytes": (sum(call.work.logical_bytes for call in calls)
                      if all(call.work.logical_bytes is not None for call in calls) else None),
            "kernel_examples": sorted({k for call in calls for k in call.kernels})[:3],
        })
    return {
        "category": category, "count": len(ops), "gpu_active_ms": gpu_ms, "wall_pct": 100 * gpu_ms / wall_ms,
        "flops": flops, "bytes": size,
        "bytes_kind": "PCIe payload" if category == OFFLOAD else "estimated logical tensor IO",
        "achieved_tflops": tflops, "tensor_core_peak_pct": compute_pct,
        "achieved_gbps": gbps, "bandwidth_peak_pct": bw_pct,
        "arithmetic_intensity_flops_per_byte": flops / size if flops is not None and size else None,
        "host_copy_api_ms": sum(op.host_copy_api_us for op in ops) / 1000 if category == OFFLOAD else None,
        "host_copy_wait_ms": copy_wait_ms if category == OFFLOAD else None,
        "diagnosis": diagnosis, "operators": sorted(details, key=lambda row: -row["gpu_active_ms"]),
    }


def _report(events, device, ceilings, wall_ms, stream_ms, *, scope=None):
    capture = observations(events, device, scope=scope)
    ops = capture.operators
    if not ops:
        if capture.unattributed:
            raise RuntimeError("no CUDA activity could be attributed to the step scope on the selected device")
        raise RuntimeError("no CUDA activity recorded on the selected device; run a CUDA step with a CUPTI-enabled PyTorch build")
    active_ms = union_us(interval for op in ops for interval in op.gpu) / 1000
    rows = [_summarize(cat, [op for op in ops if op.category == cat], ceilings, wall_ms) for cat in CATEGORIES]
    rows.sort(key=lambda row: -row["gpu_active_ms"])
    return {
        "schema_version": "dit_roofline.v1", "ceilings": ceilings,
        "timing": {
            "method": "Kineto/CUPTI CUDA activity events (category interval unions across streams)",
            "profiled_wall_ms": wall_ms, "current_stream_cuda_event_span_ms": stream_ms,
            "gpu_active_ms": active_ms,
            "unattributed_gpu_active_ms": union_us(capture.unattributed) / 1000,
            "unattributed_gpu_activity_count": len(capture.unattributed),
            "category_overlap_ms": max(0.0, sum(r["gpu_active_ms"] for r in rows) - active_ms),
            "wall_minus_gpu_active_ms": max(0.0, wall_ms - active_ms),
        },
        "largest_cuda_category": rows[0]["category"], "rows": rows,
        "work_model": "Dense-equivalent matmul FLOPs; estimated tensor IO, not DRAM counters. "
                      "Host copy API/wait time may overlap CUDA activity. Missing estimates/ceilings are null.",
    }


def measure_step(step, profile, *, device=None, trace_path=None):
    """Run a zero-arg step exactly once and return ``(output, report)``.

    Pass a warmed callable (for example ``lambda: model(x, timestep, **cond)``).
    It must launch in one process, on the selected CUDA device, and not be
    inside another profiler. The result and inference/autocast mode are preserved.
    ``profile`` is a CUDA device_profile.v1 path or an already parsed dict.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch and an available CUDA GPU are required")
    if isinstance(device, int):
        device = f"cuda:{device}"
    device = torch.device(device if device is not None else "cuda")
    if device.type != "cuda":
        raise ValueError("step roofline requires a CUDA device")
    index = torch.cuda.current_device() if device.index is None else device.index
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError(f"invalid CUDA device ordinal: {index}")
    props = torch.cuda.get_device_properties(index)
    ceilings = _read_profile(profile, props)
    _separate_paths(profile, trace_path)
    activity = torch.profiler.ProfilerActivity
    if activity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("PyTorch profiler CUDA activity support (CUPTI) is required")

    with torch.cuda.device(index), tempfile.TemporaryDirectory(prefix="inferpeak-") as temp:
        stream = torch.cuda.current_stream(index)
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        # Materialize the lazy events and drain prior work outside the trace.
        start.record(stream)
        stop.record(stream)
        torch.cuda.synchronize(index)
        with torch.profiler.profile(activities=[activity.CPU, activity.CUDA], record_shapes=True,
                                    acc_events=True) as profiler:
            t0 = perf_counter()
            start.record(stream)
            with torch.profiler.record_function(STEP_SCOPE):
                output = step()
            stop.record(stream)
            # Wait for side streams too. This wait is not charged to H2D.
            torch.cuda.synchronize(index)
            wall_ms = (perf_counter() - t0) * 1000
        stream_ms = start.elapsed_time(stop)
        path = Path(trace_path) if trace_path is not None else Path(temp) / "step.json"
        profiler.export_chrome_trace(str(path))
        open_trace = gzip_open if path.suffix == ".gz" else open
        with open_trace(path, "rt", encoding="utf-8") as trace:
            events = json.load(trace)["traceEvents"]
    report = _report(events, index, ceilings, wall_ms, stream_ms, scope=STEP_SCOPE)
    report["device"] = {"ordinal": index, "name": props.name, "compute_capability": f"sm_{props.major}{props.minor}"}
    report["pytorch_version"] = torch.__version__
    return output, report


def format_table(report):
    """Render a concise terminal table; % wall is non-additive across categories."""
    timing, ceiling = report["timing"], report["ceilings"]
    fmt = lambda value: "--" if value is None else f"{value:.2f}"
    peaks = ", ".join(f"{p.upper()} {fmt(v)}" for p, v in ceiling["tensor_core_tflops"].items())
    lines = [
        f'{report["device"]["name"]} | wall {timing["profiled_wall_ms"]:.2f} ms | '
        f'CUDA active {timing["gpu_active_ms"]:.2f} ms | outside CUDA activity {timing["wall_minus_gpu_active_ms"]:.2f} ms | '
        f'category overlap {timing["category_overlap_ms"]:.2f} ms',
        f'Measured ceilings: {peaks} TFLOP/s | DRAM {fmt(ceiling["hbm_gbps"])} | H2D {fmt(ceiling["pcie_h2d_gbps"])} GB/s',
        f'{"Category":24} {"GPU ms":>9} {"% wall":>8} {"TFLOP/s":>9} {"% TC":>7} {"GB/s*":>9} {"% BW*":>7}  Diagnosis',
    ]
    for r in report["rows"]:
        wall, tf, tc, bw, bw_pct = (fmt(r[k]) for k in
            ("wall_pct", "achieved_tflops", "tensor_core_peak_pct", "achieved_gbps", "bandwidth_peak_pct"))
        lines.append(f'{r["category"]:24} {r["gpu_active_ms"]:9.3f} {wall:>8} {tf:>9} {tc:>7} '
                     f'{bw:>9} {bw_pct:>7}  {r["diagnosis"]}')
    copy = next(r for r in report["rows"] if r["category"] == OFFLOAD)
    if copy["count"]:
        lines.append(f'H2D host API {copy["host_copy_api_ms"]:.2f} ms + explicit copy wait {copy["host_copy_wait_ms"]:.2f} ms (not additive to GPU time)')
    if timing.get("unattributed_gpu_activity_count", 0):
        lines.append(f"Unattributed CUDA activity excluded: {timing['unattributed_gpu_active_ms']:.3f} ms "
                     f"({timing['unattributed_gpu_activity_count']} events).")
    lines.append("*Logical tensor IO vs DRAM ceiling, except H2D (DMA payload vs PCIe ceiling).")
    return "\n".join(lines)


def _publish(report, path):
    Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(format_table(report))
    print(f"Wrote JSON report: {path}")


def _separate_paths(*paths):
    resolved = [Path(p).resolve() for p in paths if p is not None and not isinstance(p, dict)]
    if len(resolved) != len(set(resolved)):
        raise ValueError("profile, JSON output and trace must use separate files")


def with_comfyui_roofline(model, profile, *, evaluation=0, json_path="dit_roofline.json", trace_path=None):
    """Clone a ComfyUI MODEL, profiling one zero-based PREDICT_NOISE call.

    Includes condition batches/CFG and copies launched inside the evaluation.
    This is a one-shot wrapper; it does not replay the sampler or mutate MODEL.
    """
    from comfy.patcher_extension import WrappersMP

    if evaluation < 0:
        raise ValueError("evaluation must be >= 0")
    _separate_paths(profile, json_path, trace_path)
    wrapped = model.clone()
    calls = 0

    def wrapper(executor, x, *args, **kwargs):
        nonlocal calls
        current = calls
        calls += 1
        if current != evaluation:
            return executor(x, *args, **kwargs)
        output, report = measure_step(lambda: executor(x, *args, **kwargs), profile,
                                      device=wrapped.load_device, trace_path=trace_path)
        report["capture"] = {"kind": "comfyui_predict_noise", "evaluation": current}
        _publish(report, json_path)
        return output

    wrapped.add_wrapper_with_key(WrappersMP.PREDICT_NOISE, "inferpeak.dit", wrapper)
    return wrapped


def _integer(minimum):
    def parse(value):
        parsed = int(value)
        if parsed < minimum:
            raise argparse.ArgumentTypeError(f"must be >= {minimum}")
        return parsed
    return parse


def _attention(args):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    shape = (args.batch, args.heads, args.length, args.head_dim)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    device = torch.device(f"cuda:{args.device}")
    choices = dict(cudnn=SDPBackend.CUDNN_ATTENTION, efficient=SDPBackend.EFFICIENT_ATTENTION,
                   flash=SDPBackend.FLASH_ATTENTION)
    backends = list(choices.values()) if args.attention_backend == "auto" else [choices[args.attention_backend]]
    q, k, v = (torch.randn(shape, dtype=dtype, device=device) for _ in range(3))

    def step():
        with sdpa_kernel(backends):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    return step


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for p in (sub.add_parser("run", help="profile a user-provided step callable"),
              sub.add_parser("attention", help="profile a synthetic, fused attention shape")):
        p.add_argument("--profile", required=True, help="inferpeak CUDA device_profile.v1 path")
        p.add_argument("--device", type=_integer(0), default=0, help="CUDA ordinal (default: 0)")
        p.add_argument("--json", default="dit_roofline.json", help="output report path")
        p.add_argument("--trace", help="optional Chrome trace output path")
        p.add_argument("--warmup", type=_integer(0), default=0, help="untimed calls; use only with a repeatable step")
        p.add_argument("--samples", type=_integer(1), default=1, help="number of captures of a repeatable step; report the sample nearest median GPU-active time")
    run, attention = sub.choices["run"], sub.choices["attention"]
    run.add_argument("--factory", required=True, help="module:function returning a zero-arg step")
    for flag in ("--heads", "--length", "--head-dim"):
        attention.add_argument(flag, type=_integer(1), required=True)
    attention.add_argument("--batch", type=_integer(1), default=1)
    attention.add_argument("--dtype", choices=["fp16", "bf16"], required=True)
    attention.add_argument("--attention-backend", choices=["auto", "cudnn", "efficient", "flash"], default="auto")
    args = parser.parse_args(argv)
    if args.trace and args.samples != 1:
        parser.error("--trace requires --samples 1")
    try:
        _separate_paths(args.profile, args.json, args.trace)
        import torch

        with torch.cuda.device(args.device), torch.inference_mode():
            profile = json.loads(Path(args.profile).read_text(encoding="utf-8-sig"))
            _read_profile(profile, torch.cuda.get_device_properties(args.device))
            if args.command == "attention":
                step = _attention(args)
                metadata = {"kind": "synthetic_attention", "batch": args.batch, "heads": args.heads,
                            "length": args.length, "head_dim": args.head_dim, "dtype": args.dtype,
                            "requested_backend": args.attention_backend}
            else:
                module, sep, function = args.factory.partition(":")
                if not sep or not module or not function:
                    raise ValueError("--factory must be module:function")
                step = getattr(import_module(module), function)()
                if not callable(step):
                    raise ValueError("factory must return a zero-arg callable")
                metadata = {"kind": "step_callable", "factory": args.factory}
            for _ in range(args.warmup):
                step()
            reports = [measure_step(step, profile, device=args.device, trace_path=args.trace)[1] for _ in range(args.samples)]
        times = [r["timing"]["gpu_active_ms"] for r in reports]
        sample = min(range(len(times)), key=lambda i: abs(times[i] - median(times)))
        report = reports[sample]
        report["capture"] = dict(metadata, warmups=args.warmup, sample_gpu_active_ms=times, selected_sample=sample)
        _publish(report, args.json)
    except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as exc:
        parser.exit(1, f"inferpeak.dit: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
