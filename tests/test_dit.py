import contextlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from inferpeak._dit_trace import ATTENTION, ELEMENTWISE, LINEAR, OFFLOAD, OTHER, STEP_SCOPE, _work, observations, union_us
from inferpeak.dit import _read_profile, _report, format_table, main, measure_step, with_comfyui_roofline

UUID = "642a12f0-7489-5a54-8c25-981b25104432"


def profile(uuid=UUID):
    return dict(schema_version="device_profile.v1", backend="cuda", device_uuid=uuid,
                measured_hbm_bw_gbps=500, pcie_h2d_gbps=16, measured_fp16_tc_tflops=100,
                measured_bf16_tc_tflops=100, measured_fp8_tc_tflops=200, measured_fp4_tc_tflops=400)


def ceiling():
    return _read_profile(profile(), SimpleNamespace(uuid=f"GPU-{UUID}"))


def event(cat, name, ts, duration, *, tid=4, dims=None, types=None, **args):
    if dims is not None:
        args.update({"Input Dims": dims, "Input type": types})
    return dict(ph="X", cat=cat, name=name, ts=ts, dur=duration, pid=1, tid=tid, args=args)


class TraceTests(unittest.TestCase):
    def test_gemm_formulas(self):
        w = _work("linear", {"Input Dims": [[2, 3, 8], [16, 8], [16]], "Input type": ["Half"] * 3})
        self.assertEqual(w.flops, 2 * 6 * 8 * 16)
        self.assertEqual(w.logical_bytes, 2 * (6 * 8 + 16 * 8 + 16 + 6 * 16))
        w = _work("matmul", {"Input Dims": [[2, 1, 3, 4], [5, 4, 7]], "Input type": ["struct c10::BFloat16"] * 2})
        self.assertEqual(w.shape, dict(batch=10, m=3, n=7, k=4))
        self.assertEqual(w.precision, "bf16")
        for dtype, kind, k in [("Float8_e4m3fn", "fp8", 256), ("Float4_e2m1fn_x2", "fp4", 512)]:
            w = _work("_scaled_mm", {"Input Dims": [[16, 256], [256, 32], [], []],
                                     "Input type": [dtype, dtype, "float", "float"],
                                     "Concrete Inputs": ["", "", "", "", "", "", "15"]})
            self.assertEqual(w.precision, kind)
            self.assertEqual(w.flops, 2 * 16 * 32 * k)
            self.assertEqual(w.logical_bytes, 16 * 256 + 256 * 32 + 8 + 16 * 32 * 2)

    def test_nested_attention_and_copy_overlaps(self):
        ext = lambda i: {"External id": i}
        events = [
            event("cpu_op", "aten::scaled_dot_product_attention", 1, 120, dims=[[2, 8, 5, 32], [2, 2, 9, 32], [2, 2, 9, 48]], types=["Half"] * 3, **ext(1)),
            event("cpu_op", "aten::bmm", 2, 35, **ext(2)),
            event("cuda_runtime", "cudaLaunchKernel", 3, 1, correlation=10),
            event("cpu_op", "aten::_softmax", 39, 20, **ext(3)),
            event("kernel", "gemm", 120, 40, device=0, correlation=10),  # link via launch stack
            event("kernel", "softmax", 160, 10, device=0, **ext(3)),
            event("cpu_op", "aten::copy_", 5, 195, tid=5, **ext(4)),
            event("cuda_runtime", "cudaMemcpyAsync", 6, 3, tid=5, correlation=11, **ext(4)),
            event("cuda_runtime", "cudaStreamSynchronize", 149, 45, tid=5, **ext(4)),
            event("gpu_memcpy", "Memcpy HtoD (Pinned -> Device)", 150, 40, device=0, correlation=11, bytes=32000),
            event("gpu_memcpy", "Memcpy HtoD (Pinned -> Device)", 120, 60, device=1, bytes=64000),
            event("gpu_memcpy", "Memcpy DtoH", 190, 20, device=0, bytes=32000, **ext(4)),
        ]
        r = _report(list(reversed(events)), 0, ceiling(), 0.2, 0.11)
        rows = {row["category"]: row for row in r["rows"]}
        a, c = rows[ATTENTION], rows[OFFLOAD]
        self.assertEqual(a["count"], 1)
        self.assertEqual(rows[LINEAR]["count"], 0)
        self.assertEqual(a["flops"], 2 * 2 * 8 * 5 * 9 * (32 + 48))
        self.assertEqual(a["bytes"], 2 * (2 * 8 * 5 * (32 + 48) + 2 * 2 * 9 * (32 + 48)))
        self.assertEqual(c["count"], 1)
        self.assertEqual(c["bytes"], 32000)
        self.assertAlmostEqual(c["achieved_gbps"], 0.8)
        self.assertAlmostEqual(c["host_copy_api_ms"], 0.003)
        self.assertAlmostEqual(c["host_copy_wait_ms"], 0.04)
        self.assertAlmostEqual(r["timing"]["gpu_active_ms"], 0.09)
        self.assertAlmostEqual(r["timing"]["category_overlap_ms"], 0.02)
        self.assertAlmostEqual(rows[OTHER]["gpu_active_ms"], 0.02)
        self.assertEqual(r["largest_cuda_category"], ATTENTION)

    def test_opaque_attention_and_missing_estimates(self):
        events = [event("kernel", "custom_flash_fwd", 10, 90, device=0), event("kernel", "unknown", 50, 40, device=0)]
        r = _report(events, 0, ceiling(), 0.11, 0.10)
        self.assertEqual(r["largest_cuda_category"], ATTENTION)
        self.assertIsNone(r["rows"][0]["achieved_tflops"])
        self.assertIsNone(r["rows"][0]["bandwidth_peak_pct"])
        self.assertAlmostEqual(union_us([(5, 10), (7, 9), (10, 14), (15, 26)]), 20)
        with self.assertRaisesRegex(RuntimeError, "no CUDA activity"):
            _report(events, 1, ceiling(), 0.11, 0.10)

    def test_autocast_uses_inner_gemm_metadata(self):
        events = [
            event("cpu_op", "aten::linear", 1, 99, dims=[[128, 64], [32, 64]], types=["float"] * 2),
            event("cpu_op", "aten::mm", 20, 60, dims=[[128, 64], [64, 32]], types=["Half"] * 2, **{"External id": 8}),
            event("kernel", "gemm", 120, 20, device=0, **{"External id": 8}),
            event("kernel", "gemm epilogue", 125, 10, device=0, **{"External id": 8}),
        ]
        [op] = observations(events, 0).operators
        self.assertEqual(op.work.precision, "fp16")
        self.assertEqual(op.work.flops, 2 * 128 * 64 * 32)
        self.assertAlmostEqual(union_us(op.gpu), 20)

    def test_copy_wait_requires_ordered_stream_or_event_dependency(self):
        events = [
            event("user_annotation", STEP_SCOPE, 100, 1100),
            event("cuda_runtime", "cudaEventSynchronize", 101, 999, event=9),
            event("cuda_runtime", "cudaMemcpyAsync", 1110, 3, correlation=42),
            event("gpu_memcpy", "Memcpy HtoD", 1120, 20, device=0, correlation=42, bytes=32, stream=1),
            event("cuda_runtime", "cudaEventRecord", 1114, 1, event=9, stream=1),
            event("cuda_runtime", "cudaStreamSynchronize", 1116, 40, stream=2),
            event("cuda_runtime", "cudaEventSynchronize", 1117, 26, event=9),
            event("cuda_driver", "cuEventSynchronize", 1118, 24, event=9),
            event("cuda_runtime", "cudaStreamSynchronize", 1145, 20, stream=1),
        ]
        [copy] = observations(list(reversed(events)), 0, scope=STEP_SCOPE).operators
        self.assertEqual((copy.category, copy.host_copy_api_us, copy.host_copy_wait_us), (OFFLOAD, 3, 20))
        [early] = observations(events[:4], 0, scope=STEP_SCOPE).operators
        self.assertEqual(early.host_copy_wait_us, 0)

    def test_only_correlated_step_work_is_attributed_even_across_cuda_streams(self):
        events = [
            event("user_annotation", STEP_SCOPE, 10, 60),
            event("user_annotation", "fusionrt::linear", 15, 10),
            event("cpu_op", "aten::copy_", 16, 8, **{"External id": 42}),
            event("cuda_runtime", "cudaLaunchKernel", 17, 1, correlation=10),
            event("kernel", "opaque_quant_kernel", 90, 30, tid=11, device=0, correlation=10),
            event("kernel", "opaque_epilogue", 120, 10, tid=11, device=0, **{"External id": 42}),
            event("user_annotation", "fusionrt::attention_int8_qk_fp8_pv", 26, 8),
            event("cuda_runtime", "cudaLaunchKernel", 27, 1, correlation=11),
            event("kernel", "opaque_attn_kernel", 130, 20, tid=11, device=0, correlation=11),
            event("cuda_runtime", "cudaLaunchKernel", 29, 1, correlation=14),
            event("kernel", "value_peak", 123, 7, tid=11, device=0, correlation=14),
            event("cuda_runtime", "cudaMemcpyAsync", 45, 1, correlation=12),
            event("gpu_memcpy", "Memcpy HtoD", 95, 10, tid=12, device=0, correlation=12, bytes=512),
            event("cuda_runtime", "cudaLaunchKernel", 20, 1, tid=5, correlation=13),
            event("kernel", "outside_launch", 30, 150, tid=13, device=0, correlation=13),
            event("kernel", "missing_correlation", 170, 80, tid=14, device=0),
            event("kernel", "other_gpu", 80, 100, device=1, correlation=10),
        ]
        report = _report(list(reversed(events)), 0, ceiling(), 0.3, 0.14, scope=STEP_SCOPE)
        self.assertEqual(report["largest_cuda_category"], LINEAR)
        rows = {row["category"]: row for row in report["rows"]}
        self.assertAlmostEqual(rows[LINEAR]["gpu_active_ms"], 0.04)
        self.assertIsNone(rows[LINEAR]["flops"])
        self.assertEqual(rows[ATTENTION]["count"], 1)
        self.assertEqual(rows[ATTENTION]["operators"][0]["name"], "fusionrt::attention_int8_qk_fp8_pv")
        self.assertAlmostEqual(rows[ATTENTION]["gpu_active_ms"], 0.027)
        self.assertEqual(rows[OFFLOAD]["bytes"], 512)
        self.assertEqual(rows[OTHER]["count"], 0)
        self.assertAlmostEqual(report["timing"]["gpu_active_ms"], 0.06)
        self.assertAlmostEqual(report["timing"]["unattributed_gpu_active_ms"], 0.22)
        self.assertEqual(report["timing"]["unattributed_gpu_activity_count"], 2)
        self.assertIn("Unattributed CUDA activity excluded", format_table(report | {"device": {"name": "Test GPU"}}))
        with self.assertRaisesRegex(RuntimeError, "could be attributed"):
            _report([events[0], events[-2]], 0, ceiling(), 0.3, 0.14, scope=STEP_SCOPE)

    def test_profile_schema_uuid_missing_metrics_and_json(self):
        p = profile()
        p.update(measured_fp4_tc_tflops=-3, measured_fp8_tc_tflops=float("nan"), measured_hbm_bw_gbps=0)
        values = _read_profile(p, SimpleNamespace(uuid=UUID))
        self.assertEqual(_read_profile(p, SimpleNamespace(uuid=f"gpu-{UUID.upper()}")), values)
        self.assertIsNone(values["tensor_core_tflops"]["fp4"])
        self.assertIsNone(values["tensor_core_tflops"]["fp8"])
        self.assertIsNone(values["hbm_gbps"])
        with self.assertRaisesRegex(ValueError, "UUID mismatch"):
            _read_profile(p, SimpleNamespace(uuid="ffffffff-ffff-ffff-ffff-ffffffffffff"))
        with self.assertRaisesRegex(ValueError, "device_profile.v1"):
            _read_profile(dict(p, backend="vulkan"), SimpleNamespace(uuid=UUID))

    def test_comfy_one_shot_is_clone_and_chains_executor(self):
        wrapped = Mock(load_device="cuda:0")
        model = Mock()
        model.clone.return_value = wrapped
        executor = Mock(side_effect=["unprofiled", "measured", "again"])
        with patch.dict(sys.modules, {"comfy.patcher_extension": SimpleNamespace(WrappersMP=SimpleNamespace(PREDICT_NOISE="predict_noise"))}), \
                patch("inferpeak.dit.measure_step", side_effect=lambda step, *a, **kw: (step(), {})) as capture, \
                patch("inferpeak.dit._publish") as publish:
            self.assertIs(with_comfyui_roofline(model, profile(), evaluation=1), wrapped)
            kind, key, wrapper = wrapped.add_wrapper_with_key.call_args.args
            self.assertEqual((kind, key), ("predict_noise", "inferpeak.dit"))
            for expected in ("unprofiled", "measured", "again"):
                self.assertEqual(wrapper(executor, "x", seed=123), expected)
            capture.assert_called_once()
            publish.assert_called_once()
            self.assertEqual(publish.call_args.args[0]["capture"]["evaluation"], 1)
            self.assertEqual(executor.call_count, 3)
            executor.assert_called_with("x", seed=123)
            model.add_wrapper_with_key.assert_not_called()


def make_step():
    """Fixture for both the API and factory CLI, including a side-stream weight copy."""
    import torch
    from torch.nn import functional as F

    device = torch.device("cuda")
    q = torch.randn(1, 2, 96, 32, device=device, dtype=torch.float16)
    kv = torch.randn(1, 2, 64, 32, device=device, dtype=torch.float16)
    weight = torch.empty((32, 32), pin_memory=True, dtype=torch.float16).fill_(0.125)
    side = torch.cuda.Stream()

    def step():
        with torch.cuda.stream(side):
            w = weight.to(device, non_blocking=True)
        x = F.scaled_dot_product_attention(q, kv, kv)
        torch.cuda.current_stream().wait_stream(side)
        w.record_stream(torch.cuda.current_stream())
        x = F.linear(x, w)
        x = F.layer_norm(x, (32,))
        return x + 1

    return step


class CudaTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("INFERPEAK_TEST_FUSIONRT_BRIDGE") == "1", "requires the built ComfyUI bridge")
    def test_fusionrt_native_scopes(self):
        import torch

        from fusionrt_comfy import ops_bridge

        self.assertTrue(ops_bridge.is_available(), ops_bridge.load_error())
        dev = torch.cuda.get_device_properties(0)
        with torch.cuda.device(0), torch.inference_mode():
            dtype = torch.bfloat16
            k = 512
            x = torch.ones((17, k), dtype=dtype, device="cuda")
            w = torch.zeros((64, ops_bridge.row_bytes_for("Q6_K", k)), dtype=torch.uint8, device="cuda")
            q = torch.ones((1, 2, 73, 64), dtype=dtype, device="cuda")
            fp8_pv = ops_bridge.attention_capabilities(q.device) & ops_bridge.ATTENTION_FP8_PV

            def step():
                return (ops_bridge.quantized_linear(x, w, None, 64, "Q6_K"),
                        ops_bridge.attention_noncausal(q, q, q),
                        ops_bridge.attention_noncausal_fp8_pv(q, q, q) if fp8_pv else None)

            step()
            (_, attention, mixed), report = measure_step(step, profile(str(dev.uuid)), device=0)
            self.assertIsNotNone(attention)
            rows = {row["category"]: row for row in report["rows"]}
            scopes = [(LINEAR, "fusionrt::linear"), (ATTENTION, "fusionrt::attention")]
            if fp8_pv:
                self.assertIsNotNone(mixed)
                scopes.append((ATTENTION, "fusionrt::attention_int8_qk_fp8_pv"))
            for category, name in scopes:
                native = next((op for op in rows[category]["operators"] if op["name"] == name), None)
                self.assertIsNotNone(native, report)
                self.assertGreater(native["gpu_active_ms"], 0)

    def test_runtime_and_cli(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        if not torch.cuda.is_available() or torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
            self.skipTest("CUDA/CUPTI not available")
        dev = torch.cuda.get_device_properties(0)
        if not getattr(dev, "uuid", None):
            self.skipTest("PyTorch does not expose device UUID")
        p = profile(str(dev.uuid))
        with torch.cuda.device(0), torch.inference_mode(), tempfile.TemporaryDirectory() as d:
            step = make_step()
            reference = step()
            calls = Mock(side_effect=step)
            out, r = measure_step(calls, p, device=0, trace_path=Path(d) / "trace.json")
            calls.assert_called_once_with()
            torch.testing.assert_close(out, reference)
            self.assertTrue(out.is_inference())
            self.assertGreater(r["timing"]["current_stream_cuda_event_span_ms"], 0)
            rows = {row["category"]: row for row in r["rows"]}
            for category in (LINEAR, ATTENTION, OFFLOAD, ELEMENTWISE):
                self.assertGreater(rows[category]["gpu_active_ms"], 0, r)
            self.assertEqual(rows[OFFLOAD]["bytes"], 32 * 32 * 2)
            self.assertGreater(rows[OFFLOAD]["host_copy_api_ms"], 0)
            self.assertEqual(rows[OFFLOAD]["host_copy_wait_ms"], 0)
            self.assertEqual(rows[ATTENTION]["flops"], 4 * 2 * 96 * 64 * 32)
            self.assertEqual(rows[LINEAR]["flops"], 2 * 2 * 96 * 32 * 32)
            self.assertGreater(rows[ELEMENTWISE]["achieved_gbps"], 0)
            self.assertIn("PCIe transfer", format_table(r))

            host = torch.ones(1024**2, dtype=torch.float32, pin_memory=True)
            _, blocking = measure_step(lambda: host.to("cuda", non_blocking=False), p, device=0)
            row = next(row for row in blocking["rows"] if row["category"] == OFFLOAD)
            self.assertEqual(row["bytes"], 4 * 1024**2)
            self.assertGreater(row["host_copy_wait_ms"], 0)

            profile_path, report_path = Path(d) / "profile.json", Path(d) / "report.json"
            profile_path.write_text(json.dumps(p), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(["run", "--profile", str(profile_path), "--json", str(report_path),
                                       "--factory", f"{__name__}:make_step", "--warmup", "1"]), 0)
            self.assertIn("Self/Cross Attention", stdout.getvalue())
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["schema_version"], "dit_roofline.v1")
            self.assertEqual(saved["capture"]["kind"], "step_callable")
            self.assertEqual(saved["ceilings"]["device_uuid"], r["ceilings"]["device_uuid"])


if __name__ == "__main__":
    unittest.main()
