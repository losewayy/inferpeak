"""Reduce Kineto CUDA activity events to roofline observations (no torch dependency)."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import prod
import re
from typing import Optional

ATTENTION = "Self/Cross Attention"
LINEAR = "Linear GEMM"
OFFLOAD = "Host-to-Device Offload"
ELEMENTWISE = "Norm/RoPE/Elementwise"
OTHER = "Other CUDA"
STEP_SCOPE = "inferpeak::denoising_step"
NATIVE_CATEGORIES = {
    "fusionrt::linear": LINEAR,
    "fusionrt::attention": ATTENTION,
    "fusionrt::attention_int8_qk_fp8_pv": ATTENTION,
}

# Only claim FLOPs for schemas with known operand layout. Unknown custom
# operators can still contribute time through their scope or kernel symbol.
SDPA = {
    "scaled_dot_product_attention", "_scaled_dot_product_attention_math",
    "_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention",
    "_scaled_dot_product_cudnn_attention", "_scaled_dot_product_fused_attention_overrideable",
}
GEMM = {"linear", "matmul", "mm", "mv", "bmm", "addmm", "addmv", "baddbmm", "_scaled_mm", "_scaled_mm_v2"}
NORM = {"layer_norm", "native_layer_norm", "rms_norm", "group_norm", "native_group_norm"}
POINTWISE = set("""
    abs add addcmul addcdiv bitwise_and clamp clamp_min clamp_max cos div eq erf exp exp2
    floor gelu ge gt le lerp log log2 lt masked_fill maximum minimum mul neg ne pow reciprocal
    relu remainder round rsqrt sigmoid silu sin sqrt square sub tanh threshold tril triu where
    softmax _softmax _safe_softmax mean sum var var_mean _to_copy copy clone contiguous
""".split()) | NORM
ATTENTION_NAME = re.compile(r"attention|flash_?attn|flash_fwd|sage_?attn|fmha|sdpa", re.I)
ELEMENTWISE_NAME = re.compile(r"elementwise|(?:layer|group|rms)_?norm|rotary|\brope\b", re.I)
H2D = re.compile(r"htod|h2d|host.?to.?device", re.I)
DTYPES = {
    "half": ("fp16", 2), "float16": ("fp16", 2), "bfloat16": ("bf16", 2),
    "float": ("fp32", 4), "float32": ("fp32", 4), "double": ("fp64", 8),
    "float64": ("fp64", 8), "bool": ("bool", 1), "unsigned char": ("uint8", 1),
    "signed char": ("int8", 1), "char": ("int8", 1), "int": ("int32", 4),
    "long": ("int64", 8), "__int64": ("int64", 8), "long int": ("int64", 8),
}


def dtype(kind):
    kind = kind.lower().split("::")[-1]
    if kind.startswith("float8_"):
        return "fp8", 1
    if kind == "float4_e2m1fn_x2":
        return "fp4", 1  # two FP4 values per physical element
    return DTYPES.get(kind, (None, None))


@dataclass(frozen=True)
class Work:
    precision: Optional[str] = None
    flops: Optional[int] = None
    logical_bytes: Optional[int] = None
    shape: dict = field(default_factory=dict)


def _work(name, args):
    dims = args.get("Input Dims", [])
    types = args.get("Input type", [])

    def operand(i):
        return (dims[i], *dtype(types[i])) if i < min(len(dims), len(types)) else ([], None, None)

    def size(i):
        shape, _, width = operand(i)
        return prod(shape) * width if width else 0

    a, pa, aw = operand(0)
    b, pb, bw = operand(1)
    if name in SDPA:
        v, pv, vw = operand(2)
        if len(a) == len(b) == len(v) and 2 <= len(a) <= 4:
            a, b, v = ([1] * (4 - len(s)) + s for s in (a, b, v))
        if (len(a) == len(b) == len(v) == 4 and aw and bw and vw and
                a[0] == b[0] == v[0] and b[1] == v[1] and b[2] == v[2] and a[3] == b[3]):
            batch, heads, q, d = a
            kv, dv = b[-2], v[-1]
            shape = dict(batch=batch, heads=heads, kv_heads=b[1], q_len=q, kv_len=kv, head_dim=d, value_dim=dv)
            # Dense-equivalent QK^T + PV, excluding softmax. Applies even to
            # masked operators; do not infer attention semantics from Q/K lengths.
            return Work(pa if pa == pb == pv else None, 2 * batch * heads * q * kv * (d + dv),
                        size(0) + size(1) + size(2) + size(3) + batch * heads * q * dv * aw, shape)
    elif name in GEMM:
        addend = 0
        if name in {"addmm", "addmv", "baddbmm"}:
            addend = size(0)
            a, pa, aw = operand(1)
            b, pb, bw = operand(2)
        if a and b and aw and bw and (name != "linear" or len(b) == 2):
            aa, bb = ([1, *a] if len(a) == 1 else a), ([*b, 1] if len(b) == 1 else b)
            if name == "linear":
                bb = [b[-1], b[-2]]
                addend = size(2)
            if aa[-1] != bb[-2]:
                return Work()
            ba, bb_batch = aa[:-2][::-1], bb[:-2][::-1]
            batch_shape = []
            for i in range(max(len(ba), len(bb_batch))):
                left, right = (ba[i] if i < len(ba) else 1), (bb_batch[i] if i < len(bb_batch) else 1)
                if left != right and left != 1 and right != 1:
                    return Work()
                batch_shape.append(right if left == 1 else left)
            batch = prod(batch_shape)
            m, n, k = aa[-2], bb[-1], aa[-1]
            precision = pa if pa == pb else None
            scaled = name in {"_scaled_mm", "_scaled_mm_v2"}
            if scaled and precision == "fp4":
                k *= 2
            shape = dict(batch=batch, m=m, n=n, k=k)
            # For low precision, only model bytes when the output width is
            # explicit. Scales and epilogue bias are included when tensor-shaped.
            width = aw if pa == pb and not scaled else None
            if scaled:
                concrete = args.get("Concrete Inputs", [])
                out_index = 6 if name == "_scaled_mm" else 9
                if out_index < len(concrete):
                    width = {"5": 2, "6": 4, "15": 2}.get(str(concrete[out_index]))
                addend = sum(size(i) for i in range(2, out_index))
            return Work(precision, 2 * batch * m * n * k,
                        prod(a) * aw + prod(b) * bw + addend + batch * m * n * width if width else None, shape)
    elif name in POINTWISE and aw:
        # Only estimate simple same-dtype, same-output-shape workloads. No
        # invented FLOPs for transcendental, normalization or composed kernels.
        inputs = [operand(i) for i in range(len(dims)) if i < len(types) and dtype(types[i])[1]]
        if name in NORM and all(p == pa for _, p, _ in inputs):
            return Work(pa, logical_bytes=prod(a) * aw + sum(prod(s) * w for s, _, w in inputs))
        if name in {"abs", "add", "clamp", "cos", "div", "exp", "gelu", "mul", "neg", "relu",
                    "sigmoid", "silu", "sin", "sqrt", "square", "sub", "tanh"}:
            # A rank-zero scalar of the same or lower promotion category
            # does not widen a floating-point tensor of positive rank.
            floating = {"fp16", "bf16", "fp32", "fp64"}
            if all((p == pa or (not s and a and pa in floating)) and len(s) <= len(a) and
                   all(i == 1 or i == j for i, j in zip(reversed(s), reversed(a))) for s, p, _ in inputs):
                return Work(pa, logical_bytes=prod(a) * aw + sum(prod(s) * w for s, _, w in inputs))
    return Work()


def _operator(name):
    if name.startswith("aten::"):
        op = name[6:].split(".")[0]
        if op in SDPA:
            return ATTENTION, op
        if op in GEMM:
            return LINEAR, op
        if op.rstrip("_") in POINTWISE:
            return ELEMENTWISE, op.rstrip("_")
    if ATTENTION_NAME.search(name):
        return ATTENTION, None
    if ELEMENTWISE_NAME.search(name):
        return ELEMENTWISE, None
    return None, None


def union_us(ranges):
    end = float("-inf")
    total = 0.0
    for start, stop in sorted(ranges):
        if stop > end:
            total += stop - max(start, end)
            end = stop
    return total


def _activity_id(event, name):
    args = event.get("args", {})
    for key in (name, name + " id", name + "Id", name.title()):
        value = args.get(key)
        if type(value) in (int, str) and value != "":
            return str(value)
    return None


@dataclass
class Observation:
    category: str
    name: str
    work: Work
    gpu: list = field(default_factory=list)
    kernels: set = field(default_factory=set)
    host_copy_api_us: float = 0.0
    host_copy_wait_us: float = 0.0


@dataclass
class TraceObservations:
    operators: list
    unattributed: list


def observations(events, device, *, scope=None):
    """Assign activities by CPU launch ancestry, including work on side streams."""
    spans = defaultdict(list)
    correlations, externals, parents = {}, {}, {}
    gpu, runtime, roots = [], [], set()
    for i, event in enumerate(events):
        if event.get("ph") != "X" or event.get("dur", 0) <= 0:
            continue
        cat = event.get("cat")
        args = event.get("args", {})
        if cat in {"kernel", "gpu_memcpy", "gpu_memset"}:
            if args.get("device", event.get("pid")) == device:
                gpu.append((i, event))
        elif cat in {"cuda_runtime", "cuda_driver", "cpu_op", "user_annotation"}:
            spans[event["pid"], event["tid"]].append((i, event))
            if cat == "user_annotation" and event.get("name") == scope:
                roots.add(i)
            if cat in {"cuda_runtime", "cuda_driver"}:
                runtime.append((i, event))
                if args.get("correlation"):
                    correlations[args["correlation"]] = i
            elif args.get("External id"):
                externals[args["External id"]] = i

    for thread in spans.values():
        stack = []
        for i, event in sorted(thread, key=lambda row: (row[1]["ts"], -row[1]["dur"], row[0])):
            start, stop = event["ts"], event["ts"] + event["dur"]
            while stack and (start >= stack[-1][1] or stop > stack[-1][1] + 0.05):
                stack.pop()
            if stack:
                parents[i] = stack[-1][0]
            if event["cat"] in {"cpu_op", "user_annotation"}:
                stack.append((i, stop))

    def ancestry(owner):
        while owner is not None:
            yield owner
            owner = parents.get(owner)

    def parent(i, args):
        return externals.get(args.get("External id"), parents.get(i))

    if scope is not None and len(roots) != 1:
        raise RuntimeError(f"expected one {scope} profiler scope, found {len(roots)}")
    groups, copies, unattributed = {}, defaultdict(list), []
    for i, event in gpu:
        args, name = event.get("args", {}), event["name"]
        launch = correlations.get(args.get("correlation"))
        owner = parent(i, args)
        launch_owner = parent(launch, events[launch].get("args", {})) if launch is not None else None
        if scope is not None:
            # Execution timestamps can outlive the host scope or overlap other
            # work. Only a correlated launch or CPU op establishes ownership.
            if roots.isdisjoint(ancestry(owner)):
                owner = launch_owner
                if roots.isdisjoint(ancestry(owner)):
                    unattributed.append((event["ts"], event["ts"] + event["dur"]))
                    continue
        elif owner is None:
            owner = launch_owner
        if event["cat"] == "gpu_memcpy" and H2D.search(name):
            size = args.get("bytes")
            obs = Observation(OFFLOAD, name, Work(logical_bytes=size if isinstance(size, int) and size >= 0 else None))
            groups[OFFLOAD, i] = obs
            if launch is not None and (scope is None or not roots.isdisjoint(ancestry(launch_owner))):
                copies[launch].append((event, obs))
        else:
            semantic, native = [], None
            for p in ancestry(owner):
                name_at_scope = events[p]["name"]
                if name_at_scope in NATIVE_CATEGORIES:
                    native = NATIVE_CATEGORIES[name_at_scope], p, None
                    break
                category, op = _operator(name_at_scope)
                if category:
                    semantic.append((category, p, op))
            # Attribute an entire SDPA (including nested math fallback) once.
            # For GEMM prefer the closest real matmul to see autocast precision.
            attention = [row for row in semantic if row[0] == ATTENTION]
            known = [row for row in attention if row[2] is not None]
            if event["cat"] == "gpu_memcpy" and "dtoh" in name.lower():
                category, p, op = OTHER, i, None
            elif native:
                category, p, op = native
            elif attention:
                category, p, op = (known or attention)[-1]
            elif event["cat"] == "kernel" and ATTENTION_NAME.search(name):
                category, p, op = ATTENTION, i, None
            elif semantic:
                category, p, op = semantic[0]
                if category == ELEMENTWISE:
                    norms = [row for row in semantic if row[0] == category and row[2] in NORM]
                    if norms:
                        category, p, op = norms[-1]
            else:
                category = ELEMENTWISE if ELEMENTWISE_NAME.search(name) and event["cat"] == "kernel" else OTHER
                p, op = owner if owner is not None else i, None
            key = category, p
            if key not in groups:
                source = events[p]
                groups[key] = Observation(category, source["name"], _work(op, source.get("args", {})))
            obs = groups[key]
        if event["cat"] == "kernel":
            obs.kernels.add(name)
        obs.gpu.append((event["ts"], event["ts"] + event["dur"]))

    copies_by_stream = defaultdict(list)
    for launch, items in copies.items():
        api = events[launch]
        items[0][1].host_copy_api_us += api["dur"]
        for activity, obs in items:
            stream = _activity_id(activity, "stream") or _activity_id(api, "stream")
            if stream is not None:
                copies_by_stream[api["pid"], stream].append((launch, activity, obs))

    # Kineto can omit synchronization handles. An immediately following stream
    # synchronization in a single ATen copy scope then identifies PyTorch's
    # blocking copy pattern. Outside that scope a stream or event ID is required.
    event_records, previous = {}, {}
    waits_by_thread = defaultdict(list)
    for i, api in sorted(runtime, key=lambda row: row[1]["ts"]):
        owner = parent(i, api.get("args", {}))
        if scope is not None and roots.isdisjoint(ancestry(owner)):
            continue
        name, pid = api["name"], api["pid"]
        owner_key = pid, api["tid"], owner
        last = previous.get(owner_key)
        previous[owner_key] = i
        stream, event = _activity_id(api, "stream"), _activity_id(api, "event")
        if "EventRecord" in name and stream is not None and event is not None:
            event_records[pid, event] = stream, api["ts"], api["ts"] + api["dur"]
        elif "StreamSynchronize" in name or "EventSynchronize" in name:
            start = api["ts"]
            latest_launch = start
            if "EventSynchronize" in name:
                stream, latest_launch, recorded = event_records.get((pid, event), (None, None, None))
                if recorded is None or recorded > start:
                    continue
            if stream is not None:
                candidates = copies_by_stream[pid, stream]
            elif (last in copies and owner is not None
                  and events[owner]["name"] in {"aten::copy", "aten::copy_", "aten::_to_copy"}):
                candidates = [(last, activity, obs) for activity, obs in copies[last]]
            else:
                continue
            stop = start + api["dur"]
            for launch, activity, obs in candidates:
                launch_api = events[launch]
                copy_end = activity["ts"] + activity["dur"]
                if launch_api["ts"] + launch_api["dur"] <= latest_launch and start < copy_end <= stop + 0.05:
                    a, b = max(start, activity["ts"]), min(stop, copy_end)
                    if a < b:
                        waits_by_thread[pid, api["tid"]].append((a, b, obs))
    # Nested runtime and driver synchronizations can cover the same interval.
    for spans in waits_by_thread.values():
        spans[-1][2].host_copy_wait_us += union_us((a, b) for a, b, _ in spans)
    return TraceObservations(list(groups.values()), unattributed)
