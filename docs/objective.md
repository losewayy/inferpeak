# From a workload bound to a scheduling decision

English | [简体中文](objective.zh-CN.md)

> **Status:** Experimental offline scenario tools (`inferpeak.objective`, `inferpeak.split`). They build on the core bound utility `inferpeak.bounds` and are **not** wired into FusionRT runtime policy or engine defaults.

These offline tools use the Python standard library. They do not change engine defaults. Choose an objective first: here it is client wall time to return a fixed number of tokens, **subject to** unchanged sampling, precision and task requirements. For variable-length work, measure time to a correct result separately. A shorter answer can be wrong.

## Predict a longer request

Run `python -m inferpeak.objective request.json` from the checkout. Example with illustrative timings:

```json
{
  "target_tokens": 21,
  "samples": [
    {"policy": "small", "generated_tokens": 11, "rounds": 5, "accepted": 5,
     "wall_ms": 85, "decode_ms": 70, "steady_draft_ms": 10, "steady_verify_ms": 40},
    {"policy": "wide", "generated_tokens": 11, "rounds": 4, "accepted": 6,
     "wall_ms": 81, "decode_ms": 70, "steady_draft_ms": 10, "steady_verify_ms": 55}
  ]
}
```

Use one warm, matched short request per policy, with identical prompts, cache state, model, runtime, hardware, instrumentation and sampling. Keep request receipts: the compact input cannot prove those conditions. For FusionRT's speculative profiles use the corresponding kernprobe request audit fields. Count verification rounds including graph captures and narrowed final steps (sum of `calls + cap` across widths). Check that the width-weighted number of proposals matches the log. Reject fallback, interrupted and EOS-truncated trajectories. Only complete rounds producing one target token plus accepted proposals after the first token are supported.

For n observed tokens, L requested tokens and R rounds, mean yield is (n−1)/R. The first token belongs to prefill. With unchanged yield, expected rounds scale by s = (L−1)/(n−1). The forecast is

```text
wall(L) = (wall − decode) + (decode − draft − verify) + s × (draft + verify)
```

Use disjoint steady draft and verify totals. CPU waits and GPU event timings may overlap these intervals. Never add them. The residual mixes graph captures, sampling and cleanup. The primary forecast holds it fixed, while `linear_wall_ms` scales it with rounds. In the example the first predicts 135 vs 146 ms, the second 155 vs 151 ms: even the winner can change. These are scenarios, not confidence intervals. `margin_ms_per_round` is the extra serial cost per projected round that erases a lead over the best other candidate (negative means a required saving). It assumes unchanged yield.

Freeze predictions **before** collecting longer runs. Check both paired differences in ABBA order, mean absolute percentage error per request, and the extra time paid for wrong choices. Report any policy ties or reversals. Compare to the linear forecast. Do not extrapolate to new prompts or workloads without fresh tests; context growth, residency and content can shift both round cost and yield. A finite comparison gives no global hardware ceiling.

## How much work can move?

Run `python -m inferpeak.split split.json`. Specify two endpoints of the **same** fixed workload. Each accepts the resources and paths from [bounds](bounds.md); names, kinds, units and rates must match. Example:

```json
{
  "budget_ms": 7,
  "zero": {"paths": [
    {"name": "host", "kind": "strict", "ms": 10, "basis": "toy serial host work"},
    {"name": "link", "kind": "strict", "ms": 0, "basis": "no transfer"}
  ]},
  "one": {"paths": [
    {"name": "host", "kind": "strict", "ms": 0, "basis": "all work offloaded"},
    {"name": "link", "kind": "strict", "ms": 10, "basis": "toy mandatory link traffic"}
  ]}
}
```

For a fraction x between 0 and 1, interpolate **each constraint** between its endpoints. Minimize the largest of these affine times. The solution here is 5 ms at x = 0.5; only x in [0.3, 0.7] can meet the 7 ms budget. The solver checks endpoints and line intersections, including flat optima. It is intended for small sets of constraints. Aggregate shared resources first: if CPU and DMA read the same memory bus, include both loads on that bus. Include mandatory serial dependencies separately. Use this relaxation only if each affine constraint is justified throughout the interval. It cannot model discrete capacity cliffs, nonlinear cache reuse or changed routing by interpolation.

`strict` considers justified lower bounds; `conditional` also includes measured rates. Within either result, `within_budget: null` means infeasible under those constraints. A null result instead means no known constraints of that kind. An unknown endpoint removes the entire term and is listed in `unknown`. A surviving fraction is only a necessary condition. Unmodeled GPU compute, contention and memory limits may still make it impossible. A physical bound on a hypothetical transfer plan is not a bound on all inference algorithms.
