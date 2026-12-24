# Workload time bounds

English | [简体中文](bounds.zh-CN.md)

Run `python -m inferpeak.bounds case.json` in the checkout (standard library only), or call `inferpeak.bounds.analyze(case)`. Supply **one** measurement interval in milliseconds. This illustrative workload must transfer 60 MB through a link with a hard 16 GB/s ceiling. A probe sustained 10 GB/s. A separate dependency chain has an independently justified minimum duration of 4 ms.

```json
{
  "wall_ms": 9,
  "resources": [
    {"name": "link", "work": 60000000, "rate_per_s": 16000000000,
     "kind": "strict", "basis": "Mandatory uncompressed bytes; link line rate"},
    {"name": "copy", "work": 60000000, "rate_per_s": 10000000000,
     "kind": "calibrated", "basis": "Same bytes; pinned H2D probe"}
  ],
  "paths": [
    {"name": "chain", "ms": 4, "kind": "strict", "basis": "Two mandatory sequential steps of at least 2 ms each"}
  ]
}
```

- `strict_ms` = max(3.75, 4) = **4 ms**. A workload producing 100 tokens under these constraints cannot exceed 25,000 tokens/s. This may be a loose ceiling.
- `conditional_ms` = max(4, 6) = **6 ms**. Faster implementations can exceed the measured rate. Neither the remaining 3 ms nor the identity of the largest term proves a recoverable loss or a runtime bottleneck.
- Group all required work on one shared resource before dividing by its aggregate rate. Use matching units (bytes and bytes/s, FLOPs and FLOPs/s). Across resources and dependency paths we take the maximum to allow overlap. Count work inside a path only if its steps cannot overlap.
- Both lists are optional. Use `null` for an unknown work, rate or path time. Unknown terms appear in `unknown`; no known term means a null bound. If `exceeds_wall` names a strict term, check the assumptions against the measurement before using the result. A calibrated overrun flags a mismatch.
- The caller supplies the justification. Only mark work strict if its minimum and the maximum possible rate are established for the specified workload. Trace byte counts, cache misses, speculative acceptance, stage durations and device profile rates usually describe a particular run. Never infer PCIe traffic directly from CPU-resident weights.
