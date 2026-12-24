# 工作负载的耗时下界

[English](bounds.md) | 简体中文

在仓库根目录执行 `python -m inferpeak.bounds case.json`，或调用 `inferpeak.bounds.analyze(case)`。两种方式都只依赖 Python 标准库。每次输入**同一个测量区间**的数据，时间单位为毫秒。假设一项任务必须通过带宽上限为 16 GB/s 的链路传输 60 MB 数据，实测持续带宽为 10 GB/s。另有一条依赖链，有独立依据表明它至少需要 4 ms。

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

- `strict_ms` = max(3.75, 4) = **4 ms**。如果任务在这些约束下生成 100 个 token，吞吐量至多为 25,000 token/s。这个上限可能很宽松。
- `conditional_ms` = max(4, 6) = **6 ms**。更快的实现可能超过探针测出的速率。剩下的 3 ms 不一定能省掉，耗时最大的一项也不一定就是实际瓶颈。
- 先合计占用同一资源的全部必要工作量，再除以该资源的总速率。单位必须匹配，例如字节与字节/秒、FLOPs 与 FLOPs/秒。不同资源和依赖链可能重叠，因此取耗时最大值。只有确实无法重叠的步骤才可以在一条依赖链中累加。
- 两个列表都可以省略。未知的工作量、速率和路径耗时填 `null`，报告会在 `unknown` 中列出这些项。如果所有项都未知，下界为 `null`。若 `exceeds_wall` 包含严格约束，先检查假设与实测是否矛盾。校准项超出实测耗时同样表示二者不匹配。
- 调用方负责提供依据。只有能确定该任务的最小工作量和最高可能速率时，才能标记为 `strict`。追踪记录中的字节数、缓存未命中次数、投机接受率、阶段耗时和设备档案中的速率通常只描述某次运行。不能直接用驻留在 CPU 端的权重大小推算 PCIe 流量。
