# 从耗时下界到调度决策

[English](objective.md) | 简体中文

> **状态：** `inferpeak.objective` 和 `inferpeak.split` 是基于 `inferpeak.bounds` 的实验性离线工具，尚未接入 FusionRT 的运行时调度，也不会改变引擎默认设置。

这两个工具只依赖 Python 标准库。首先确定优化目标：在采样、精度和任务要求不变的前提下，尽量缩短客户端收到固定数量 token 所需的总时间。对于输出长度不固定的任务，另行测量得到正确结果的耗时，回答更短也可能是答错了。

## 预测更长请求的耗时

在仓库根目录运行 `python -m inferpeak.objective request.json`。以下数据仅用于演示：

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

每种策略取一条预热后的短请求，确保提示词、缓存状态、模型、运行时、硬件、测量方式和采样设置一致。保留请求原始记录，这组简化数据本身不能证明条件相同。分析 FusionRT 投机解码时，使用 kernprobe 请求审计中的对应字段。统计验证轮次要计入计算图捕获和末尾缩窄的步骤，将各宽度的 `calls + cap` 相加。按宽度加权后，核对提议 token 总数是否与日志一致。排除发生回退、中断或被 EOS 提前截断的请求。只支持这样的完整轮次：首个 token 之后，每轮产出一个目标模型 token，再加上本轮接受的提议 token。

设实际观察到 n 个 token，请求生成 L 个 token，共验证 R 轮，平均每轮产出 (n−1)/R 个 token。首个 token 计入预填充。假设每轮产出不变，预计轮数按 s = (L−1)/(n−1) 倍增长。预测公式如下：

```text
wall(L) = (wall − decode) + (decode − draft − verify) + s × (draft + verify)
```

草稿生成与验证各自使用互不重叠的稳态总耗时。CPU 等待与 GPU 事件计时可能与它们重叠，不能再相加。余下的耗时包括计算图捕获、采样和清理。主预测假设这部分固定不变，`linear_wall_ms` 则让它随轮数增长。示例中，前者预测两项策略分别用时 135 和 146 ms，后者预测 155 和 151 ms，连优胜策略都发生了变化。这是两种假设下的预测，不代表置信区间。`margin_ms_per_round` 表示在每轮产出不变时，预计每轮再增加多少串行开销就会失去相对其他最优候选的优势，负值表示每轮需要节省多少时间。

**先固定预测结果，再测长请求。** 按 ABBA 顺序对照，检查两组配对差值、各请求的平均绝对百分比误差和选错策略多花的时间。报告并列和排名反转情况，并与线性预测比较。换提示词或工作负载后要重新实测，上下文增长、权重驻留和内容变化都可能改变单轮开销与产出。有限的策略对照无法确定硬件的全局性能上限。

## 有多少工作可以转移？

运行 `python -m inferpeak.split split.json`。为**同一个固定任务**提供两种端点方案。各端点沿用[耗时下界](bounds.zh-CN.md)中的资源与路径格式，名称、类型、单位和速率都必须匹配。例如：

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

令转移比例 x 在 0 到 1 之间变化。对**每项约束**分别在两端点间做线性插值，再找到使这些耗时中最大值最小的比例。本例中，x = 0.5 时最小耗时为 5 ms；只有 x 落在 [0.3, 0.7] 内才可能满足 7 ms 预算。求解器检查端点和直线交点，也能处理一段区间内都最优的情况，适用于约束较少的场景。先合计共享资源开销，例如 CPU 和 DMA 读取同一内存总线时，两者的负载都要计入。必须串行执行的依赖关系单独列出。只有每项仿射约束在整个区间内都成立时，才能采用这种简化。插值无法描述跨过容量阈值后的突变、非线性缓存复用或路由变化。

`strict` 只考虑有依据的严格下界，`conditional` 还包括实测速率。任一结果中的 `within_budget: null` 表示这些约束下无可行方案；如果整项结果为 `null`，则表示这类约束没有已知项。只要一个端点未知，该约束就会被整项排除，并记入 `unknown`。落在可行区间只是必要条件，未建模的 GPU 计算、资源争用和内存限制仍可能让方案无法实现。某个假设传输方案的物理下界不能推广到所有推理算法。
