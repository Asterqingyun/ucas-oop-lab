# E1b 原始实验产物

**post-filter 的 fetch 深度该从哪来**的对照实验。配套报告见
[`docs/e1b-fetch-source-experiment.md`](../../docs/e1b-fetch-source-experiment.md)，
上游基线见 [`experiments/e1a/`](../e1a/)。

## 文件

| 文件 | 内容 | 行数 |
|---|---|---|
| `records.jsonl.gz` | 23 条 post 路由查询 × 6 臂 = 138 行：A1（重放）、A1b（**新取回**）、A1c 固定 F=100/200/500（重放）、A2 scoped（重放） | 138 |
| `summary.json` | 宏平均、配对结果、全 70 条投影、一致性告警 | — |

解压：

```bash
gunzip -k records.jsonl.gz
```

## 哪部分是新的

- **只有 A1b 的 23 条是新取回**（`arm == "A1b_measured_fetch"`，23 行）；
- 其余 115 行是从 [`experiments/e1a/records.jsonl.gz`](../e1a/records.jsonl.gz) 重放的，
  每行带 `replayed_from` 字段标明原始臂名。

重放的正当性：在一条 post 查询上，`A1c(F)` 的定义与 E1a 的 `A3_post_F{F}` 完全相同
（同一查询、塔、通道、融合、rerank、post 机制），所以是同一测量的重命名。

## 复现

```bash
cd D:\learning\oop\core-hub\Mandol
set PYTHONUTF8=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1

.venv\Scripts\python.exe tools\run_fetch_source_experiment.py --out <DIR> --quiet --hf-offline
```

依赖已入库的 `experiments/e1a/`（脚本直接从那里读冻结的路由与记录），以及产物快照与缓存模型。
运行时间约 1.5 分钟（三塔加载 + 23 次取回）。

脚本会在开始前**复核**：集合段候选集仍等于冻结 GT、当前实测路由与 E1a 冻结的
`measured_route` 一致；不一致会打印 `WARN` 并以非零码退出。
