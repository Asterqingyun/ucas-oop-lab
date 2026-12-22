# E2 原始实验产物

**质量—成本前沿**实验：哪种路由与 post-filter fetch 策略在可比质量下最便宜。
配套报告见 [`docs/e2-quality-cost-frontier.md`](../../docs/e2-quality-cost-frontier.md)；
上游基线 [`experiments/e1a/`](../e1a/)、[`experiments/e1b/`](../e1b/)。

## 文件

| 文件 | 内容 | 行数 |
|---|---|---|
| `cost.jsonl.gz` | 逐（查询 × 臂 × 轮）的延迟与工作量记录：`set_phase_ms` / `scope_build_ms` / `score_phase_ms` / `post_filter_ms` / `e2e_ms`、分通道 `channels{method:{ms,returned,calls}}`、`candidate_size` / `requested_fetch` / `per_channel_search_depth` / `raw_pool_size` / `eligible_survivors` / `scoped_candidate_uids` / `returned` | 2520 = 70 × 12 × 3 |
| `quality.jsonl.gz` | 逐（查询 × 臂）质量记录（取第 1 轮结果，检索确定性）：R@K / nDCG@K / MRR / P@K、RER、HC、purity、shortfall、`hit_uids` / `hit_scores` | 840 = 70 × 12 |
| `summary.json` | 配置、构建成本、宏平均质量、延迟 p50/p95、分通道均值、逐查询 e2e 值 | — |

解压：

```bash
gunzip -k cost.jsonl.gz quality.jsonl.gz
```

## 复现

```bash
cd D:\learning\oop\core-hub\Mandol
set PYTHONUTF8=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1

.venv\Scripts\python.exe tools\run_cost_experiment.py --out <DIR> --rounds 3 --quiet --hf-offline
```

全量约 **35 分钟**（70 查询 × 12 臂 × 3 轮 = 2520 次真实检索；模型加载与塔构建另计约 9 秒/塔）。

快速回归（改工具后用，约 1 分钟）：

```bash
.venv\Scripts\python.exe tools\run_cost_experiment.py --out <DIR> --limit 2 --rounds 1 --quiet --hf-offline
```

## 计时口径

- 模型与索引加载**不计入**单次查询延迟，`summary.json` 的 `build_costs` 单独给；
- 每塔先做 2 次**预热**检索并丢弃；
- 每个臂**独立真实执行**，不从缓存派生计时；
- 各臂**交错**运行：第 `r` 轮到第 `r` 个臂开始（循环移位），避免某臂总是排在前面；
- 先取每（查询 × 臂）的 3 轮**中位数**，再做 70 条宏平均；p50/p95 跨查询统计；
- 原始逐轮记录全部保留在 `cost.jsonl.gz`，便于排查异常值。

## 冻结口径

- 生产基线 commit：`5592c321539fc610b55bc3555958ec1f6b55e622`（P3）
- 查询集 SHA256：`A2CA6CDD3DBC7A4DBD921BE76124F94A30C1CA6C35A3BFA2FFB49E355D2B591A`
- 通道 `cosine_similarity + bm25`，融合 `rrf`，`rerank=None`，prune 关闭，无 SPLADE

## 已知缺口

- **dense 通道不可观测**（不走 `MultiRetriever.retrievers`），只能折进 `score_phase_ms - bm25_ms` 的 `other` 里；
- `requested_fetch` 是请求深度，实际每通道搜索深度是 `max(3F, 50)`（见报告 §5.1）；
- 通道可能并行，分通道内部耗时可能重叠。
