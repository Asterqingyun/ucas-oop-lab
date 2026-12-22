# E1a 原始实验产物

本目录保存 **E1a 检索质量与路由机制实验**的原始产物，配套报告见
[`docs/e1a-retrieval-routing-experiment.md`](../../docs/e1a-retrieval-routing-experiment.md)。

## 文件

| 文件 | 内容 | 行数 |
|---|---|---|
| `records.jsonl.gz` | 逐（查询 × 臂）记录：集合段事实、路由事实、fetch 事实、全部指标、`hit_uids` / `hit_scores` | 630 = 70 × 9 |
| `routing.jsonl.gz` | 逐查询路由事实：`estimated_rho` / `actual_rho` / `estimated_route` / `measured_route` / `routing_changed` / `plan_over_fetch` | 70 |
| `summary.json` | 表 1 / 表 2 的宏平均与 A1−A0 配对结果（机器可读） | — |
| `manifest.json` | 实验清单：commit、查询集 SHA256、冻结配置、每塔 N 与钳制后的 fetch 深度、全部预检结果 | — |

JSONL 以 gzip 保存（未压缩合计约 1.96 MB，压缩后约 106 KB）。解压：

```bash
gunzip -k records.jsonl.gz routing.jsonl.gz
# 或 Python：
python -c "import gzip,shutil; shutil.copyfileobj(gzip.open('records.jsonl.gz','rb'), open('records.jsonl','wb'))"
```

## 未入库的内容

| 未入库 | 原因 | 位置 |
|---|---|---|
| 未压缩的 `records.jsonl` / `routing.jsonl` | 体积（可用上面的命令从 `.gz` 还原，内容完全一致） | — |
| `run.log`（11.6 KB） | 运行日志，信息量已由 `manifest.json` 的 `checks` 与报告正文覆盖 | 本地 `p001/e1/run.log` |

## 复现

```bash
cd D:\learning\oop\core-hub\Mandol
set PYTHONUTF8=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1

.venv\Scripts\python.exe tools\run_routing_experiment.py --out <DIR> --quiet --hf-offline
```

需要：产物快照（`D:\learning\oop\mandol论文压缩包\mandol论文压缩包`，仅 `conv-26` 有抽取好的塔）、
已缓存的 `Qwen/Qwen3-Embedding-0.6B`、以及 faiss + rustworkx。全量约 6 分钟（模型加载约 40 秒）。

## 冻结口径

- 生产基线 commit：`5592c321539fc610b55bc3555958ec1f6b55e622`（P3）
- 查询集 SHA256：`A2CA6CDD3DBC7A4DBD921BE76124F94A30C1CA6C35A3BFA2FFB49E355D2B591A`
- 通道 `cosine_similarity + bm25`，融合 `rrf`，`rerank=None`，prune 关闭，未启用 SPLADE

复跑后 `manifest.json` 的 `query_sha256` 与 `commit` 应保持一致；若不一致，说明查询集或代码已变动，
两份结果不可直接比较。
