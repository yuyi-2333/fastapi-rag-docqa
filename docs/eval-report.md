# RAG 检索评估报告

- 语料：FastAPI 官方中文文档（126 篇，code_aware 切分，chunk_size=512）
- 评估集：`data/eval_seed_fastapi.jsonl`（24 条）
- Top-K：5
- Embedding：`BAAI/bge-small-zh-v1.5`（本地 CPU）
- 精排：`BAAI/bge-reranker-base`（本地 CPU）
- 复现命令：`python -m scripts.build_index --dir data_fastapi_zh` → `python -m scripts.evaluate --eval-file data/eval_seed_fastapi.jsonl --repeat 3`

## 结果对比

| 检索模式 | Hit@K | MRR@K | Precision@K | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- |
| vector | 0.9583 | 0.8125 | 0.5667 | 25.9 | 30.3 |
| bm25 | 0.9167 | 0.7687 | 0.5583 | 1.3 | 1.8 |
| hybrid | 0.9583 | 0.8625 | 0.6500 | 44.3 | 51.3 |
| hybrid_rerank | 0.9583 | 0.8750 | 0.7250 | 3520.6 | 5675.2 |

相对 vector 基线：

| 模式 | Hit@K | MRR@K |
| --- | --- | --- |
| hybrid | +0.0000 | +0.0500 |
| hybrid_rerank | +0.0000 | +0.0625 |

## 已知局限

- 评估集 24 条，统计意义有限，一条题即可造成指标波动
- 相关性判定基于关键词匹配，天然偏向 BM25
- 精排延迟在 CPU 上不可用于生产，需 GPU 或缩小候选池

## 后续计划

- 评估集扩到 50+ 条，覆盖更多文档与难度分层
- 引入 LLM-as-judge 替代关键词判定（ragas `context_precision` 思路）
- 增量索引与文档版本管理（fetch 管道已预留 `_meta.json` 记录抓取时间与来源）
