# FastAPI 文档智能问答系统（RAG）

> 面向 FastAPI 官方中文文档的检索增强问答系统：答案带可溯源引用，代码示例保证完整可运行。

技术文档 RAG 有三个真实痛点，也是这个项目的出发点：

1. **答案跨页分散** —— 一个问题（比如"依赖注入怎么用"）的答案散在多个页面，需要多路召回与融合
2. **代码示例被截断** —— 朴素切分会把 fenced code block 从中间砍断，检索返回"半截代码"，复制即报错
3. **中英混合检索** —— 中文提问 + 英文 API 名（`Depends`、`Query`、`OAuth2PasswordBearer`），纯中文分词处理不好

## 核心特性

- **代码块感知切分**（[src/chunker_code_aware.py](src/chunker_code_aware.py)）
  把 Markdown 切成"原子段"：一个完整代码块是不可分割的单元；超长代码块拆分时**为每一段重新补全 ``` 围栏**，保证拆出来的每一块都是合法代码。在 FastAPI 中文文档（126 篇 / 1037 chunks）上，**代码块残缺率 5.69% → 0%**，代价仅为 chunk 数 +3.7%。

- **两阶段检索**（[src/retriever.py](src/retriever.py)）
  粗排：向量语义 + BM25 关键词加权融合，召回 Top-20；精排：`bge-reranker-base`（CrossEncoder）对候选逐对打分取 Top-5。

- **可量化的评估闭环**（[scripts/evaluate.py](scripts/evaluate.py)）
  自建评估集（[data/eval_seed_fastapi.jsonl](data/eval_seed_fastapi.jsonl)，24 条），Hit@K / MRR@K / Precision@K / p95 延迟四项指标，四种检索方案一键对比，自动列出未命中问题用于定位检索短板。

- **可切换的向量库后端**：Chroma（默认）/ FAISS，改 `config.yaml` 一行即可切换。

- **本地化部署 + 拒答边界**：bge-small-zh-v1.5（约 100MB）+ Ollama/Qwen3-8B，纯 CPU 可跑；Prompt 做证据约束，资料中没有的内容明确拒答而不是编造。

## 架构

```mermaid
flowchart LR
    A[GitHub 文档抓取] --> B[代码块感知切分]
    B --> C[向量库 Chroma / FAISS]
    C --> D{混合检索}
    E[向量召回 bge-small-zh] --> D
    F[BM25 关键词 jieba] --> D
    D --> G[CrossEncoder 精排 bge-reranker]
    G --> H[证据约束 Prompt]
    H --> I[LLM Ollama / DeepSeek]
    I --> J[带来源标注的回答]
```

## 快速开始

```bash
pip install -r requirements.txt
# 可选：CPU 版 torch 体积更小
# pip install torch --index-url https://download.pytorch.org/whl/cpu
```

首次下载 embedding 模型约 100MB，国内网络建议设置镜像：

```bash
# PowerShell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

**1）抓取语料**（或直接把自己的 PDF / Word / Markdown / TXT 放进 `data/`）：

```bash
python -m scripts.fetch_github_docs --repo fastapi/fastapi --ref master --subdir docs/zh/docs --out data_fastapi_zh
```

**2）构建向量库**（默认代码块感知切分）：

```bash
python -m scripts.build_index --dir data_fastapi_zh
```

**3）跑检索评估**：

```bash
python -m scripts.evaluate --eval-file data/eval_seed_fastapi.jsonl
```

**4）启动 Web UI**：

```bash
streamlit run app.py
```

**5）可选：接入本地 LLM 生成自然语言回答**

```bash
ollama pull qwen3:8b
```

然后把 `config.yaml` 中 `llm_provider` 设为 `"ollama"`（也可切 `"deepseek"` 走 API，key 从环境变量 `DEEPSEEK_API_KEY` 读取）。

## 评估结果

语料：FastAPI 官方中文文档 126 篇，code_aware 切分（chunk_size=512），评估集 24 条，K=5。

**切分质量**（复现：`python -m scripts.analyze_chunks --dir data_fastapi_zh --compare`）：

| 切分方案 | chunk 数 | 代码块残缺 chunk | 残缺率 |
| --- | --- | --- | --- |
| recursive（朴素） | 1037 | 59 | **5.69%** |
| code_aware（本方案） | 1075 | 0 | **0.00%** |

**检索效果**（复现：`python -m scripts.evaluate --eval-file data/eval_seed_fastapi.jsonl`，完整报告见 [docs/eval-report.md](docs/eval-report.md)）：

| 检索模式 | Hit@5 | MRR@5 | Precision@5 | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- |
| vector | 0.9583 | 0.8125 | 0.5667 | 25.9 | 30.3 |
| bm25 | 0.9167 | 0.7687 | 0.5583 | 1.3 | 1.8 |
| hybrid | 0.9583 | 0.8625 | 0.6500 | 44.3 | 51.3 |
| hybrid_rerank | 0.9583 | 0.8750 | **0.7250** | 3520.6 | 5675.2 |

从数据读出的三个结论：

1. **混合检索的价值在排序质量而非召回率**：Hit@5 与纯向量持平（0.9583），但 Precision@5 从 0.5667 提升到 0.6500（+14.7%）——进 Top-5 的噪声更少
2. **精排大幅改善信噪比，代价是延迟**：Precision@5 达 0.7250（较纯向量 +27.9%），但 CPU 上 p50 从 44ms 涨到 3.5s，必须按 SLA 决定是否开启
3. **BM25 快到可以忽略不计**（p50 1.3ms），作为兜底召回通道几乎零成本

## 设计权衡

**为什么 code_aware 放弃了字符级重叠（chunk_overlap）？**
从上一个 chunk 尾部截取 N 个字符做重叠，可能把 ``` 围栏切到一半，反而制造新的残缺代码块——与模块目标自相矛盾。既然已按段落/代码块边界切分，语义连续性由边界保证，重叠的边际收益很小，因此优先保证代码完整性。代价是 chunk 数 +3.7%（代码块必须整体保留，无法压满容量）。

**精排（rerank）值不值得开？**
CrossEncoder 精排的精度收益真实存在但幅度有限，代价是 CPU 上 3 秒级延迟（对 20 个候选逐对打分）。生产上三条路：GPU 部署（约 100ms）、缩小重排候选池、延迟敏感场景直接关闭。按业务 SLA 选，而不是无脑堆技术。

**评估集的已知局限**
- 24 条样本统计意义有限，一条题就能让指标波动几个点
- 用关键词判定相关性，天然偏向 BM25（它就是靠关键词匹配的）
- 改进方向：扩到 50+ 条、定期人工抽检、改用 LLM-as-judge

## 项目结构

```
├── app.py                       # Streamlit Web UI 入口
├── config.yaml                  # 全部可调参数
├── src/
│   ├── config.py                # 配置加载
│   ├── document_loader.py       # PDF / Word / Markdown / TXT 加载
│   ├── chunker.py               # 朴素切分（baseline）
│   ├── chunker_code_aware.py    # 代码块感知切分（核心）
│   ├── embeddings.py            # bge-small-zh 本地加载
│   ├── vectorstore.py           # Chroma / FAISS 可切换封装
│   ├── retriever.py             # 向量 + BM25 混合检索
│   ├── reranker.py              # CrossEncoder 精排
│   └── rag_pipeline.py          # 检索 → Prompt → LLM 生成
├── scripts/
│   ├── fetch_github_docs.py     # GitHub 文档抓取管道
│   ├── build_index.py           # 一键构建向量库
│   ├── evaluate.py              # 检索评估（四指标 + 失败样本定位）
│   ├── analyze_chunks.py        # 切分质量分析（残缺率实验）
│   ├── test_e2e.py              # 端到端验证（含拒答测试）
│   └── test_rag_with_llm.py     # LLM 全链路测试
└── data/
    ├── rag_whitepaper.md        # 示例文档（可替换成你自己的）
    ├── eval_seed.jsonl          # 示例文档评估集（20 条）
    └── eval_seed_fastapi.jsonl  # FastAPI 语料评估集（24 条）
```

## License

[MIT](LICENSE)
