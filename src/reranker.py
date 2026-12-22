"""
Reranker：基于 bge-reranker-base 的 CrossEncoder 二次排序

为什么不用 sentence_transformers.CrossEncoder？
    sentence-transformers 6.x 的 CrossEncoder 内部调用 AutoProcessor.from_pretrained()，
    该接口面向多模态模型，纯文本 reranker（XLMRoberta 二分类头）没有 processor 文件，
    会抛 "Unrecognized processing class" 异常。
    因此这里直接用 transformers 原生 API 加载，行为更可控、兼容性更好。

架构定位（面试话术）：
    粗排（向量+BM25 混合检索）负责召回 —— 快，但精度有限
    精排（CrossEncoder 重排）负责精度 —— 慢，但只对 Top-N 候选打分，开销可控
"""
from __future__ import annotations

import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import CONFIG

# 模型只下载一次到本地缓存，之后全程离线加载（与 embeddings.py 同样的策略）
os.environ.setdefault("HF_HOME", CONFIG["models_cache_dir"])
os.environ.setdefault("HF_HUB_OFFLINE", "1")

RERANKER_MODEL = "BAAI/bge-reranker-base"


class Reranker:
    """CrossEncoder 重排器：对 (query, passage) 对打相关性分，分数越高越相关。"""

    def __init__(self, model_name: str = RERANKER_MODEL, max_length: int = 512,
                 device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Reranker] 加载模型: {model_name}  (device={self.device})")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.max_length = max_length

    @torch.no_grad()
    def score(self, query: str, passages: list[str]) -> list[float]:
        """对每个 passage 与 query 的相关性打分（sigmoid 前的 logit）。"""
        if not passages:
            return []
        pairs = [[query, p] for p in passages]
        inputs = self.tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**inputs).logits.view(-1).float()
        return logits.tolist()

    def rerank(self, query: str, docs: list):
        """
        对 LangChain Document 列表重排。
        返回按相关性降序的新列表，metadata 里写入 rerank_score。
        """
        if len(docs) <= 1:
            return docs
        scores = self.score(query, [d.page_content for d in docs])
        for d, s in zip(docs, scores):
            d.metadata["rerank_score"] = round(float(s), 4)
        return sorted(docs, key=lambda d: d.metadata["rerank_score"], reverse=True)


# 简单自测
if __name__ == "__main__":
    r = Reranker()
    q = "chunk_size 推荐多大？"
    passages = [
        "chunk_size=512、overlap=64 在这个场景下取得了最好的 Hit Rate 表现。",
        "今天天气很好，适合出去跑步。",
        "常见 chunk_size 取 256 到 1024 tokens。",
    ]
    scores = r.score(q, passages)
    for p, s in zip(passages, scores):
        print(f"  {s:+.3f}  {p[:40]}")
