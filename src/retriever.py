"""
检索器：实现**向量相似度 + BM25 关键词**的混合检索
"""
from __future__ import annotations
from typing import List

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
import jieba

from .config import CONFIG
from .vectorstore import similarity_search_with_score


def _chinese_tokenize(text: str) -> List[str]:
    return [t.strip() for t in jieba.lcut(text) if t.strip()]


class HybridRetriever:
    """
    混合检索器：向量召回 + BM25 关键词召回 → 加权融合 →（可选）CrossEncoder 精排

    两阶段架构（rerank=True 时）：
        粗排召回 rerank_recall 个候选（快）→ 精排重排取 top-k（准）
    """

    def __init__(self, vectorstore, k: int | None = None, mode: str = "hybrid",
                 rerank: bool = False, rerank_recall: int = 20):
        """
        mode:
            "hybrid"      向量 + BM25 加权融合（默认）
            "vector"      仅向量相似度（baseline）
            "bm25"        仅关键词检索（baseline）
        rerank:
            True 时启用 CrossEncoder 二次精排（首次会加载 ~400MB 模型）
        """
        if mode not in ("hybrid", "vector", "bm25"):
            raise ValueError(f"unknown mode: {mode}")
        self.vs = vectorstore
        self.k = k or CONFIG["top_k"]
        self.mode = mode
        self.rerank = rerank
        self.rerank_recall = rerank_recall
        self.w_vec = CONFIG["hybrid_weight_vector"]
        self.w_bm25 = CONFIG["hybrid_weight_bm25"]
        self._reranker = None  # 惰性加载，只有真正用到时才加载模型

        # 从向量库读出全量 chunk 文本，构建 BM25 索引
        try:
            data = self.vs.get(include=["documents", "metadatas"])
        except Exception:
            data = {"documents": [], "metadatas": []}

        self.all_docs: List[Document] = []
        self.bm25: BM25Okapi | None = None
        if data.get("documents"):
            for txt, meta in zip(data["documents"], data["metadatas"]):
                self.all_docs.append(Document(page_content=txt, metadata=meta or {}))
            # 文本 → 索引 的哈希表，避免 _find_idx 每次都做 O(n) 线性扫描
            self._text2idx: dict[str, int] = {
                d.page_content: i for i, d in enumerate(self.all_docs)
            }
            tokenized = [_chinese_tokenize(d.page_content) for d in self.all_docs]
            self.bm25 = BM25Okapi(tokenized)
            print(f"[HybridRetriever] BM25 已索引 {len(self.all_docs)} chunks")
        else:
            self._text2idx = {}
            print("[HybridRetriever] 向量库为空，BM25 未初始化（先跑 build_index.py）")

    def retrieve(self, query: str) -> List[Document]:
        # 1) 向量相似度（按 mode 决定是否启用）
        vec_dict: dict[int, float] = {}
        vec_docs: dict[int, Document] = {}
        if self.mode in ("hybrid", "vector"):
            vec_results = similarity_search_with_score(self.vs, query, k=self.k * 3)
            for doc, sim in vec_results:
                idx = self._find_idx(doc)
                if idx < 0:
                    # 向量库里的 chunk 未能与本地 BM25 语料对齐，跳过以免索引错位
                    continue
                vec_dict[idx] = vec_dict.get(idx, 0.0) + sim
                vec_docs[idx] = doc

        # 2) BM25  — rank_bm25.get_scores() 返回 numpy array，不能直接 if 判断
        bm25_dict: dict[int, float] = {}
        if self.mode in ("hybrid", "bm25") and self.bm25 is not None:
            bm25_scores = self.bm25.get_scores(_chinese_tokenize(query))
            if bm25_scores is not None and bm25_scores.size > 0:
                bm25_max = float(max(bm25_scores)) if float(max(bm25_scores)) > 0 else 1.0
                bm25_dict = {i: float(s) / bm25_max for i, s in enumerate(bm25_scores) if float(s) > 0}

        # 3) 加权融合（单路模式下权重退化为 1）
        fused: dict[int, float] = {}
        if self.mode == "vector":
            fused = dict(vec_dict)
        elif self.mode == "bm25":
            fused = dict(bm25_dict)
        else:
            for idx, s in vec_dict.items():
                fused[idx] = fused.get(idx, 0.0) + self.w_vec * s
            for idx, s in bm25_dict.items():
                fused[idx] = fused.get(idx, 0.0) + self.w_bm25 * s

        # 4) 排序取候选（rerank 模式先多召回一些，交给精排筛）
        recall_count = self.rerank_recall if self.rerank else self.k
        sorted_idx = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:recall_count]

        out: List[Document] = []
        for idx, score in sorted_idx:
            doc = vec_docs.get(idx, self.all_docs[idx] if 0 <= idx < len(self.all_docs) else Document(page_content=""))
            doc.metadata["score"] = round(score, 4)
            out.append(doc)

        # 5) CrossEncoder 精排：对候选重打相关性分，取 top-k
        if self.rerank:
            if self._reranker is None:
                from .reranker import Reranker
                self._reranker = Reranker()
            out = self._reranker.rerank(query, out)[:self.k]
        return out

    def _find_idx(self, doc: Document) -> int:
        return self._text2idx.get(doc.page_content, -1)
