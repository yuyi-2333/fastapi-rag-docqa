"""
向量库管理器（Chroma / FAISS 可切换）
用法：在 config.yaml 里设置 vectorstore_backend: "chroma" 或 "faiss"

默认 Chroma（持久化 + 过滤能力更好），FAISS 作为 Windows 上的备选方案。
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document

from .config import CONFIG
from .embeddings import get_embeddings

_BACKEND = CONFIG.get("vectorstore_backend", "chroma").lower()


# ====================================================================
# 自动选择后端
# ====================================================================
def _select_backend():
    global _BACKEND
    if _BACKEND == "auto":
        # 先试 Chroma，不行就 FAISS
        try:
            import langchain_chroma  # noqa
            _BACKEND = "chroma"
        except ImportError:
            _BACKEND = "faiss"
    return _BACKEND


# ====================================================================
# Chroma 实现
# ====================================================================
def _build_chroma():
    from langchain_chroma import Chroma
    vs = Chroma(
        persist_directory=CONFIG["vectorstore_dir"],
        collection_name=CONFIG["collection_name"],
        embedding_function=get_embeddings(),
    )
    print(f"[VectorStore] Chroma 已打开: {CONFIG['vectorstore_dir']}, collection={CONFIG['collection_name']}")
    return vs


def _add_chroma(vs, chunks: List[Document]) -> List[str]:
    if not chunks:
        print("[VectorStore] 没有 chunks 可添加")
        return []

    ids, metadatas, texts, seen = [], [], [], set()
    for i, c in enumerate(chunks):
        src = c.metadata.get("source", "unknown")
        pg = c.metadata.get("page", 0)
        key = (src, pg, c.page_content[:30])
        if key in seen:
            continue
        seen.add(key)
        ids.append(f"{Path(src).stem}_p{pg}_c{i}")
        metadatas.append(c.metadata)
        texts.append(c.page_content)

    existing = set(vs.get()["ids"]) if vs.get()["ids"] else set()
    new_mask = [i for i, id_ in enumerate(ids) if id_ not in existing]
    if not new_mask:
        print("[VectorStore] 所有 chunks 已存在，跳过写入")
        return []

    new_ids = [ids[i] for i in new_mask]
    vs.add_texts(
        texts=[texts[i] for i in new_mask],
        metadatas=[metadatas[i] for i in new_mask],
        ids=new_ids,
    )
    print(f"[VectorStore] 新增 {len(new_ids)} chunks（累计 {len(existing) + len(new_ids)}）")
    return new_ids


def _clear_chroma():
    import shutil
    d = CONFIG["vectorstore_dir"]
    if Path(d).exists():
        shutil.rmtree(d)
        print(f"[VectorStore] 已清空 {d}")
    Path(d).mkdir(parents=True, exist_ok=True)


# ====================================================================
# FAISS 实现
# ====================================================================
def _build_faiss():
    from langchain_community.vectorstores import FAISS
    persist_dir = Path(CONFIG["vectorstore_dir"])
    persist_dir.mkdir(parents=True, exist_ok=True)
    idx_path = persist_dir / "faiss_index"
    embeddings = get_embeddings()

    if (idx_path.with_suffix(".faiss")).exists() and (idx_path.with_suffix(".pkl")).exists():
        vs = FAISS.load_local(str(persist_dir), embeddings, index_name="faiss_index", allow_dangerous_deserialization=True)
        print(f"[VectorStore] FAISS 已加载: {persist_dir}")
    else:
        vs = FAISS.from_texts(["__init__"], embeddings)
        vs.save_local(str(persist_dir), index_name="faiss_index")
        print(f"[VectorStore] FAISS 新建空索引: {persist_dir}")
    return vs


def _add_faiss(vs, chunks: List[Document]) -> None:
    if not chunks:
        return

    from langchain_community.vectorstores import FAISS
    persist_dir = Path(CONFIG["vectorstore_dir"])
    embeddings = get_embeddings()

    texts = [c.page_content for c in chunks]
    metas = [c.metadata for c in chunks]

    # FAISS 不支持增量 add，每次全量重建（简单可靠，数据量大时才需要换方案）
    new_vs = FAISS.from_texts(texts, embeddings, metas=metas)
    new_vs.save_local(str(persist_dir), index_name="faiss_index")
    print(f"[VectorStore] FAISS 已写入 {len(texts)} chunks")


def _clear_faiss():
    import shutil
    d = Path(CONFIG["vectorstore_dir"])
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    print(f"[VectorStore] 已清空 FAISS {d}")


# ====================================================================
# 公共 API
# ====================================================================
def build_vectorstore():
    backend = _select_backend()
    if backend == "chroma":
        return _build_chroma()
    else:
        return _build_faiss()


def add_documents(vs, chunks: List[Document]):
    backend = _BACKEND
    if backend == "chroma":
        return _add_chroma(vs, chunks)
    else:
        return _add_faiss(vs, chunks)


def clear_vectorstore():
    backend = _BACKEND
    if backend == "chroma":
        _clear_chroma()
    else:
        _clear_faiss()


# 给 HybridRetriever 用的相似度搜索统一接口
def similarity_search_with_score(vs, query: str, k: int):
    """
    Chroma: 返回 [(doc, score)]，score 是距离（越小越相似）
    FAISS:  返回 [(doc, score)]，score 是距离
    这里统一转成相似度（越大越相似），方便 retriever 融合。
    """
    backend = _BACKEND
    results = vs.similarity_search_with_score(query, k=k)
    out = []
    for doc, score in results:
        # 两种后端都是"距离"，转成相似度
        sim = 1.0 / (1.0 + float(score))
        out.append((doc, sim))
    return out
