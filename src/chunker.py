"""
文本切分器：把长文档切成适合 embedding 的 chunk
提供多种策略，实验 Notebook 里可以对比效果。
"""
from __future__ import annotations
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
)

from .config import CONFIG


def get_splitter(strategy: str = "recursive",
                 chunk_size: int | None = None,
                 chunk_overlap: int | None = None):
    """
    返回一个 LangChain splitter。

    strategy:
        - "recursive"  递归按段落/句子切（默认，效果最好）
        - "char"       纯字符等长切（baseline）
    """
    cs = chunk_size or CONFIG["chunk_size"]
    co = chunk_overlap if chunk_overlap is not None else CONFIG["chunk_overlap"]

    if strategy == "recursive":
        return RecursiveCharacterTextSplitter(
            chunk_size=cs,
            chunk_overlap=co,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        )
    elif strategy == "char":
        return CharacterTextSplitter(
            chunk_size=cs,
            chunk_overlap=co,
            separator="\n",
        )
    else:
        raise ValueError(f"unknown strategy: {strategy}")


def split_documents(docs: List[Document],
                   strategy: str = "recursive",
                   chunk_size: int | None = None,
                   chunk_overlap: int | None = None) -> List[Document]:
    """对 Document 列表执行切分。"""
    splitter = get_splitter(strategy, chunk_size, chunk_overlap)
    chunks = splitter.split_documents(docs)
    print(f"[Chunker] {strategy}: {len(docs)} docs -> {len(chunks)} chunks "
          f"(chunk_size={chunk_size or CONFIG['chunk_size']}, "
          f"overlap={chunk_overlap if chunk_overlap is not None else CONFIG['chunk_overlap']})")
    return chunks


if __name__ == "__main__":
    # 简单自测
    sample = [Document(page_content="这是第一段。" * 20 + "\n\n" + "这是第二段。" * 20)]
    out = split_documents(sample, strategy="recursive", chunk_size=50, chunk_overlap=10)
    for c in out[:3]:
        print(repr(c.page_content[:60]))
