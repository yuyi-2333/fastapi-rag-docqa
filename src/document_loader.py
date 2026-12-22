"""
多格式文档加载器：PDF / Word / Markdown / 纯文本
用法:
    docs = load_all_docs("data/")
    # 或按后缀：
    docs = load_docs_by_suffix("data/", ".pdf")
"""
from __future__ import annotations
from pathlib import Path
from typing import List

from langchain_core.documents import Document

from .config import CONFIG


SUPPORTED_SUFFIXES = {".pdf", ".docx", ".md", ".txt"}


def _load_pdf(path: Path) -> List[Document]:
    from langchain_community.document_loaders import PyPDFLoader
    loader = PyPDFLoader(str(path))
    return loader.load()


def _load_docx(path: Path) -> List[Document]:
    from langchain_community.document_loaders import Docx2txtLoader
    loader = Docx2txtLoader(str(path))
    return loader.load()


def _load_markdown_or_txt(path: Path) -> List[Document]:
    from langchain_community.document_loaders import TextLoader
    loader = TextLoader(str(path), encoding="utf-8")
    return loader.load()


def load_single_doc(path: str | Path) -> List[Document]:
    """加载单个文件，自动按后缀分发。"""
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".pdf":
        docs = _load_pdf(path)
    elif suf == ".docx":
        docs = _load_docx(path)
    elif suf in (".md", ".txt"):
        docs = _load_markdown_or_txt(path)
    else:
        raise ValueError(f"暂不支持的文件类型: {suf}")

    # 统一给 metadata 加上 source
    for d in docs:
        d.metadata.setdefault("source", str(path))
    return docs


def load_all_docs(folder: str | Path | None = None) -> List[Document]:
    """递归加载目录下所有支持格式的文档。"""
    folder = Path(folder or CONFIG["data_dir"])
    all_docs: List[Document] = []
    for suf in SUPPORTED_SUFFIXES:
        for p in folder.rglob(f"*{suf}"):
            try:
                docs = load_single_doc(p)
                all_docs.extend(docs)
                print(f"[OK] 加载 {p.name}  -> {len(docs)} 段")
            except Exception as e:
                print(f"[WARN] 加载 {p.name} 失败: {e}")
    print(f"\n合计加载 {len(all_docs)} 个 Document")
    return all_docs


if __name__ == "__main__":
    docs = load_all_docs()
    for i, d in enumerate(docs[:2]):
        print(f"\n--- doc[{i}] source={d.metadata.get('source')} ---")
        print(d.page_content[:200])
