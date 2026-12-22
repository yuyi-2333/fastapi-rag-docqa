"""
Embedding 封装：用 sentence-transformers 跑本地中文模型

设计要点：
    - 模型只下载一次到 models_cache_dir，之后全程离线加载（避免国内网络超时）
    - 首次下载时自动走 hf-mirror.com 镜像
"""
from __future__ import annotations
import os

from langchain_huggingface import HuggingFaceEmbeddings

from .config import CONFIG


def get_embeddings() -> HuggingFaceEmbeddings:
    """返回 LangChain 兼容的 Embeddings 对象（本地模型，强制离线加载）。"""
    cache_dir = CONFIG["models_cache_dir"]

    # 1) 缓存目录（统一用 HF_HOME，transformers 4.x 已弃用 TRANSFORMERS_CACHE）
    os.environ["HF_HOME"] = cache_dir

    # 2) 强制离线加载 —— 这是解决 Streamlit 启动报错的关键
    #    如果缓存里模型文件齐全，直接走本地，不会尝试 ping HuggingFace Hub
    os.environ["HF_HUB_OFFLINE"] = "1"

    model_name = CONFIG["embedding_model"]
    print(f"[Embeddings] 加载模型: {model_name}  (离线模式)")
    print(f"[Embeddings] 缓存目录: {cache_dir}")

    try:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as e:
        # 离线模式下如果缓存里没有模型，会报 "not found in offline mode"
        print(f"\n⚠️  离线加载失败（缓存里可能没有模型）：{e}")
        print(f"    请先联网下载一次：")
        print(f"    $env:HF_ENDPOINT='https://hf-mirror.com'")
        print(f"    python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('{model_name}', cache_folder=r'{cache_dir}')\"")
        raise
