"""
一键构建向量库：扫描文档目录 → 切分 → 写入向量库
运行:
    python -m scripts.build_index                      # 用 config.yaml 的 data_dir
    python -m scripts.build_index --dir data_fastapi_zh  # 指定目录（如先抓取 FastAPI 中文文档）
切分策略取 config.yaml 的 chunker_strategy（默认 code_aware），可用 --strategy 覆盖。
"""
import argparse
import sys
from pathlib import Path

# 把项目根目录加到 sys.path，方便 scripts/ 里 import src
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CONFIG
from src.document_loader import load_all_docs
from src.chunker import split_documents
from src.chunker_code_aware import split_code_aware
from src.vectorstore import build_vectorstore, add_documents


def main():
    ap = argparse.ArgumentParser(description="RAG 向量库构建")
    ap.add_argument("--dir", default=None,
                    help="文档目录，默认取 config.yaml 的 data_dir")
    ap.add_argument("--strategy", default=None, choices=["recursive", "code_aware"],
                    help="切分策略，默认取 config.yaml 的 chunker_strategy")
    args = ap.parse_args()

    print("=" * 60)
    print("RAG 向量库构建脚本")
    print("=" * 60)

    docs = load_all_docs(args.dir or CONFIG["data_dir"])
    if not docs:
        print("\n❌ 目录下没有找到支持的文档（PDF / DOCX / MD / TXT）")
        print("   请先把文档放进 data/（或用 --dir 指定目录）后再运行。")
        return

    strategy = args.strategy or CONFIG.get("chunker_strategy", "recursive")
    if strategy == "code_aware":
        chunks = split_code_aware(docs)
    else:
        chunks = split_documents(docs, strategy=strategy)

    vs = build_vectorstore()
    add_documents(vs, chunks)

    print("\n✅ 向量库构建完成！可以运行 streamlit run app.py 开始问答")


if __name__ == "__main__":
    main()
