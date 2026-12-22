"""快速测试：Ollama + RAG 完整链路"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.vectorstore import build_vectorstore
from src.retriever import HybridRetriever
from src.rag_pipeline import answer_with_context
from src.config import CONFIG

questions = [
    "RAG 的核心流程是什么？",
    "chunk_size 推荐多大？",
    "混合检索相比纯向量检索有什么优势？",
]


def main():
    print("=" * 60)
    print("🧠 RAG + Ollama 问答测试")
    print(f"   LLM provider: {CONFIG['llm_provider']}")
    print(f"   Ollama model: {CONFIG['ollama_model']}")
    print("=" * 60)

    vs = build_vectorstore()
    retriever = HybridRetriever(vs, k=5, mode="hybrid")

    for q in questions:
        print(f"\n{'─'*60}")
        print(f"❓ 问题：{q}")
        print(f"{'─'*60}")

        docs = retriever.retrieve(q)
        print(f"📚 检索到 {len(docs)} 个相关片段")
        for i, d in enumerate(docs[:2], 1):
            src = Path(d.metadata.get("source", "?")).name
            print(f"   [{i}] {src} | score={d.metadata.get('score', '-')}")

        print("🤖 LLM 思考中...")
        answer = answer_with_context(q, docs)
        print(f"\n💬 回答：\n{answer}")


if __name__ == "__main__":
    main()
