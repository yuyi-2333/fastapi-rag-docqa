"""端到端测试脚本：验证检索 + 回答都能正常工作"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.vectorstore import build_vectorstore
from src.retriever import HybridRetriever
from src.rag_pipeline import answer_with_context


def main():
    print("=" * 60)
    print("🔍 RAG 端到端验证")
    print("=" * 60)

    # 1. 打开向量库
    vs = build_vectorstore()
    data = vs.get(include=["documents"])
    print(f"\n✅ 向量库已加载，共 {len(data['ids'])} 个 chunks")

    # 2. 初始化混合检索器
    retriever = HybridRetriever(vs)

    # 3. 测试检索
    test_questions = [
        "RAG 的核心流程是什么？",
        "混合检索有什么优势？",
        "知识库更新后需要重新训练模型吗？",
        "RAG 的检索效果可以用什么指标评估？",
        "这份资料里完全没有提到的火星有多圆？",  # 测试拒答能力
    ]

    print("\n" + "=" * 60)
    print("📝 检索 + 回答测试")
    print("=" * 60)

    for q in test_questions:
        print(f"\n❓ 问题: {q}")
        docs = retriever.retrieve(q)
        print(f"   检索到 {len(docs)} 个片段")
        for i, d in enumerate(docs[:2]):
            src = Path(d.metadata.get("source", "?")).name
            score = d.metadata.get("score", "?")
            snippet = d.page_content[:80].replace("\n", " ")
            print(f"   [{i+1}] score={score} | {src} | {snippet}...")

        # 无 LLM 时退化展示片段
        answer = answer_with_context(q, docs)
        print(f"   💬 回答:\n   {answer[:300]}")
        print("   " + "-" * 40)


if __name__ == "__main__":
    main()
