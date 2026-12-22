"""
Streamlit Web UI：最直观的演示入口
运行:  streamlit run app.py
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.vectorstore import build_vectorstore
from src.retriever import HybridRetriever
from src.rag_pipeline import answer_with_context
from src.config import CONFIG


st.set_page_config(page_title="企业知识库 RAG Demo", page_icon="🧠", layout="wide")
st.title("🧠 企业知识库 RAG 系统")
st.caption("基于 LangChain + Chroma + 混合检索（向量 + BM25）的中文问答 Demo")


@st.cache_resource
def get_pipeline():
    vs = build_vectorstore()
    retriever = HybridRetriever(vs)
    return vs, retriever


def main():
    vs, retriever = get_pipeline()

    # 侧边栏
    with st.sidebar:
        st.header("⚙️ 配置")
        k = st.slider("Top-K 检索片段数", min_value=2, max_value=10, value=CONFIG["top_k"])
        st.write(f"**Embedding**: `{CONFIG['embedding_model']}`")
        st.write(f"**向量库**: `{CONFIG['vectorstore_dir']}`")

        vs_size = len(vs.get()["ids"]) if vs.get()["ids"] else 0
        st.metric("📦 向量库 chunks", vs_size)

        if st.button("🔄 重新构建索引"):
            st.cache_resource.clear()
            st.success("已清空缓存，请重新运行 build_index.py")

    # 主区
    col1, col2 = st.columns([3, 2])

    with col1:
        query = st.text_input("输入你的问题：", placeholder="比如：这份文档里提到的数据安全措施有哪些？")
        if st.button("🚀 提问") and query.strip():
            with st.spinner("检索中..."):
                docs = retriever.retrieve(query)
            with st.spinner("生成回答中..."):
                answer = answer_with_context(query, docs)
            st.markdown("### 📝 答案")
            st.write(answer)

    with col2:
        st.subheader("🔍 检索到的片段")
        if "docs" in locals():
            for i, d in enumerate(docs, 1):
                src = Path(d.metadata.get("source", "unknown")).name
                score = d.metadata.get("score", "-")
                with st.expander(f"[{i}] {src}  (score={score})"):
                    st.write(d.page_content)


if __name__ == "__main__":
    main()
