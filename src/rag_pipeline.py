"""
RAG 主链路：把检索结果 + 用户问题喂给 LLM 生成答案
支持三种 LLM：本地 Ollama / DeepSeek API / 无 LLM（只返回检索片段）
"""
from __future__ import annotations
import os
from typing import List

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from .config import CONFIG


SYSTEM_PROMPT = """你是一个问答助手，只能根据下方【参考文档】的内容回答用户问题。

规则：
1. 如果参考文档里没有相关信息，直接说"根据现有资料无法回答该问题"，不要编造。
2. 回答要清晰，尽量引用原文关键句。
3. 最后标注你的回答依据了哪些文档（来源文件名）。

【参考文档】
{context}

现在，请回答用户的问题。"""

HUMAN_PROMPT = "问题：{question}"


def _format_docs(docs: List[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "unknown")
        pg = d.metadata.get("page", "-")
        parts.append(f"[{i}] (来源: {src}, 页码: {pg})\n{d.page_content}")
    return "\n\n".join(parts)


def get_llm():
    """按 config 返回 LLM；若不可用返回 None。"""
    provider = CONFIG.get("llm_provider", "none")

    if provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
            return ChatOllama(
                model=CONFIG["ollama_model"],
                base_url=CONFIG["ollama_base_url"],
                temperature=0.2,
            )
        except ImportError:
            print("[LLM] langchain_ollama 未安装，先 pip install langchain-ollama")
        except Exception as e:
            print(f"[LLM] Ollama 连接失败: {e}")

    elif provider == "deepseek":
        try:
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model="deepseek-chat",
                base_url="https://api.deepseek.com/v1",
                api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
                temperature=0.2,
            )
        except Exception as e:
            print(f"[LLM] DeepSeek 初始化失败: {e}")

    return None


def answer_with_context(query: str, retrieved_docs: List[Document]) -> str:
    """
    核心函数：把检索结果 + query 喂给 LLM，返回答案字符串。
    若 LLM 不可用，退化成"只展示检索片段"的模式。
    """
    context = _format_docs(retrieved_docs)
    print(f"\n[RAG] 用户问题: {query}")
    print(f"[RAG] 检索到 {len(retrieved_docs)} 个片段")

    llm = get_llm()
    if llm is None:
        # 退化：把片段展示出来
        lines = ["⚠️ LLM 不可用，以下是检索到的相关片段：\n"]
        for i, d in enumerate(retrieved_docs, 1):
            src = d.metadata.get("source", "unknown")
            lines.append(f"--- [{i}] 来源: {src} ---")
            lines.append(d.page_content)
            lines.append("")
        return "\n".join(lines)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", HUMAN_PROMPT),
    ])

    chain = (
        {"context": lambda _: context, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain.invoke(query)


def answer(query: str, retriever) -> str:
    """便捷入口：retriever 是有 .retrieve(query) 方法的对象。"""
    docs = retriever.retrieve(query)
    return answer_with_context(query, docs)
