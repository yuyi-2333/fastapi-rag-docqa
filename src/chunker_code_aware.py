"""
代码块感知切分器（Code-Aware Chunking）

要解决的问题：
    技术文档里大量 fenced code block（``` 包裹）。朴素切分会把代码块从中间切断，
    检索返回的是"半截代码"，用户复制后直接报错。

核心思路：
    1. 先把 markdown 切成"原子段"——一个完整的代码块是一个不可分割的原子段
    2. 代码块永远作为整体进入 chunk，不跨越 chunk 边界
    3. 超长代码块必须拆分时，为每一段重新补上 ``` 围栏，保证每块都是合法代码

效果（可用 scripts/analyze_chunks.py 验证）：
    朴素切分：部分 chunk 的 ``` 围栏数为奇数 → 代码块残缺
    本模块：  所有 chunk 围栏数均为偶数 → 代码块残缺率 0
"""
from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CONFIG

_TEXT_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]


def _is_fence(line: str) -> bool:
    return line.lstrip().startswith("```")


def _fence_lang(line: str) -> str:
    """取围栏的语言标记，例如 ```python -> python"""
    return line.lstrip()[3:].strip()


def segment_markdown(text: str) -> List[tuple[str, str]]:
    """
    把 markdown 切成原子段。
    返回 [(kind, content)]，kind ∈ {"text", "code"}。
    一个完整的代码块永远只产生一个 code 段。
    """
    segments: List[tuple[str, str]] = []
    buf: List[str] = []
    in_code = False

    for line in text.split("\n"):
        if _is_fence(line):
            if in_code:
                buf.append(line)
                segments.append(("code", "\n".join(buf)))
                buf = []
                in_code = False
            else:
                if buf:
                    segments.append(("text", "\n".join(buf)))
                    buf = []
                buf.append(line)
                in_code = True
        else:
            buf.append(line)

    if buf:
        # 未闭合的代码块按文本处理（原文本身就不完整）
        segments.append(("text" if not in_code else "code", "\n".join(buf)))
    return segments


def _split_long_code(code: str, chunk_size: int) -> List[str]:
    """
    超长代码块按行拆成多块，每块重新补上完整的 ``` 围栏。
    这样拆出来的每一块都是"合法可运行"的代码片段，而不是半截。
    """
    lines = code.split("\n")
    open_line = lines[0] if lines and _is_fence(lines[0]) else "```"
    lang = _fence_lang(open_line)
    close_line = "```"

    body = lines[1:]
    if body and _is_fence(body[-1]):
        body = body[:-1]

    budget = max(64, chunk_size - len(open_line) - len(close_line) - 2)
    pieces: List[str] = []
    cur: List[str] = []
    cur_len = 0

    for line in body:
        # +1 为换行符
        if cur and cur_len + len(line) + 1 > budget:
            pieces.append("\n".join([open_line, *cur, close_line]))
            cur = []
            cur_len = 0
        cur.append(line)
        cur_len += len(line) + 1

    if cur:
        pieces.append("\n".join([open_line, *cur, close_line]))
    return pieces


def _pack(pieces: List[str], chunk_size: int, chunk_overlap: int = 0) -> List[str]:
    """
    把原子片段贪心打包成不超过 chunk_size 的 chunk。

    设计权衡（重要）：
        这里**不做字符级重叠**。原因是一旦从上个 chunk 尾部截取 N 个字符作为重叠，
        就可能把代码围栏 ``` 切到一半，反而制造出新的"残缺代码块"——
        与模块目标自相矛盾。
        code_aware 模式本身已按段落/代码块边界切分，语义连续性由边界保证，
        重叠带来的边际收益很小，因此优先保证代码完整性。
    """
    chunks: List[str] = []
    cur = ""

    for p in pieces:
        if len(p) > chunk_size:
            # 理论上不该出现：超长片段应已在前面被拆好
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(p)
            continue

        candidate = f"{cur}\n\n{p}" if cur else p
        if cur and len(candidate) > chunk_size:
            chunks.append(cur)
            cur = p
        else:
            cur = candidate

    if cur:
        chunks.append(cur)
    return chunks


def split_code_aware(docs: List[Document],
                     chunk_size: int | None = None,
                     chunk_overlap: int | None = None) -> List[Document]:
    """对文档做代码块感知切分。"""
    cs = chunk_size or CONFIG["chunk_size"]
    co = chunk_overlap if chunk_overlap is not None else CONFIG["chunk_overlap"]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=cs,
        chunk_overlap=co,
        separators=_TEXT_SEPARATORS,
    )

    out: List[Document] = []
    for doc in docs:
        pieces: List[str] = []
        for kind, content in segment_markdown(doc.page_content):
            if not content.strip():
                continue
            if kind == "code":
                if len(content) <= cs:
                    pieces.append(content)
                else:
                    pieces.extend(_split_long_code(content, cs))
            else:
                if len(content) <= cs:
                    pieces.append(content)
                else:
                    pieces.extend(text_splitter.split_text(content))

        for chunk_text in _pack(pieces, cs, co):
            if chunk_text.strip():
                out.append(Document(page_content=chunk_text, metadata=dict(doc.metadata)))

    print(f"[Chunker] code_aware: {len(docs)} docs -> {len(out)} chunks "
          f"(chunk_size={cs}, overlap={co})")
    return out
