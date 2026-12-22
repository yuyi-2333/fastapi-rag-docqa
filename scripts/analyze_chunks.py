"""
切分质量分析：量化"代码块被拦腰截断"的问题有多严重。

背景（项目故事线的核心证据）：
    技术文档里约 30% 的内容是 fenced code block（``` 包裹）。
    朴素的定长/递归切分会把代码块从中间切断，导致检索到的片段是"半截代码"，
    用户复制就报错 —— 这是真实文档 RAG 里最常见、也最少被处理的坑。

度量方式：
    Markdown 的代码围栏必须成对出现。一个 chunk 里 ``` 的个数如果是奇数，
    说明它切开了一个代码块（开头或结尾被切掉了）。

用法:
    python -m scripts.analyze_chunks               # 分析 data 目录
    python -m scripts.analyze_chunks --dir data_fastapi_zh
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.documents import Document

from src.document_loader import load_all_docs
from src.chunker import split_documents
from src.config import CONFIG

FENCE = re.compile(r"^\s*```", re.MULTILINE)


def fence_count(text: str) -> int:
    """统计文本中代码围栏的行数（``` 出现次数）。"""
    return len(FENCE.findall(text))


def is_broken_code_chunk(text: str) -> bool:
    """围栏数量为奇数 → 该 chunk 切开了一个代码块。"""
    return fence_count(text) % 2 == 1


def analyze(docs: list[Document], chunks: list[Document], label: str) -> dict:
    n = len(chunks)
    broken = [c for c in chunks if is_broken_code_chunk(c.page_content)]
    lens = [len(c.page_content) for c in chunks]
    with_code = [c for c in chunks if fence_count(c.page_content) > 0]

    print()
    print("=" * 68)
    print(f"📐 切分质量分析：{label}")
    print("=" * 68)
    print(f"  输入文档数           : {len(docs)}")
    print(f"  切分后 chunk 数      : {n}")
    print(f"  含代码块的 chunk 数   : {len(with_code)}  ({len(with_code)/n*100:.1f}%)")
    print(f"  ⚠️ 代码块残缺 chunk  : {len(broken)}  ({len(broken)/n*100:.2f}%)")
    print(f"  平均 chunk 长度       : {statistics.mean(lens):.0f} 字符")
    print(f"  chunk 长度中位数       : {statistics.median(lens):.0f} 字符")
    print(f"  最长 chunk            : {max(lens)} 字符")

    if broken:
        print()
        print("  残缺片段示例（前 2 条）：")
        for c in broken[:2]:
            src = Path(c.metadata.get("source", "?")).name
            head = c.page_content.strip().replace("\n", " ")[:100]
            print(f"    · {src}: {head}...")

    return {
        "label": label,
        "n_docs": len(docs),
        "n_chunks": n,
        "n_with_code": len(with_code),
        "n_broken": len(broken),
        "broken_ratio": round(len(broken) / n, 4) if n else 0.0,
        "mean_len": round(statistics.mean(lens), 1) if lens else 0,
        "median_len": round(statistics.median(lens), 1) if lens else 0,
        "max_len": max(lens) if lens else 0,
    }


def main():
    ap = argparse.ArgumentParser(description="分析切分质量（代码块完整性）")
    ap.add_argument("--dir", default=None, help="文档目录，默认取 config.yaml 的 data_dir")
    ap.add_argument("--chunk-size", type=int, default=None)
    ap.add_argument("--chunk-overlap", type=int, default=None)
    ap.add_argument("--compare", action="store_true",
                    help="同时对比 naive(recursive) 与 code_aware 两种切分")
    args = ap.parse_args()

    data_dir = args.dir or CONFIG["data_dir"]
    cs = args.chunk_size or CONFIG["chunk_size"]
    co = args.chunk_overlap if args.chunk_overlap is not None else CONFIG["chunk_overlap"]

    print(f"扫描目录: {data_dir}")
    docs = load_all_docs(data_dir)
    if not docs:
        raise SystemExit("未找到任何文档")

    label = f"{Path(data_dir).name} (chunk_size={cs}, overlap={co})"

    if not args.compare:
        chunks = split_documents(docs, strategy="recursive", chunk_size=cs, chunk_overlap=co)
        analyze(docs, chunks, label + " | recursive")
        return

    # 对比模式：朴素递归切分 vs 代码块感知切分
    naive = split_documents(docs, strategy="recursive", chunk_size=cs, chunk_overlap=co)
    r_naive = analyze(docs, naive, label + " | recursive（朴素）")

    from src.chunker_code_aware import split_code_aware
    aware = split_code_aware(docs, chunk_size=cs, chunk_overlap=co)
    r_aware = analyze(docs, aware, label + " | code_aware（代码块感知）")

    print()
    print("=" * 68)
    print("📊 前后对比")
    print("=" * 68)
    print(f"  {'方案':<24} {'chunk数':>8} {'残缺数':>8} {'残缺率':>10}")
    print(f"  {'-'*24} {'-'*8} {'-'*8} {'-'*10}")
    for r in (r_naive, r_aware):
        name = "recursive（朴素）" if r is r_naive else "code_aware（感知）"
        print(f"  {name:<24} {r['n_chunks']:>8} {r['n_broken']:>8} "
              f"{r['broken_ratio']*100:>9.2f}%")
    print()
    print(f"  ✅ 代码块残缺率：{r_naive['broken_ratio']*100:.2f}% → {r_aware['broken_ratio']*100:.2f}%")


if __name__ == "__main__":
    main()
