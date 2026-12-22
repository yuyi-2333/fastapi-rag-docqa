"""
RAG 检索效果评估脚本

用法:
    python -m scripts.evaluate                    # 对比 vector / bm25 / hybrid 三种模式
    python -m scripts.evaluate --mode hybrid      # 只跑一种模式
    python -m scripts.evaluate --k 3              # 指定 top_k
    python -m scripts.evaluate --eval-file data/eval_seed.jsonl

指标说明:
    Hit@K        命中率：Top-K 中至少有一个相关片段的问题占比
    MRR@K        平均倒数排名：正确答案排得越靠前分数越高（0~1）
    Precision@K  精确率：Top-K 中被判定为相关的片段比例
    p50/p95      单次检索耗时（毫秒）
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

# 模型已缓存，强制离线可避免每次都去 ping HuggingFace（省时且不受 429 影响）
os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CONFIG
from src.vectorstore import build_vectorstore
from src.retriever import HybridRetriever


# ----------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------
def _disp_width(s: str) -> int:
    """计算终端显示宽度：中文算 2 个字符。"""
    return sum(2 if ord(ch) > 127 else 1 for ch in s)


def _pad(s: str, width: int) -> str:
    return s + " " * max(0, width - _disp_width(s))


def load_eval_set(path: str | Path) -> list[dict]:
    """加载 jsonl 格式的评估集，每行一个 JSON 对象。"""
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"❌ {path} 第 {lineno} 行 JSON 解析失败: {e}")
            if "question" not in obj or "relevant_keywords" not in obj:
                raise SystemExit(f"❌ {path} 第 {lineno} 行缺少 question / relevant_keywords 字段")
            items.append(obj)
    if not items:
        raise SystemExit(f"❌ 评估集为空: {path}")
    return items


def is_relevant(text: str, keywords: list[str]) -> bool:
    """片段中只要出现任意一个关键词，即判定为相关。"""
    return any(kw and kw in text for kw in keywords)


def pctl(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round(p * (len(s) - 1))))
    return s[idx]


# ----------------------------------------------------------------------
# 单模式评估
# ----------------------------------------------------------------------
def evaluate_mode(vs, mode: str, eval_items: list[dict], k: int, repeat: int = 3) -> dict:
    # hybrid_rerank = 混合检索 + CrossEncoder 精排（召回 Top-20 → 重排 → Top-K）
    rerank = mode == "hybrid_rerank"
    base_mode = "hybrid" if rerank else mode
    retriever = HybridRetriever(vs, k=k, mode=base_mode, rerank=rerank)

    rows = []
    for item in eval_items:
        q = item["question"]
        kws = item["relevant_keywords"]

        # 延迟取 repeat 次的中位数，抵消系统负载抖动；指标用第一次的结果
        latency_samples = []
        docs = None
        for _ in range(max(1, repeat)):
            t0 = time.perf_counter()
            docs = retriever.retrieve(q)
            latency_samples.append((time.perf_counter() - t0) * 1000)
        latency_ms = statistics.median(latency_samples)

        ranks = [r for r, d in enumerate(docs, 1) if is_relevant(d.page_content, kws)]
        hit = 1 if ranks else 0
        mrr = 1.0 / ranks[0] if ranks else 0.0
        precision = len(ranks) / len(docs) if docs else 0.0

        rows.append({
            "qid": item.get("qid", ""),
            "question": q,
            "hit": hit,
            "mrr": round(mrr, 4),
            "precision": round(precision, 4),
            "first_rank": ranks[0] if ranks else None,
            "latency_ms": round(latency_ms, 2),
        })

    n = len(rows)
    latencies = [r["latency_ms"] for r in rows]
    return {
        "mode": mode,
        "k": k,
        "n_questions": n,
        "hit_at_k": round(sum(r["hit"] for r in rows) / n, 4),
        "mrr_at_k": round(sum(r["mrr"] for r in rows) / n, 4),
        "precision_at_k": round(sum(r["precision"] for r in rows) / n, 4),
        "latency_p50_ms": round(pctl(latencies, 0.50), 2),
        "latency_p95_ms": round(pctl(latencies, 0.95), 2),
        "latency_mean_ms": round(statistics.mean(latencies), 2),
        "details": rows,
    }


# ----------------------------------------------------------------------
# 输出
# ----------------------------------------------------------------------
def print_summary(results: list[dict], eval_items: list[dict]) -> None:
    headers = ["检索模式", "Hit@K", "MRR@K", "Prec@K", "p50(ms)", "p95(ms)"]
    widths = [14, 8, 8, 8, 9, 9]

    print()
    print("=" * 72)
    print(f"📊 检索效果对比（{len(eval_items)} 条问题，K={results[0]['k']}）")
    print("=" * 72)
    print("".join(_pad(h, w) for h, w in zip(headers, widths)))
    print("-" * 72)
    for r in results:
        cells = [
            r["mode"],
            f"{r['hit_at_k']:.4f}",
            f"{r['mrr_at_k']:.4f}",
            f"{r['precision_at_k']:.4f}",
            f"{r['latency_p50_ms']:.1f}",
            f"{r['latency_p95_ms']:.1f}",
        ]
        print("".join(_pad(c, w) for c, w in zip(cells, widths)))
    print("-" * 72)

    # 相对 baseline（vector）的提升
    if len(results) > 1:
        base = next((r for r in results if r["mode"] == "vector"), results[0])
        print("\n📈 相对 vector 基线的变化：")
        for r in results:
            if r is base:
                continue
            dh = r["hit_at_k"] - base["hit_at_k"]
            dm = r["mrr_at_k"] - base["mrr_at_k"]
            print(f"   {_pad(r['mode'], 10)} Hit@K {dh:+.4f}   MRR@K {dm:+.4f}")

    # 失败问题清单
    print("\n❌ 未命中的问题（可用于排查检索短板）：")
    any_miss = False
    for r in results:
        miss = [d for d in r["details"] if d["hit"] == 0]
        if miss:
            any_miss = True
            print(f"   [{r['mode']}] {len(miss)} 条")
            for d in miss[:5]:
                print(f"      - {d['qid']} {d['question'][:40]}")
    if not any_miss:
        print("   无，全部命中 ✅")
    print()


def save_report(results: list[dict], eval_items: list[dict], eval_file: str) -> Path:
    out_dir = PROJECT_ROOT / "eval_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # JSON 明细
    json_path = out_dir / f"eval_{ts}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": ts,
            "eval_file": str(eval_file),
            "n_questions": len(eval_items),
            "k": results[0]["k"],
            "results": results,
        }, f, ensure_ascii=False, indent=2)

    # Markdown 报告
    md_path = out_dir / f"eval_{ts}.md"
    lines = [
        f"# RAG 检索评估报告",
        "",
        f"- 时间：{ts}",
        f"- 评估集：`{eval_file}`（{len(eval_items)} 条）",
        f"- Top-K：{results[0]['k']}",
        f"- 向量库：`{CONFIG['vectorstore_dir']}`",
        f"- Embedding：`{CONFIG['embedding_model']}`",
        "",
        "## 结果对比",
        "",
        "| 检索模式 | Hit@K | MRR@K | Precision@K | p50 (ms) | p95 (ms) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(
            f"| {r['mode']} | {r['hit_at_k']:.4f} | {r['mrr_at_k']:.4f} | "
            f"{r['precision_at_k']:.4f} | {r['latency_p50_ms']:.1f} | {r['latency_p95_ms']:.1f} |"
        )

    lines += ["", "## 逐题明细", ""]
    for r in results:
        lines.append(f"### {r['mode']}")
        lines.append("")
        lines.append("| qid | 问题 | 命中 | 首个相关排名 | MRR | 耗时(ms) |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for d in r["details"]:
            mark = "✅" if d["hit"] else "❌"
            lines.append(
                f"| {d['qid']} | {d['question']} | {mark} | {d['first_rank'] or '-'} | "
                f"{d['mrr']:.4f} | {d['latency_ms']:.1f} |"
            )
        lines.append("")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"📄 明细 JSON: {json_path}")
    print(f"📄 报告 Markdown: {md_path}")
    return md_path


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="RAG 检索效果评估")
    parser.add_argument("--mode", default="compare",
                        choices=["compare", "vector", "bm25", "hybrid", "hybrid_rerank"],
                        help="compare=四种模式全跑（默认，含 rerank，CPU 上约多花 1-2 分钟）")
    parser.add_argument("--k", type=int, default=None, help="Top-K，默认取 config.yaml")
    parser.add_argument("--eval-file", default=str(PROJECT_ROOT / "data" / "eval_seed.jsonl"))
    parser.add_argument("--repeat", type=int, default=3,
                        help="每个问题重复检索次数，取延迟中位数（默认 3）")
    args = parser.parse_args()

    eval_items = load_eval_set(args.eval_file)
    k = args.k or CONFIG["top_k"]
    print(f"✅ 评估集加载完成：{len(eval_items)} 条问题，K={k}")

    vs = build_vectorstore()
    modes = ["vector", "bm25", "hybrid", "hybrid_rerank"] if args.mode == "compare" else [args.mode]

    # 预热：模型首次推理、BM25 首次构建都有冷启动开销，不能算进延迟统计
    print("\n🔥 预热中（首条不计入延迟统计）...")
    warmup = HybridRetriever(vs, k=k, mode="hybrid")
    warmup.retrieve("预热查询")

    results = []
    for m in modes:
        print(f"\n▶ 正在评估模式：{m} ...")
        results.append(evaluate_mode(vs, m, eval_items, k, repeat=args.repeat))

    print_summary(results, eval_items)
    save_report(results, eval_items, args.eval_file)


if __name__ == "__main__":
    main()
