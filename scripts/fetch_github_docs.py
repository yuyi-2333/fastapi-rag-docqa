"""
从 GitHub 仓库抓取指定目录下的 Markdown 文档，落到本地 data 目录。

网络环境说明（这是踩过的坑，也是可讲的工程细节）：
    - raw.githubusercontent.com 在本机被重置（WinError 10054）
    - codeload tarball 只有 0.03 MB/s，全仓库下载不可行
    - GitHub contents API 可用，但未认证限流 60 次/小时，128 个文件不够用
    → 最终方案：trees API 一次拿全量文件清单（1 次请求）
                 + gh-proxy.com 代理逐文件拉 raw 内容（不限流）

用法:
    python -m scripts.fetch_github_docs --repo fastapi/fastapi --subdir docs/zh/docs --out data_fastapi_zh
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HEADERS = {"User-Agent": "Mozilla/5.0 (rag-project doc fetcher)"}
DEFAULT_PROXY = "https://gh-proxy.com/"


def _get_json(url: str, timeout: int = 40, retries: int = 3) -> dict:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            return json.loads(raw.decode("utf-8"))
        except Exception as e:
            last = e
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"请求失败（已重试 {retries} 次）: {url}\n{last}")


def list_markdown(repo: str, ref: str, subdir: str) -> list[str]:
    """
    只拉子目录的文件树（响应体小，避免整仓库 tree 被截断）。
    GitHub 支持 `{ref}:{path}` 形式直接定位子树，例如 master:docs/zh/docs
    """
    subdir = subdir.strip("/")
    url = (f"https://api.github.com/repos/{repo}/git/trees/"
           f"{urllib.parse.quote(ref + ':' + subdir)}?recursive=1")
    print(f"[List] 获取子目录文件树: {repo}@{ref}:{subdir}")
    tree = _get_json(url)
    if tree.get("truncated"):
        print("[List] ⚠️ 文件树被截断，结果可能不完整")
    paths = [
        f"{subdir}/{t['path']}" for t in tree.get("tree", [])
        if t.get("type") == "blob" and t["path"].endswith(".md")
    ]
    print(f"[List] 匹配到 {len(paths)} 个 .md 文件")
    return paths


def download_one(repo: str, ref: str, path: str, proxy: str,
                 out_dir: Path, subdir: str, retries: int = 2) -> dict | None:
    raw = f"https://raw.githubusercontent.com/{repo}/{ref}/{path}"
    url = proxy + raw if proxy else raw
    inner = path[len(subdir.strip("/")) + 1:]
    target = out_dir / inner
    target.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=45) as r:
                data = r.read()
            if not data.strip():
                raise ValueError("空响应")
            target.write_bytes(data)
            return {"path": str(target.relative_to(PROJECT_ROOT)), "inner_path": inner,
                    "bytes": len(data)}
        except Exception as e:
            if attempt == retries:
                print(f"  ✗ {inner}: {type(e).__name__} {str(e)[:60]}")
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def main():
    ap = argparse.ArgumentParser(description="抓取 GitHub 仓库的 Markdown 文档")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ref", default="master")
    ap.add_argument("--subdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--proxy", default=DEFAULT_PROXY,
                    help="raw 内容代理前缀，留空则直连 raw.githubusercontent.com")
    ap.add_argument("--workers", type=int, default=6, help="并发下载数")
    ap.add_argument("--limit", type=int, default=0, help="只下载前 N 个（调试用）")
    args = ap.parse_args()

    out_dir = PROJECT_ROOT / args.out
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = list_markdown(args.repo, args.ref, args.subdir)
    if args.limit:
        paths = paths[: args.limit]

    print(f"[Fetch] 开始下载 {len(paths)} 个文件 (workers={args.workers}, proxy={args.proxy})")
    t0 = time.time()
    records, failed = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_one, args.repo, args.ref, p, args.proxy,
                        out_dir, args.subdir): p
            for p in paths
        }
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            if rec:
                records.append(rec)
            else:
                failed += 1
            if i % 20 == 0 or i == len(futures):
                print(f"  进度 {i}/{len(futures)}  成功 {len(records)}  失败 {failed}")

    meta = {
        "repo": args.repo,
        "ref": args.ref,
        "subdir": args.subdir,
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "file_count": len(records),
        "failed": failed,
        "total_bytes": sum(r["bytes"] for r in records),
        "files": records,
    }
    with open(out_dir / "_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[Fetch] 完成：{len(records)} 个文件, {meta['total_bytes']/1024:.0f} KB, "
          f"耗时 {time.time()-t0:.1f}s, 失败 {failed}")


if __name__ == "__main__":
    main()
