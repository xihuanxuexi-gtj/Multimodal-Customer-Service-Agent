# -*- coding: utf-8 -*-
"""RAG 检索准确率评测（基于人工金标，离线可复现）。

数据
  · 金标   evaluation/gold_retrieval.csv —— 对 350 道产品题(A/B/D)人工标注的"正确出处"：
            gold_chunk_ids = 正确 chunk 编号，gold_manual_id = 正确手册。
  · 系统输出 data/processed/retrieval_results.json —— step6 三路召回+RRF+Reranker 的检索结果缓存。

做法
  对每道题，在系统检索的 top-k 里找"金标 chunk"出现的最佳排名，据此计算：
    chunk 级：Recall@1 / Recall@5 / Recall@8 / MRR
    手册级：Acc@1 / Acc@5（top-k 是否命中正确手册）
  纯离线字符串匹配，不加载任何模型、不调用任何 LLM，结果完全可复现。
  （chunk 编号带 _p0/_p1 段切后缀时，按去后缀的基号兼容匹配。）

用法
  conda activate agent
  python evaluation/eval_retrieval.py
"""
import csv, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD = Path(__file__).resolve().parent / "gold_retrieval.csv"
RETR = ROOT / "data" / "processed" / "retrieval_results.json"


def _base(cid: str) -> str:
    """去掉段切后缀（Manual09_c116_p1 -> Manual09_c116），兼容不同切分粒度。"""
    return re.sub(r"_p\d+$", "", cid)


def load_gold(path):
    gold = {}
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        ids = [x.strip() for x in re.split(r"[;,|]+", r.get("gold_chunk_ids", "")) if "_c" in x]
        ids = [x for x in ids if x]
        if ids:
            gold[str(r["id"])] = {
                "chunks": set(ids),
                "manual": r.get("gold_manual_id", "").strip(),
                "cat": r.get("category", ""),
            }
    return gold


def evaluate(gold, rr):
    N = miss = r1 = r5 = r8 = m1 = m5 = 0
    mrr = 0.0
    per = []
    for qid, g in gold.items():
        if qid not in rr:
            miss += 1
            continue
        rc = sorted(rr[qid].get("retrieved_chunks", []), key=lambda c: c.get("rank", 999))
        cids = [c.get("chunk_id", "") for c in rc]
        mans = [c.get("manual_id", "") for c in rc]
        gbase = {_base(x) for x in g["chunks"]}
        rank = next((i for i, c in enumerate(cids, 1)
                     if c in g["chunks"] or _base(c) in gbase), None)
        N += 1
        if rank:
            r1 += rank == 1
            r5 += rank <= 5
            r8 += rank <= 8
            mrr += 1.0 / rank
        if mans and mans[0] == g["manual"]:
            m1 += 1
        if g["manual"] in mans[:5]:
            m5 += 1
        per.append({"id": qid, "cat": g["cat"], "gold_rank": rank,
                    "manual_hit_top1": bool(mans and mans[0] == g["manual"])})
    return {
        "n": N, "miss": miss,
        "recall@1": round(r1 / N, 3), "recall@5": round(r5 / N, 3),
        "recall@8": round(r8 / N, 3), "mrr": round(mrr / N, 3),
        "manual_acc@1": round(m1 / N, 3), "manual_acc@5": round(m5 / N, 3),
    }, per


def main():
    gold = load_gold(GOLD)
    rr = {str(x["id"]): x for x in json.load(open(RETR, encoding="utf-8"))}
    agg, _ = evaluate(gold, rr)
    print(f"参与评测 {agg['n']} 题（金标 {len(gold)}，retrieval_results 缺 {agg['miss']}）")
    print("=== RAG 检索准确率（金标 GT，a0.8 当前 retrieval_results.json）===")
    print(f"chunk 级  Recall@1={agg['recall@1']}  Recall@5={agg['recall@5']}  "
          f"Recall@8={agg['recall@8']}  MRR={agg['mrr']}")
    print(f"手册级    Acc@1={agg['manual_acc@1']}   Acc@5={agg['manual_acc@5']}")


if __name__ == "__main__":
    main()
