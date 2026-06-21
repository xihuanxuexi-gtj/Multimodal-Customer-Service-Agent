# -*- coding: utf-8 -*-
"""本地 LLM 裁判（质量代理）。

近似赛题的 LLM 评判（整体回答质量）。**相对代理**：用于比较"改前 vs 改后"哪个高，
不追求对齐到官方绝对分。默认裁判模型 qwen-plus（可用 JUDGE_MODEL 环境变量切换）。

用法：
  python evaluation/llm_judge.py submission.csv            # 评整份 CSV
  python evaluation/llm_judge.py submission.csv --ids 87,106,67
可导入：judge_answers(items, workers) -> {id: {...}}
"""
import os, re, sys, json, csv, argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (QUESTION_FILE, CLASSIFIED_FILE, IMAGE_DESC_FILE,
                             QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL)

JUDGE_MODEL = os.getenv("JUDGE_MODEL", QWEN_MODEL)   # 默认 qwen-plus

_IMG_DESC = None
def _img_desc():
    global _IMG_DESC
    if _IMG_DESC is None:
        try:
            _IMG_DESC = json.load(open(IMAGE_DESC_FILE, encoding="utf-8"))
        except Exception:
            _IMG_DESC = {}
    return _IMG_DESC


def annotate_pics(ret):
    """把 ret 里第 k 个 <PIC> 就地替换成【配图k: 图片内容描述】，让裁判能判图文互补。
    依赖末尾 ["id",...] 列表与 <PIC> 顺序一一对应（提交格式保证）。"""
    img = _img_desc()
    m = re.search(r'\[("[^"]*"(?:,\s*"[^"]*")*)\]\s*$', ret)
    ids, body = [], ret
    if m:
        try:
            ids = json.loads("[" + m.group(1) + "]")
            body = ret[:m.start()].rstrip()
        except Exception:
            ids = []
    out, k = [], 0
    for seg in re.split(r'(<PIC>)', body):
        if seg == '<PIC>':
            if k < len(ids):
                d = (img.get(ids[k], {}) or {}).get("description", "")
                d = re.sub(r'\s+', ' ', d).strip()[:130]
                out.append(f"【配图{k+1}：{d}】")
                k += 1
            else:
                out.append("<PIC>")
        else:
            out.append(seg)
    return "".join(out)

# ── 产品手册题 rubric（A/B/D）──
RUBRIC_PRODUCT = """你是产品手册客服问答的质量评审。根据【用户问题】给【客服回答】打分（0-10，可一位小数）。

评分维度（综合成一个总分 score，越高越好）：
1. 内容质量（最重要，权重最大）：是否准确忠于产品手册、信息详细有深度、**覆盖问题里每一个子诉求**（多问句必须逐项回答，漏答子问题严重扣分）。内容空泛、避而不答、或编造手册外信息要扣分。
2. 结构与连贯：条理清晰、步骤/清单格式得当、逻辑连贯、读起来不啰嗦也不残缺。
3. 表达：直接作答，无"您好/根据手册/以下是"等客套开场白，无 markdown 加粗或符号，语言自然。
4. 图文互补（真实评分项）：回答里每个【配图N：…】是它在该位置引用的真实图片内容。判断该图是否与紧邻正文互补、能增强理解。配图内容与正文一致/补充=加分；该配图却没配、或配了与正文无关的图=扣分。

【用户问题】
{question}

【客服回答（其中【配图N：…】是该处引用图片的真实内容）】
{answer}

只输出 JSON（不要任何其他内容）：
{{"score": <0-10>, "content": <0-10>, "structure": <0-10>, "image": <0-10>, "reason": "<一句话点评，指出主要失分点>"}}"""

# ── 通用客服题 rubric（C）──
RUBRIC_CS = """你是电商通用客服的质量评审。根据【用户问题】给【客服回答】打分（0-10，可一位小数）。

评分维度（综合成一个总分 score）：
1. 诉求覆盖（最重要）：是否识别并逐项回应了客户的每一个独立诉求，不遗漏、不混为一谈。
2. 政策准确与不编造：自然嵌入相关政策（7天无理由、三包、运费险等），用"1-3个工作日"等留有余地的表述，不编造工单号/快递公司/法条/超额承诺。
3. 语气与共情：亲切自然、投诉类先共情致歉再给方案。
4. 表达规范：以"您好"开头但不啰嗦，无 markdown，无 <PIC>，结尾轻量不官腔。

【用户问题】
{question}

【客服回答】
{answer}

只输出 JSON（不要任何其他内容）：
{{"score": <0-10>, "content": <0-10>, "structure": <0-10>, "expression": <0-10>, "reason": "<一句话点评>"}}"""


def _client():
    from openai import OpenAI
    return OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL)


def judge_one(qid, question, answer, category, client):
    if category != "C":
        answer = annotate_pics(answer)          # 把图片描述就地嵌入，供裁判判图文互补
    rubric = RUBRIC_CS if category == "C" else RUBRIC_PRODUCT
    prompt = rubric.format(question=question, answer=answer)
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0, max_tokens=300, timeout=40,
            )
            txt = resp.choices[0].message.content.strip()
            m = re.search(r'\{[\s\S]*\}', txt)
            data = json.loads(m.group(0))
            return {
                "id": qid, "category": category,
                "score": float(data.get("score", 0)),
                "content": float(data.get("content", 0)),
                "structure": float(data.get("structure", 0)),
                "image": float(data.get("image", data.get("expression", 0))),
                "reason": str(data.get("reason", "")),
            }
        except Exception as e:
            if attempt == 2:
                return {"id": qid, "category": category, "score": None,
                        "reason": f"[judge失败] {str(e)[:60]}"}


def judge_answers(items, workers=8):
    """items: list of dict(id, question, answer, category). 返回 {id: result}."""
    client = _client()
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(judge_one, it["id"], it["question"], it["answer"],
                          it.get("category", "A"), client) for it in items]
        for f in futs:
            r = f.result()
            out[str(r["id"])] = r
    return out


def _load_questions():
    cls = {str(c["id"]): c for c in json.load(open(CLASSIFIED_FILE, encoding="utf-8"))}
    return cls


def aggregate(results):
    scored = [r for r in results.values() if r.get("score") is not None]
    if not scored:
        return {}
    mean = sum(r["score"] for r in scored) / len(scored)
    by_cat = {}
    for r in scored:
        by_cat.setdefault(r["category"], []).append(r["score"])
    return {
        "n": len(scored),
        "mean_0_10": round(mean, 3),
        "mean_0_1": round(mean / 10, 3),
        "by_category": {k: round(sum(v) / len(v), 2) for k, v in sorted(by_cat.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("--ids", default="", help="逗号分隔的题号，留空=全部")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cls = _load_questions()
    rows = list(csv.DictReader(open(args.csv_path, encoding="utf-8-sig")))
    want = set(args.ids.split(",")) if args.ids else None
    items = []
    for r in rows:
        qid = str(r["id"])
        if want and qid not in want:
            continue
        c = cls.get(qid, {})
        items.append({"id": qid, "question": c.get("question", ""),
                      "answer": r["ret"], "category": c.get("category", "A")})
    print(f"评判 {len(items)} 题（模型 {JUDGE_MODEL}）...")
    results = judge_answers(items, workers=args.workers)
    agg = aggregate(results)
    print(f"\n聚合: {json.dumps(agg, ensure_ascii=False)}")
    lows = sorted([r for r in results.values() if r.get("score") is not None],
                  key=lambda x: x["score"])[:10]
    print("\n最低分 10 题:")
    for r in lows:
        print(f"  [{r['id']}] {r['score']:.1f} ({r['category']}) {r['reason'][:70]}")


if __name__ == "__main__":
    main()
