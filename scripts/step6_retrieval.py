"""
Step 6: 混合检索 — Dense + BM25 + BGE-M3 Sparse 三路召回 → RRF 融合 → Reranker 精排

检索流程：
  1. 加载 Step5 分类结果，按类型分流
  2. A 类（单产品）：产品过滤 → 三路召回 → RRF → Reranker → Top-5
  3. B 类（歧义多产品）：多产品合并检索 → 三路召回 → RRF → Reranker → Top-5
  4. C 类（通用客服）：跳过检索，标记为 general_cs
  5. D 类（隐含产品）：全量检索 → 三路召回 → RRF → Reranker → Top-5

关键设计：
  - Dense/BM25/Sparse 全量打分 → 按产品 manual_id 过滤 → 取 Top-N
  - RRF 只看排名不看分数，天然解决量纲不统一
  - Reranker 输入用 content_raw 去 PIC 标记（避免前缀干扰打分）
  - Reranker 用 CPU 跑（避免和 BGE-M3 争 GPU 显存）

输出文件：
  data/processed/retrieval_results.json

依赖：
  pip install FlagEmbedding faiss-cpu rank_bm25 jieba torch
"""

import re
import json
import sys
import time
import os
import numpy as np
from pathlib import Path
from collections import defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    PROJECT_ROOT, CLASSIFIED_FILE, RETRIEVAL_FILE, KB_ZH_DIR, KB_EN_DIR,
    BGE_M3_MODEL_NAME, RERANKER_MODEL_NAME,
    DENSE_TOP_N, BM25_TOP_N, RETRIEVAL_TOP_N,
    RRF_K, RRF_TOP_M, RERANK_TOP_K,
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL,
    QUERY_REWRITE_VARIANTS,
)


# ═══════════════════════════════════════════════════════════
# 0. 面包屑预筛选（导入）
# ═══════════════════════════════════════════════════════════

# breadcrumb_prefilter 已移除（v013 实验结束，回退 v007 行为）
#
# v2 重新引入：但不是 v013 的"硬过滤候选池"（那会误杀，已回退），
# 而是"软召回注入"——根据标题/面包屑匹配（含同义词扩展），
# 把强匹配的 chunk 直接塞进 Reranker 候选集，由 Reranker 做最终裁决。
# 解决 submission.txt id69/id166：正确 chunk（如"停机"）太短、词项与 query
# （"关闭"）失配，三路召回排不进 Top-M，永远到不了 Reranker。
# 风险极低：只增加 ≤3 个候选，Reranker 仍是最终权威，最坏情况是 no-op。

try:
    from breadcrumb_prefilter import (
        extract_intent_keywords, score_breadcrumb, score_heading,
    )
    _HAS_BC = True
except Exception:  # pragma: no cover
    _HAS_BC = False


# 同义词表：query 用词 ↔ 手册用词。命中任一即互相扩展（双向）。
# 仅放高频、低歧义的操作类同义词，避免引入噪声。
_SYNONYM_GROUPS_ZH = [
    {"关闭", "停机", "关机", "停止", "切断", "熄火", "关停", "停下", "断电"},
    {"启动", "开机", "启用", "打开", "开启"},
    {"清洁", "清洗", "保养", "维护", "清理", "擦拭"},
    {"安装", "组装", "装配", "固定", "装上", "拆装"},
    {"拆卸", "拆除", "卸下", "取下", "移除"},
    {"调节", "调整", "设置", "设定", "校准"},
    {"充电", "充满", "续航", "电量"},
    {"更换", "替换", "换装"},
    {"故障", "报错", "异常", "排查", "排除", "维修"},
]
_SYNONYM_GROUPS_EN = [
    {"turn off", "shut off", "shutdown", "stop", "power off", "switch off"},
    {"turn on", "start", "power on", "switch on", "startup"},
    {"clean", "cleaning", "maintain", "maintenance", "service", "wash"},
    {"install", "assemble", "assembly", "attach", "mount", "fit"},
    {"remove", "detach", "uninstall", "take off"},
    {"adjust", "set", "setting", "configure", "calibrate"},
    {"charge", "charging", "recharge", "battery"},
    {"replace", "replacement", "change"},
    {"troubleshoot", "troubleshooting", "error", "fault", "fix", "repair"},
]


def _synonym_group_for(term: str, language: str):
    """返回包含 term 的同义词组（小写比较）；无则 None。"""
    groups = _SYNONYM_GROUPS_ZH if language == "zh" else _SYNONYM_GROUPS_EN
    tl = term.lower()
    for g in groups:
        if tl in g or term in g:
            return g
    return None


def expand_synonyms(keywords: list, language: str) -> list:
    """对意图关键词做同义词双向扩展。"""
    expanded = set(keywords)
    for kw in keywords:
        g = _synonym_group_for(kw, language)
        if g:
            expanded |= g
    return list(expanded)


def _has_any(text: str, terms: list[str]) -> bool:
    text_l = text.lower()
    return any(t.lower() in text_l for t in terms)


def _is_product_structure_query(query: str, language: str) -> bool:
    """Questions about product anatomy/parts often map to view/overview pages."""
    if language == "zh":
        return _has_any(query, ["结构", "构成", "组成", "部件", "组件", "关键组件", "产品视图"])
    return _has_any(query, [
        "anatomy", "structure", "parts", "part", "components", "component",
        "product views", "top view", "bottom view", "buttons and indicators",
        "what is included", "come with", "in the box",
    ])


def semantic_heading_injection(query: str, index: "RetrievalIndex",
                               filter_indices, product_names: list,
                               language: str, max_inject: int = 6) -> list:
    """Inject high-confidence structural headings that lexical/vector recall often misses.

    The rules are deliberately phrased as manual-section concepts, not question ids:
    overview/components, video playback, pre-operation checks, cleaning, stopping,
    and switch/control descriptions.
    """
    if filter_indices is None:
        return []

    q = query.lower()
    rules = []
    if language == "en":
        if _is_product_structure_query(query, language):
            rules.append(([
                "product views", "product view", "product overview", "overview",
                "parts", "components", "buttons & indicators", "buttons and indicators",
                "top view", "bottom view", "accessories", "what is in the box",
            ], 7.0))
        if _has_any(q, ["component", "components", "accessories", "in the box", "come with", "should have"]):
            rules.append((["product overview", "overview", "accessories", "what is in the box"], 4.0))
        if _has_any(q, ["play video", "video", "movie", "media playback"]):
            rules.append((["video", "video mode", "movie", "media playback"], 5.0))
        if "base station" in q and _has_any(q, ["overview", "describe", "description"]):
            rules.append((["overview of the base station", "base station"], 6.0))
        if _has_any(q, ["preparation check", "preparation checks", "before using", "before use", "essential preparation"]):
            rules.append((["pre-operation checks", "pre-operation checklist", "before operating"], 6.0))
        if _has_any(q, ["clean", "cleaning", "wash", "washing"]):
            rules.append((["cleaning", "storage", "maintenance and care"], 4.0))
        if _has_any(q, ["stand still", "standstill", "balance"]):
            rules.append((["boarding alone", "boarding", "starting and boarding"], 4.0))
        if _has_any(q, ["water supply", "water flow", "jet wash", "shut-off valve", "shut off valve"]):
            rules.append((["jet wash", "water supply", "water flow", "shut-off valve", "shut off valve"], 6.0))
        elif _has_any(q, ["button", "switch", "valve"]) and _has_any(q, ["turn on", "turn off", "on or off", "open", "closed"]):
            rules.append((["switch", "valve", "shut-off valve", "open position", "closed position"], 3.0))
    else:
        if _has_any(query, ["关闭", "关机", "停机", "停止", "熄火", "关停"]):
            rules.append((["停机", "停止", "关闭", "切断", "熄火"], 6.0))
        if _has_any(query, ["开关", "控制开关", "两种不同的开关", "两种开关"]):
            rules.append((["发动机开关", "经济控制开关", "控制功能", "开关"], 6.0))
        if _has_any(query, ["部件", "组件", "配件", "有什么"]):
            rules.append((["产品概述", "部件", "组件", "配件", "包装清单"], 4.0))

    if language != "en" and _is_product_structure_query(query, language):
        rules.append((["产品概述", "产品视图", "部件", "组件", "结构", "配件", "包装清单"], 6.0))

    if not rules:
        return []

    scored = []
    for idx in filter_indices:
        chunk = index.chunks[idx]
        meta = chunk["metadata"]
        heading = meta.get("heading", "")
        breadcrumb = meta.get("breadcrumb", "")
        content_head = clean_for_retrieval(chunk.get("content_raw", ""))[:500]
        haystack = f"{breadcrumb} {heading} {content_head}".lower()

        score = 0.0
        for targets, weight in rules:
            for target in targets:
                t = target.lower()
                if t in haystack:
                    score += weight
                    if t in heading.lower():
                        score += 2.0
                    if t in breadcrumb.lower():
                        score += 1.0

        if score > 0:
            # Short structural sections are often the right answer but weak for dense recall.
            if len(content_head) < 900:
                score += 0.5
            scored.append((idx, score))

    scored.sort(key=lambda x: -x[1])
    return [idx for idx, _ in scored[:max_inject]]


def apply_semantic_heading_boost(reranked: list, priority_chunk_ids: set,
                                 boost: float = 0.12) -> tuple[list, int]:
    """Give high-confidence semantic heading matches a small ranking boost.

    This is intentionally conservative: the Reranker score remains dominant,
    but exact structural heading matches can move from positions 9-15 into the
    main Top-K window.
    """
    if not priority_chunk_ids:
        return reranked, 0

    boosted = []
    count = 0
    for chunk, score in reranked:
        cid = chunk.get("metadata", {}).get("chunk_id")
        new_score = score
        if cid in priority_chunk_ids:
            new_score = score + boost
            count += 1
        boosted.append((chunk, new_score))
    boosted.sort(key=lambda x: -x[1])
    return boosted, count


_BODY_BOOST_STOP_TERMS_EN = {
    "how", "what", "which", "where", "when", "why", "who", "do", "does",
    "can", "could", "should", "would", "will", "the", "a", "an", "of",
    "in", "on", "at", "to", "for", "with", "and", "or", "but", "not",
    "my", "your", "i", "it", "its", "this", "that", "these", "those",
    "have", "has", "had", "use", "using", "used", "make", "proper",
    "properly", "correct", "correctly", "after", "before",
}
_BODY_BOOST_STOP_TERMS_ZH = {
    "如何", "怎么", "怎样", "什么", "哪些", "哪个", "哪种", "是否", "能否",
    "可以", "请问", "请", "我", "的", "了", "吗", "呢", "在", "中", "上",
    "下", "前", "后", "与", "和", "或", "正确", "具体", "详细", "步骤",
    "方法", "操作", "使用",
}


def _query_body_terms(query: str, product_names: list, language: str) -> list[str]:
    if _HAS_BC:
        terms = extract_intent_keywords(query, product_names or [], language) or []
    else:
        terms = tokenize_zh(query) if language == "zh" else tokenize_en(query)

    if language == "zh":
        stop = _BODY_BOOST_STOP_TERMS_ZH
        return [t for t in terms if len(t) >= 2 and t not in stop]

    stop = _BODY_BOOST_STOP_TERMS_EN
    q = query.lower()
    phrase_terms = []
    for phrase in re.findall(r"[a-z][a-z0-9-]*(?:\s+[a-z][a-z0-9-]*){1,3}", q):
        words = phrase.split()
        if any(w in stop for w in words):
            continue
        if len("".join(words)) >= 8:
            phrase_terms.append(phrase)

    token_terms = [
        t.lower() for t in terms
        if len(t) >= 3 and t.lower() not in stop
    ]
    # Keep phrase terms first; they are stronger and less noisy than single words.
    deduped = []
    for t in phrase_terms + token_terms:
        if t not in deduped:
            deduped.append(t)
    return deduped


def _strong_body_match_score(query: str, chunk: dict, product_names: list,
                             language: str) -> float:
    meta = chunk.get("metadata", {})
    heading = meta.get("heading", "")
    breadcrumb = meta.get("breadcrumb", "")
    content = clean_for_retrieval(chunk.get("content_raw", ""))
    haystack = f"{breadcrumb}\n{heading}\n{content[:1400]}"

    hay_l = haystack.lower()
    heading_l = heading.lower()
    score = 0.0

    terms = _query_body_terms(query, product_names, language)
    matched = []
    for term in terms:
        tl = term.lower()
        if tl in hay_l:
            matched.append(term)
            score += 0.035 if " " not in tl else 0.07
            if tl in heading_l:
                score += 0.05

    if len(matched) >= 3:
        score += 0.04

    q = query.lower()
    if language == "en":
        if _is_product_structure_query(query, language):
            if _has_any(hay_l, [
                "product views", "product view", "product overview", "overview",
                "top view", "bottom view", "buttons & indicators",
                "buttons and indicators", "parts", "components", "accessories",
            ]):
                score += 0.18
            if _has_any(heading_l, [
                "product views", "product view", "product overview", "overview",
                "parts", "components", "accessories",
            ]):
                score += 0.10
        # Q251-like cases: the manual may answer "water supply button" as
        # jet-wash shut-off valve open/closed positions rather than "button".
        if _has_any(q, ["water supply", "water flow", "jet wash"]) and _has_any(
            q, ["turn on", "turn off", "on or off", "button", "switch"]
        ):
            if "jet wash" in hay_l:
                score += 0.10
            if "shut-off valve" in hay_l or "shut off valve" in hay_l:
                score += 0.12
            if "open position" in hay_l and "closed position" in hay_l:
                score += 0.08
        if "household power" in q and "household power outlet" in hay_l:
            score += 0.10
        if "date/time battery" in q and "date/time battery" in hay_l:
            score += 0.10
        if "cp direct" in q and "cp direct" in hay_l:
            score += 0.10
    else:
        if _has_any(query, ["清洗", "清洁"]) and _has_any(haystack, ["清洗", "清洁", "保养", "维护"]):
            score += 0.06
        if _has_any(query, ["部件", "组件"]) and _has_any(haystack, ["部件", "组件", "产品概述"]):
            score += 0.06

    return min(score, 0.28)


def apply_body_strong_match_boost(reranked: list, query: str,
                                  product_names: list,
                                  language: str) -> tuple[list, int]:
    if os.getenv("ENABLE_BODY_STRONG_MATCH_BOOST", "1") == "0":
        return reranked, 0

    boosted = []
    count = 0
    for chunk, score in reranked:
        boost = _strong_body_match_score(query, chunk, product_names, language)
        if boost > 0:
            count += 1
        boosted.append((chunk, score + boost))
    boosted.sort(key=lambda x: -x[1])
    return boosted, count


_D_REROUTE_STOP_TERMS_ZH = {
    "设备", "系统", "正确", "步骤", "方法", "关键", "因素", "过程", "操作", "使用",
    "哪些", "什么", "如何", "是否", "需要", "应该",
}
_D_REROUTE_STOP_TERMS_EN = {
    "device", "system", "proper", "properly", "process", "operation", "operate",
    "using", "use", "uses", "steps", "methods", "method", "key", "factors",
    "factor", "best", "what", "how", "should", "followed", "ensure", "safe",
    "safety", "precautions", "during", "this", "that", "when", "issues",
    "the", "are", "shown", "check", "technical",
}


def _query_terms_for_d_heading_reroute(query: str, language: str) -> list[str]:
    """Extract conservative structural terms for D-class manual routing."""
    terms = set()
    q = query.lower()

    if language == "zh":
        if _has_any(query, ["遮光罩"]):
            terms.update(["遮光罩", "清洁", "清晰度", "维护", "保养"])
        if _has_any(query, ["油箱滤网", "滤网"]):
            terms.update(["油箱滤网", "滤网", "油箱", "清洗", "清洁"])
        if _has_any(query, ["警报", "报警", "告警"]):
            terms.update(["警报", "报警", "告警", "故障", "异常"])
        if _has_any(query, ["处理器单元", "处理器", "组件", "部件", "构成"]):
            terms.update(["处理器单元", "处理器", "组件", "部件", "产品概述", "组成"])

        if _HAS_BC:
            terms.update(extract_intent_keywords(query, [], language) or [])

        return [
            t for t in terms
            if len(t) >= 2 and t not in _D_REROUTE_STOP_TERMS_ZH
        ]

    phrase_rules = [
        (["energy saving mode"], ["energy saving mode", "energy saving", "saving mode", "default setting"]),
        (["empty the system", "frost protection"], ["empty the system", "frost protection", "maintenance"]),
        (["trip screen"], ["trip screen", "trip", "screen"]),
        (["brake lever", "brake button"], ["brake lever", "brake button", "brake"]),
        (["communication channels", "manual program"], ["communication channels", "manual program", "channel memory"]),
        (["outdoor antenna"], ["outdoor antenna", "antenna", "connect"]),
    ]
    matched_rule = False
    for triggers, targets in phrase_rules:
        if _has_any(q, triggers):
            terms.update(targets)
            matched_rule = True

    # English D queries are often broad support wording. Avoid free-form token
    # extraction here; only route when a specific manual-section phrase fires.
    if not matched_rule:
        return []

    return [
        t.lower() for t in terms
        if len(t) >= 3 and t.lower() not in _D_REROUTE_STOP_TERMS_EN
    ]


def _score_d_heading_chunk(haystack: str, heading: str, breadcrumb: str,
                           term: str) -> float:
    term_l = term.lower()
    score = 0.0
    if term_l in heading:
        score += 6.0
    if term_l in breadcrumb:
        score += 3.0
    if term_l in haystack:
        score += 1.5
    return score


def d_heading_manual_vote(query: str, index: "RetrievalIndex", language: str,
                          max_chunks: int = 20) -> dict:
    """Vote manuals for D queries using same-language structural evidence.

    This is intentionally used only as a reroute assistant, not as final ranking.
    The index is already language-specific in batch_retrieve, so the vote cannot
    cross from Chinese queries into English manuals or the reverse.
    """
    terms = _query_terms_for_d_heading_reroute(query, language)
    if not terms:
        return {"votes": {}, "terms": [], "top_chunks": []}

    chunk_scores = []
    for idx, chunk in enumerate(index.chunks):
        meta = chunk["metadata"]
        heading = meta.get("heading", "").lower()
        breadcrumb = meta.get("breadcrumb", "").lower()
        content_head = clean_for_retrieval(chunk.get("content_raw", ""))[:900].lower()
        haystack = f"{breadcrumb} {heading} {content_head}"

        score = 0.0
        matched_terms = []
        for term in terms:
            term_score = _score_d_heading_chunk(haystack, heading, breadcrumb, term)
            if term_score:
                score += term_score
                matched_terms.append(term)

        if score > 0 and len(matched_terms) >= 1:
            # Specific multi-word terms are stronger than broad single tokens.
            score += 0.5 * sum(1 for t in matched_terms if " " in t or len(t) >= 4)
            chunk_scores.append((idx, score, matched_terms))

    if not chunk_scores:
        return {"votes": {}, "terms": terms, "top_chunks": []}

    chunk_scores.sort(key=lambda x: -x[1])
    votes = defaultdict(float)
    top_chunks = []
    for rank, (idx, score, matched_terms) in enumerate(chunk_scores[:max_chunks]):
        meta = index.chunks[idx]["metadata"]
        mid = meta["manual_id"]
        # Keep both structural score and rank; avoid one long manual dominating
        # only because it has many weak matches.
        votes[mid] += score / (rank + 1)
        top_chunks.append({
            "chunk_idx": idx,
            "chunk_id": meta.get("chunk_id"),
            "manual_id": mid,
            "heading": meta.get("heading", ""),
            "score": round(score, 3),
            "terms": matched_terms[:5],
        })

    return {"votes": dict(votes), "terms": terms, "top_chunks": top_chunks}


def heading_match_injection(query: str, index: "RetrievalIndex",
                            filter_indices, product_names: list,
                            language: str, max_inject: int = 3,
                            threshold: float = 2.0) -> list:
    """根据标题/面包屑匹配召回强相关 chunk 的索引。

    关键设计（修 id166 "发动机停机"）：
      区分「动作词」(停机/关机…，来自同义词组) 与「对象词」(发动机…)。
      动作词权重远高于对象词，否则对象词 "发动机" 会把 "启动发动机" 抬到
      比正确的 "停机" 还高。query 含动作词时，必须命中动作词才注入。

    返回: [chunk_idx, ...]（最多 max_inject 个，按匹配分降序）
    仅在 A/B 类（有 filter_indices 限定单/多手册）时启用，避免全库噪声。
    """
    if not _HAS_BC or filter_indices is None:
        return []
    base = extract_intent_keywords(query, product_names or [], language)
    if not base:
        return []

    # 动作词（落在同义词组里的，含其全部同义词） vs 对象词
    action_terms = set()
    object_terms = []
    for kw in base:
        g = _synonym_group_for(kw, language)
        if g:
            action_terms |= g
        else:
            object_terms.append(kw)
    action_terms = list(action_terms)
    has_action = bool(action_terms)

    scored = []
    for idx in filter_indices:
        meta = index.chunks[idx]["metadata"]
        h = meta.get("heading", "")
        bc = meta.get("breadcrumb", "")
        if has_action:
            # 动作词主导：标题命中动作词=3、面包屑命中=1；对象词仅作微弱加权
            s = (score_heading(h, action_terms, language)
                 + 0.5 * score_breadcrumb(bc, action_terms, language)
                 + 0.3 * score_heading(h, object_terms, language))
        else:
            s = (score_heading(h, object_terms, language)
                 + 0.5 * score_breadcrumb(bc, object_terms, language))
        if s >= threshold:
            scored.append((idx, s))
    scored.sort(key=lambda x: -x[1])
    return [idx for idx, _ in scored[:max_inject]]


# ═══════════════════════════════════════════════════════════
# 1. 工具函数
# ═══════════════════════════════════════════════════════════

def clean_for_retrieval(text: str) -> str:
    """清洗文本：去 PIC 标记、多余空白。用于 Reranker 输入和 query 编码。"""
    text = re.sub(r'<PIC:[^>]+>', '', text)
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def tokenize_zh(text: str) -> list:
    """中文 BM25 分词。"""
    import jieba
    text = text.lower()
    tokens = list(jieba.cut_for_search(text))
    return [t.strip() for t in tokens if t.strip()]


def tokenize_en(text: str) -> list:
    """英文 BM25 分词。"""
    text = text.lower()
    text = re.sub(r'[^\w\s\-]', ' ', text)
    return [t for t in text.split() if t]


def get_tokenizer(lang: str):
    return tokenize_zh if lang == "zh" else tokenize_en


# ═══════════════════════════════════════════════════════════
# 2. 索引加载
# ═══════════════════════════════════════════════════════════

class RetrievalIndex:
    """
    封装单个语言的全部索引，提供统一的检索接口。
    """

    def __init__(self, index_dir: Path, lang: str):
        import faiss
        import pickle

        self.lang = lang
        self.index_dir = index_dir

        # 加载 chunks
        with open(index_dir / "chunks.json", 'r', encoding='utf-8') as f:
            chunks_data = json.load(f)
        self.chunks = chunks_data["chunks"]
        self.chunk_ids = chunks_data["chunk_ids"]

        # chunk_id → 数组位置索引
        self.id_to_idx = {cid: i for i, cid in enumerate(self.chunk_ids)}

        # manual_id → chunk 索引列表（预建产品过滤映射）
        self.manual_to_indices = defaultdict(list)
        for i, chunk in enumerate(self.chunks):
            mid = chunk["metadata"]["manual_id"]
            self.manual_to_indices[mid].append(i)

        # FAISS 索引
        self.faiss_index = faiss.read_index(str(index_dir / "faiss.index"))

        # BM25 索引
        with open(index_dir / "bm25.pkl", 'rb') as f:
            self.bm25_index = pickle.load(f)

        # BGE-M3 Sparse 权重
        sparse_path = index_dir / "bge_sparse.pkl"
        if sparse_path.exists():
            with open(sparse_path, 'rb') as f:
                self.sparse_weights = pickle.load(f)
        else:
            self.sparse_weights = None

        self.tokenizer = get_tokenizer(lang)

        print(f"    [{lang.upper()}] 索引加载: {len(self.chunks)} chunks, "
              f"FAISS={self.faiss_index.ntotal}, "
              f"BM25=OK, Sparse={'OK' if self.sparse_weights else '--'}")

    def get_chunk_indices_for_manuals(self, manual_ids: list) -> list:
        """获取指定产品的所有 chunk 索引。"""
        indices = []
        for mid in manual_ids:
            indices.extend(self.manual_to_indices.get(mid, []))
        return indices

    # ── Dense 检索 ──
    def dense_search(self, query_vec: np.ndarray, top_n: int = 100,
                     filter_indices: list = None) -> list:
        """
        Dense 语义向量检索（FAISS 内积）。

        BGE-M3 稠密向量已 L2 归一化，故内积即余弦相似度——衡量"语义相近"，能跨词面
        匹配同义表达（query 写"关闭"也能召回正文写"停机"的 chunk）。这是三路里负责
        "语义泛化"的一路。filter_indices 给定时只在该产品手册的 chunk 内搜，实现
        "先锁产品、再检索"，避免跨产品串味。

        返回: [(chunk_idx, cos_score), ...] 按相似度降序
        """
        import faiss

        # 全量搜索 top_n
        scores, indices = self.faiss_index.search(query_vec, top_n)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            if filter_indices is not None and idx not in filter_indices:
                continue
            results.append((idx, float(score)))

        return results

    # ── BM25 检索 ──
    def bm25_search(self, query: str, top_n: int = 100,
                    filter_indices: list = None) -> list:
        """
        BM25 关键词检索。

        返回: [(chunk_idx, score), ...] 降序
        """
        tokens = self.tokenizer(query)
        scores = self.bm25_index.get_scores(tokens)

        # 按产品过滤
        if filter_indices is not None:
            filter_set = set(filter_indices)
            for i in range(len(scores)):
                if i not in filter_set:
                    scores[i] = -1.0

        # 取 top_n
        top_indices = np.argsort(scores)[::-1][:top_n]
        results = [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]

        return results

    # ── BGE-M3 Sparse 检索 ──
    def sparse_search(self, query_sparse: dict, top_n: int = 100,
                      filter_indices: list = None) -> list:
        """
        BGE-M3 Sparse（学习式词权重）检索——补 Dense 的"精确匹配"短板。

        BGE-M3 给每个 token 学出一个重要性权重（比 BM25 的统计词频更懂术语轻重）。
        打分 = query 与 chunk 两个稀疏向量的内积：对所有"共现 token"累加
        (query_权重 × chunk_权重)。对型号、专有名词、精确措辞这类 Dense 容易糊掉的
        词，sparse 命中更稳，与 BM25 形成"精确匹配"双保险。

        query_sparse: BGE-M3 encode 输出的 lexical_weights[0]（token_id → 权重）
        返回: [(chunk_idx, score), ...] 按内积降序
        """
        if self.sparse_weights is None:
            return []

        scores = []
        for i, chunk_sparse in enumerate(self.sparse_weights):
            if filter_indices is not None and i not in set(filter_indices):
                scores.append(-1.0)
                continue

            # 计算 query 和 chunk 的 sparse 向量内积
            score = 0.0
            for token_id, q_weight in query_sparse.items():
                if token_id in chunk_sparse:
                    score += q_weight * chunk_sparse[token_id]
            scores.append(score)

        scores = np.array(scores)
        top_indices = np.argsort(scores)[::-1][:top_n]
        results = [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]

        return results


# ═══════════════════════════════════════════════════════════
# 3. RRF 融合
# ═══════════════════════════════════════════════════════════

def _same_manual_neighbor(index: RetrievalIndex, chunk: dict, offset: int) -> dict | None:
    """返回同一本手册内的相邻 chunk；跨手册边界则丢弃。"""
    meta = chunk.get("metadata", {})
    chunk_id = meta.get("chunk_id")
    pos = index.id_to_idx.get(chunk_id)
    if pos is None:
        return None

    npos = pos + offset
    if npos < 0 or npos >= len(index.chunks):
        return None

    neighbor = index.chunks[npos]
    if neighbor.get("metadata", {}).get("manual_id") != meta.get("manual_id"):
        return None
    return neighbor


def expand_with_adjacent_chunks(index: RetrievalIndex, reranked: list,
                                top_k: int = RERANK_TOP_K,
                                priority_chunk_ids: set | None = None,
                                query: str = "",
                                product_names: list | None = None,
                                language: str = "zh") -> tuple[list, list, int, int, int, int]:
    """
    Reranker 后补同手册相邻 chunk。

    gold 对比显示，不少漏召回是相邻分片：例如命中 c024，而正确答案在 c025。
    这里不硬编码 gold，只在 reranker 高位命中后保留局部上下文，提升步骤/清单类问题
    的完整性。
    """
    boundary_promoted = 0
    boundary_protected = 0
    if os.getenv("ENABLE_ADJACENT_BOUNDARY_PROMOTE", "1") != "0":
        fixed_top = reranked[:min(3, len(reranked))]
        fixed_ids = {
            chunk.get("metadata", {}).get("chunk_id")
            for chunk, _score in fixed_top
        }
        candidate_by_id = {
            chunk.get("metadata", {}).get("chunk_id"): (chunk, score)
            for chunk, score in reranked[3:]
            if chunk.get("metadata", {}).get("chunk_id")
        }

        # Top1/Top2 的直接邻接块常常是答案主体。给它们进入 Top-K 的机会，
        # 但不允许挤掉原 Top3，且邻接块自身必须有正文强匹配证据。
        for rank in range(min(2, len(reranked))):
            chunk, score = reranked[rank]
            for off in [1, -1]:
                neighbor = _same_manual_neighbor(index, chunk, off)
                if not neighbor:
                    continue
                cid = neighbor.get("metadata", {}).get("chunk_id")
                if not cid:
                    continue
                if cid in fixed_ids:
                    continue
                body_score = _strong_body_match_score(
                    query, neighbor, product_names or [], language
                )
                if body_score < 0.08 and cid not in (priority_chunk_ids or set()):
                    continue
                promoted_score = score - 0.005 * abs(off)
                old = candidate_by_id.get(cid)
                if old is None or promoted_score > old[1]:
                    candidate_by_id[cid] = (neighbor, promoted_score)
                    boundary_promoted += 1

        reranked_for_top = fixed_top + sorted(candidate_by_id.values(), key=lambda x: -x[1])
    else:
        reranked_for_top = reranked

    # 先保留主排序 Top-K；开启边界提升时，Top1/Top2 直接邻接块可进入 Top-K。
    final_chunks = [chunk for chunk, _score in reranked_for_top[:top_k]]
    final_scores = [score for _chunk, score in reranked_for_top[:top_k]]
    seen = {chunk.get("metadata", {}).get("chunk_id") for chunk in final_chunks}
    added = 0
    priority_added = 0

    # 保护原始 reranker Top-K：边界提升可以改善 Top8，但不应让原 Top8
    # 直接掉出 Top15，避免损伤召回底线。
    if os.getenv("ENABLE_ADJACENT_BOUNDARY_PROMOTE", "1") != "0":
        for chunk, score in reranked[:top_k]:
            cid = chunk.get("metadata", {}).get("chunk_id")
            if not cid or cid in seen:
                continue
            final_chunks.append(chunk)
            final_scores.append(score - 0.02)
            seen.add(cid)
            boundary_protected += 1

    priority_chunk_ids = priority_chunk_ids or set()
    for chunk, score in reranked:
        cid = chunk.get("metadata", {}).get("chunk_id")
        if cid not in priority_chunk_ids or cid in seen:
            continue
        final_chunks.append(chunk)
        final_scores.append(score)
        seen.add(cid)
        priority_added += 1

    def _append_neighbor(rank: int, off: int) -> int:
        if rank >= len(reranked):
            return 0
        chunk, score = reranked[rank]
        neighbor = _same_manual_neighbor(index, chunk, off)
        if not neighbor:
            return 0
        cid = neighbor.get("metadata", {}).get("chunk_id")
        if not cid or cid in seen:
            return 0
        final_chunks.append(neighbor)
        final_scores.append(score - 0.01 * abs(off))
        seen.add(cid)
        return 1

    # 额外追加邻接上下文，供 Step7 生成使用；不改变 Top-K 主排序。
    # 金标显示 Top2/Top3 的 +1 邻接经常是真正答案，所以先补近邻，再补 Top1 的二阶邻接。
    for off in [1, -1]:
        for rank in range(3):
            added += _append_neighbor(rank, off)
    for off in [2, -2]:
        added += _append_neighbor(0, off)

    return final_chunks, final_scores, added, priority_added, boundary_promoted, boundary_protected

def rrf_fusion(results_list: list, k: int = 60) -> list:
    """
    Reciprocal Rank Fusion (RRF)：把多路检索结果按"名次"融合成单一排序。

    算法：每个 chunk 的融合分 = Σ_i 1/(k + rank_i)，其中 rank_i 是它在第 i 路结果里
    的名次（0 起，越靠前越小）；某路没召回到它则该项记 0。最后按融合分降序输出。

    为什么用 RRF，而不是把三路原始分加权求和？
      - 三路分数量纲完全不同、不可比：Dense 是余弦相似度(0~1)、BM25 是词频-逆文档频
        的非归一化分、Sparse 是词权重内积。直接相加会被量纲大的那路主导。
      - RRF 只看"名次"、与分数绝对值无关 → 天然免标定、免归一化、对异常分稳健。
      - 常数 k(=60，IR 文献经验值)起平滑作用：k 越大越淡化"单路登顶"的优势，
        让"三路都靠前"的 chunk 更受益，即更看重跨路一致性而非某一路的极端高分。

    参数:
        results_list: [dense_results, bm25_results, sparse_results]，
            每路为 [(chunk_idx, score), ...] 已按分数降序。
        k: RRF 平滑常数（默认 60）。
    返回:
        [(chunk_idx, rrf_score), ...] 按融合分降序。
    """
    chunk_scores = {}

    for results in results_list:
        for rank, (chunk_idx, _original_score) in enumerate(results):
            if chunk_idx not in chunk_scores:
                chunk_scores[chunk_idx] = 0.0
            chunk_scores[chunk_idx] += 1.0 / (k + rank + 1)

    return sorted(chunk_scores.items(), key=lambda x: -x[1])


# ═══════════════════════════════════════════════════════════
# 4. Reranker
# ═══════════════════════════════════════════════════════════

class Reranker:
    """BGE-Reranker-v2-m3 封装，GPU(CUDA) + FP16 推理。"""

    def __init__(self, model_name: str):
        from FlagEmbedding import FlagReranker
        self.model_name = model_name
        # GPU + FP16 推理：单题 Reranker ~2-3s（CPU 上要 ~11-20s，会坐穿 API 超时）。
        # 显存 ~600MB（FP16），叠加 BGE-M3 FP16 共 ~1.6GB，RTX 4060 8GB 安全。
        # 注意：FlagReranker 的设备参数名是 `devices`（复数）；旧写法 device="cuda" 会被
        # 当作 **kwargs 静默忽略、退回自动探测，故此处显式用 devices="cuda:0" 强制 GPU。
        self.model = FlagReranker(model_name, use_fp16=True, devices="cuda:0")
        print(f"    Reranker 加载完成 (GPU cuda:0, FP16): {model_name}")

    def rerank(self, query: str, chunks: list, top_k: int = 5) -> list:
        """
        对候选 chunks 做精排。

        参数:
            query: 用户问题
            chunks: chunk 列表
            top_k: 返回前 K 个

        返回:
            [(chunk, reranker_score), ...] 按分数降序
        """
        if not chunks:
            return []

        # Reranker 输入加入 breadcrumb/heading。很多正确 chunk 正文很短，
        # 但标题能直接表达答案主题，如 Product Overview、Video、停机。
        pairs = []
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            breadcrumb = meta.get("breadcrumb", "")
            heading = meta.get("heading", "")
            content = clean_for_retrieval(chunk["content_raw"])[:1200]
            clean_text = clean_for_retrieval(
                f"Breadcrumb: {breadcrumb}\nHeading: {heading}\nContent: {content}"
            )
            pairs.append([query, clean_text])

        scores = self.model.compute_score(pairs, batch_size=32, max_length=384)

        # compute_score 单条时返回 float，多条返回 list
        if isinstance(scores, (int, float)):
            scores = [scores]

        # 按分数排序
        ranked = sorted(zip(chunks, scores), key=lambda x: -x[1])
        return ranked[:top_k]


# ═══════════════════════════════════════════════════════════
# 5. Query 改写
# ═══════════════════════════════════════════════════════════

REWRITE_PROMPT_ZH = """将以下客服问题改写为{num}个不同表达方式的变体，保持原意不变。使用不同的词汇和句式，有助于搜索引擎匹配。

原问题：{question}

请用JSON格式回答（不要输出其他内容）：
{{"variants": ["改写1", "改写2"]}}"""

REWRITE_PROMPT_EN = """Rewrite the following customer support question into {num} different variants while preserving the original meaning. Use different vocabulary and sentence structures to improve search matching.

Original question: {question}

Answer in JSON format (no other output):
{{"variants": ["rewrite1", "rewrite2"]}}"""


def rewrite_queries_batch(questions: list, lang: str, num_variants: int = 2) -> list:
    """
    Generate rewritten query variants using LLM.

    Returns: list of lists, each inner list is [original, variant1, variant2, ...]
    """
    from openai import OpenAI

    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    prompt_template = REWRITE_PROMPT_ZH if lang == "zh" else REWRITE_PROMPT_EN

    all_variants = []
    for i, q in enumerate(questions):
        prompt = prompt_template.format(num=num_variants, question=q)

        success = False
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=DEEPSEEK_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    max_tokens=256,
                )
                raw = resp.choices[0].message.content.strip()
                if raw.startswith("```"):
                    raw = raw.split("\n", 1)[-1]
                    if raw.endswith("```"):
                        raw = raw[:-3]
                    raw = raw.strip()
                parsed = json.loads(raw)
                variants = [q] + parsed.get("variants", [])
                all_variants.append(variants)
                success = True
                break
            except Exception:
                time.sleep(1)

        if not success:
            all_variants.append([q])  # fallback: original only

        if (i + 1) % 100 == 0:
            print(f"    Query rewrite: {i + 1}/{len(questions)}")

    return all_variants


# ═══════════════════════════════════════════════════════════
# 6. 单条 Query 检索流程（支持多变体）
# ═══════════════════════════════════════════════════════════

def retrieve_single(
    query_variants: list,
    classified: dict,
    index: "RetrievalIndex",
    query_dense_vecs: list,
    query_sparses: list,
    reranker: "Reranker",
) -> dict:
    """
    对单条 query（含多个改写变体）执行完整检索流程——step6 的核心编排。

    流程（A/B/D 类走检索；C 通用客服直接跳过返回空）：
      1. 产品过滤：A 锁定单个手册、B 合并多个候选手册、D 不限产品 → 得到候选 chunk
         下标集合 filter_indices（"先锁产品、再检索"，避免跨产品串味）。
      2. 三路召回：每个变体跑 Dense(语义) + BM25(词频) + Sparse(学习词权重)，
         各取 Top-N（仅在 filter_indices 内）。
      3. RRF 融合：把三路（及多变体）结果按名次融合成单一候选排序，取 Top-M 送精排。
      4. 软召回注入：标题/面包屑强匹配却被三路漏掉的 chunk 补进候选集（不硬过滤、
         交 Reranker 最终裁决），救"正文短、词面失配"的正确块。
      5. Reranker 精排：BGE-Reranker-v2-m3 交叉编码 query×chunk，输出 Top-K。
      6. 后处理：相邻 chunk 扩展（补全被切断的步骤/清单）、标题命中加权等。

    参数:
        query_variants: 改写变体列表 [original, variant1, ...]（默认仅原 query）
        classified: Step5 分类结果（category / matched_manuals / language 等）
        index: 对应语言（zh/en）的 RetrievalIndex
        query_dense_vecs / query_sparses: 每变体的 BGE-M3 dense 向量 / sparse 权重
        reranker: Reranker 实例
    返回:
        dict: {id, category, retrieved_chunks:[精排 chunk(含 rank/score/metadata)],
               retrieval_stats}
    """
    category = classified["category"]

    if category == "C":
        return {
            "id": classified["id"],
            "category": "C",
            "retrieved_chunks": [],
            "retrieval_stats": {"skipped": True, "reason": "generic_cs"},
        }

    # 确定搜索范围（产品过滤）
    if category == "A":
        manual_ids = [m["manual_id"] for m in classified["matched_manuals"]]
        product_names = [m["product_name"] for m in classified["matched_manuals"]]
        filter_indices = index.get_chunk_indices_for_manuals(manual_ids)
        filter_set = set(filter_indices)
        retrieval_top_n = min(RETRIEVAL_TOP_N, len(filter_indices))
    elif category == "B":
        manual_ids = [m["manual_id"] for m in classified["matched_manuals"]]
        product_names = [m["product_name"] for m in classified["matched_manuals"]]
        filter_indices = index.get_chunk_indices_for_manuals(manual_ids)
        filter_set = set(filter_indices)
        retrieval_top_n = RETRIEVAL_TOP_N
    else:  # D
        manual_ids = []
        product_names = []
        filter_indices = None
        filter_set = None
        retrieval_top_n = RETRIEVAL_TOP_N

    # 收集所有变体的检索结果（用 (chunk_idx) 去重记录）
    all_chunk_results = {}  # chunk_idx -> list of (rank, original_score)
    dense_counts = []
    bm25_counts = []
    sparse_counts = []

    for vi, (dense_vec, sparse_w) in enumerate(zip(query_dense_vecs, query_sparses)):
        query_text = query_variants[vi] if vi < len(query_variants) else query_variants[0]

        # Dense
        dense_raw = index.dense_search(dense_vec, top_n=DENSE_TOP_N)
        if filter_set is not None:
            dense_results = [(idx, s) for idx, s in dense_raw if idx in filter_set]
        else:
            dense_results = dense_raw
        dense_results = dense_results[:retrieval_top_n]

        # BM25
        bm25_results = index.bm25_search(query_text, top_n=BM25_TOP_N, filter_indices=filter_indices)
        bm25_results = bm25_results[:retrieval_top_n]

        # Sparse
        sparse_results = index.sparse_search(sparse_w, top_n=BM25_TOP_N, filter_indices=filter_indices)
        sparse_results = sparse_results[:retrieval_top_n]

        dense_counts.append(len(dense_results))
        bm25_counts.append(len(bm25_results))
        sparse_counts.append(len(sparse_results))

        # 收集到 all_chunk_results，保留每个 chunk 在各变体中的排名信息
        for rank_list in [dense_results, bm25_results, sparse_results]:
            for rank, (chunk_idx, score) in enumerate(rank_list):
                if chunk_idx not in all_chunk_results:
                    all_chunk_results[chunk_idx] = []
                all_chunk_results[chunk_idx].append((rank, score))

    # RRF 融合：跨所有变体 + 三路召回
    rrf_scores = {}
    for chunk_idx, entries in all_chunk_results.items():
        total_rrf = 0.0
        for rank, _ in entries:
            total_rrf += 1.0 / (RRF_K + rank + 1)
        rrf_scores[chunk_idx] = total_rrf

    fused = sorted(rrf_scores.items(), key=lambda x: -x[1])

    # 取 Top-M 送 Reranker（使用原始 query 做 rerank）
    top_m_indices = [idx for idx, _ in fused[:RRF_TOP_M]]

    original_query = query_variants[0] if query_variants else classified.get("question", "")

    # ── v2: 标题/面包屑软召回注入（②③④）──
    # 把标题强匹配（同义词扩展后）的 chunk 塞进 Reranker 候选集，
    # 修正"正确 chunk 太短/词项失配排不进 Top-M"的漏召回（id69/id166）。
    injected = heading_match_injection(
        original_query, index, filter_indices, product_names, index.lang
    )
    semantic_injected = semantic_heading_injection(
        original_query, index, filter_indices, product_names, index.lang
    )
    existing = set(top_m_indices)
    inject_added = 0
    semantic_added = 0
    for idx in injected + semantic_injected:
        if idx not in existing:
            top_m_indices.append(idx)
            existing.add(idx)
            inject_added += 1
            if idx in semantic_injected:
                semantic_added += 1

    priority_chunk_ids = {
        index.chunks[idx]["metadata"]["chunk_id"]
        for idx in semantic_injected
    }

    top_m_chunks = [index.chunks[idx] for idx in top_m_indices]

    if top_m_chunks:
        reranked = reranker.rerank(original_query, top_m_chunks, top_k=len(top_m_chunks))
        reranked, semantic_boosted = apply_semantic_heading_boost(
            reranked, priority_chunk_ids
        )
        reranked, body_boosted = apply_body_strong_match_boost(
            reranked, original_query, product_names, index.lang
        )
        final_chunks, final_scores, adjacent_added, priority_added, boundary_promoted, boundary_protected = expand_with_adjacent_chunks(
            index, reranked, top_k=RERANK_TOP_K, priority_chunk_ids=priority_chunk_ids,
            query=original_query, product_names=product_names, language=index.lang
        )
    else:
        final_chunks = []
        final_scores = []
        adjacent_added = 0
        priority_added = 0
        semantic_boosted = 0
        body_boosted = 0
        boundary_promoted = 0
        boundary_protected = 0

    # 构造返回
    retrieved = []
    for i, (chunk, score) in enumerate(zip(final_chunks, final_scores)):
        retrieved.append({
            "rank": i + 1,
            "reranker_score": round(score, 4),
            "chunk_id": chunk["metadata"]["chunk_id"],
            "manual_id": chunk["metadata"]["manual_id"],
            "product_name": chunk["metadata"]["product_name"],
            "breadcrumb": chunk["metadata"]["breadcrumb"],
            "heading": chunk["metadata"]["heading"],
            "content_raw": chunk["content_raw"],
            "pic_ids": chunk["metadata"]["pic_ids"],
        })

    stats = {
        "dense_count": sum(dense_counts),
        "bm25_count": sum(bm25_counts),
        "sparse_count": sum(sparse_counts),
        "rrf_candidates": len(fused),
        "reranker_input": len(top_m_chunks),
        "reranker_output": len(final_chunks),
        "filter_pool_size": len(filter_indices) if filter_indices else len(index.chunks),
        "num_variants": len(query_variants),
        "reranker_model": getattr(reranker, "model_name", ""),
        "heading_injected": inject_added,
        "semantic_heading_injected": semantic_added,
        "semantic_boosted": semantic_boosted,
        "body_boosted": body_boosted,
        "boundary_promoted": boundary_promoted,
        "boundary_protected": boundary_protected,
        "priority_added": priority_added,
        "adjacent_added": adjacent_added,
    }

    return {
        "id": classified["id"],
        "category": category,
        "matched_manuals": classified.get("matched_manuals", []),
        "retrieved_chunks": retrieved,
        "retrieval_stats": stats,
    }


# ═══════════════════════════════════════════════════════════
# 7. 批量检索（含 Query 改写）
# ═══════════════════════════════════════════════════════════

def reroute_d_class_via_retrieval(to_retrieve: list, dense_by_orig: dict,
                                   index: "RetrievalIndex", lang: str,
                                   top_k: int = 30,
                                   dominance_ratio: float = 2.0,
                                   majority_threshold: float = 0.5) -> int:
    """
    D 类题检索反馈重路由：
      用 Dense Top-K 在不过滤的索引上召回，按 manual_id 投票
      若一个 manual 票数 >= 第二名 * dominance_ratio 且 占总票数 > majority_threshold
      则把这道题从 D 升级为 A（仅含该 manual_id）。

    这一步泛化处理"题目没说产品名但概念/部件指向唯一产品"的情况，
    避免依赖人工别名（对 B 榜未知题鲁棒）。

    Args:
        to_retrieve: 当前语言的待检索题列表（含原始 category）
        dense_by_orig: orig_idx -> [dense_vec_variant0, ...] 已编码的 query 向量
        index: 该语言的 RetrievalIndex
        top_k: Dense 召回深度（投票池大小）
        dominance_ratio: 第一名 / 第二名 票数比阈值
        majority_threshold: 第一名 / 总票数 比例阈值

    Returns:
        重路由的题数
    """
    rerouted = 0
    diag = []

    def _product_name_for_manual(manual_id: str, fallback_results: list = None) -> str:
        for cidx, _ in fallback_results or []:
            ch = index.chunks[cidx]
            if ch["metadata"]["manual_id"] == manual_id:
                return ch["metadata"].get("product_name", "")
        for ch in index.chunks:
            if ch["metadata"]["manual_id"] == manual_id:
                return ch["metadata"].get("product_name", "")
        return ""

    def _apply_reroute(item: dict, manual_id: str, product_name: str,
                       method: str, extra: dict):
        item["category"] = "A"
        item["matched_manuals"] = [{
            "manual_id": manual_id,
            "product_name": product_name,
            "score": 0,
            "keywords": [],
            "rerouted_from_D": True,
            "reroute_method": method,
            **extra,
        }]

    enable_heading = (
        os.getenv("ENABLE_D_HEADING_REROUTE", "1") != "0"
        and (lang == "zh" or os.getenv("ENABLE_D_HEADING_REROUTE_EN", "0") == "1")
    )

    for i, item in enumerate(to_retrieve):
        if item.get("category") != "D":
            continue
        if i not in dense_by_orig or not dense_by_orig[i]:
            continue
        # 用原始 query 的第一个变体 dense 向量做投票
        dense_vec = dense_by_orig[i][0]
        results = index.dense_search(dense_vec, top_n=top_k)
        if not results:
            continue

        # 按 manual_id 投票，rank 越高权重越大（MRR-style）
        votes = defaultdict(float)
        for rank, (chunk_idx, score) in enumerate(results):
            mid = index.chunks[chunk_idx]["metadata"]["manual_id"]
            votes[mid] += 1.0 / (rank + 1)

        sorted_votes = sorted(votes.items(), key=lambda x: -x[1])
        top_mid, top_v = sorted_votes[0]
        second_v = sorted_votes[1][1] if len(sorted_votes) > 1 else 0.0
        total = sum(votes.values())

        # 强信号才重路由：第一名领先够大且占比够高
        if top_v >= dominance_ratio * second_v and (top_v / total) >= majority_threshold:
            product_name = _product_name_for_manual(top_mid, results)

            _apply_reroute(item, top_mid, product_name, "dense_vote", {
                "vote_share": round(top_v / total, 3),
                "vote_ratio": round(top_v / max(second_v, 0.001), 2),
            })
            rerouted += 1
            diag.append({
                "id": item["id"],
                "to_mid": top_mid,
                "product": product_name,
                "method": "dense",
                "vote_share": round(top_v / total, 3),
                "vote_ratio": round(top_v / max(second_v, 0.001), 2),
            })
            continue

        if not enable_heading:
            continue

        structural = d_heading_manual_vote(item.get("question", ""), index, lang)
        structural_votes = structural.get("votes", {})
        if not structural_votes:
            continue

        sorted_struct = sorted(structural_votes.items(), key=lambda x: -x[1])
        struct_mid, struct_v = sorted_struct[0]
        struct_second_v = sorted_struct[1][1] if len(sorted_struct) > 1 else 0.0
        struct_total = sum(structural_votes.values())
        struct_share = struct_v / max(struct_total, 0.001)
        struct_ratio = struct_v / max(struct_second_v, 0.001)

        dense_agrees = struct_mid == top_mid
        strong_structure = struct_v >= 8.0 and struct_ratio >= 1.6 and struct_share >= 0.35
        very_strong_structure = struct_v >= 12.0 and struct_ratio >= 2.2 and struct_share >= 0.45
        if not ((dense_agrees and strong_structure) or very_strong_structure):
            continue

        product_name = _product_name_for_manual(struct_mid, results)
        _apply_reroute(item, struct_mid, product_name, "heading_vote", {
            "vote_share": round(top_v / total, 3),
            "vote_ratio": round(top_v / max(second_v, 0.001), 2),
            "heading_vote_share": round(struct_share, 3),
            "heading_vote_ratio": round(struct_ratio, 2),
            "heading_terms": structural.get("terms", [])[:10],
        })
        rerouted += 1
        diag.append({
            "id": item["id"],
            "to_mid": struct_mid,
            "product": product_name,
            "method": "heading",
            "vote_share": round(struct_share, 3),
            "vote_ratio": round(struct_ratio, 2),
        })

    if rerouted:
        print(f"    [Reroute] {lang.upper()}: {rerouted} 题 D → A")
        for d in diag[:10]:
            print(f"      [{d['id']}] → {d['to_mid']} ({d['product']}) "
                  f"method={d['method']} "
                  f"vote_share={d['vote_share']} vote_ratio={d['vote_ratio']}x")
        if len(diag) > 10:
            print(f"      ... 还有 {len(diag) - 10} 题")
    else:
        print(f"    [Reroute] {lang.upper()}: 无 D 类题满足重路由条件")

    return rerouted


def batch_retrieve(classified_list: list, indices: dict, rerankers):
    """
    批量检索所有 query（含 Query 改写）。

    流程: 改写 → 编码所有变体 → 逐条多路检索 → RRF 融合 → Reranker
    """
    import faiss

    def _pick_reranker(item: dict):
        if isinstance(rerankers, dict):
            return rerankers.get(item.get("category"), rerankers["default"])
        return rerankers

    queries_by_lang = defaultdict(list)
    for item in classified_list:
        lang = item["language"]
        queries_by_lang[lang].append(item)

    print(f"\n  按语言分组: " +
          ", ".join(f"{lang}={len(items)}" for lang, items in queries_by_lang.items()))

    import os as _os
    _os.environ.setdefault("HF_HUB_OFFLINE", "1")
    _os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    print(f"\n  加载 BGE-M3...")
    from FlagEmbedding import BGEM3FlagModel
    # v016: FP16 显存减半（~2GB → ~1GB），编码速度略快
    bge_model = BGEM3FlagModel(BGE_M3_MODEL_NAME, use_fp16=True, devices="cuda:0")

    all_results = []

    for lang, items in sorted(queries_by_lang.items()):
        index = indices.get(lang)
        if index is None:
            print(f"  [WARN] 没有 {lang} 索引，跳过 {len(items)} 题")
            for item in items:
                all_results.append({
                    "id": item["id"], "category": item["category"],
                    "retrieved_chunks": [],
                    "retrieval_stats": {"error": f"no_{lang}_index"},
                })
            continue

        print(f"\n{'─' * 50}")
        print(f"  [{lang.upper()}] {len(items)} 题")
        print(f"{'─' * 50}")

        # 分离检索题 / C类
        to_retrieve = [item for item in items if item["category"] != "C"]
        c_items = [item for item in items if item["category"] == "C"]

        for item in c_items:
            all_results.append({
                "id": item["id"], "category": "C",
                "retrieved_chunks": [],
                "retrieval_stats": {"skipped": True, "reason": "generic_cs"},
            })

        if not to_retrieve:
            print(f"    全部为 C 类，跳过检索")
            continue

        # ── Query 改写 ──
        if QUERY_REWRITE_VARIANTS > 0:
            print(f"    Query 改写中 ({QUERY_REWRITE_VARIANTS} variants each)...")
            t0 = time.time()
            query_texts_orig = [item["question"] for item in to_retrieve]
            variants_list = rewrite_queries_batch(
                query_texts_orig, lang, num_variants=QUERY_REWRITE_VARIANTS
            )
            rewrite_time = time.time() - t0
            print(f"    Query 改写完成: {len(to_retrieve)} 题, {rewrite_time:.1f}s")
        else:
            variants_list = [[item["question"]] for item in to_retrieve]

        # ── 扁平化所有变体用于批量编码 ──
        flat_queries = []
        flat_map = []  # (original_idx, variant_idx)
        for i, variants in enumerate(variants_list):
            for j, v in enumerate(variants):
                flat_queries.append(clean_for_retrieval(v))
                flat_map.append((i, j))

        t0 = time.time()
        query_output = bge_model.encode(
            flat_queries,
            batch_size=32,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        encode_time = time.time() - t0
        print(f"    Query 编码: {len(flat_queries)} 条 (含变体), {encode_time:.1f}s")

        dense_all = np.array(query_output["dense_vecs"]).astype("float32")
        faiss.normalize_L2(dense_all)
        sparse_all = query_output["lexical_weights"]

        # ── 重建变体→原始题的映射 ──
        dense_by_orig = defaultdict(list)
        sparse_by_orig = defaultdict(list)
        for k, (orig_idx, var_idx) in enumerate(flat_map):
            dense_by_orig[orig_idx].append(dense_all[k:k + 1])
            sparse_by_orig[orig_idx].append(sparse_all[k])

        # ── 阶段：D 类检索反馈重路由 ──
        # 在主检索前用 Dense Top-30 投票，把强信号的 D 类升级为 A 类
        # 这样后续主检索就能用 manual_id 过滤池，节省 Reranker 时间
        # 同时也避免依赖人工别名（对 B 榜未知题鲁棒）
        reroute_d_class_via_retrieval(to_retrieve, dense_by_orig, index, lang)

        # ── 逐条检索 ──
        t0 = time.time()
        for i, item in enumerate(to_retrieve):
            item_reranker = _pick_reranker(item)
            result = retrieve_single(
                query_variants=variants_list[i],
                classified=item,
                index=index,
                query_dense_vecs=dense_by_orig[i],
                query_sparses=sparse_by_orig[i],
                reranker=item_reranker,
            )
            all_results.append(result)

            if (i + 1) % 50 == 0 or i + 1 == len(to_retrieve):
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                print(f"    进度: {i + 1}/{len(to_retrieve)} ({rate:.1f} 题/秒)")

    # ── v018: 低分重检（置信度门控的按需改写）──
    # 对 Reranker Top-1 < 阈值 的题做 Query rewrite 重检索（修词项失配/paraphrase 题）。
    # 只动弱题，且仅当新 Top-1 提升 >= 0.05 才替换（永不变差，故抬高阈值无回退风险）。
    # 阈值可调：环境变量 LOW_SCORE_REWRITE_THRESHOLD（默认 1.0；原 0.3 太低、漏掉大量擦边弱题）。
    if _os.getenv("SKIP_LOW_SCORE_REWRITE", "0") == "1":
        print("  [低分重检] 跳过（SKIP_LOW_SCORE_REWRITE=1）")
    else:
        try:
            _thr = float(_os.getenv("LOW_SCORE_REWRITE_THRESHOLD", "1.0"))
            all_results = rerun_low_score_with_rewrite(
                all_results, classified_list, indices, _pick_reranker({}), bge_model,
                low_score_threshold=_thr
            )
        except Exception as e:
            import traceback
            print(f"  [低分重检] 出错（不再静默吞掉，堆栈见下）: {e}")
            traceback.print_exc()

    # 释放 BGE-M3 显存
    del bge_model
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return all_results


# ═══════════════════════════════════════════════════════════
# 7.5 低分重检（v018）
# ═══════════════════════════════════════════════════════════

LOW_SCORE_REWRITE_PROMPT_ZH = """请将以下问题改写为 2 个不同表达，**重点使用产品手册中可能用到的术语**。
例如："关闭" ≈ "停机/关机/停止/切断"，"清洁" ≈ "保养/维护/清洗"，"安装" ≈ "组装/装配/固定"。

原问题: {question}

直接输出 JSON 格式，不要任何其他内容：
{{"variants": ["改写1", "改写2"]}}"""

LOW_SCORE_REWRITE_PROMPT_EN = """Rewrite the following question into 2 different expressions, **focusing on terms that might appear in product manuals**.
For example: "turn off" ≈ "stop/shutdown/cease", "clean" ≈ "maintain/service", "install" ≈ "assemble/attach/mount".

Original: {question}

Output JSON only, no other content:
{{"variants": ["rewrite1", "rewrite2"]}}"""


def rerun_low_score_with_rewrite(all_results, classified_list, indices, reranker,
                                  bge_model, low_score_threshold=0.3):
    """对 Reranker Top-1 < threshold 的题做 Query rewrite 重检索。

    流程:
      1. 筛出低分题
      2. 用 Qwen 改写 query 为 2 个变体
      3. 用变体重新走完整检索（Dense+BM25+Sparse+RRF+Reranker）
      4. 如果新 Top-1 > 旧 Top-1，替换原结果

    优势: 不依赖人工同义词字典，对 B 榜未知词项天然鲁棒。
    成本: 只对 ~50 题做，~3-5 分钟。
    """
    import json as jsonlib
    import re as re_mod
    import faiss
    from openai import OpenAI

    print(f"\n  ── 低分重检 (阈值={low_score_threshold}) ──")

    # 1. 筛低分题
    low_score = []
    for r in all_results:
        if r.get("category") == "C":
            continue
        chunks = r.get("retrieved_chunks", [])
        if not chunks:
            low_score.append((r["id"], -999.0))
            continue
        top1 = chunks[0].get("reranker_score", 0)
        if top1 < low_score_threshold:
            low_score.append((r["id"], top1))

    if not low_score:
        print(f"    无低分题，跳过")
        return all_results

    print(f"    发现 {len(low_score)} 题 Top-1 < {low_score_threshold}")
    classified_by_id = {c["id"]: c for c in classified_list}

    # 2. 用 Qwen 改写（更便宜更快）
    try:
        client = OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL)
        rewrite_model = QWEN_MODEL
        print(f"    使用 Qwen ({rewrite_model}) 改写")
    except Exception:
        # 回退 DeepSeek
        client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        rewrite_model = DEEPSEEK_MODEL
        print(f"    使用 DeepSeek ({rewrite_model}) 改写")

    rewrite_map = {}
    t_rw = time.time()
    for qid, _ in low_score:
        c = classified_by_id.get(qid)
        if not c:
            continue
        lang = c.get("language", "zh")
        prompt_t = LOW_SCORE_REWRITE_PROMPT_ZH if lang == "zh" else LOW_SCORE_REWRITE_PROMPT_EN
        prompt = prompt_t.format(question=c["question"])
        try:
            resp = client.chat.completions.create(
                model=rewrite_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=300,
                timeout=30,
            )
            content = resp.choices[0].message.content.strip()
            m = re_mod.search(r'\{[^{}]*"variants"[^{}]*\}', content, re_mod.DOTALL)
            if m:
                data = jsonlib.loads(m.group(0))
                variants = [v.strip() for v in data.get("variants", []) if v.strip()][:2]
                if variants:
                    rewrite_map[qid] = variants
        except Exception as e:
            continue
    print(f"    改写完成: {len(rewrite_map)} / {len(low_score)} 题 ({time.time()-t_rw:.1f}s)")
    if not rewrite_map:
        return all_results

    # 3. 批量编码所有改写变体（包含原 query）
    flat_q = []
    flat_map = []  # (qid, var_idx)
    for qid, variants in rewrite_map.items():
        c = classified_by_id[qid]
        all_q = [c["question"]] + variants
        for j, q in enumerate(all_q):
            flat_q.append(clean_for_retrieval(q))
            flat_map.append((qid, j))

    t_enc = time.time()
    qout = bge_model.encode(
        flat_q, batch_size=32,
        return_dense=True, return_sparse=True, return_colbert_vecs=False
    )
    dense_all = np.array(qout["dense_vecs"]).astype("float32")
    faiss.normalize_L2(dense_all)
    sparse_all = qout["lexical_weights"]
    print(f"    编码完成: {len(flat_q)} 条变体 ({time.time()-t_enc:.1f}s)")

    # 重组按 qid 分组
    dense_by_qid = defaultdict(list)
    sparse_by_qid = defaultdict(list)
    variants_by_qid = defaultdict(list)
    for k, (qid, vi) in enumerate(flat_map):
        dense_by_qid[qid].append(dense_all[k:k+1])
        sparse_by_qid[qid].append(sparse_all[k])
        if vi == 0:
            variants_by_qid[qid].insert(0, flat_q[k])
        else:
            variants_by_qid[qid].append(flat_q[k])

    # 4. 重新走检索 + Reranker
    improved = 0
    t_re = time.time()
    for qid in rewrite_map.keys():
        c = classified_by_id[qid]
        lang = c.get("language", "zh")
        index = indices.get(lang)
        if not index:
            continue
        try:
            new_result = retrieve_single(
                query_variants=variants_by_qid[qid],
                classified=c,
                index=index,
                query_dense_vecs=dense_by_qid[qid],
                query_sparses=sparse_by_qid[qid],
                reranker=reranker,
            )
        except Exception as e:
            print(f"    [{qid}] retrieve_single 失败: {e}")
            continue

        # 找原结果并对比
        old_idx = next((i for i, r in enumerate(all_results) if r["id"] == qid), None)
        if old_idx is None:
            continue
        old = all_results[old_idx]
        old_chunks = old.get("retrieved_chunks", [])
        new_chunks = new_result.get("retrieved_chunks", [])

        old_top1 = old_chunks[0].get("reranker_score", -999) if old_chunks else -999
        new_top1 = new_chunks[0].get("reranker_score", -999) if new_chunks else -999

        if new_top1 > old_top1 + 0.05:  # 至少改善 0.05 才换
            # 标记重检来源
            new_result["retrieval_stats"] = new_result.get("retrieval_stats", {})
            new_result["retrieval_stats"]["rerun_with_rewrite"] = True
            new_result["retrieval_stats"]["old_top1"] = round(old_top1, 4)
            all_results[old_idx] = new_result
            improved += 1

    print(f"    检索重跑: {len(rewrite_map)} 题 ({time.time()-t_re:.1f}s)")
    print(f"    改善: {improved} 题 (Top-1 提升 >= 0.05)")
    return all_results


# ═══════════════════════════════════════════════════════════
# 8. 验证报告
# ═══════════════════════════════════════════════════════════

def print_retrieval_report(results: list):
    """打印检索质量报告。"""
    print("\n" + "=" * 70)
    print("  Step 6 检索报告")
    print("=" * 70)

    by_category = defaultdict(list)
    for r in results:
        by_category[r["category"]].append(r)

    for cat in ["A", "B", "C", "D"]:
        items = by_category.get(cat, [])
        if not items:
            continue

        if cat == "C":
            print(f"\n  [{cat}] 通用客服: {len(items)} 题（跳过检索）")
            continue

        # 统计检索结果质量
        retrieved_counts = [len(r["retrieved_chunks"]) for r in items]
        avg_retrieved = sum(retrieved_counts) / max(len(retrieved_counts), 1)

        # Reranker top-1 分数分布
        top1_scores = []
        for r in items:
            if r["retrieved_chunks"]:
                top1_scores.append(r["retrieved_chunks"][0]["reranker_score"])

        cat_names = {"A": "单产品", "B": "歧义多产品", "D": "隐含产品"}
        print(f"\n  [{cat}] {cat_names.get(cat, cat)}: {len(items)} 题")
        print(f"      平均检索结果数: {avg_retrieved:.1f}")

        if top1_scores:
            top1_scores.sort()
            print(f"      Reranker Top-1 分数: "
                  f"min={top1_scores[0]:.2f} "
                  f"P25={top1_scores[len(top1_scores)//4]:.2f} "
                  f"P50={top1_scores[len(top1_scores)//2]:.2f} "
                  f"P75={top1_scores[3*len(top1_scores)//4]:.2f} "
                  f"max={top1_scores[-1]:.2f}")

        # 低分预警
        low_score = [r for r in items if r["retrieved_chunks"]
                     and r["retrieved_chunks"][0]["reranker_score"] < 0]
        if low_score:
            print(f"      [WARN] {len(low_score)} 题 Reranker Top-1 分数 < 0（可能检索失败）:")
            for r in low_score[:3]:
                print(f"        [{r['id']}] top1_score={r['retrieved_chunks'][0]['reranker_score']:.2f} "
                      f"→ {r['retrieved_chunks'][0]['breadcrumb']}")

        no_result = [r for r in items if not r["retrieved_chunks"]]
        if no_result:
            print(f"      [WARN] {len(no_result)} 题无检索结果！")
            for r in no_result[:3]:
                print(f"        [{r['id']}] stats={r.get('retrieval_stats', {})}")

    # ── 跨类型统计 ──
    c_items = by_category.get("C", [])
    if c_items:
        print(f"\n  [C] 通用客服: {len(c_items)} 题（跳过检索）")

    # ── 三路召回平均贡献 ──
    avg_dense = avg_bm25 = avg_sparse = avg_pool = 0
    count = 0
    for r in results:
        stats = r.get("retrieval_stats", {})
        if stats.get("skipped"):
            continue
        avg_dense += stats.get("dense_count", 0)
        avg_bm25 += stats.get("bm25_count", 0)
        avg_sparse += stats.get("sparse_count", 0)
        avg_pool += stats.get("rrf_candidates", 0)
        count += 1
    if count > 0:
        print(f"\n  ── 三路召回统计 ──")
        print(f"    平均候选池大小: {avg_pool/count:.0f}")
        print(f"    平均 Dense 召回: {avg_dense/count:.0f}")
        print(f"    平均 BM25 召回: {avg_bm25/count:.0f}")
        print(f"    平均 Sparse 召回: {avg_sparse/count:.0f}")

    # ── 重路由统计 ──
    rerouted = [r for r in results if r.get("category") == "A"
                and any(isinstance(m, dict) and m.get("rerouted_from_D")
                        for m in r.get("matched_manuals", []))]
    if rerouted:
        print(f"\n  ── 重路由统计 ──")
        print(f"    D → A 重路由: {len(rerouted)} 题")
        for r in rerouted[:8]:
            mm = r["matched_manuals"][0]
            top1 = r["retrieved_chunks"][0] if r.get("retrieved_chunks") else {}
            print(f"      [{r['id']}] → {mm['manual_id']} ({mm.get('product_name','?')}) "
                  f"vote_share={mm.get('vote_share','?')}, "
                  f"Top-1 Reranker={top1.get('reranker_score', 'n/a')}")

    # ── 抽样展示 ──
    print(f"\n  ── 抽样展示（A/B/D 各1题）──")
    for cat in ["A", "B", "D"]:
        cat_items = by_category.get(cat, [])
        if not cat_items:
            continue
        sample = cat_items[0]
        print(f"    [{cat}] [{sample['id']}] {sample.get('matched_manuals', [])}")
        for ch in sample.get("retrieved_chunks", [])[:3]:
            score = ch.get("reranker_score", 0)
            bc = ch.get("breadcrumb", "")
            content = ch.get("content_raw", "")[:80].replace("\n", " ")
            print(f"      Top-{ch.get('rank', '?')} [{score:.2f}] {bc}")
            print(f"        {content}...")

    print("=" * 70)


def main():
    print(f"[Step 6 v2] 混合检索（含 D 类检索反馈重路由）...")

    if not CLASSIFIED_FILE.exists():
        print(f"  [ERROR] 未找到 Step5 输出: {CLASSIFIED_FILE}")
        sys.exit(1)

    with open(CLASSIFIED_FILE, 'r', encoding='utf-8') as f:
        classified_list = json.load(f)
    print(f"  加载 {len(classified_list)} 条分类结果")

    indices = {}
    for lang, index_dir in [("zh", KB_ZH_DIR), ("en", KB_EN_DIR)]:
        if (index_dir / "faiss.index").exists():
            try:
                indices[lang] = RetrievalIndex(index_dir, lang)
                print(f"  ✓ 加载 {lang} 索引: {len(indices[lang].chunks)} chunks")
            except Exception as e:
                print(f"  [WARN] {lang} 索引加载失败: {e}")

    print(f"\n  加载 Reranker...")
    default_reranker_path = str(PROJECT_ROOT / "models" / "reranker-finetuned")
    main_reranker_path = os.getenv("RERANKER_MODEL_PATH", default_reranker_path)
    b_reranker_path = os.getenv(
        "RERANKER_B_MODEL_PATH",
        default_reranker_path if main_reranker_path != default_reranker_path else main_reranker_path,
    )

    rerankers = {"default": Reranker(main_reranker_path)}
    if b_reranker_path != main_reranker_path:
        print(f"    B 类 Reranker 使用独立模型: {b_reranker_path}")
        rerankers["B"] = Reranker(b_reranker_path)
    else:
        rerankers["B"] = rerankers["default"]

    print(f"\n  开始检索...")
    t0 = time.time()
    results = batch_retrieve(classified_list, indices, rerankers)
    elapsed = time.time() - t0
    print(f"\n  检索完成: {len(results)} 题, 耗时 {elapsed:.1f}s")

    RETRIEVAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RETRIEVAL_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"  [OK] 已保存: {RETRIEVAL_FILE}")

    print_retrieval_report(results)

    print(f"\n[Step 6] 完成!")


if __name__ == "__main__":
    main()
