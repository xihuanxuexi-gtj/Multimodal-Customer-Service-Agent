# -*- coding: utf-8 -*-
"""构建标题倒排索引 — 把每本手册的章节标题+面包屑里的"词/短语"建一张
{ term -> {manual_id: count} } 的倒排表。

用途：消歧 step5 里硬编码的几条默认锁定别名（camera→canon, 遮光罩→VR, airfryer→philips）。
当 query 里出现某个词、且该词在全库标题中**只在一本手册里出现**(IDF=1) 时，
直接把该手册作为高置信路由 —— 完全数据驱动，无硬编码。

实测覆盖率：EN 84% (3929/4630) 唯一锚点；ZH 74% (559/752) 唯一锚点。
输出: data/processed/heading_index.json
"""
import sys, json, re
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import CHUNKS_FILE, PROCESSED_DIR

import jieba
jieba.setLogLevel(20)

STOP_EN = set(
    "the a an of in on at to for with and or but not no if my your i it its this that "
    "these those is are was be been how what which when where why who do does use using "
    "your you about from into manual section instructions guide info information".split())
STOP_ZH = set(["如何","怎么","怎样","什么","哪些","使用","操作","说明","介绍","进行",
               "以及","和","与","的","了","在","及","或","等","手册","章节","产品",
               "功能","注意","方法","步骤"])

def tokens_en(text: str) -> set:
    """英文：unigram + bigram，去停用词。
    bigram 必须**两词都不是停用词**——否则像"use the"/"to my"会在标题里巧合唯一，
    诱导整本手册被误锁。"""
    text = text.lower()
    words = [w for w in re.split(r'[^a-z0-9]+', text) if w]
    out = set()
    for w in words:
        if len(w) >= 4 and w not in STOP_EN:
            out.add(w)
    for i in range(len(words) - 1):
        a, b = words[i], words[i + 1]
        if len(a) >= 3 and len(b) >= 3 and a not in STOP_EN and b not in STOP_EN:
            out.add(f"{a} {b}")
    return out

def tokens_zh(text: str) -> set:
    """中文：jieba 分词，去停用词，≥2 字。"""
    return {t.strip() for t in jieba.cut(text)
            if len(t.strip()) >= 2 and t.strip() not in STOP_ZH}


def build():
    chunks = json.load(open(CHUNKS_FILE, encoding='utf-8'))
    print(f"读 {len(chunks)} 个 chunk...")

    # term -> {manual_id: count}，按语言分
    idx = {"en": defaultdict(lambda: defaultdict(int)),
           "zh": defaultdict(lambda: defaultdict(int))}
    product_by_mid = {}

    for c in chunks:
        m = c['metadata']
        lang = m.get('language', 'en')
        mid = m['manual_id']
        product_by_mid[mid] = m.get('product_name', '')
        tok = tokens_en if lang == 'en' else tokens_zh
        # 标题与面包屑段（去掉产品根）
        terms = tok(m.get('heading', '') or '')
        for seg in (m.get('breadcrumb', '') or '').split(' > ')[1:]:
            terms |= tok(seg)
        for t in terms:
            idx[lang][t][mid] += 1

    # 转为普通 dict 并统计
    out = {"en": {}, "zh": {}, "products_by_manual": product_by_mid}
    for lang in ["en", "zh"]:
        for term, mids in idx[lang].items():
            out[lang][term] = dict(mids)

    # 报告
    for lang in ["en", "zh"]:
        total = len(out[lang])
        uniq = sum(1 for mids in out[lang].values() if len(mids) == 1)
        n_manuals = len({mid for mids in out[lang].values() for mid in mids})
        print(f"  [{lang.upper()}] {total} 个标题词 / {n_manuals} 本手册 / "
              f"唯一锚点 {uniq} ({uniq*100//max(total,1)}%)")

    path = PROCESSED_DIR / "heading_index.json"
    json.dump(out, open(path, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print(f"  已保存: {path}")


def lookup_unique_anchors(query: str, lang: str, index: dict,
                          product_names_to_ignore: set = None) -> list:
    """从 query 中提取标题级唯一锚点，返回 [(manual_id, terms)] 按置信降序。

    置信信号（至少满足其一才返回该 manual）：
      (a) 命中一个**多词短语**（强信号）
      (b) 命中 ≥2 个不同的唯一锚点词（弱信号叠加）
    单个 unigram 锚点不够（避免巧合误锁）。

    product_names_to_ignore: 避免拿产品名本身做锚点（防自循环）。
    """
    if not query:
        return []
    tok = tokens_en if lang == 'en' else tokens_zh
    qterms = tok(query)
    if product_names_to_ignore:
        qterms = {t for t in qterms if t not in product_names_to_ignore}
    raw = defaultdict(list)
    table = index.get(lang, {})
    for t in qterms:
        mids = table.get(t)
        if not mids or len(mids) != 1:
            continue
        mid = next(iter(mids))
        raw[mid].append(t)

    # 通用名词黑名单 — 即便 len>=6 且唯一，这类词当单锚点也是噪声
    # (因为它们在很多类手册都可能出现，恰巧只在一本里 = 巧合不是信号)
    GENERIC_NOISE = {
        "issues", "problems", "things", "items", "options", "settings",
        "controls", "functions", "modes", "factors", "methods", "ways",
        "parts", "components", "accessories", "details", "section",
        "chapter", "topic", "purpose", "before", "after", "during",
    }

    # 置信门槛：满足其一
    #   (a) 命中至少一个多词短语（强信号，bigram 已过滤停用词）
    #   (b) ≥2 个不同唯一锚点词
    #   (c) ZH 单 unigram 长度≥3（中文 3 字词通常足够 specific，如 遮光罩/处理器）
    # 注意：EN 单 unigram 即便 len≥6 也不允许独立路由——实测 q427 的 'communication'
    # 是一本手册独有，但作为通用名词反而把题路由到错产品。EN 必须靠多词短语或 2+ 命中
    # 来叠加置信度。
    confident = []
    for mid, terms in raw.items():
        has_phrase = any(' ' in t for t in terms)
        has_zh_specific_unigram = (lang == 'zh' and any(
            ' ' not in t and len(t) >= 3 for t in terms))
        if has_phrase or len(terms) >= 2 or has_zh_specific_unigram:
            confident.append((mid, terms))
    # 按"命中词数 + 多词短语奖励"排序
    confident.sort(key=lambda x: (-(len(x[1]) + sum(1 for t in x[1] if ' ' in t)),
                                  x[0]))
    return confident


if __name__ == "__main__":
    build()
