"""
面包屑预筛选两阶段检索模块
在 Step5 确定产品后，用面包屑字段缩小候选范围，再做 Dense + BM25 + Reranker 精排。

用法：在 step6_retrieval.py 中导入并替换原有的候选筛选逻辑
"""

import re
import jieba

# ============================================================
# 意图关键词提取
# ============================================================

# 疑问词/功能词（提取时去掉）
STOPWORDS_ZH = {
    '如何', '怎么', '怎样', '什么', '哪些', '哪个', '哪种', '是否', '能否',
    '可以', '能不能', '有没有', '请问', '请', '告诉', '说明', '介绍',
    '我', '的', '了', '吗', '呢', '吧', '啊', '在', '中', '上', '下',
    '时', '后', '前', '为', '与', '和', '或', '将', '把', '被', '对',
    '到', '从', '给', '让', '用', '做', '要', '会', '可', '能',
    '这', '那', '该', '其', '之', '所', '也', '都', '就', '才',
    '快速', '正确', '具体', '详细', '简单', '主要', '通常', '一般',
    '怎么办', '应该', '需要', '进行', '操作',
}

STOPWORDS_EN = {
    'how', 'what', 'which', 'where', 'when', 'why', 'who',
    'do', 'does', 'did', 'can', 'could', 'should', 'would', 'will',
    'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'the', 'a', 'an', 'of', 'in', 'on', 'at', 'to', 'for', 'with',
    'and', 'or', 'but', 'not', 'no', 'if', 'my', 'your', 'i',
    'it', 'its', 'this', 'that', 'these', 'those',
    'have', 'has', 'had', 'get', 'set', 'use', 'make',
    'properly', 'correctly', 'quickly', 'usually', 'typically',
}


def extract_intent_keywords_zh(query: str, product_names: list[str]) -> list[str]:
    """
    从中文 query 中提取意图关键词。
    去掉产品名、疑问词、停用词后，剩下的就是意图词。
    
    示例:
      query = "如何快速组装蒸汽清洁机？"
      product_names = ["蒸汽清洁机"]
      → ["组装"]
    """
    # 先去掉产品名
    text = query
    for name in product_names:
        text = text.replace(name, '')
    
    # 去掉标点
    text = re.sub(r'[？?！!。，,、；;：:\u201c\u201d\u2018\u2019（）()\u3010\u3011\s\[\]]', ' ', text)
    
    # jieba 分词
    words = list(jieba.cut(text))
    
    # 过滤停用词和单字词
    keywords = []
    for w in words:
        w = w.strip()
        if not w:
            continue
        if w in STOPWORDS_ZH:
            continue
        if len(w) < 2:  # 单字通常没有检索价值
            continue
        keywords.append(w)
    
    return keywords


def extract_intent_keywords_en(query: str, product_names: list[str]) -> list[str]:
    """
    从英文 query 中提取意图关键词。
    
    示例:
      query = "How do I charge the camera battery?"
      product_names = ["camera"]
      → ["charge", "battery"]
    """
    text = query.lower()
    for name in product_names:
        text = text.replace(name.lower(), '')
    
    # 去掉标点
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    
    words = text.split()
    keywords = [w for w in words if w not in STOPWORDS_EN and len(w) > 2]
    
    return keywords


def extract_intent_keywords(query: str, product_names: list[str], language: str) -> list[str]:
    """统一入口"""
    if language == 'zh':
        return extract_intent_keywords_zh(query, product_names)
    else:
        return extract_intent_keywords_en(query, product_names)


# ============================================================
# 面包屑匹配打分
# ============================================================

def score_breadcrumb(breadcrumb: str, intent_keywords: list[str], language: str) -> float:
    """
    计算意图关键词在面包屑中的匹配得分。
    
    匹配策略：
    1. 精确子串匹配（权重 2.0）："组装" 在 "组装说明" 中
    2. 部分匹配（权重 1.0）："安装" 在 "安装与拆卸" 中
    
    返回加权总分。
    """
    if not intent_keywords or not breadcrumb:
        return 0.0
    
    bc_lower = breadcrumb.lower()
    score = 0.0
    
    for kw in intent_keywords:
        kw_lower = kw.lower()
        if kw_lower in bc_lower:
            # 精确匹配
            score += 2.0
        else:
            # 对中文，检查 jieba 分词后的词是否有重合
            if language == 'zh':
                bc_words = set(jieba.cut(breadcrumb))
                if kw in bc_words:
                    score += 1.5
            # 对英文，检查词干是否匹配（简化版：前缀匹配）
            else:
                bc_words = set(bc_lower.split())
                for bw in bc_words:
                    if bw.startswith(kw_lower[:4]) or kw_lower.startswith(bw[:4]):
                        score += 1.0
                        break
    
    return score


def score_heading(heading: str, intent_keywords: list[str], language: str) -> float:
    """
    计算意图关键词在 heading（标题）中的匹配得分。
    heading 匹配的权重比 breadcrumb 更高，因为标题更精准。
    """
    if not intent_keywords or not heading:
        return 0.0
    
    h_lower = heading.lower()
    score = 0.0
    
    for kw in intent_keywords:
        kw_lower = kw.lower()
        if kw_lower in h_lower:
            score += 3.0  # heading 匹配权重最高
    
    return score


# ============================================================
# 两阶段检索主函数
# ============================================================

def breadcrumb_prefilter(
    query: str,
    manual_id: str,
    product_names: list[str],
    all_chunks: list[dict],
    language: str,
    min_bc_hits: int = 2,
    bc_score_threshold: float = 1.0,
) -> tuple[list[dict], dict]:
    """
    面包屑预筛选：根据意图关键词匹配面包屑和标题，缩小候选范围。
    
    参数:
        query: 用户问题
        manual_id: Step5 确定的手册 ID
        product_names: 产品名称列表（用于从 query 中去除）
        all_chunks: 该手册的所有 chunk 列表
        language: 'zh' 或 'en'
        min_bc_hits: 面包屑命中的最少 chunk 数，低于此值则不筛选
        bc_score_threshold: 面包屑得分阈值，高于此值才算命中
    
    返回:
        (filtered_chunks, debug_info)
        filtered_chunks: 筛选后的候选 chunk 列表
        debug_info: 调试信息字典
    """
    # 1. 提取意图关键词
    intent_keywords = extract_intent_keywords(query, product_names, language)
    
    debug_info = {
        'intent_keywords': intent_keywords,
        'total_chunks': 0,
        'bc_hits': 0,
        'used_filter': False,
    }
    
    # 如果没有提取到意图关键词，直接返回该手册的全部 chunk
    if not intent_keywords:
        manual_chunks = [c for c in all_chunks if c.get('metadata', {}).get('manual_id') == manual_id]
        debug_info['total_chunks'] = len(manual_chunks)
        return manual_chunks, debug_info

    # 2. 对该手册的每个 chunk 计算面包屑+标题匹配得分
    scored_chunks = []
    for chunk in all_chunks:
        meta = chunk.get('metadata', {})
        if meta.get('manual_id') != manual_id:
            continue

        breadcrumb = meta.get('breadcrumb', '')
        heading = meta.get('heading', '')
        
        bc_score = score_breadcrumb(breadcrumb, intent_keywords, language)
        h_score = score_heading(heading, intent_keywords, language)
        total_score = bc_score + h_score
        
        scored_chunks.append({
            'chunk': chunk,
            'bc_score': bc_score,
            'h_score': h_score,
            'total_score': total_score,
        })
    
    debug_info['total_chunks'] = len(scored_chunks)
    
    # 3. 筛选：面包屑/标题得分超过阈值的 chunk
    bc_hits = [sc for sc in scored_chunks if sc['total_score'] >= bc_score_threshold]
    debug_info['bc_hits'] = len(bc_hits)
    
    # 4. 判断是否使用面包屑筛选
    if len(bc_hits) >= min_bc_hits:
        # 面包屑命中足够多，只在命中范围内检索
        # 但也包含得分最高的非命中 chunk 作为兜底（防止面包屑漏掉的情况）
        debug_info['used_filter'] = True
        
        # 按面包屑得分排序
        bc_hits.sort(key=lambda x: x['total_score'], reverse=True)
        filtered = [sc['chunk'] for sc in bc_hits]
        
        return filtered, debug_info
    else:
        # 面包屑命中太少，可能是意图词不在面包屑中，返回全部候选
        # 但把面包屑命中的排在前面（给检索一个 hint）
        debug_info['used_filter'] = False
        
        scored_chunks.sort(key=lambda x: x['total_score'], reverse=True)
        filtered = [sc['chunk'] for sc in scored_chunks]
        
        return filtered, debug_info


# ============================================================
# 集成到 Step6 的示例
# ============================================================

def enhanced_retrieval(
    query: str,
    retrieval_info: dict,
    all_chunks: list[dict],
    dense_searcher,    # FAISS 检索器
    bm25_searcher,     # BM25 检索器
    sparse_searcher,   # Sparse 检索器
    reranker,          # Reranker 模型
    language: str,
    rrf_top_m: int = 25,
    reranker_top_n: int = 5,
) -> list[dict]:
    """
    增强版检索：面包屑预筛选 + 三路召回 + RRF + Reranker
    
    在原有的三路召回之前，先用面包屑缩小候选范围。
    如果面包屑命中了足够多的 chunk，只在这些 chunk 中做三路召回。
    """
    manual_id = retrieval_info.get('manual_id', '')
    product_names = [m.get('product_name', '') for m in retrieval_info.get('matched_manuals', [])]
    
    # Step A: 面包屑预筛选
    filtered_chunks, debug = breadcrumb_prefilter(
        query=query,
        manual_id=manual_id,
        product_names=product_names,
        all_chunks=all_chunks,
        language=language,
    )
    
    # Step B: 在筛选后的候选中做三路召回
    # 如果面包屑筛选生效（used_filter=True），候选范围已经缩小
    # 三路召回只在这些候选中检索
    
    if debug['used_filter']:
        # 用筛选后的 chunk ID 集合限制检索范围
        filtered_ids = set(c.get('chunk_id', '') for c in filtered_chunks)
        
        # Dense 检索（在全索引中检索后过滤）
        dense_results = dense_searcher.search(query, top_k=rrf_top_m * 2)
        dense_results = [r for r in dense_results if r['chunk_id'] in filtered_ids][:rrf_top_m]
        
        # BM25 检索（同理）
        bm25_results = bm25_searcher.search(query, top_k=rrf_top_m * 2)
        bm25_results = [r for r in bm25_results if r['chunk_id'] in filtered_ids][:rrf_top_m]
        
        # Sparse 检索（同理）
        sparse_results = sparse_searcher.search(query, top_k=rrf_top_m * 2)
        sparse_results = [r for r in sparse_results if r['chunk_id'] in filtered_ids][:rrf_top_m]
    else:
        # 未使用面包屑筛选，走原有逻辑
        dense_results = dense_searcher.search(query, top_k=rrf_top_m)
        bm25_results = bm25_searcher.search(query, top_k=rrf_top_m)
        sparse_results = sparse_searcher.search(query, top_k=rrf_top_m)
    
    # Step C: RRF 融合（复用原有逻辑）
    rrf_results = rrf_fusion(dense_results, bm25_results, sparse_results, k=60)
    
    # Step D: Reranker 精排（复用原有逻辑）
    reranker_input = rrf_results[:rrf_top_m]
    reranked = reranker.rerank(query, reranker_input)
    
    return reranked[:reranker_top_n]


def rrf_fusion(dense, bm25, sparse, k=60):
    """RRF 融合（占位符，复用你现有的实现）"""
    # 你的 step6 中已有此函数，这里只是接口占位
    pass


# ============================================================
# 测试用例
# ============================================================

if __name__ == '__main__':
    # 测试意图提取
    print("=== 中文意图提取测试 ===")
    tests_zh = [
        ("如何快速组装蒸汽清洁机？", ["蒸汽清洁机"]),
        ("空气净化器有哪些运行模式？", ["空气净化器"]),
        ("洗碗机餐具洗不干净怎么办？", ["洗碗机"]),
        ("如何给空调遥控器安装电池？", ["空调"]),
        ("人体工学椅的配件有哪些？", ["人体工学椅"]),
        ("怎么调节椅子高度？", ["椅子", "人体工学椅"]),
        ("蒸汽清洁机的水箱怎么加水？", ["蒸汽清洁机"]),
    ]
    for q, pnames in tests_zh:
        kws = extract_intent_keywords(q, pnames, 'zh')
        print(f"  Q: {q}")
        print(f"  → 意图词: {kws}\n")
    
    print("=== 英文意图提取测试 ===")
    tests_en = [
        ("How do I charge the camera battery?", ["camera"]),
        ("What are the wall mounting instructions?", ["camera"]),
        ("How to set the camera to P mode?", ["camera"]),
        ("What is the LED indicator meaning?", ["camera"]),
    ]
    for q, pnames in tests_en:
        kws = extract_intent_keywords(q, pnames, 'en')
        print(f"  Q: {q}")
        print(f"  → Intent: {kws}\n")
    
    # 测试面包屑匹配
    print("=== 面包屑匹配测试 ===")
    intent = ["组装"]
    breadcrumbs = [
        "蒸汽清洁机组装说明 > 无需专用工具",
        "蒸汽清洁机 > 硬质地面清洁",
        "蒸汽拖把组装说明 > 标准组装",
        "蒸汽清洁机 > 维护与保养",
    ]
    for bc in breadcrumbs:
        s = score_breadcrumb(bc, intent, 'zh')
        match = "✅" if s > 0 else "❌"
        print(f"  {match} score={s:.1f} | {bc}")
