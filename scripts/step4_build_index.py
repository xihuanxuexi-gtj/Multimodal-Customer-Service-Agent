"""
Step 4: 构建检索索引 — 分语言建立 Dense + BM25 双路索引

架构：
  knowledge_base/
  ├── zh/
  │   ├── faiss.index      # 中文 chunk 的 dense 向量（FAISS FlatIP）
  │   ├── bm25.pkl         # 中文 BM25 索引（jieba 分词）
  │   ├── bge_sparse.pkl   # BGE-M3 sparse 权重（可选第三路）
  │   └── chunks.json      # 中文 chunk 元数据（与向量位置对齐）
  ├── en/
  │   ├── faiss.index      # 英文 chunk 的 dense 向量
  │   ├── bm25.pkl         # 英文 BM25 索引（空格分词）
  │   ├── bge_sparse.pkl   # BGE-M3 sparse 权重
  │   └── chunks.json      # 英文 chunk 元数据
  └── metadata.json        # 全局索引元信息

关键设计：
  - 中英文索引完全分离（中文题只查中文索引，英文题只查英文索引）
  - embedding 文本去除 PIC 标记，避免噪声干扰向量表征
  - FAISS 向量与 chunks.json 通过数组位置对齐，附加 chunk_ids 校验
  - BM25 分词：中文用 jieba.cut_for_search，英文用空格分词

依赖安装：
  pip install FlagEmbedding faiss-cpu rank_bm25 jieba torch --break-system-packages
  （如有 CUDA GPU，改用 faiss-gpu）
"""

import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import re
import json
import sys
import pickle
import time
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    CHUNKS_FILE, KB_DIR, KB_ZH_DIR, KB_EN_DIR,
    FAISS_INDEX_NAME, BM25_INDEX_NAME, CHUNKS_KB_NAME,
    BGE_SPARSE_NAME, KB_METADATA_FILE, BGE_M3_MODEL_NAME,
)


# ═══════════════════════════════════════════════════════════
# 1. embedding 文本清洗
# ═══════════════════════════════════════════════════════════

def clean_for_embedding(text: str) -> str:
    """
    清洗 embedding 输入文本：
    - 去掉 <PIC:xxx> 标记（非自然语言，干扰向量表征）
    - 清理残留的连续空格和空行
    """
    text = re.sub(r'<PIC:[^>]+>', '', text)
    text = re.sub(r' {2,}', ' ', text)       # 连续空格 → 单空格
    text = re.sub(r'\n{3,}', '\n\n', text)   # 3+ 空行 → 2 空行
    return text.strip()


# ═══════════════════════════════════════════════════════════
# 2. BM25 分词
# ═══════════════════════════════════════════════════════════

def tokenize_zh(text: str) -> list:
    """中文分词：jieba.cut_for_search（召回率优先）。"""
    import jieba
    # 转小写（兼容中文文本中混入的英文词）
    text = text.lower()
    tokens = list(jieba.cut_for_search(text))
    # 过滤空白和单字符标点
    return [t.strip() for t in tokens if t.strip() and len(t.strip()) > 0]


def tokenize_en(text: str) -> list:
    """英文分词：空格分词 + 小写 + 去标点。"""
    text = text.lower()
    # 去掉标点（保留字母、数字、连字符）
    text = re.sub(r'[^\w\s\-]', ' ', text)
    tokens = text.split()
    return [t for t in tokens if t]


def get_tokenizer(lang: str):
    """返回对应语言的分词函数。"""
    return tokenize_zh if lang == "zh" else tokenize_en


# ═══════════════════════════════════════════════════════════
# 3. 加载和分组 chunks
# ═══════════════════════════════════════════════════════════

def load_and_split_chunks(chunks_file: Path) -> dict:
    """
    加载 Step3 输出的 chunks，按语言分组。

    返回: {"zh": [chunk, ...], "en": [chunk, ...]}
    """
    with open(chunks_file, 'r', encoding='utf-8') as f:
        all_chunks = json.load(f)

    groups = defaultdict(list)
    for chunk in all_chunks:
        lang = chunk["metadata"]["language"]
        groups[lang].append(chunk)

    print(f"  加载 {len(all_chunks)} 个 chunks")
    for lang, chunks in sorted(groups.items()):
        print(f"    {lang}: {len(chunks)} 个")

    return dict(groups)


# ═══════════════════════════════════════════════════════════
# 4. 构建 BGE-M3 Dense + Sparse 向量
# ═══════════════════════════════════════════════════════════

def build_bge_m3_embeddings(chunks: list, model, batch_size: int = 64):
    """
    用 BGE-M3 对 chunks 做 dense + sparse 编码。

    参数:
        chunks: chunk 列表
        model: 已加载的 BGEM3FlagModel 实例
        batch_size: 每批编码数量（RTX 4060 8GB 建议 64）

    返回:
        dense_vecs: np.ndarray, shape (n, 1024)
        sparse_weights: list of dict, 每个 chunk 的稀疏词权重
    """
    # 清洗 embedding 文本
    texts = [clean_for_embedding(c["content_for_embedding"]) for c in chunks]

    print(f"    编码 {len(texts)} 个文本 (batch_size={batch_size})...")
    t0 = time.time()

    output = model.encode(
        texts,
        batch_size=batch_size,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,   # ColBERT 向量太大，rerank 时再算
    )

    elapsed = time.time() - t0
    print(f"    编码完成: {elapsed:.1f}秒 ({len(texts)/elapsed:.1f} chunks/秒)")

    dense_vecs = np.array(output["dense_vecs"]).astype("float32")
    sparse_weights = output["lexical_weights"]

    return dense_vecs, sparse_weights


# ═══════════════════════════════════════════════════════════
# 5. 构建 FAISS 索引
# ═══════════════════════════════════════════════════════════

def build_faiss_index(dense_vecs: np.ndarray):
    """
    构建 FAISS FlatIP 索引。

    BGE-M3 推荐余弦相似度 → L2 归一化后用内积等价。
    数据量 <3000，FlatIP 精确搜索，毫秒级延迟。
    """
    import faiss

    # L2 归一化: 归一化后 inner product = cosine similarity
    faiss.normalize_L2(dense_vecs)

    dim = dense_vecs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(dense_vecs)

    print(f"    FAISS 索引: {index.ntotal} vectors, dim={dim}")
    return index


# ═══════════════════════════════════════════════════════════
# 6. 构建 BM25 索引
# ═══════════════════════════════════════════════════════════

def build_bm25_index(chunks: list, lang: str):
    """
    构建 BM25 索引。

    注意: query 检索时必须用同一套分词逻辑（get_tokenizer(lang)）。
    """
    from rank_bm25 import BM25Okapi

    tokenizer = get_tokenizer(lang)

    # 对 content_raw 做分词（BM25 用原始文本，不用 embedding 前缀）
    corpus_tokens = []
    for chunk in chunks:
        # BM25 用 content_raw（含产品名等关键词），但去掉 PIC 标记
        text = re.sub(r'<PIC:[^>]+>', '', chunk["content_raw"])
        tokens = tokenizer(text)
        corpus_tokens.append(tokens)

    bm25 = BM25Okapi(corpus_tokens)
    print(f"    BM25 索引: {len(corpus_tokens)} documents, "
          f"avg tokens/doc={sum(len(t) for t in corpus_tokens)/len(corpus_tokens):.0f}")

    return bm25


# ═══════════════════════════════════════════════════════════
# 7. 保存索引
# ═══════════════════════════════════════════════════════════

def save_index(output_dir: Path, chunks: list, faiss_index,
               bm25_index, sparse_weights, lang: str):
    """
    保存一个语言的全部索引文件。

    文件:
      - chunks.json:    chunk 元数据（与 FAISS 向量位置对齐）
      - faiss.index:    FAISS 向量索引
      - bm25.pkl:       BM25 索引
      - bge_sparse.pkl: BGE-M3 sparse 权重
    """
    import faiss

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. chunks 元数据（含对齐校验用的 chunk_ids）
    chunks_data = {
        "chunk_ids": [c["metadata"]["chunk_id"] for c in chunks],
        "chunks": chunks,
    }
    with open(output_dir / CHUNKS_KB_NAME, 'w', encoding='utf-8') as f:
        json.dump(chunks_data, f, ensure_ascii=False, indent=2)

    # 2. FAISS 索引
    faiss.write_index(faiss_index, str(output_dir / FAISS_INDEX_NAME))

    # 3. BM25 索引
    with open(output_dir / BM25_INDEX_NAME, 'wb') as f:
        pickle.dump(bm25_index, f)

    # 4. BGE-M3 sparse 权重
    with open(output_dir / BGE_SPARSE_NAME, 'wb') as f:
        pickle.dump(sparse_weights, f)

    print(f"    [{lang}] 索引已保存至: {output_dir}")


# ═══════════════════════════════════════════════════════════
# 8. 加载索引（供后续 Step6 使用）
# ═══════════════════════════════════════════════════════════

def load_index(index_dir: Path):
    """
    加载一个语言的全部索引。

    返回:
        chunks: chunk 列表
        faiss_index: FAISS 索引对象
        bm25_index: BM25 索引对象
        sparse_weights: BGE-M3 sparse 权重列表
        chunk_ids: 对齐校验用的 ID 列表
    """
    import faiss

    # chunks
    with open(index_dir / CHUNKS_KB_NAME, 'r', encoding='utf-8') as f:
        chunks_data = json.load(f)
    chunks = chunks_data["chunks"]
    chunk_ids = chunks_data["chunk_ids"]

    # FAISS
    faiss_index = faiss.read_index(str(index_dir / FAISS_INDEX_NAME))

    # BM25
    with open(index_dir / BM25_INDEX_NAME, 'rb') as f:
        bm25_index = pickle.load(f)

    # BGE-M3 sparse
    sparse_weights = None
    sparse_path = index_dir / BGE_SPARSE_NAME
    if sparse_path.exists():
        with open(sparse_path, 'rb') as f:
            sparse_weights = pickle.load(f)

    # 对齐校验
    assert faiss_index.ntotal == len(chunks), \
        f"FAISS 向量数({faiss_index.ntotal}) != chunk 数({len(chunks)})"
    assert chunk_ids == [c["metadata"]["chunk_id"] for c in chunks], \
        "chunk_ids 对齐校验失败！索引可能已损坏"

    return chunks, faiss_index, bm25_index, sparse_weights, chunk_ids


# ═══════════════════════════════════════════════════════════
# 9. Sanity Check（建后验证）
# ═══════════════════════════════════════════════════════════

def sanity_check(model, chunks_by_lang: dict):
    """
    用测试 query 验证索引质量。
    检查 top-5 结果是否和 query 语义相关。
    """
    import faiss

    test_queries = {
        "zh": [
            "烤箱温度怎么调",
            "洗碗机怎么清洁过滤器",
            "空调遥控器怎么用",
            "退换货政策是什么",         # 通用客服题，应无高分匹配
        ],
        "en": [
            "How to mount the camera on the wall",
            "airfryer first time use before cooking",
            "snowmobile oil change procedure",
            "What is your return policy",   # 通用客服题
        ],
    }

    print("\n" + "=" * 70)
    print("  Sanity Check: 测试检索质量")
    print("=" * 70)

    for lang in ["zh", "en"]:
        if lang not in chunks_by_lang:
            continue

        # 加载索引
        index_dir = KB_ZH_DIR if lang == "zh" else KB_EN_DIR
        chunks, faiss_index, bm25_index, _, _ = load_index(index_dir)
        tokenizer = get_tokenizer(lang)

        queries = test_queries.get(lang, [])
        if not queries:
            continue

        print(f"\n  ── {lang.upper()} 索引测试 ──")

        for query in queries:
            # Dense 检索
            q_clean = clean_for_embedding(query)
            q_vec = model.encode(
                [q_clean], return_dense=True, return_sparse=False,
                return_colbert_vecs=False
            )["dense_vecs"]
            q_vec = np.array(q_vec).astype("float32")
            faiss.normalize_L2(q_vec)
            scores, indices = faiss_index.search(q_vec, 5)

            # BM25 检索
            q_tokens = tokenizer(query)
            bm25_scores = bm25_index.get_scores(q_tokens)
            bm25_top5 = np.argsort(bm25_scores)[::-1][:5]

            print(f"\n    Query: \"{query}\"")
            print(f"    Dense Top-3:")
            for i in range(min(3, len(indices[0]))):
                idx = indices[0][i]
                score = scores[0][i]
                c = chunks[idx]
                print(f"      [{score:.3f}] {c['metadata']['product_name']}"
                      f" > {c['metadata']['heading'][:30]}")

            print(f"    BM25 Top-3:")
            for i in range(min(3, len(bm25_top5))):
                idx = bm25_top5[i]
                score = bm25_scores[idx]
                c = chunks[idx]
                print(f"      [{score:.2f}] {c['metadata']['product_name']}"
                      f" > {c['metadata']['heading'][:30]}")

    print("\n" + "=" * 70)
    print("  验证说明:")
    print("  - 产品相关 query 的 Top-3 应来自对应产品的手册")
    print("  - 通用客服 query（退换货/return policy）应无高分匹配")
    print("  - Dense 和 BM25 结果有差异是正常的（互补检索）")
    print("=" * 70)


# ═══════════════════════════════════════════════════════════
# 10. 主函数
# ═══════════════════════════════════════════════════════════

def main():
    print("[Step 4] 构建检索索引...")
    print(f"  索引目录: {KB_DIR}")

    # ── 依赖检查 ──
    missing = []
    for pkg in ["FlagEmbedding", "faiss", "rank_bm25", "jieba", "torch"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"\n  [ERROR] 缺少依赖包: {', '.join(missing)}")
        print(f"  请运行: pip install FlagEmbedding faiss-cpu rank_bm25 jieba torch")
        sys.exit(1)

    # ── 检查 GPU ──
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  GPU: {gpu_name} ({gpu_mem:.1f} GB)")
        batch_size = 64
    else:
        print(f"  GPU: 不可用，将使用 CPU（速度较慢）")
        batch_size = 16

    # ── 加载 chunks ──
    if not CHUNKS_FILE.exists():
        print(f"\n  [ERROR] 未找到 Step3 输出: {CHUNKS_FILE}")
        print(f"  请先运行 step3_chunk_text.py")
        sys.exit(1)

    chunks_by_lang = load_and_split_chunks(CHUNKS_FILE)

    # ── 加载 BGE-M3 模型 ──
    import os as _os
    _os.environ["HF_HUB_OFFLINE"] = "1"
    _os.environ["TRANSFORMERS_OFFLINE"] = "1"
    print(f"\n  加载 BGE-M3 模型: {BGE_M3_MODEL_NAME}")
    from FlagEmbedding import BGEM3FlagModel
    model = BGEM3FlagModel(BGE_M3_MODEL_NAME, use_fp16=True, devices="cuda:0")
    print(f"  模型加载完成 (GPU cuda:0, FP16)")

    # ── 分语言构建索引 ──
    total_t0 = time.time()

    for lang, chunks in sorted(chunks_by_lang.items()):
        print(f"\n{'─' * 50}")
        print(f"  构建 [{lang.upper()}] 索引 ({len(chunks)} chunks)")
        print(f"{'─' * 50}")

        output_dir = KB_ZH_DIR if lang == "zh" else KB_EN_DIR

        # 1. BGE-M3 编码
        print(f"\n  [1/3] BGE-M3 Dense + Sparse 编码")
        dense_vecs, sparse_weights = build_bge_m3_embeddings(
            chunks, model, batch_size=batch_size
        )

        # 2. FAISS 索引
        print(f"\n  [2/3] 构建 FAISS 索引")
        faiss_index = build_faiss_index(dense_vecs)

        # 3. BM25 索引
        print(f"\n  [3/3] 构建 BM25 索引")
        bm25_index = build_bm25_index(chunks, lang)

        # 保存
        save_index(output_dir, chunks, faiss_index, bm25_index, sparse_weights, lang)

    # ── 保存全局元信息 ──
    metadata = {
        "total_chunks": sum(len(c) for c in chunks_by_lang.values()),
        "languages": {
            lang: {
                "chunk_count": len(chunks),
                "index_dir": str(KB_ZH_DIR if lang == "zh" else KB_EN_DIR),
            }
            for lang, chunks in chunks_by_lang.items()
        },
        "model": BGE_M3_MODEL_NAME,
        "index_type": "FlatIP (cosine)",
        "bm25_tokenizer": {
            "zh": "jieba.cut_for_search",
            "en": "str.lower().split()",
        },
    }
    with open(KB_METADATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    total_elapsed = time.time() - total_t0
    print(f"\n  索引构建完成: {total_elapsed:.1f}秒")

    # ── Sanity Check ──
    sanity_check(model, chunks_by_lang)

    # ── 文件清单 ──
    print(f"\n{'─' * 50}")
    print(f"  生成文件清单:")
    for lang in sorted(chunks_by_lang.keys()):
        d = KB_ZH_DIR if lang == "zh" else KB_EN_DIR
        for f in sorted(d.iterdir()):
            size_mb = f.stat().st_size / 1024 / 1024
            print(f"    {f.relative_to(KB_DIR)}: {size_mb:.2f} MB")
    print(f"    metadata.json")
    print(f"\n[Step 4] 完成!")


if __name__ == "__main__":
    main()