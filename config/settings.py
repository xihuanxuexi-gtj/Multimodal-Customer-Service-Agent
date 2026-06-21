"""
全局配置文件
路径、模型参数、API Key 等集中管理
"""
import os
from pathlib import Path

# ─────────────────────── 项目根目录 ───────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ─────────────────────── 数据路径 ───────────────────────
DATA_DIR          = PROJECT_ROOT / "data"
MANUALS_DIR       = DATA_DIR / "manuals"          # 40 本清洗后 md 手册（step1 输出，管线实际用；原始 txt 见 data/raw_manuals/）
MANUALS_CLEANED_DIR = DATA_DIR / "manuals_cleaned"  # step1 清洗后
IMAGES_DIR        = DATA_DIR / "images"            # 2608 张图片
PROCESSED_DIR     = DATA_DIR / "processed"         # 中间产物

# 使用清洗后的手册（如果存在）
ACTIVE_MANUALS_DIR = MANUALS_CLEANED_DIR if MANUALS_CLEANED_DIR.exists() else MANUALS_DIR

KB_DIR            = PROJECT_ROOT / "knowledge_base"  # 最终索引

# ─────────────────────── 中间产物文件 ───────────────────────
PARSED_MANUALS_FILE   = PROCESSED_DIR / "parsed_manuals.json"      # step2 输出
CHUNKS_FILE           = PROCESSED_DIR / "chunks.json"               # step3 输出
IMAGE_DESC_FILE       = PROCESSED_DIR / "image_descriptions.json"   # 图片描述（历史步骤产物，仅 llm_judge 评测用）
CLASSIFIED_FILE       = PROCESSED_DIR / "classified_questions.json"  # step5 输出
RETRIEVAL_FILE        = PROCESSED_DIR / "retrieval_results.json"    # step6 输出
ANSWERS_FILE          = PROCESSED_DIR / "answers.json"              # step7 输出

# ─────────────────────── 索引文件（分语言存储） ───────────────────────
KB_ZH_DIR         = KB_DIR / "zh"
KB_EN_DIR         = KB_DIR / "en"

# 每个语言目录下的文件名
FAISS_INDEX_NAME  = "faiss.index"
BM25_INDEX_NAME   = "bm25.pkl"
CHUNKS_KB_NAME    = "chunks.json"       # 与向量索引位置对齐的 chunk 元数据
BGE_SPARSE_NAME   = "bge_sparse.pkl"    # BGE-M3 sparse 权重

KB_METADATA_FILE  = KB_DIR / "metadata.json"  # 全局索引元信息

# ─────────────────────── 提交文件 ───────────────────────
SUBMISSION_FILE   = PROJECT_ROOT / "submission.csv"
QUESTION_FILE     = DATA_DIR / "question_public.csv"

# ─────────────────────── 模型配置 ───────────────────────
# DeepSeek（用于回答生成 step7）
# Key 一律从环境变量注入，绝不硬编码（见 .env.example）。运行前请设置 DASHSCOPE_API_KEY。
DEEPSEEK_API_KEY  = os.getenv("DASHSCOPE_API_KEY") or os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEEPSEEK_MODEL    = "qwen3.7-max"

# Qwen（用于手册清洗 step1 — 长文本理解更好）
QWEN_API_KEY      = os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY", "")
QWEN_BASE_URL     = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL        = "qwen-plus"        # Qwen3.6-Plus

# Embedding
BGE_M3_MODEL_NAME = "BAAI/bge-m3"

# Reranker
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

# 注：分块阈值在 step3_chunk_text.py 内（MAX_CHUNK_ZH/EN 等，分步骤/清单/普通三档）。

# ─────────────────────── 检索参数 ───────────────────────
# 三路召回
DENSE_TOP_N         = 100    # Dense 全量搜索后取 top-N
BM25_TOP_N          = 100    # BM25 同上
RETRIEVAL_TOP_N     = 30     # 每路过滤后送入 RRF 的数量
# RRF 融合
RRF_K               = 60     # RRF 融合参数
RRF_TOP_M           = 25     # RRF 融合后送 Reranker 的数量（v007: 15→25, 减少截断）
# Reranker 精排
RERANK_TOP_K        = 8      # Reranker 精排后送 LLM 的数量（v007: 5→8, 更多上下文）

# Query 改写
QUERY_REWRITE_VARIANTS = 0   # 每条 query 的改写变体数（不含原始 query）。v016: 关掉以节省 ~48min API 时间

# ─────────────────────── LLM 生成参数 ───────────────────────
LLM_TEMPERATURE       = 0.3    # 生成温度
LLM_MAX_TOKENS        = 2000   # 单次生成最大 token 数（需要详细回答）

# ─────────────────────── LLM 手册清洗参数（Qwen） ───────────────────────
CLEANING_MAX_TOKENS   = 16000  # 清洗输出最大 token
CLEANING_TEMPERATURE  = 0.0    # 零温度保证稳定性（结构重组不需要随机性）
CLEANING_MAX_INPUT_CHARS = 60000  # 单次 LLM 调用输入上限（字符）
CHUNK_SPLIT_THRESHOLD = 40000  # 超过此字符按 H2 分块

# ─────────────────────── 自动创建目录 ───────────────────────
for d in [DATA_DIR, MANUALS_DIR, IMAGES_DIR, PROCESSED_DIR, KB_DIR, KB_ZH_DIR, KB_EN_DIR]:
    d.mkdir(parents=True, exist_ok=True)