# 多模态客服智能体 · 源码与运行说明

基于 40 份产品使用手册（中英文各 20 份、2608 张配图）构建的**多模态 RAG 客服智能体**。
两个产物：
- **在线 `/chat` API**（交付物①）：标准 RESTful 服务，支持文本 / Base64 图片 / 多轮对话，输出"正文 + `<PIC>` 配图 + 图片 ID 列表"。
- **离线 `submission.csv`**：对 400 道公开题批量作答（排行榜）。

核心能力：多模态图片理解、三路混合检索 RAG、多轮指代消解、幻觉抑制。

---

## 一、目录结构

```
multimodal-agent/
├── config/settings.py        # 全局配置（API Key、路径、检索/生成参数）
├── scripts/                  # 离线管线（step1→8，按序运行）
│   ├── step1_clean_manuals_llm.py   # ① LLM 语义清洗手册（结构重建）
│   ├── step2_parse_manuals.py       # ② 解析 md → 结构化 section（面包屑自动重建）
│   ├── step3_chunk_text.py          # ③ 智能分块（步骤/清单/普通三档阈值）
│   ├── step4_build_index.py         # ④ 建索引：FAISS + BM25 + BGE-M3 Sparse（分 zh/en）
│   ├── step5_classify_question.py   # ⑤ 问题分类 A/B/C/D + 产品匹配
│   ├── step6_retrieval.py           # ⑥ 三路召回 → RRF 融合 → Reranker 精排
│   ├── step7_generate.py            # ⑦ LLM 生成回答 + <PIC> 装配 + submission.csv
│   ├── step8_build_image_index.py   # ⑧ 视觉图索引（DINOv2 + dHash，供在线图到图检索）
│   ├── breadcrumb_prefilter.py      # 检索辅助：标题/面包屑软召回（被 step6 引用）
│   └── build_heading_index.py       # 分类辅助：标题倒排索引（被 step5 引用）
├── api/                      # 在线 /chat 服务
│   ├── main.py               # FastAPI：/chat、/images/{id}、/health、浏览器验证台
│   ├── engine.py             # CSEngine：单题端到端推理（指代消解→VLM→分类→检索→生成）
│   ├── console.html          # 浏览器在线验证台（裁判零工具可测）
│   ├── schemas.py / config.py / ask.py      # 请求模型 / 鉴权配置 / CLI 客户端
│   └── _test_*.py            # 自动化测试（契约 25/25、e2e 12/12、多轮）
├── evaluation/               # 评测（见 docs/验证报告.md）
│   ├── eval_retrieval.py     # RAG 检索准确率（金标 → Recall@k / MRR / 手册命中）
│   ├── eval_multimodal.py    # 视觉检索准度（留一法）
│   ├── eval_multiturn.py     # 多轮指代消解正确率
│   ├── llm_judge.py          # 本地 LLM 裁判（答案质量代理）
│   └── gold_retrieval.csv    # 350 道产品题人工检索金标
├── data/
│   ├── raw_manuals/          # 40 份原始手册（txt；主办方 txt 经拆分英文 + 绑定 PIC）
│   ├── manuals/              # 40 份清洗后手册（md，step1 输出，管线实际使用）
│   ├── images/               # 2608 张配图
│   ├── question_public.csv   # 400 道公开题（目前是A榜试题，可直接更换B榜）
│   └── processed/            # 中间产物（parsed/chunks/classified/retrieval/answers.json）
├── knowledge_base/           # 最终索引（zh/ + en/ + image_index.pkl + metadata.json）
├── models/reranker-finetuned/ # 领域微调的 BGE-Reranker-v2-m3（2.27 GB，引擎在用）
├── deploy/                   # 公网部署基础设施（FRP 隧道 + 自启脚本 + 裁判验证指南）
├── docs/                     # API.md / 总体设计.md / 验证报告.md / 验证截图
├── requirements.txt          # 管线核心依赖
└── README.md
```

---

## 二、环境配置

| 项 | 要求 |
|---|---|
| 操作系统 | Windows 10/11（或 Linux）|
| GPU | **NVIDIA GPU（≥8GB 显存，如 RTX 4060）** —— 引擎硬性要求 CUDA，CPU 跑 Reranker 会慢 ~10× 撞超时 |
| Python | 3.10 / 3.11（conda 虚拟环境）|
| 大模型 | 阿里云 DashScope（OpenAI 兼容）：qwen-plus / qwen3.7-max / qwen3-vl-plus |

**步骤：**
```bash
# 1) 建并激活隔离环境
conda create -n agent python=3.11 -y
conda activate agent

# 2) 先装 CUDA 版 torch（按你的 CUDA 版本选，下例 cu126；CPU-only 版会拖垮 Reranker）
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 3) 装管线依赖 + 在线服务依赖
pip install -r requirements.txt
pip install -r api/requirements.txt

# 4) 配置大模型 API Key（通过环境变量注入，勿写进代码）
#    设置 DASHSCOPE_API_KEY 即可（step1 清洗 / step6,7 生成 / 在线引擎共用同一把）。
#    bash:  export DASHSCOPE_API_KEY=sk-xxxx     PowerShell:  $env:DASHSCOPE_API_KEY="sk-xxxx"
#    详见 .env.example。
```

**注意事项：**
- **Windows 控制台跑脚本前设** `set PYTHONIOENCODING=utf-8`（脚本含中文/emoji，GBK 控制台会报错）。
- 首次运行会从 HuggingFace 自动下载 BGE-M3 / BGE-Reranker / DINOv2-base；如需指定缓存目录设 `HF_HOME`。
- 在线引擎模型默认 `qwen-plus`；离线 `submission.csv` 用 `qwen3.7-max`（见 settings.py，两者解耦）。

---

## 三、依赖清单
- **管线核心**（`requirements.txt`）：openai、FlagEmbedding、transformers、torch、faiss-cpu、rank-bm25、jieba、numpy、Pillow。
- **在线服务额外**（`api/requirements.txt`）：fastapi、uvicorn、httpx、python-multipart。
- **本地模型**：`BAAI/bge-m3`（嵌入）、`models/reranker-finetuned`（微调精排）、`facebook/dinov2-base`（视觉）。
- **远程大模型**：DashScope API（无需本地权重）。

---

## 四、隔离环境复现前提（数据/模型就位）

> 📦 **资源获取（GitHub 版）**：为保持仓库精简，**图片与微调模型不随仓库分发**，按下方获取：
> - **手册配图**（2608 张）：从本仓库 **Releases** 下载 `images.zip`，解压到 `data/images/`：
>   ```bash
>   unzip images.zip -d data/images/
>   ```
> - **微调 Reranker**（`models/reranker-finetuned/`，约 2.2GB）：精排所用为领域自微调的
>   `bge-reranker-v2-m3`。如需完整复现可联系作者获取权重；或将 reranker 加载路径改指向公开基座
>   `BAAI/bge-reranker-v2-m3`（首次运行自动从 HuggingFace 下载，精排精度略降）。
> - **索引 / 中间产物**（`knowledge_base/`、`data/processed/`）：可由手册一键重建，见第六节 6.2。

复现前确保以下已就位：
- `data/manuals/`（40 手册）、`data/images/`（2608 图，见上「资源获取」）、`data/question_public.csv`。
- `models/reranker-finetuned/`（微调 Reranker）或回退公开基座（见上「资源获取」）。
- `knowledge_base/`（索引）—— **若缺失**，按"第六节 6.2"跑 step2→4 + step8 重建即可（step1 手册清洗已离线完成、无需复现）。

---

## 五、运行 ① —— 在线 `/chat` API（交付物①核心）
```powershell
conda activate agent
$env:PYTHONIOENCODING = "utf-8"
$env:KAFU_API_TOKEN   = "给裁判的强随机Token"     # /chat 的 Bearer 鉴权令牌
uvicorn api.main:app --host 0.0.0.0 --port 8000
# 等到 "Application startup complete" + "[api] 预热完成"
```
- **浏览器验证台**：打开 `http://<host>:8000/` 即可测（文本/图片/多轮，零工具）。
- **curl 调用**：
  ```bash
  curl -X POST http://<host>:8000/chat \
    -H "Authorization: Bearer <KAFU_API_TOKEN>" -H "Content-Type: application/json" \
    -d '{"question":"如何清洁咖啡机的滤网？"}'
  ```
- **接口规格**详见 `docs/API.md`；**裁判在线访问与验证**见 `deploy/裁判验证指南.md`。

---

## 六、复现与生成 `submission.csv`（含 B 榜试题复现验证）

> **裁判复现验证须知**：本源码包**已随附**索引（`knowledge_base/`）、领域微调 Reranker
> （`models/reranker-finetuned/`）以及全部离线中间产物（`data/processed/` 下的
> `parsed_manuals.json`、`chunks.json` 等）。因此**知识库无需重建**——拿到 B 榜试题后，只需
> 替换试题文件、跑最后三步即可生成新的 `submission.csv`。
> 下面 **6.1 是推荐路径（从 step5 开始，最省事）**；若希望从原始手册端到端重建索引以核验全
> 链路，见 **6.2（从 step2 开始）**。两条路径产出一致，裁判按拿到的内容自行选择。

### 6.0 数据来源 / 预处理
主办方原始手册为 txt（20 本中文各一份 + 20 本英文【融合在同一个 txt】里）。人工预处理：
拆分英文 txt 为 20 本、为每本把图片 `<PIC>` 与图片 ID 绑定 → 40 本原始 txt（`data/raw_manuals/`）。
再经 **step1（LLM 语义清洗）** 修复 OCR 识别错误、章节/段落层级混乱、内容碎片等问题 → 40 本
md（`data/manuals/`，管线实际使用）。清洗方法详见 `scripts/step1_clean_manuals_llm.py` 头部说明。
> ⚠ step1（手册清洗）耗时长且需大量调用 LLM；清洗后的 md 已随源码提供在 `data/manuals/`，
> **无需复现**。

### 6.1 🌟 推荐：用 B 榜试题快速复现榜单（从 step5 开始）
索引与中间产物已随包提供、知识库不变，故**只需跑题目相关的最后三步**：

1. **放置 B 榜试题**：用 B 榜文件**覆盖** `data/question_public.csv`。格式须与原文件一致——
   两列 `id,question`、含表头、UTF-8 编码（`question` 单元格允许多行/多个子问题）。
2. **备份旧答案**：step7 会**原地覆盖** `submission.csv`，复现前请先备份现有 `submission.csv`。
3. **依次运行**（每步读上一步产物，靠 `data/processed/` 流转）：
```powershell
conda activate agent
$env:PYTHONIOENCODING = "utf-8"   # 脚本含中文/emoji，Windows 控制台必设，否则 GBK 报错
python scripts/step5_classify_question.py    # 分类 → data/processed/classified_questions.json
python scripts/step6_retrieval.py            # 检索 → data/processed/retrieval_results.json（用 GPU）
python scripts/step7_generate.py             # 生成 → data/processed/answers.json + submission.csv
```
> - **须在装有 GPU 版 PyTorch 的环境运行**（如 `conda activate agent`）；CPU 跑 Reranker 极慢易超时。
> - step6/step7 会调用 DashScope 大模型，运行前需设置环境变量 `DASHSCOPE_API_KEY`（见 `.env.example`）。
> - 可选开关：step6 设环境变量 `SKIP_LOW_SCORE_REWRITE=1` 跳过低分重检（更快）；step7 设
>   `STEP7_MAX_WORKERS=5` 可在 API 限流(429)时降并发。
> - 自检：step7 末尾质检报告应显示「PIC 对齐 [OK]」「API 调用状态 [OK] 全部成功」，且题数与 B 榜一致。

### 6.2 可选：从原始手册完整重建索引后复现（从 step2 开始）
若希望不依赖随包索引、从手册端到端重建后再作答，则先重建索引、视觉索引，再跑后三步：
```powershell
conda activate agent; $env:PYTHONIOENCODING = "utf-8"
# step1（手册清洗）已离线完成、产物即 data/manuals/，无需复现 —— 从 step2 开始：
python scripts/step2_parse_manuals.py        # 解析    → parsed_manuals.json
python scripts/step3_chunk_text.py           # 分块    → chunks.json
python scripts/step4_build_index.py          # 建索引  → knowledge_base/{zh,en}/
python scripts/step8_build_image_index.py    # 视觉索引 → knowledge_base/image_index.pkl（在线多模态用）
python scripts/step5_classify_question.py    # 分类    → classified_questions.json
python scripts/step6_retrieval.py            # 检索    → retrieval_results.json
python scripts/step7_generate.py             # 生成    → answers.json + submission.csv
```
> 离线榜单只需 step2→7；step8（视觉索引）给**在线 API 的图到图检索**用，可独立运行（依赖 step3 的 chunks.json）。

### 6.3 在线 `/chat` 验证 B 榜试题（可选）
除离线榜单外，也可用在线服务逐题验证（支持图片 / 多轮）：按**第五节**启动服务后，打开
`http://<host>:8000/` 浏览器验证台，把 B 榜问题（可附图片、可多轮追问）逐条提交查看回答；
或用 `curl` / `api/ask.py` 调 `POST /chat`。接口规格见 `docs/API.md`。

---

## 七、验证 / 评测（详见 `docs/验证报告.md`）
```powershell
conda activate agent; $env:PYTHONIOENCODING = "utf-8"
python evaluation/eval_retrieval.py    # RAG 检索：Recall@1/5/8、MRR、手册命中率（金标 GT）
python evaluation/eval_multimodal.py   # 多模态：视觉检索 top-1/5 同产品命中率（留一法）
python evaluation/eval_multiturn.py    # 多轮：指代消解正确率（15 用例）
python api/_test_api_layer.py          # 接口契约 25/25
python api/_test_e2e.py                # 全栈 e2e + 并发 12/12（自起 uvicorn）
```

---

## 八、注释覆盖率
核心源码（`api/` + `scripts/step*` + `config/` + `evaluation/`）注释覆盖率测量（tokenize 统计注释行 + docstring 行）：

| 口径 | 数值 |
|---|---|
| 注释行 / 代码行 | **37.9%**（≥30%）|
| 注释行 /（代码+注释）非空行 | 27.5% |

复现测量：见验证报告或用 `tokenize` 统计上述目录的注释/代码行。

---

## 九、关键技术栈
| 组件 | 选型 |
|---|---|
| 嵌入 | BAAI/bge-m3（多语言，Dense 1024 维 + 学习式 Sparse 词权重）|
| 向量索引 | FAISS FlatIP（L2 归一化后内积 = 余弦）|
| 关键词检索 | BM25（jieba 中文 / 空格英文分词）|
| 精排 | BAAI/bge-reranker-v2-m3（领域微调，GPU+FP16）|
| 视觉检索 | DINOv2-base 图嵌入 + dHash 感知哈希（图到图定位产品/章节）|
| 检索策略 | Dense + BM25 + Sparse 三路召回 → RRF 融合 → Reranker 精排 |
| 生成 | DashScope qwen-plus（在线，<20s）/ qwen3.7-max（离线榜单）|
| 多模态读图 | qwen3-vl-plus（VLM）|

---

## 十、在线验证平台

下面是自己搭建的在线平台上，展示相关实现能力

### 1.通用类客服咨询能力

<img width="894" height="722" alt="屏幕截图 2026-06-25 144548" src="https://github.com/user-attachments/assets/17afde2b-aad0-457e-bb9f-34474c289241" />

### 2.产品说明手册咨询能力

<img width="689" height="885" alt="屏幕截图 2026-06-25 145856" src="https://github.com/user-attachments/assets/e2cae269-b4dc-41a1-a684-22038a482413" />
<img width="810" height="849" alt="屏幕截图 2026-06-25 153118" src="https://github.com/user-attachments/assets/68b8574c-7270-4e73-a04c-5dd40399d918" />

### 3.产品图片识别能力

<img width="807" height="599" alt="屏幕截图 2026-06-25 153026" src="https://github.com/user-attachments/assets/7bc63613-7818-441e-b52e-a6825358d831" />


