"""
api/engine.py — 多模态客服智能体的常驻推理引擎（P0.1）。

作用
----
把原本的离线批处理管线（step5 分类 → step6 三路检索 → step7 生成）封装成一个
"加载一次、反复单题调用"的引擎，供 /chat API 实时调用。这样可以：
  - 复用 scripts/ 中已验证（A 榜 0.8225）的检索/生成逻辑，不重复实现；
  - 重模型（BGE-M3、领域微调 Reranker、zh/en FAISS 索引、章节树）只在启动时加载一次，
    避免每次请求冷启动，把单题在线时延控制在数秒内。

线程安全
--------
`answer()` 内部调用的 BGE-M3 编码、Reranker 推理与底层 LLM 调用并非线程安全。
并发由上层 API 负责串行化（单 worker 或互斥锁），见 api/main.py。
"""
import os
import re
import sys
import json
import time
from pathlib import Path

# ── 让本模块能 import 到项目的 config/ 与 scripts/ ──
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "scripts"))

# ── 离线加载本地模型（与各 step 脚本保持一致，避免联网拉取）──
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

from config.settings import (
    PROJECT_ROOT, PARSED_MANUALS_FILE, CHUNKS_FILE, KB_ZH_DIR, KB_EN_DIR,
    BGE_M3_MODEL_NAME,
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
)
import step5_classify_question as s5  # 分类（语言/产品/类别 A/B/C/D）
import step6_retrieval as s6          # 三路召回 + RRF + Reranker 精排
import step7_generate as s7           # Grader 重排 + LLM 生成 + <PIC> 装配


# 多对象/列举题检测（"两种开关""三个模式""哪些…""分别…"/two/both…）：
# 命中则给生成补一句"逐一分别介绍"提示，防 LLM 把并列对象合并/只答其一（如 id160 两种开关）。
_MULTIOBJ_RE = re.compile(
    r"[两二三四五六七八九十俩几多][种个类项款样组对]|哪些|有哪些|分别|各[自种个类]"
    r"|\b(?:both|two|three|four|five|several|various|different)\b", re.I)

# "取子集/计数"的顺序步骤问法（前两个步骤 / 头三步 / 第2步）：问的是序列里的一部分，不是
# "并列多对象"。与多对象正则同时命中时不走多对象补图，否则会把整节后续步骤的图也补进来（id158）。
_SUBSET_RE = re.compile(
    r"(?:前|头)\s*[\d一二三四五六七八九十两俩几]+\s*(?:个|步|项|条|步骤)?"
    r"|第\s*[\d一二三四五六七八九十]+\s*(?:步|个|项|条)")

# ── 寒暄/身份/能力/致谢等社交话术（线上专属）：给确定性的干净回复，避免被误分类成手册题、
#    乱配产品作答（如"你是谁"→扯"健身追踪器"、"你好"→讲"换机油"）。社交话术用固定回答是
#    客服机器人的标准做法，且不走 LLM、不碰检索、零幻觉。不动 step5/step7，B 榜不受影响。──
_IDENTITY_RE = re.compile(
    r"你(?:是谁|叫什么名?字?|是不是(?:机器人|ai|人工智能|真人|人)|是(?:机器人|ai|人工智能))"
    r"|介绍(?:一?下)?(?:你)?自己|你叫啥|who\s+are\s+you|what\s+are\s+you", re.I)
_CAPABILITY_RE = re.compile(
    r"你(?:能|可以|会|能不能|可不可以)(?:帮(?:我)?)?(?:做|干|提供|解答|回答|处理)?(?:些)?(?:什么|啥|哪些|嘛)"
    r"|你有(?:什么|哪些)(?:功能|能力|本事|用)|能帮(?:我)?(?:做)?(?:些)?什么"
    r"|你能干(?:什么|啥|嘛)|what\s+can\s+you\s+do|how\s+can\s+you\s+help", re.I)
# 问候/致谢/告别：要求"整条基本就是该社交词"才命中（避免"你好，我的X坏了"被误判）
_GREETING_RE = re.compile(
    r"^(?:你好|您好|哈喽|嗨|hi|hello|hey|在吗|在不在|在么|有人吗|在线吗|你好呀|您好呀|早上好|晚上好)+$", re.I)
_THANKS_RE = re.compile(
    r"^(?:谢谢|谢谢你|谢谢您|多谢|感谢|感谢你|太感谢了|非常感谢|辛苦了|麻烦你了|好的谢谢|谢啦|3q|thanks?|thank\s*you|thx)+$", re.I)
_IDENTITY_REPLY = ("您好~我是产品使用手册智能客服助手。我可以根据各类产品的官方手册，"
                   "帮您解答使用方法、安装设置、功能操作和故障排查等问题。请问有什么可以帮您？")
_CAPABILITY_REPLY = ("您好~我可以根据产品官方使用手册，帮您解答产品的使用方法、功能设置、安装步骤、"
                     "故障排查等问题，也能看您上传的产品图片来定位具体型号和对应章节。请把您遇到的问题告诉我吧~")
_GREETING_REPLY = "您好~很高兴为您服务！请问您在使用哪款产品、遇到了什么问题？我来帮您解答~"
_THANKS_REPLY = "不客气~能帮到您就好！还有其他产品使用方面的问题，随时找我哦~"


class CSEngine:
    """多模态客服 RAG 引擎：构造时加载全部资源，`answer()` 单题端到端推理。"""

    def __init__(self, verbose: bool = True):
        self._log = print if verbose else (lambda *a, **k: None)
        t0 = time.time()
        self._log("[engine] 开始加载...")

        # 0) 强制 GPU：在线服务要求 CUDA GPU（CPU 上 reranker ~11s 会坐穿 API 超时）。
        #    若误在 CPU 版 torch 环境启动，这里立刻报错，避免静默回退 CPU 后慢到超时。
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "未检测到可用 CUDA GPU。请在装有 GPU 版 PyTorch 的环境运行"
                f"（如 conda activate agent）。当前 torch={torch.__version__}"
            )
        self._log(f"[engine] GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")

        # 1) 产品关键词词典（step5 分类用）——由手册元数据自动构建
        manuals = json.load(open(PARSED_MANUALS_FILE, encoding="utf-8")) \
            if PARSED_MANUALS_FILE.exists() else []
        self.dictionary = s5.build_product_dictionary(manuals)
        self._log(f"[engine] 产品词典: {len(self.dictionary)} 关键词")

        # 2) 全量 chunks 按 manual_id 分组（step7 树状路由构造章节树用）
        self.chunks_by_manual = {}
        for c in json.load(open(CHUNKS_FILE, encoding="utf-8")):
            mid = c.get("metadata", {}).get("manual_id", "")
            if mid:
                self.chunks_by_manual.setdefault(mid, []).append(c)
        self._log(f"[engine] 章节树: 覆盖 {len(self.chunks_by_manual)} 本手册")

        # 3) zh/en 索引（FAISS dense + BM25 + BGE-M3 sparse + chunk 元数据）
        self.indices = {}
        for lang, d in (("zh", KB_ZH_DIR), ("en", KB_EN_DIR)):
            if (d / "faiss.index").exists():
                self.indices[lang] = s6.RetrievalIndex(d, lang)
                self._log(f"[engine] {lang} 索引: {len(self.indices[lang].chunks)} chunks")

        # 4) 领域微调 Reranker（精排）
        reranker_path = str(PROJECT_ROOT / "models" / "reranker-finetuned")
        self.reranker = s6.Reranker(reranker_path)

        # 5) BGE-M3（query 编码：dense + sparse）
        from FlagEmbedding import BGEM3FlagModel
        self.bge = BGEM3FlagModel(BGE_M3_MODEL_NAME, use_fp16=True, devices="cuda:0")

        # 6) 生成模型：默认全用 qwen-plus。
        #    对照实验（同一检索、只换模型）显示：qwen-turbo 在"窄问法"下会漏答——如
        #    "指示灯闪烁代表什么"只答 1 种状态(drill0_04)，而 qwen-plus 稳定给全 3 种
        #    (drill0_04/05/06)、9.4s < 20s；qwen3.7-max 质量最好但 40s 超时不可在线用。
        #    答案完整度直接影响系统设计评分，故 A/B/D 由 turbo 改回 qwen-plus（速度让位质量）。
        #    若个别复杂题逼近 20s 文本超时，可用 env KAFU_GEN_MODEL=qwen-turbo 回退。
        #    离线排行榜仍用 qwen3.7-max（见 settings.py），与在线解耦。
        self.gen_model_main = os.getenv("KAFU_GEN_MODEL", "qwen-plus")     # A/B/D
        self.gen_model_c    = os.getenv("KAFU_GEN_MODEL_C", "qwen-plus")   # C（提示词修好后 qwen-plus 已够好且 ~6s；qwen3.7-plus 质量更高但 ~22s 超 20s 上限）
        self._log(f"[engine] 生成模型: A/B/D={self.gen_model_main} | C={self.gen_model_c}")

        # 7) 视觉模型（VLM，P0.5）：理解用户上传的图片。默认 qwen3-vl-plus
        #    （探针实测 ~3.2s，准确读出型号/指示灯状态；旧 qwen-vl-plus 即将下架，已弃用）。
        #    复用同一 DashScope 兼容 key/base_url。env KAFU_VLM_MODEL 可覆盖。
        from openai import OpenAI
        self.vlm_model = os.getenv("KAFU_VLM_MODEL", "qwen3-vl-plus")
        self._oai = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        self._log(f"[engine] 视觉模型(VLM): {self.vlm_model}")

        # 8) 视觉"图到图"检索（多模态增强）：DINOv2 图嵌入 + dHash，把上传图直接和 2608 张
        #    手册图比对，定位到正确产品/章节——解决 VLM 文字描述无法区分相似产品（如两台相机）。
        #    索引由 scripts/step8_build_image_index.py 预建（knowledge_base/image_index.pkl）。
        self.visual = None
        img_idx = PROJECT_ROOT / "knowledge_base" / "image_index.pkl"
        if img_idx.exists():
            import pickle
            from transformers import AutoModel, AutoImageProcessor
            self._dino_name = "facebook/dinov2-base"
            self._dino_proc = AutoImageProcessor.from_pretrained(self._dino_name)
            self._dino = AutoModel.from_pretrained(self._dino_name).to("cuda:0").eval()
            d = pickle.load(open(img_idx, "rb"))
            self.visual = {"ids": d["image_ids"], "emb": d["emb"],
                           "dhash": d["dhash"], "id2meta": d["id2meta"]}
            self._log(f"[engine] 视觉图索引: {len(self.visual['ids'])} 张 ({self._dino_name})")
        else:
            self._log("[engine] 视觉图索引缺失，多模态退化为纯 VLM 描述（建议跑 step8）")

        self._log(f"[engine] 加载完成，耗时 {time.time() - t0:.1f}s")

    # ── 内部：把一条 query 编码为检索所需的向量 ──
    def _encode(self, text: str):
        """返回 (dense[1,1024]（已 L2 归一化）, sparse 词权重 dict)，对齐 step6 批量编码。"""
        import faiss
        out = self.bge.encode(
            [s6.clean_for_retrieval(text)],
            return_dense=True, return_sparse=True, return_colbert_vecs=False,
        )
        dense = np.array(out["dense_vecs"]).astype("float32")
        faiss.normalize_L2(dense)
        return dense[0:1], out["lexical_weights"][0]

    # ── 内部：多轮指代消解（P0.6 对话记忆）──
    def _resolve_coreference(self, question: str, history: list) -> str:
        """
        结合最近几轮历史，把含指代/省略的追问改写成「自包含、可独立检索」的完整问题；
        若本就完整则原样返回。用轻量模型(turbo)，任何异常 fail-open 回退原问题。

        history: [{"q": 用户问, "a": 客服答}, ...]，时间正序（最早在前）。
        """
        if not history:
            return question
        try:
            lang = s5.detect_language(question)
            hist_lines = []
            for h in history[-3:]:  # 只看最近 3 轮，防上下文膨胀
                q = (h.get("q") or "").strip()
                a = (h.get("a") or "").strip().replace("\n", " ")
                hist_lines.append(f"用户：{q}\n客服：{a[:200]}")
            hist_text = "\n".join(hist_lines)
            if lang == "zh":
                prompt = (
                    "你是客服多轮对话的问题改写器。下面是历史对话和用户的最新一句话。\n"
                    "若最新一句存在指代（它/这个/那款/刚才说的…）或省略、依赖上文，"
                    "请结合历史改写成一句自包含、可独立检索的完整问题；"
                    "若它本身已完整、不依赖上文，则原样输出。只输出最终问题，不要解释。\n\n"
                    f"历史对话：\n{hist_text}\n\n用户最新一句：{question}\n改写后的完整问题：")
            else:
                prompt = (
                    "You rewrite follow-up questions in a multi-turn customer-service chat. "
                    "Given the history and the user's latest message: if the latest message "
                    "uses references (it/this/that one/the one you mentioned) or omissions that "
                    "depend on context, rewrite it into a self-contained, independently "
                    "searchable question; if it is already self-contained, output it unchanged. "
                    "Output only the final question, no explanation.\n\n"
                    f"History:\n{hist_text}\n\nLatest message: {question}\nRewritten question:")
            r = self._oai.chat.completions.create(
                model=self.gen_model_main,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200, temperature=0.0,
            )
            rewritten = (r.choices[0].message.content or "").strip()
            # 防御：空或异常膨胀 → 回退原问题，避免改写器引入噪声
            if rewritten and len(rewritten) <= len(question) + 200:
                if rewritten != question:
                    self._log(f"[engine] 指代消解: {question!r} → {rewritten!r}")
                return rewritten
            return question
        except Exception as e:
            self._log(f"[engine] 指代消解失败（用原问题）: {type(e).__name__}: {e}")
            return question

    # ── 内部：用 VLM 把用户上传的图片读成文字（P0.5 多模态输入理解）──
    def understand_images(self, question: str, images: list, lang: str = "zh") -> str:
        """
        调用 Qwen-VL 理解用户上传的图片，返回与问题相关的图片内容文字描述，
        供下游融合进检索 query 与生成上下文（赛题能力①：识别"顾客的问题和图片"）。

        约定：
          - images 为 data:image/...;base64,... 列表（数量/大小已由 API 层校验，≤3 张）；
          - 只陈述图中可见事实，不臆测、不给方案——避免把幻觉引入检索/生成；
          - **fail-open**：任何异常都返回 ""，链路自动退化为纯文本问答，不因图片拖垮服务。
        """
        if not images:
            return ""
        try:
            if lang == "zh":
                instr = ("你是客服系统的视觉理解模块。请观察用户上传的图片，结合用户问题，"
                         "用中文简要描述图中与问题相关的关键信息（设备型号/铭牌、指示灯或报错"
                         "状态、订单或物流信息、部件外观等）。图中若出现英文按键名、标签或说明，"
                         "请翻译成中文，并在括号内保留英文原名（例：风速键（FAN SPEED）、"
                         "模式键（MODE）），方便用户在实物上对照。只陈述图中可见事实，"
                         "不要臆测、不要给解决方案。")
            else:
                instr = ("You are the visual-understanding module of a customer-service system. "
                         "Look at the user's uploaded image(s) and, given the user's question, "
                         "briefly describe the key facts visible (device model/labels, indicator "
                         "or error states, order/logistics info, part appearance). State only what "
                         "is visible; do not speculate or propose solutions.")
            content = [{"type": "text", "text": f"{instr}\n\n用户问题：{question}"}]
            for img in images[:3]:
                content.append({"type": "image_url", "image_url": {"url": img}})
            r = self._oai.chat.completions.create(
                model=self.vlm_model,
                messages=[{"role": "user", "content": content}],
                max_tokens=300, temperature=0.0,
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            self._log(f"[engine] VLM 图片理解失败（降级为纯文本）: {type(e).__name__}: {e}")
            return ""

    # ── 内部：视觉"图到图"检索（多模态产品/章节定位）──
    @staticmethod
    def _dhash_pil(pil, hs: int = 8):
        """差值哈希（与建索引一致）：(hs+1)x hs 灰度逐行相邻比较 → 64bit uint64。"""
        g = pil.convert("L").resize((hs + 1, hs))
        a = np.asarray(g, dtype=np.int16)
        diff = (a[:, 1:] > a[:, :-1]).flatten()
        bits = 0
        for b in diff:
            bits = (bits << 1) | int(b)
        return np.uint64(bits)

    def _embed_image(self, pil):
        """DINOv2 CLS 向量（L2 归一化），与图索引对齐。"""
        import torch
        x = self._dino_proc(images=pil, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            o = self._dino(**x)
        v = torch.nn.functional.normalize(o.last_hidden_state[:, 0], dim=-1)
        return v[0].cpu().numpy().astype("float32")

    def _visual_locate(self, images: list):
        """
        图到图检索：上传图 vs 2608 张手册图，返回最匹配手册图所属
        {manual_id, lang, image_id, chunk_id, score, exact} 或 None（不够自信时）。
          - dHash 近似精确命中(Hamming≤6) → 高置信（裁判直接传手册原图的常见场景）；
          - 否则用 DINOv2 余弦，Top-1≥阈值(0.45)才采信，避免误锚。
        """
        if not self.visual or not images:
            return None
        import io, base64, re as _re
        from PIL import Image
        best = None
        for img in images[:3]:
            try:
                b64 = img.split(",", 1)[1] if "," in img else img
                raw = base64.b64decode(_re.sub(r"\s+", "", b64))
                pil = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception:
                continue
            # dHash 汉明距离（逐元素 popcount；2608 张，~1ms）
            xor = np.bitwise_xor(self.visual["dhash"], self._dhash_pil(pil))
            ham = np.fromiter((bin(int(v)).count("1") for v in xor), dtype=np.int32, count=len(xor))
            hi = int(ham.argmin()); hmin = int(ham[hi])
            # DINOv2 余弦（emb 已归一化 → 点积即余弦）
            v = self._embed_image(pil)
            sims = self.visual["emb"] @ v
            ci = int(sims.argmax()); cmax = float(sims[ci])
            if hmin <= 6:
                iid, score, exact = self.visual["ids"][hi], 1.0, True
            else:
                iid, score, exact = self.visual["ids"][ci], cmax, False
            meta = self.visual["id2meta"].get(iid)
            if not meta:
                continue  # 孤图（无章节归属）
            cand = {"manual_id": meta["manual_id"], "lang": meta["lang"],
                    "image_id": iid, "chunk_id": meta.get("chunk_id", ""),
                    "score": score, "exact": exact}
            if best is None or score > best["score"]:
                best = cand
        if best is None:
            return None
        return best if (best["exact"] or best["score"] >= 0.45) else None

    def _inject_visual_chunk(self, retrieval: dict, visual: dict) -> dict:
        """把视觉匹配到的手册图所属 chunk（图所在章节原文）注入检索结果置顶。
        这样"上传某张图问它"时，作答直接基于该图绑定的章节，而非产品内别处误检的章节；
        是否真正用它由 step7 的 Grader 按问题相关性决定（问别的就只当补充资料）。"""
        cid = (visual or {}).get("chunk_id")
        if not cid or not retrieval:
            return retrieval
        chunks = [c for c in retrieval.get("retrieved_chunks", []) if c.get("chunk_id") != cid]
        chunk = next((c for c in self.chunks_by_manual.get(visual["manual_id"], [])
                      if c.get("metadata", {}).get("chunk_id") == cid), None)
        if chunk is None:
            return retrieval
        md = chunk.get("metadata", {})
        entry = {"rank": 1, "reranker_score": 99.0,
                 "chunk_id": md.get("chunk_id", ""), "manual_id": md.get("manual_id", ""),
                 "product_name": md.get("product_name", ""), "breadcrumb": md.get("breadcrumb", ""),
                 "heading": md.get("heading", ""), "content_raw": chunk.get("content_raw", ""),
                 "pic_ids": md.get("pic_ids", [])}
        new = [entry] + chunks
        for i, c in enumerate(new):
            c["rank"] = i + 1
        retrieval["retrieved_chunks"] = new
        return retrieval

    def _ensure_inline_pics(self, retrieval: dict) -> dict:
        """补内联 <PIC>：极少数 chunk（约 19/1268）的 content_raw 缺了内联 <PIC>（清洗时被剥，
        图只剩在 pic_ids 里），模型抄不到 <PIC> → 答案丢图（如 id160 两个开关的图）。给这些
        chunk 在正文末补上 <PIC:id>，模型即可像其它 chunk 一样输出、后处理对齐填图。"""
        for c in (retrieval or {}).get("retrieved_chunks", []):
            cr = c.get("content_raw", "") or ""
            pids = c.get("pic_ids", []) or []
            if pids and "<PIC" not in cr:
                pic_str = "".join(f"<PIC:{p}>" for p in pids)
                # 插在标题（首行）后——贴着小节名，模型重写时更易保留（对齐原文 ###X<PIC>）
                parts = cr.split("\n", 1)
                head = parts[0].rstrip()
                rest = parts[1] if len(parts) > 1 else ""
                c["content_raw"] = head + pic_str + ("\n" + rest if rest else "")
        return retrieval

    # ── 内部：多对象题"点名式"覆盖提示（防 LLM 合并/漏答并列同类小节，如 id160）──
    def _named_sections(self, question: str, retrieval: dict, lang: str) -> list:
        """挑出"与问题相关、且并列"的小节标题。相关性判定：中文用"标题后缀(2-4字)∈问题"
        （标题'发动机开关'后缀'开关'∈问题）；英文用标题词与问题词重叠。"""
        named = []
        for c in (retrieval or {}).get("retrieved_chunks", [])[:8]:
            h = (c.get("heading") or "").strip()
            if not h:
                continue
            if lang == "zh":
                hit = any(len(h) >= L and h[-L:] in question for L in (4, 3, 2))
            else:
                hw = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", h)}
                qw = {w.lower() for w in re.findall(r"[A-Za-z]{3,}", question)}
                hit = bool(hw & qw)
            if hit and h not in named:
                named.append(h)
        return named[:5]

    @staticmethod
    def _multiobject_hint(named: list, lang: str) -> str:
        """多对象题"点名式"覆盖提示。"""
        if lang == "zh":
            if len(named) >= 2:
                return ("\n（资料中并列的相关小节有：" + "、".join(named) +
                        "。请【严格照原文】分别完整列出每一个小节，原样保留其编号（①②、I/O 等）、"
                        "术语和 <PIC> 图片标记，不要改写、不要合并、不要遗漏。）")
            return ("\n（注意：若资料含多个不同的对象/开关/部件/模式，请逐一分别介绍每一个，"
                    "不要合并、不要只讲其中之一。）")
        if len(named) >= 2:
            return ("\n(Parallel relevant sections: " + ", ".join(named) +
                    ". Describe each separately and completely; do not merge or omit any.)")
        return ("\n(Note: if the materials cover multiple distinct objects/parts/modes, "
                "describe each separately; do not merge or answer only one.)")

    def _backfill_named_pics(self, answer: str, retrieval: dict, named: list) -> str:
        """确定性兜底补图：命名小节被答案覆盖(标题出现在答案里)却漏了其图时，按序在末尾补
        <PIC>+图片ID。应对"个别 chunk 内联<PIC>缺失 + 模型重写丢图"导致的图文不全。"""
        if not answer or not named:
            return answer
        chunks = (retrieval or {}).get("retrieved_chunks", [])
        m = re.search(r'\[([^\[\]]*)\]\s*$', answer.strip())
        existing = re.findall(r'"([^"]+)"', m.group(1)) if m else []
        add = []
        for h in named:
            if h not in answer:
                continue
            for c in chunks:
                if (c.get("heading") or "").strip() == h:
                    for p in (c.get("pic_ids") or []):
                        if p not in existing and p not in add:
                            add.append(p)
        if not add:
            return answer
        body = (answer[:m.start()].rstrip() if m else answer.rstrip()) + "<PIC>" * len(add)
        return body + "\n[" + ", ".join('"%s"' % i for i in existing + add) + "]"

    @staticmethod
    def _smalltalk_reply(q: str):
        """寒暄/身份/能力/致谢等社交话术 → 返回确定性干净话术；否则 None（走正常 RAG 管线）。
        身份/能力按意图匹配；问候/致谢要求整条基本就是该社交词，避免误伤真实问题。"""
        if not q:
            return None
        s = re.sub(r"[\s,，。.!！?？~、:：;；'\"]+", "", q.strip())
        if not s:
            return None
        if _IDENTITY_RE.search(s):
            return _IDENTITY_REPLY
        if _CAPABILITY_RE.search(s):
            return _CAPABILITY_REPLY
        if len(s) <= 12:
            if _GREETING_RE.match(s):
                return _GREETING_REPLY
            if _THANKS_RE.match(s):
                return _THANKS_REPLY
        return None

    # ── 对外：单题端到端推理 ──
    @staticmethod
    def _strip_pics(ret: str) -> str:
        """多模态输入场景：去掉答案中的 <PIC> 占位与末尾图片 ID 列表，只保留正文。
        （用户上传图片提问时不回显匹配到的手册配图；文本产品咨询不走此处。）"""
        import re
        if not ret:
            return ret
        ret = re.sub(r'<PIC[^>]*>', '', ret)
        ret = re.sub(r'\s*\[\s*"[^\]]*"\s*\]\s*$', '', ret)
        ret = re.sub(r'\n{3,}', '\n\n', ret).strip()
        return ret

    def answer(self, question: str, qid: str = "live", images: list = None,
               history: list = None) -> dict:
        """
        单题：（指代消解）→（VLM 图片理解）→ 分类 →（检索）→ 生成。返回与
        step7.generate_single_answer 同形的 dict，其中 ret 即赛题要求的最终答案字符串
        （正文 + <PIC> + 末尾图片 ID 列表）。

        images  可选 base64 图片列表；提供时先用 VLM 读成文字融合进问题（P0.5）。
        history 可选多轮历史 [{"q":..,"a":..}]；提供时先做指代消解再走 RAG（P0.6）。
        """
        images = images or []
        history = history or []

        # 0) 寒暄/身份/能力/致谢话术：无图片时短路成确定性干净回复（避免被误当手册题乱配产品）。
        if not images:
            st = self._smalltalk_reply(question)
            if st:
                self._log(f"[engine] 社交话术短路: {question!r}")
                return {"ret": st, "id": qid, "category": "C",
                        "retrieved_chunks": [], "matched_manuals": []}

        # 0a) 多轮指代消解（P0.6）：有历史时把追问改写成自包含问题。
        resolved_q = self._resolve_coreference(question, history) if history else question

        # 0b) 视觉图检索（多模态增强）：图到图定位产品/章节——比 VLM 文字描述更能区分相似产品。
        visual = self._visual_locate(images) if images else None

        # 0c) 多模态输入（P0.5）：VLM 把图读成文字拼进问题（读型号/状态，精到具体章节）。
        rag_question = resolved_q
        if images:
            vlm_lang = s5.detect_language(resolved_q)
            img_desc = self.understand_images(resolved_q, images, vlm_lang)
            if img_desc:
                tag = "用户上传图片显示" if vlm_lang == "zh" else "User-uploaded image shows"
                rag_question = f"{resolved_q}\n[{tag}：{img_desc}]"
                self._log(f"[engine] VLM 图片理解: {img_desc[:60]}…")

        # 1) 分类：语言 + 类别(A/B/C/D) + 匹配到的产品手册（基于融合后的问题）
        classified = s5.classify_question(rag_question, self.dictionary)
        classified["id"] = qid
        classified["question"] = rag_question

        # 1b) 视觉锚定：图到图匹配可信时，用它【覆盖】产品+语言（视觉认产品比文本分类更准），
        #     从而把检索范围正确限定到该产品手册（如 EOS 单反，而非被错配到即时相机）。
        if visual:
            pname = ""
            cb = self.chunks_by_manual.get(visual["manual_id"])
            if cb:
                pname = cb[0].get("metadata", {}).get("product_name", "")
            classified["language"] = visual["lang"]
            classified["category"] = "A"
            classified["matched_manuals"] = [{"manual_id": visual["manual_id"], "product_name": pname}]
            _tag = "精确命中" if visual["exact"] else f"sim={visual['score']:.2f}"
            self._log(f"[engine] 视觉锚定: {visual['manual_id']}({pname}) {_tag} via {visual['image_id']}")

        lang = classified.get("language", "zh")
        category = classified.get("category", "A")

        # 2) 检索：C 类（纯通用客服）或无对应语言索引 → 跳过，直接生成
        if category == "C" or lang not in self.indices:
            retrieval = {
                "id": qid, "category": category, "retrieved_chunks": [],
                "matched_manuals": classified.get("matched_manuals", []),
            }
        else:
            dense, sparse = self._encode(rag_question)
            retrieval = s6.retrieve_single(
                query_variants=[rag_question], classified=classified,
                index=self.indices[lang],
                query_dense_vecs=[dense], query_sparses=[sparse],
                reranker=self.reranker,
            )
            # 视觉命中：注入"图所在章节"的 chunk 置顶，确保按该章节作答（用户的核心诉求）
            if visual:
                retrieval = self._inject_visual_chunk(retrieval, visual)
            # 补回少数 chunk 缺失的内联 <PIC>，避免答案丢图（如 id160 两个开关的图）
            retrieval = self._ensure_inline_pics(retrieval)

        # 3) 生成：按类别选模型 + Grader 重排 + <PIC>/图片 ID 装配。
        #    多对象题（"两种开关""哪些…"）给问题补一句"逐一覆盖"提示，防 LLM 把并列对象
        #    合并或只答其一（如 id160：两种开关被误读成一个开关的 ON/STOP）。仅作用于生成，
        #    不进检索、不动 step7，故不影响离线榜单。
        gen_question = rag_question
        named = []
        if (category != "C" and _MULTIOBJ_RE.search(question or "")
                and not _SUBSET_RE.search(question or "")):
            qlang = s5.detect_language(question)
            named = self._named_sections(question, retrieval, qlang)
            gen_question = rag_question + self._multiobject_hint(named, qlang)
        gen_model = self.gen_model_c if category == "C" else self.gen_model_main
        result = s7.generate_single_answer(
            gen_question, retrieval, classified,
            api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL, model=gen_model,
            chunks_by_manual=self.chunks_by_manual,
        )
        # 多对象题兜底补图：命名小节被覆盖却漏图 → 按序补 <PIC>+图片ID（保图文互补）
        if named and isinstance(result, dict):
            result["ret"] = self._backfill_named_pics(result.get("ret", ""), retrieval, named)
        # 多模态输入（用户上传图片）：答案只返回文字，不回显匹配到的手册配图；
        # 文本产品咨询（images 为空）不触发此分支，仍正常返回 <PIC>+图片ID。
        if images and isinstance(result, dict):
            result["ret"] = self._strip_pics(result.get("ret", ""))
        return result
