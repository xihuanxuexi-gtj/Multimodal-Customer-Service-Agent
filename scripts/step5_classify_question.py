"""
Step 5: 问题分类与产品匹配

三层分类：
  1. 语言检测（zh / en）
  2. 产品匹配（关键词词典 → LLM 兜底）
  3. 类型判定：
     - A: 精确匹配 1 个产品 → 单产品检索
     - B: 歧义匹配多个产品 → 多产品检索，Reranker 选最优
     - C: 纯通用客服（无产品） → LLM 直接生成模板回答
     - D: 隐含产品（有意图但没说名字） → 全量检索该语言索引

输出文件：
  data/processed/classified_questions.json

设计原则：
  - A 榜 400 题用于调试，不可过拟合（B 榜是另外 400 题）
  - 关键词词典做主力（覆盖 85%+），LLM 做兜底（处理边界 case）
  - 歧义场景不询问用户（CSV 离线提交，无交互）
"""

import re
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    QUESTION_FILE, CLASSIFIED_FILE, PARSED_MANUALS_FILE, PROCESSED_DIR,
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
)


# ═══════════════════════════════════════════════════════════
# 1. 语言检测
# ═══════════════════════════════════════════════════════════

def detect_language(text: str) -> str:
    """通过中文字符占比检测语言。"""
    if not text:
        return "en"
    chinese = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    return "zh" if chinese / max(len(text), 1) > 0.05 else "en"


# ═══════════════════════════════════════════════════════════
# 2. 产品关键词词典
# ═══════════════════════════════════════════════════════════

# 英文停用词（不作为产品关键词）
_STOP_WORDS = {
    'the', 'a', 'an', 'and', 'or', 'for', 'to', 'in', 'on', 'of', 'with',
    'use', 'care', 'your', 'how', 'can', 'you', 'get', 'set', 'new',
    'over', 'all', 'its', 'not', 'but', 'from', 'this', 'that',
    'are', 'was', 'has', 'been', 'will', 'may',
    'range',  # "over-the-range" 中的 range 不是产品名
    'series', 'model', 'type', 'size', 'duo', 'pot',
    'color', 'active', 'noise', 'canceling', 'truly', 'turn',
    'zero',  # "zero turn riding lawn mower" 中的 zero
    'riding',  # 同上
}


def build_product_dictionary(manuals: list) -> dict:
    """
    构建产品关键词词典。

    返回格式：
    {
      "keyword": {
        "manual_ids": ["Manual28"],
        "product_name": "烤箱",
        "word_boundary": True,  # 是否需要完整单词匹配
        "priority": 10,         # 优先级（越高越优先，用于消歧）
      }
    }

    词典来源：
      1. 手册文件名提取的产品名（最权威）
      2. 手册标题中的品牌型号
      3. 手动维护的别名/同义词表
    """
    dictionary = {}
    manual_lang_by_id = {}

    # ── 从手册元数据自动生成 ──
    for m in manuals:
        mid = m["manual_id"]
        pname = m["product_name"]
        detail = m.get("product_detail", "")
        lang = m["language"]
        manual_lang_by_id[mid] = lang

        # 产品名本身。英文产品名使用词边界，避免 Phone 命中 earphones 这类子串碰撞；
        # 中文产品名仍使用子串匹配，适配自然问法。
        product_word_boundary = (lang == "en")
        _add_keyword(dictionary, pname, mid, pname,
                     word_boundary=product_word_boundary, priority=10,
                     language=lang)

        # product_detail 中的品牌型号
        if detail and detail != pname:
            _add_keyword(dictionary, detail.lower(), mid, pname,
                         word_boundary=product_word_boundary, priority=8,
                         language=lang)

        # 产品名中的每个有意义的词
        words = re.split(r'[\s_\-/]+', pname)
        for w in words:
            # 中文2字符就有意义（如"空调"、"冰箱"），英文至少3字符
            min_len = 2 if any('\u4e00' <= c <= '\u9fff' for c in w) else 3
            if len(w) >= min_len and w.lower() not in _STOP_WORDS:
                _add_keyword(dictionary, w.lower(), mid, pname,
                             word_boundary=True, priority=5, language=lang)

    # ── 手动补充别名和同义词 ──
    _add_manual_aliases(dictionary, manual_lang_by_id)

    return dictionary


def _add_keyword(d: dict, keyword: str, manual_id: str, product_name: str,
                 word_boundary: bool = True, priority: int = 5,
                 language: str = None):
    """
    向词典添加一个关键词映射。

    每个关键词可以指向多个 manual_id，每个 manual_id 有独立的
    product_name 和 priority。
    """
    key = keyword.lower().strip()
    if not key or len(key) < 2:
        return

    if key not in d:
        d[key] = {
            "manual_entries": {},   # manual_id → {product_name, priority}
            "word_boundary": word_boundary,
        }

    if manual_id not in d[key]["manual_entries"]:
        d[key]["manual_entries"][manual_id] = {
            "product_name": product_name,
            "priority": priority,
            "language": language,
        }
    else:
        # 同一 manual_id 的同一关键词，取最高优先级
        d[key]["manual_entries"][manual_id]["priority"] = max(
            d[key]["manual_entries"][manual_id]["priority"], priority
        )
        if language:
            d[key]["manual_entries"][manual_id]["language"] = language


def _infer_alias_language(keyword: str, product_name: str) -> str:
    text = f"{keyword} {product_name}"
    return "zh" if any('\u4e00' <= c <= '\u9fff' for c in text) else "en"


def _add_manual_aliases(d: dict, manual_lang_by_id: dict = None):
    """
    手动维护的别名表。覆盖以下场景：
      - 用户常用的非正式称呼（如"椅子" → 人体工学椅）
      - 消歧关键词（如"pressure cooker" → Instant Pot 而非 Philips）
      - 场景关键词（如"on board" → boat）
      - 子串碰撞修复（如"earphones"不应匹配到 phone）
    """
    aliases = [
        # ── 中文别名 ──
        # (关键词, manual_id, product_name, word_boundary, priority)
        ("椅子", "Manual02", "人体工学椅子", False, 6),
        ("人体工学椅", "Manual02", "人体工学椅子", False, 10),
        ("净化器", "Manual03", "空气净化器", False, 6),
        ("健身车", "Manual14", "健身单车", False, 8),
        ("追踪器", "Manual16", "健身追踪器", False, 6),
        ("摩托车", "Manual26", "儿童电动摩托车", False, 5),
        ("功能键盘", "Manual21", "多功能键盘", False, 10),
        ("即时相机", "Manual29", "混合即时相机", False, 8),
        ("相纸", "Manual29", "混合即时相机", False, 7),
        ("蓝牙鼠标", "Manual27", "蓝牙激光鼠标", False, 8),
        ("蒸汽拖把", "Manual05", "蒸汽清洁机", False, 8),
        ("起子", "Manual11", "电钻", False, 6),
        ("冲击钻", "Manual11", "电钻", False, 6),
        ("热泵", "Manual36", "可编程温控器", False, 8),
        ("温控器", "Manual36", "可编程温控器", False, 9),
        ("VR头显", "Manual38", "VR头显", False, 10),
        ("VR", "Manual38", "VR头显", False, 8),
        ("游玩区域", "Manual38", "VR头显", False, 6),
        # 删: ("遮光罩", "Manual38", "VR头显", False, 5)
        # 理由: 自标"可能也指相机"已暴露是真歧义；标题倒排索引自动发现遮光罩唯一锚点=Manual38。
        ("耳机", "Manual38", "VR头显", False, 8),
        ("耳塞", "Manual38", "VR头显", False, 7),# 中文"耳机"不歧义
        ("划船", "Manual40", "摩托艇", False, 6),
        ("钓鱼", "Manual40", "摩托艇", False, 5),

        # ── 英文别名 ──
        # boat 相关场景词
        ("sailing", "Manual09", "boat", True, 7),
        ("anchor", "Manual09", "boat", True, 6),
        ("on board", "Manual09", "boat", False, 6),
        ("ship", "Manual09", "boat", True, 6),
        ("vessel", "Manual09", "boat", True, 6),
        ("hull", "Manual09", "boat", True, 6),

        # waverunner / jetski
        ("jetski", "Manual20", "waverunner", True, 10),
        ("jet ski", "Manual20", "waverunner", False, 10),
        ("waverunner", "Manual20", "waverunner", True, 10),

        # phone（完整单词匹配，避免 earphone 碰撞）
        ("phone", "Manual22", "philips xl490 xl495 phone", True, 7),
        ("landline", "Manual22", "philips xl490 xl495 phone", True, 9),
        ("handset", "Manual22", "philips xl490 xl495 phone", True, 8),
        ("base station", "Manual22", "philips xl490 xl495 phone", False, 8),

        # earphones（优先级高于 phone 的子串匹配）
        ("earphone", "Manual12", "wireless earphones", True, 10),
        ("earphones", "Manual12", "wireless earphones", True, 10),
        ("headphone", "Manual12", "wireless earphones", True, 9),
        ("headphones", "Manual12", "wireless earphones", True, 9),

        # e-reader
        ("e-reader", "Manual13", "color e-reader", True, 10),
        ("ereader", "Manual13", "color e-reader", True, 10),
        ("eReader", "Manual13", "color e-reader", True, 10),

        # pressure cooker → Instant Pot (消歧)
        ("pressure cooker", "Manual30", "instant pot duo crisp air fryer", False, 10),
        ("instant pot", "Manual30", "instant pot duo crisp air fryer", False, 10),
        ("multi-use", "Manual30", "instant pot duo crisp air fryer", True, 9),

        # Philips airfryer (消歧) — v007: 加强
        ("philips airfryer", "Manual08", "philips airfryer", False, 12),
        ("philips air fryer", "Manual08", "philips airfryer", False, 12),
        # 删: airfryer/air fryer 单独出现的默认锁定 → Manual08
        # 理由: 真歧义（Manual30 instant pot duo crisp ALSO air fryer），裸词应当走 B 类
        # 让 Reranker 用完整问题裁决，而非静态默认。带"philips"的别名仍命中。

        # camera 消歧线索
        ("security camera", "Manual33", "security camera", False, 12),
        ("t-rail", "Manual33", "security camera", True, 9),
        ("wall mount", "Manual33", "security camera", False, 8),
        ("surveillance", "Manual33", "security camera", True, 8),
        ("canon", "Manual10", "canon camera", True, 12),
        ("eos", "Manual10", "canon camera", True, 10),
        ("photography", "Manual10", "canon camera", True, 7),
        ("taking photo", "Manual10", "canon camera", False, 8),
        ("taking picture", "Manual10", "canon camera", False, 8),
        ("before taking photo", "Manual10", "canon camera", False, 9),
        ("shutter", "Manual10", "canon camera", True, 8),
        ("lens", "Manual10", "canon camera", True, 7),
        ("eyepiece", "Manual10", "canon camera", True, 9),
        ("image", "Manual10", "canon camera", True, 6),
        ("photo", "Manual10", "canon camera", True, 7),
        ("picture", "Manual10", "canon camera", True, 7),
        ("erase", "Manual10", "canon camera", True, 7),
        ("shooting", "Manual10", "canon camera", True, 7),
        ("autofocus", "Manual10", "canon camera", True, 9),
        ("AF Mode", "Manual10", "canon camera", False, 8),
        ("print photos", "Manual10", "canon camera", False, 9),
        # v007: 扩展camera消歧 — battery/card/date等信号→单反
        ("camera battery", "Manual10", "canon camera", False, 10),
        ("charge the camera", "Manual10", "canon camera", False, 9),
        ("date/time battery", "Manual10", "canon camera", False, 9),
        ("memory card", "Manual10", "canon camera", False, 9),
        ("CF card", "Manual10", "canon camera", False, 10),
        ("P model", "Manual10", "canon camera", False, 8),
        ("off-center", "Manual10", "canon camera", False, 8),
        ("CP direct", "Manual10", "canon camera", False, 9),
        ("delete a single image", "Manual10", "canon camera", False, 8),
        ("erase all images", "Manual10", "canon camera", False, 8),
        ("mount the lens", "Manual10", "canon camera", False, 9),
        ("install the card", "Manual10", "canon camera", False, 9),
        # v007: security camera 额外信号
        ("power the camera", "Manual33", "security camera", False, 8),
        ("camera model", "Manual10", "canon camera", False, 7),
        # 删: 当只说camera时默认单反的 priority-4 锁定
        # 理由: 真歧义（Manual10 canon DSLR vs Manual33 security camera），裸"camera"应当走 B 类
        # 让 Reranker 用完整问题语境裁决。canon/security-camera/shutter/lens/dashboard 等
        # 具体别名仍命中各自手册；新增的标题倒排索引会自动消歧大多数有上下文的情况。
        # v007: 更多canon特征词
        ("household power", "Manual10", "canon camera", False, 9),
        ("fine tune", "Manual10", "canon camera", False, 7),
        ("remove the camera", "Manual10", "canon camera", False, 7),
        ("replace the camera", "Manual10", "canon camera", False, 7),

        # 其他英文产品别名
        ("nespresso", "Manual07", "nespresso coffee machine", True, 10),
        ("coffee maker", "Manual07", "nespresso coffee machine", False, 9),
        ("coffee machine", "Manual07", "nespresso coffee machine", False, 9),
        ("tv", "Manual35", "color television", True, 7),
        ("DVD", "Manual35", "color television", True, 7),
        ("captions", "Manual35", "color television", True, 6),
        ("bluetooth", "Manual12", "wireless earphones", True, 5),
        ("V-Belt", "Manual34", "snowmobile", False, 7),
        ("V-BeltHolder", "Manual34", "snowmobile", False, 10),
        ("electric toothbrush", "Manual37", "toothbrush", False, 10),
        ("sonicare", "Manual37", "toothbrush", True, 10),
        ("brush head", "Manual37", "toothbrush", False, 7),
        ("washer", "Manual39", "washing machine", True, 6),
        ("emission control", "Manual34", "snowmobile", False, 7),
        ("throttle cable", "Manual34", "snowmobile", False, 7),
        ("V-BeltHolder", "Manual34", "snowmobile", False, 10),
    ]

    for item in aliases:
        keyword, mid, pname, wb, pri = item
        lang = (manual_lang_by_id or {}).get(mid) or _infer_alias_language(keyword, pname)
        _add_keyword(d, keyword, mid, pname, word_boundary=wb, priority=pri,
                     language=lang)


# ═══════════════════════════════════════════════════════════
# 2b. 特征消歧表（解决同名产品歧义）
# ═══════════════════════════════════════════════════════════

# 当两个产品共享同一个通用名（camera, air fryer）时，
# 通过产品专属的技术词汇来区分。
# key = frozenset({manual_id_1, manual_id_2})
# value = {manual_id: [专属特征词, ...]}
#
# 设计原则：
#   - 特征词来自各自手册的独有内容，不会出现在对方手册中
#   - B 榜新题只要提到这些技术词就能自动消歧
#   - 如果两边特征词都没命中，保持歧义（双产品检索）

_PRODUCT_FEATURES = {
    # Canon Camera vs Security Camera
    frozenset({"Manual10", "Manual33"}): {
        "Manual10": [  # 佳能相机的摄影专属词汇
            "lens", "photo", "photograph", "photography",
            "shutter", "eyepiece", "shooting", "shoot",
            "image", "picture", "autofocus", "af mode",
            "flash", "exposure", "aperture", "iso",
            "viewfinder", "self-timer", "white balance",
            "metering", "focus", "zoom", "erase",
            "print photo", "card", "memory card",
            "playback", "movie", "video record",
            "date/time", "file number",
        ],
        "Manual33": [  # 安防摄像头的安装/网络专属词汇
            "wall mount", "t-rail", "mounting",
            "poe", "ethernet", "network", "ip address",
            "led indicator", "surveillance", "dashboard",
            "ceiling", "bracket", "screw",
            "motion detection", "night vision",
            "pre-install", "cable",
        ],
    },

    # Instant Pot (multi-use pressure cooker + air fryer) vs Philips Airfryer
    frozenset({"Manual30", "Manual08"}): {
        "Manual30": [  # Instant Pot 独有词汇
            "pressure cooker", "pressure cooking",
            "sealing ring", "steam release", "float valve",
            "condensation collector", "multi-use",
            "natural release", "quick release",
            "anti-block shield", "silicone cap",
            "inner pot", "trivet",
        ],
        "Manual08": [  # Philips Airfryer 独有词汇
            "rapid air", "food separator",
            "philips", "airfryer basket",
            "drawer", "frying",
            "double layer rack",
        ],
    },

    # Canon Camera vs Color Television (当 "TV" 和 "camera" 同时出现)
    frozenset({"Manual10", "Manual35"}): {
        "Manual10": [
            "lens", "photo", "shutter", "eyepiece",
            "shooting", "image", "picture", "autofocus",
            "flash", "exposure", "playback", "camera",
        ],
        "Manual35": [
            "channel", "remote control", "antenna",
            "hdmi", "aspect ratio", "caption",
            "broadcast", "tuner", "volume",
            "screen size", "dvd", "program",
        ],
    },
}


def disambiguate_by_features(query: str, ambiguous_mids: list) -> str | None:
    """
    基于产品专属特征词汇消歧。

    参数:
        query: 用户问题（已小写化）
        ambiguous_mids: 歧义的 manual_id 列表

    返回:
        消歧后的 manual_id，如果无法消歧返回 None

    逻辑:
        1. 查找是否有匹配的产品对特征表
        2. 统计 query 中命中各产品的特征词数量
        3. 如果某产品命中 > 0 且对方命中 = 0 → 消歧
        4. 如果双方都命中 → 取命中数多的（差值 ≥ 2）
        5. 如果双方都未命中 → 无法消歧
    """
    query_lower = query.lower()

    # 对歧义列表中的每对产品尝试消歧
    for i in range(len(ambiguous_mids)):
        for j in range(i + 1, len(ambiguous_mids)):
            pair_key = frozenset({ambiguous_mids[i], ambiguous_mids[j]})
            if pair_key not in _PRODUCT_FEATURES:
                continue

            features = _PRODUCT_FEATURES[pair_key]
            scores = {}

            for mid in [ambiguous_mids[i], ambiguous_mids[j]]:
                if mid in features:
                    count = sum(1 for feat in features[mid] if feat in query_lower)
                    scores[mid] = count
                else:
                    scores[mid] = 0

            mid_a, mid_b = ambiguous_mids[i], ambiguous_mids[j]
            score_a, score_b = scores.get(mid_a, 0), scores.get(mid_b, 0)

            # 消歧条件：一方命中 > 0 且显著领先
            if score_a > 0 and score_b == 0:
                return mid_a
            elif score_b > 0 and score_a == 0:
                return mid_b
            elif score_a > 0 and score_b > 0 and abs(score_a - score_b) >= 2:
                return mid_a if score_a > score_b else mid_b

    return None



# ═══════════════════════════════════════════════════════════
# 3. 产品匹配引擎
# ═══════════════════════════════════════════════════════════

def match_products(query: str, dictionary: dict, lang: str) -> dict:
    """
    从 query 中匹配产品。

    返回:
    {
        "matched_manuals": [{"manual_id": "Manual28", "product_name": "烤箱", "score": 10}],
        "match_type": "single" | "ambiguous" | "none",
    }
    """
    query_lower = query.lower()
    hits = {}  # manual_id → {"product_name": str, "score": int, "keywords": [str]}

    for keyword, info in dictionary.items():
        # 检查关键词是否出现在 query 中
        if info["word_boundary"]:
            # 完整单词匹配（防止 phone 匹配到 earphone）
            pattern = r'(?<![a-zA-Z])' + re.escape(keyword.lower()) + r'(?![a-zA-Z])'
            if not re.search(pattern, query_lower):
                continue
        else:
            # 子串匹配
            if keyword.lower() not in query_lower:
                continue

        # 命中 — 遍历该关键词指向的所有 manual
        for mid, entry in info["manual_entries"].items():
            if entry.get("language") != lang:
                continue
            if mid not in hits:
                hits[mid] = {
                    "product_name": entry["product_name"],
                    "language": entry.get("language"),
                    "score": 0,
                    "keywords": [],
                }
            hits[mid]["score"] = max(hits[mid]["score"], entry["priority"])
            hits[mid]["keywords"].append(keyword)

    if not hits:
        return {"matched_manuals": [], "match_type": "none"}

    # 按 score 排序
    sorted_hits = sorted(hits.items(), key=lambda x: -x[1]["score"])

    # 判断是否歧义
    if len(sorted_hits) == 1:
        mid, info = sorted_hits[0]
        return {
            "matched_manuals": [{"manual_id": mid, "product_name": info["product_name"],
                                  "language": info.get("language"),
                                  "score": info["score"], "keywords": info["keywords"]}],
            "match_type": "single",
        }

    # 多个匹配 — 检查是否能消歧
    top_score = sorted_hits[0][1]["score"]
    second_score = sorted_hits[1][1]["score"]

    if top_score >= second_score + 2:
        # 最高分领先 ≥2 → 视为精确匹配
        mid, info = sorted_hits[0]
        return {
            "matched_manuals": [{"manual_id": mid, "product_name": info["product_name"],
                                  "language": info.get("language"),
                                  "score": info["score"], "keywords": info["keywords"]}],
            "match_type": "single",
        }

    # ── 特征消歧：基于产品专属词汇区分近似产品 ──
    ambiguous_mids = [mid for mid, info in sorted_hits if info["score"] >= top_score - 2]
    disambiguated = disambiguate_by_features(query_lower, ambiguous_mids)
    if disambiguated:
        mid = disambiguated
        info = hits[mid]
        return {
            "matched_manuals": [{"manual_id": mid, "product_name": info["product_name"],
                                  "language": info.get("language"),
                                  "score": info["score"], "keywords": info["keywords"]}],
            "match_type": "single",
        }

    # 仍无法消歧 → 保留所有高分候选
    results = []
    for mid, info in sorted_hits:
        if info["score"] >= top_score - 2:
            results.append({"manual_id": mid, "product_name": info["product_name"],
                            "language": info.get("language"),
                            "score": info["score"], "keywords": info["keywords"]})
    return {
        "matched_manuals": results,
        "match_type": "ambiguous",
    }


# ═══════════════════════════════════════════════════════════
# 4. 通用客服检测
# ═══════════════════════════════════════════════════════════

# 通用客服特征词（中文）
_GENERIC_CS_KEYWORDS_ZH = [
    '退换货', '退货', '退款', '换货', '发票', '投诉', '补发',
    '快递', '物流', '订单', '优惠券', '以旧换新', '智能客服',
    '试用', '上门安装', '上门检修', '配件费', '质保期',
    '包装破损', '签收', '详情页', '临期', '生产日期',
    '翻新机', '假货', '正品', '赔偿', '运费', '二手',
    '付款', '开发票', '抬头', '纸质版说明书', '寄到国外',
    '颜色偏差', '虚假宣传', '保障卡',
    '售后维修', '维修', '售后',     # ← 新增
    '维修费', '服务范围',
    # v021: 扩展新通用客服场景，避免新售后题落入 D 类全库检索
    '客服', '人工客服', '退差价', '价保', '价格保护', '保价',
    '会员', '会员权益', '积分', '赠品', '优惠活动', '促销活动',
    '保修', '保修期', '三包', '质保', '保质期', '质量问题',
    '破损', '损坏', '少发', '漏发', '错发', '发错货', '缺件',
    '补寄', '重新发', '重新寄', '拒收', '取消订单', '改地址',
    '改收货地址', '发货', '收货', '到货', '配送', '运费险',
    '理赔', '赔付', '赔偿', '维权', '退订', '取消购买',
    '支付', '付款失败', '重复扣款', '税号', '发票抬头',
    '电子发票', '专票', '普票', '售后单', '工单',
]

# 通用客服特征词（英文）
_GENERIC_CS_KEYWORDS_EN = [
    'return policy', 'refund', 'shipping', 'delivery',
    'invoice', 'complaint', 'warranty claim',
    # v021: broader customer-service vocabulary
    'return', 'returns', 'exchange', 'replacement', 'repair',
    'warranty', 'guarantee', 'customer service', 'support',
    'order', 'cancel order', 'cancellation', 'tracking',
    'package', 'parcel', 'shipment', 'shipping cost',
    'return label', 'damaged', 'broken', 'defective',
    'missing item', 'missing part', 'wrong item', 'wrong color',
    'wrong size', 'coupon', 'discount', 'price match',
    'price protection', 'membership', 'member benefits', 'loyalty points',
    'gift item', 'promotion', 'receipt', 'tax invoice', 'vat invoice',
    'proof of purchase', 'international shipping', 'late delivery',
    'not delivered', 'lost package', 'lost parcel',
]

_GENERIC_PRODUCT_TERMS_ZH = ['商品', '家电', '产品', '物品', '货品', '包裹']
_GENERIC_PRODUCT_TERMS_EN = ['product', 'item', 'goods', 'package', 'parcel', 'order']

# These are normally manual/product-operation intents. If a question only says
# "product/item" plus one of these actions, keep it as D for retrieval instead
# of sending it to generic customer service.
_MANUAL_INTENT_KEYWORDS_ZH = [
    '如何使用', '怎么使用', '如何操作', '怎么操作', '如何安装', '怎么安装',
    '如何设置', '怎么设置', '如何清洁', '怎么清洁', '如何清洗', '怎么清洗',
    '如何打开', '怎么打开', '如何关闭', '怎么关闭', '如何启动', '怎么启动',
    '如何充电', '怎么充电', '如何更换', '怎么更换', '如何组装', '怎么组装',
]

_MANUAL_INTENT_KEYWORDS_EN = [
    'how to use', 'how do i use', 'how can i use',
    'how to operate', 'how do i operate',
    'how to install', 'how do i install',
    'how to set up', 'how do i set up', 'setup',
    'how to clean', 'how do i clean',
    'how to turn on', 'how do i turn on',
    'how to turn off', 'how do i turn off',
    'how to charge', 'how do i charge',
    'how to replace', 'how do i replace',
    'how to assemble', 'how do i assemble',
    'troubleshooting steps',
]

_GENERIC_CS_PATTERNS_ZH = [
    r'(?:能|可以|支持).{0,8}(?:退|换|退货|换货|退款)',
    r'(?:多久|多长时间).{0,8}(?:到账|到货|发货|退款|处理|维修)',
    r'(?:运费|邮费).{0,8}(?:谁|哪边|怎么|如何|承担|支付|算)',
    r'(?:发票|抬头|税号).{0,8}(?:开|改|重开|修改|填写)',
    r'(?:客服|售后).{0,8}(?:没人|不回|联系不上|处理|解决)',
    r'(?:收到|到货|签收).{0,12}(?:破损|损坏|少发|漏发|错发|二手|假货)',
    r'(?:人为|进水|摔坏|弄坏).{0,12}(?:维修|保修|售后|费用|收费)',
]

_GENERIC_CS_PATTERNS_EN = [
    r'\b(can|could|may)\s+i\s+(return|exchange|refund|cancel)\b',
    r'\b(how long|when)\b.{0,40}\b(refund|delivery|ship|shipping|repair|replacement)\b',
    r'\b(who|how)\b.{0,40}\b(pay|cover|charge).{0,20}\b(shipping|postage|repair)\b',
    r'\b(invoice|receipt|tax|vat)\b.{0,40}\b(issue|change|modify|correct|reissue)\b',
    r'\b(customer service|support|after-sales)\b.{0,40}\b(no reply|not responding|contact|help)\b',
    r'\b(received|arrived|delivered)\b.{0,40}\b(damaged|broken|missing|wrong|defective)\b',
]

# 排除词：如果同时出现产品名，则不是通用客服
# （如 "功能键盘的保修政策" → 是产品题，不是通用客服）


def is_generic_customer_service(query: str, lang: str, has_product_match: bool) -> bool:
    """
    判断是否为纯通用客服题。

    关键逻辑：如果题目中同时提到了具体产品名和客服关键词（如"功能键盘的保修政策"），
    则不是通用客服，而是产品手册题。
    """
    # 如果已经匹配到产品 → 一定不是通用客服
    if has_product_match:
        return False

    query_lower = query.lower()

    if lang == "zh":
        has_cs_keyword = any(kw in query_lower for kw in _GENERIC_CS_KEYWORDS_ZH)
        has_cs_pattern = any(re.search(pat, query_lower) for pat in _GENERIC_CS_PATTERNS_ZH)
        has_generic_product = any(w in query_lower for w in _GENERIC_PRODUCT_TERMS_ZH)
        has_manual_intent = any(w in query_lower for w in _MANUAL_INTENT_KEYWORDS_ZH)

        if has_cs_keyword or has_cs_pattern:
            return True
        # Only generic product wording is weak evidence. Keep operation/setup
        # questions as D so they can still retrieve from manuals.
        if has_generic_product and not has_manual_intent:
            return True
        return False

    has_cs_keyword = any(kw in query_lower for kw in _GENERIC_CS_KEYWORDS_EN)
    has_cs_pattern = any(re.search(pat, query_lower) for pat in _GENERIC_CS_PATTERNS_EN)
    has_generic_product = any(w in query_lower for w in _GENERIC_PRODUCT_TERMS_EN)
    has_manual_intent = any(w in query_lower for w in _MANUAL_INTENT_KEYWORDS_EN)

    if has_cs_keyword or has_cs_pattern:
        return True
    if has_generic_product and not has_manual_intent:
        return True
    return False


# ═══════════════════════════════════════════════════════════
# 5. 完整分类流程
# ═══════════════════════════════════════════════════════════

_HEADING_INDEX = None
_HEADING_PRODUCT_NAMES = None


def _get_heading_index():
    """Lazy-load 标题倒排索引（首次用时加载）。"""
    global _HEADING_INDEX, _HEADING_PRODUCT_NAMES
    if _HEADING_INDEX is None:
        from pathlib import Path
        p = PROCESSED_DIR / "heading_index.json"
        if not p.exists():
            _HEADING_INDEX = {}
            _HEADING_PRODUCT_NAMES = set()
        else:
            _HEADING_INDEX = json.load(open(p, encoding='utf-8'))
            _HEADING_PRODUCT_NAMES = {
                p.lower() for p in _HEADING_INDEX.get('products_by_manual', {}).values() if p
            }
    return _HEADING_INDEX, _HEADING_PRODUCT_NAMES


def _heading_anchor(question: str, lang: str):
    """返回标题倒排索引的高置信路由：[(manual_id, hit_terms), ...] 按强度降序。"""
    idx, pn = _get_heading_index()
    if not idx:
        return []
    try:
        from scripts.build_heading_index import lookup_unique_anchors
    except Exception:
        return []
    return lookup_unique_anchors(question, lang, idx, pn)


def classify_question(question: str, dictionary: dict) -> dict:
    """
    对单个问题做完整分类。

    返回:
    {
        "language": "zh" | "en",
        "category": "A" | "B" | "C" | "D",
        "category_name": "single_product" | "ambiguous" | "generic_cs" | "implicit_product",
        "matched_manuals": [...],
        "confidence": float,
    }
    """
    lang = detect_language(question)

    # 产品匹配
    match_result = match_products(question, dictionary, lang)

    # 标题倒排索引：高置信路由的辅助 / 兜底信号
    # 用法：
    #  (a) 别名结果为 ambiguous → 锚点若清晰指向其中一个候选，提升为 single
    #  (b) 别名结果为 none → 锚点若清晰指向某手册，作为路由依据（D 类降为 A 类）
    #  (c) 别名结果为 single 但置信弱（top score ≤ 5）→ 锚点若指向同一手册，加强；
    #      指向不同手册 → 改为 ambiguous（B 类）让 Reranker 裁决
    # 关键护栏：通用客服题（退款/破损/快递/发票…）跳过锚点 —— 锚点是按"手册标题词唯一"
    # 数据驱动的，会把 CS 题里"信用卡/退货/破损"等通用词锚到某本碰巧含该词的手册。
    is_cs = is_generic_customer_service(question, lang, False)
    anchors = [] if is_cs else _heading_anchor(question, lang)
    anchor_mids = [mid for mid, _ in anchors]
    if anchors and match_result["match_type"] == "ambiguous":
        # 看锚点是否指向当前候选之一
        cands = {m["manual_id"] for m in match_result["matched_manuals"]}
        for mid, terms in anchors:
            if mid in cands:
                # 提升该 manual 为唯一答案
                picked = next(m for m in match_result["matched_manuals"] if m["manual_id"] == mid)
                picked["heading_anchor_terms"] = terms[:5]
                match_result = {"matched_manuals": [picked], "match_type": "single"}
                break
    elif anchors and match_result["match_type"] == "none":
        # 兜底：query 没命中任何产品别名，但标题锚点强 → 直接路由
        from scripts.build_heading_index import lookup_unique_anchors  # noqa
        mid, terms = anchors[0]
        idx, _ = _get_heading_index()
        product = idx.get('products_by_manual', {}).get(mid, '')
        match_result = {
            "matched_manuals": [{
                "manual_id": mid, "product_name": product,
                "language": lang, "score": 0, "keywords": [],
                "heading_anchor_terms": terms[:5],
                "routed_via_heading_anchor": True,
            }],
            "match_type": "single",
        }
    elif anchors and match_result["match_type"] == "single":
        cur = match_result["matched_manuals"][0]
        cur_mid = cur["manual_id"]
        weak = cur.get("score", 0) <= 5
        anchor_mid = anchors[0][0]
        if cur_mid == anchor_mid:
            cur["heading_anchor_terms"] = anchors[0][1][:5]
        elif weak and anchor_mid in anchor_mids:
            # 弱别名命中 + 锚点指向另一手册 → 改 B 类让 Reranker 裁决
            from scripts.build_heading_index import lookup_unique_anchors  # noqa
            idx, _ = _get_heading_index()
            anchor_product = idx.get('products_by_manual', {}).get(anchor_mid, '')
            match_result = {
                "matched_manuals": [
                    cur,
                    {"manual_id": anchor_mid, "product_name": anchor_product,
                     "language": lang, "score": 0, "keywords": [],
                     "heading_anchor_terms": anchors[0][1][:5]},
                ],
                "match_type": "ambiguous",
            }

    has_match = match_result["match_type"] != "none"

    # 判定类型
    if match_result["match_type"] == "single":
        category = "A"
        category_name = "single_product"
        confidence = 0.95
    elif match_result["match_type"] == "ambiguous":
        category = "B"
        category_name = "ambiguous"
        confidence = 0.7
    elif is_generic_customer_service(question, lang, has_match):
        category = "C"
        category_name = "generic_cs"
        confidence = 0.85
    else:
        category = "D"
        category_name = "implicit_product"
        confidence = 0.5

    return {
        "language": lang,
        "category": category,
        "category_name": category_name,
        "matched_manuals": match_result["matched_manuals"],
        "confidence": confidence,
    }


# ═══════════════════════════════════════════════════════════
# 6. 批量处理与验证
# ═══════════════════════════════════════════════════════════

def process_questions(questions: list, dictionary: dict) -> list:
    """批量分类所有问题。"""
    results = []
    for qid, question in questions:
        classified = classify_question(question, dictionary)
        classified["id"] = qid
        classified["question"] = question
        results.append(classified)
    return results


def print_classification_report(results: list):
    """打印分类报告。"""
    print("\n" + "=" * 70)
    print("  Step 5 分类报告")
    print("=" * 70)

    # 按类型统计
    by_category = {"A": [], "B": [], "C": [], "D": []}
    for r in results:
        by_category[r["category"]].append(r)

    category_names = {
        "A": "精确匹配1个产品",
        "B": "歧义（匹配多个产品）",
        "C": "通用客服（无产品）",
        "D": "隐含产品（有意图但没说名字）",
    }

    for cat in ["A", "B", "C", "D"]:
        items = by_category[cat]
        print(f"\n  [{cat}] {category_names[cat]}: {len(items)} 题")

        if cat == "A" and items:
            # 统计各产品的题目数
            from collections import Counter
            product_counts = Counter()
            for r in items:
                for m in r["matched_manuals"]:
                    product_counts[m["product_name"]] += 1
            print(f"      产品分布（前10）:")
            for pname, cnt in product_counts.most_common(10):
                print(f"        {pname}: {cnt} 题")

        if cat == "B" and items:
            print(f"      歧义详情:")
            for r in items[:5]:
                products = [m["product_name"] for m in r["matched_manuals"]]
                print(f"        [{r['id']:>3s}] → {products}")
                print(f"              {r['question'][:60]}")

        if cat == "C" and items:
            print(f"      前5题:")
            for r in items[:5]:
                print(f"        [{r['id']:>3s}] {r['question'][:60]}")

        if cat == "D" and items:
            print(f"      全部列出:")
            for r in items:
                print(f"        [{r['id']:>3s}] {r['question'][:60]}")

    # 语言分布
    zh_count = sum(1 for r in results if r["language"] == "zh")
    en_count = sum(1 for r in results if r["language"] == "en")
    print(f"\n  语言分布: 中文 {zh_count} 题 / 英文 {en_count} 题")

    # 异常检测
    print(f"\n  ── 异常检测 ──")
    # 检查是否有英文题被分到中文产品
    cross_lang = []
    for r in results:
        if r["category"] in ["A", "B"]:
            for m in r["matched_manuals"]:
                mid = m["manual_id"]
                # 简单检查：产品名含中文但问题是英文，或反之
                pname = m["product_name"]
                pname_is_zh = any('\u4e00' <= c <= '\u9fff' for c in pname)
                if r["language"] == "en" and pname_is_zh:
                    cross_lang.append(r)
                elif r["language"] == "zh" and not pname_is_zh and len(pname) > 3:
                    cross_lang.append(r)

    if cross_lang:
        print(f"    ⚠ {len(cross_lang)} 题可能存在语言-产品不匹配:")
        for r in cross_lang[:3]:
            products = [m["product_name"] for m in r["matched_manuals"]]
            print(f"      [{r['id']}] lang={r['language']} products={products}")
    else:
        print(f"    ✓ 无语言-产品不匹配")

    print("=" * 70)


# ═══════════════════════════════════════════════════════════
# 7. 主函数
# ═══════════════════════════════════════════════════════════

def main():
    print("[Step 5] 问题分类与产品匹配...")

    # 加载手册元数据（用于自动构建产品词典）
    if PARSED_MANUALS_FILE.exists():
        with open(PARSED_MANUALS_FILE, 'r', encoding='utf-8') as f:
            manuals = json.load(f)
        print(f"  加载 {len(manuals)} 个手册的元数据")
    else:
        print(f"  [WARN] 未找到手册元数据 {PARSED_MANUALS_FILE}，将仅使用手动别名表")
        manuals = []

    # 构建产品词典
    dictionary = build_product_dictionary(manuals)
    print(f"  产品词典: {len(dictionary)} 个关键词")

    # 加载赛题
    if not QUESTION_FILE.exists():
        print(f"  [ERROR] 未找到赛题文件: {QUESTION_FILE}")
        sys.exit(1)

    with open(QUESTION_FILE, 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        next(reader)  # 跳过表头
        questions = [(row[0], row[1]) for row in reader]
    print(f"  加载 {len(questions)} 道赛题")

    # 分类
    results = process_questions(questions, dictionary)

    # 保存
    CLASSIFIED_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CLASSIFIED_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"  分类结果已保存至: {CLASSIFIED_FILE}")

    # 报告
    print_classification_report(results)

    print(f"\n[Step 5] 完成!")


if __name__ == "__main__":
    main()
