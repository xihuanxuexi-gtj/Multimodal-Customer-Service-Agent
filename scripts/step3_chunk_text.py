"""
Step 3: 智能分块 v2 — 将 Step2 的 sections 转化为适合检索的 chunks

四阶段处理：
  阶段 0: 丢弃空父节点（清洗后 Phone 等手册有 H2 仅作目录，无正文）
  阶段 1: 超短 section 合并（从后往前扫描，解决级联问题）
  阶段 2: 超长 section 切分（步骤类 / 清单类 / 普通三档阈值）
  阶段 3: 上下文前缀拼接 + 三字段输出

设计依据（详见 切分chunk策略制定_v2.md）：
  - 上一版 29% 失败属 B 类"切分问题"（同流程被拆/同清单被拆）
  - 题型分布：59% how-to + 18% list + 27% fact
    → chunk 必须保持完整步骤、完整清单
  - 全 40 本 section 长度分布：ZH p95=481, EN p95=1700
    → 旧阈值 ZH 500 / EN 1200 太激进，切坏了大量正常段

输出文件：
  data/processed/chunks.json

输出字段：
  - content_for_embedding: 带 [产品][章节][标题] 前缀，用于 BGE-M3 编码
  - content_raw: 纯正文（含 PIC 标记），用于送 LLM 生成回答
  - metadata: 结构化元数据（chunk_id, manual_id, product_name, breadcrumb, pic_ids, chunk_type 等）
"""

import re
import json
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import PARSED_MANUALS_FILE, CHUNKS_FILE, IMAGES_DIR


# ═══════════════════════════════════════════════════════════
# 1. 配置参数（v2 新阈值）
# ═══════════════════════════════════════════════════════════

MIN_CHUNK_ZH = 80
MIN_CHUNK_EN = 120

MAX_CHUNK_ZH = 1500
MAX_CHUNK_EN = 2500

MAX_CHUNK_STEPS_ZH = 3000
MAX_CHUNK_STEPS_EN = 5000

MAX_CHUNK_LIST_ZH = 2200
MAX_CHUNK_LIST_EN = 4000

EMPTY_PARENT_THRESHOLD = 25


# ═══════════════════════════════════════════════════════════
# 2. 工具函数
# ═══════════════════════════════════════════════════════════

def get_min_threshold(lang: str) -> int:
    return MIN_CHUNK_ZH if lang == "zh" else MIN_CHUNK_EN


def get_max_threshold(lang: str, content: str, heading: str = "") -> int:
    """三档阈值：步骤类 > 清单类 > 普通。"""
    if is_step_list(content):
        return MAX_CHUNK_STEPS_ZH if lang == "zh" else MAX_CHUNK_STEPS_EN
    if is_list_section(heading, content, lang):
        return MAX_CHUNK_LIST_ZH if lang == "zh" else MAX_CHUNK_LIST_EN
    return MAX_CHUNK_ZH if lang == "zh" else MAX_CHUNK_EN


def get_chunk_type(content: str, heading: str = "", lang: str = "zh") -> str:
    """返回 chunk 类型标签：steps / list / normal。"""
    if is_step_list(content):
        return "steps"
    if is_list_section(heading, content, lang):
        return "list"
    return "normal"


_LIST_HEADING_KEYWORDS_ZH = [
    '组件', '部件', '配件', '组成', '组装零件',
    '注意事项', '警告', '安全', '安全说明', '重要安全',
    '故障排除', '故障排查', '故障', '排查',
    '规格', '参数', '技术参数', '产品规格', '技术规格',
    '保修', '保固', '保用',
    '功能介绍', '产品概览', '产品介绍',
    '常见问题', 'FAQ',
]
_LIST_HEADING_KEYWORDS_EN = [
    'component', 'part', 'accessor', 'overview',
    'specification', 'spec',
    'troubleshoot', 'troubleshooting',
    'warranty',
    'safety', 'safeguard', 'precaution', 'warning', 'notice',
    'feature', 'feature overview',
    'faq', 'frequently asked',
]


def is_list_section(heading: str, content: str, lang: str) -> bool:
    """识别清单类章节（标题命中关键词 或 bullet/编号 ≥5 条）。"""
    h_lower = (heading or "").lower()
    kws = _LIST_HEADING_KEYWORDS_ZH if lang == "zh" else _LIST_HEADING_KEYWORDS_EN
    for kw in kws:
        if kw.lower() in h_lower:
            return True
    bullet_count = len(re.findall(r'^\s*[•\-\*・·]\s', content, re.MULTILINE))
    numbered_count = len(re.findall(r'^\s*\d+[\.\)、]\s', content, re.MULTILINE))
    return bullet_count >= 5 or numbered_count >= 5


def is_step_list(content: str) -> bool:
    """检测有序步骤列表：编号 ≥3 项，从 1 开始，基本连续。"""
    digit_matches = re.findall(r'(?:^|\n)\s*(\d+)\s*[\.\)、]', content)
    if len(digit_matches) >= 3:
        nums = [int(n) for n in digit_matches]
        if nums[0] <= 1:
            sequential = all(
                nums[i+1] - nums[i] <= 2 and nums[i+1] > nums[i]
                for i in range(min(len(nums)-1, 5))
            )
            if sequential:
                return True

    step_patterns = [
        r'(?:^|\n)\s*Step\s*\d',
        r'(?:^|\n)\s*第[一二三四五六七八九十]+步',
    ]
    for pattern in step_patterns:
        if len(re.findall(pattern, content, re.IGNORECASE)) >= 3:
            return True
    return False


def extract_pic_ids(text: str) -> list:
    """提取 <PIC:xxx>，去重保序。"""
    pics = re.findall(r'<PIC:([^>]+)>', text)
    seen, out = set(), []
    for p in pics:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


# ═══════════════════════════════════════════════════════════
# 3. 阶段 1：超短 section 合并
# ═══════════════════════════════════════════════════════════

def _headings_related(h1: str, h2: str, lang: str,
                      b1: str = "", b2: str = "") -> bool:
    """判断两 section 是否可以合并。

    ⚠ v2 修复（兄弟节点误合并）：
      旧逻辑把"同父面包屑"(parent1==parent2) 和 "common_depth>=3" 当作可合并，
      于是像 [显示屏亮度调节] 这样一个完整但短的小节，会被吞进相邻的兄弟小节
      [无遥控器操作空调]，导致标题与正文错配、检索/生成串味（见 submission.txt id80）。

      兄弟关系 ≠ 主题相关。本版只在以下两种"真碎片/真延续"情况下才合并：
        1. 短段没有自己的标题（h1/h2 为空）→ 它是上一段的尾巴碎片
        2. 两个标题有 ≥2 字（中文）/实词（英文）的真实词项重叠 → 同一主题被拆开
        3. 面包屑是父子包含关系（一个是另一个的祖先路径）→ 子节并入父节
      明确删除"同父即合并""common_depth>=3"两条兄弟规则。
    """
    # 1. 无标题 → 视为上一段的碎片，允许合并
    if not h1 or not h2:
        return True

    # 2. 标题真实词项重叠（同主题被拆）→ 合并
    if lang == "zh":
        import jieba
        w1 = {w for w in jieba.cut_for_search(h1) if len(w) >= 2}
        w2 = {w for w in jieba.cut_for_search(h2) if len(w) >= 2}
    else:
        w1 = {w for w in re.findall(r'\w+', h1.lower()) if len(w) > 2}
        w2 = {w for w in re.findall(r'\w+', h2.lower()) if len(w) > 2}
    if w1 & w2:
        return True

    # 3. 面包屑父子包含关系（子节并入父节）→ 合并
    #    注意：仅父子（祖先路径前缀）才合并，兄弟（同父）不合并。
    if b1 and b2:
        if b2.startswith(b1 + " > ") or b1.startswith(b2 + " > "):
            return True

    return False


def merge_short_sections(sections: list, lang: str) -> list:
    """从后往前扫描，超短 section 合并到下一个同主题 section。"""
    min_threshold = get_min_threshold(lang)
    if not sections:
        return sections

    merged = []
    for i in range(len(sections) - 1, -1, -1):
        sec = sections[i]
        has_pic = bool(sec.get("pic_ids"))
        is_short = len(sec["content"].strip()) < min_threshold and not has_pic

        if is_short and merged:
            target = merged[-1]
            if _headings_related(sec.get("heading", ""), target.get("heading", ""), lang,
                                 sec.get("breadcrumb", ""), target.get("breadcrumb", "")):
                _merge_into_target(sec, target)
            else:
                merged.append(sec)
        else:
            merged.append(sec)

    merged.reverse()

    # 正向尾部修复
    while len(merged) >= 2:
        last = merged[-1]
        if len(last["content"].strip()) < min_threshold and not bool(last.get("pic_ids")):
            target = merged[-2]
            if _headings_related(last.get("heading", ""), target.get("heading", ""), lang,
                                 last.get("breadcrumb", ""), target.get("breadcrumb", "")):
                _merge_into_target(last, target)
                merged.pop()
            else:
                break
        else:
            break
    return merged


def _merge_into_target(source: dict, target: dict):
    """将 source 合并到 target 开头。"""
    source_heading = source["heading"]
    source_content = source["content"].strip()
    if source_heading and source_content:
        prefix = f"[{source_heading}] {source_content}"
    elif source_heading:
        prefix = f"[{source_heading}]"
    elif source_content:
        prefix = source_content
    else:
        return

    if target["content"].strip():
        target["content"] = prefix + "\n\n" + target["content"]
    else:
        target["content"] = prefix

    existing_pics = set(target["pic_ids"])
    for pic_id in source["pic_ids"]:
        if pic_id not in existing_pics:
            target["pic_ids"].insert(0, pic_id)
            existing_pics.add(pic_id)

    if "merged_from" not in target:
        target["merged_from"] = []
    target["merged_from"].append(source.get("section_id", "unknown"))


# ═══════════════════════════════════════════════════════════
# 4. 阶段 0.5：姊妹步骤合并
# ═══════════════════════════════════════════════════════════

# 单纯步骤式标题（必须严格匹配，避免误伤）
_STEP_TITLE_RES = [
    re.compile(r'^Step\s*(\d+)\b', re.IGNORECASE),
    re.compile(r'^第\s*([一二三四五六七八九十0-9]+)\s*步\b'),
]
_CN_NUM = {'一':1,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9,'十':10}


def _step_title_num(heading: str):
    """返回标题中的步骤号；非步骤标题返回 None。"""
    h = heading.strip()
    for pat in _STEP_TITLE_RES:
        m = pat.match(h)
        if m:
            tok = m.group(1)
            if tok.isdigit():
                return int(tok)
            if tok in _CN_NUM:
                return _CN_NUM[tok]
    return None


def merge_sibling_steps(sections: list) -> tuple:
    """
    合并"姊妹步骤"——清洗后部分手册把每个步骤做成了独立 H3
    （如 grill 的 ASSEMBLY > Step 1..20）。这种结构对"前N步/last N steps"
    类问题致命：每个 chunk 只含一步，无法回答位置题。

    判定（必须严格）：
      - 同一父 breadcrumb 下，连续 ≥ 3 个 sibling
      - 每个 sibling 的 heading 严格匹配 'Step N' 或 '第N步'
      - 编号从 1 或 2 开始且连续递增

    合并后 chunk_type 标记为 'steps'，由 split_long_sections 按步骤边界切分。

    Returns:
        (merged_sections, num_groups_merged)
    """
    if not sections:
        return sections, 0

    out = []
    groups_merged = 0
    i = 0
    while i < len(sections):
        s = sections[i]
        n = _step_title_num(s.get("heading", ""))
        if n is None or n > 2:
            out.append(s)
            i += 1
            continue

        # 候选起点：是 step 标题且编号 ≤ 2
        parent_bc = ' > '.join(s.get("breadcrumb", "").split(' > ')[:-1])
        group = [s]
        j = i + 1
        expected = n + 1
        while j < len(sections):
            nxt = sections[j]
            nxt_parent = ' > '.join(nxt.get("breadcrumb", "").split(' > ')[:-1])
            nxt_n = _step_title_num(nxt.get("heading", ""))
            if nxt_parent == parent_bc and nxt_n == expected:
                group.append(nxt)
                expected += 1
                j += 1
            else:
                break

        if len(group) >= 3:
            # 真正合并
            merged = _merge_sibling_step_group(group, parent_bc)
            out.append(merged)
            groups_merged += 1
            i = j
        else:
            out.append(s)
            i += 1

    return out, groups_merged


def _merge_sibling_step_group(group: list, parent_bc: str) -> dict:
    """把姊妹步骤合并为一个父级 section。"""
    # 父标题取 parent_bc 的最后一节
    parts = parent_bc.split(' > ')
    parent_heading = parts[-1] if parts else group[0].get("heading", "Steps")

    # body 用 ### 子标题分隔各步骤
    body_parts = []
    all_pics = []
    seen_pics = set()
    merged_from = []
    for s in group:
        sub_h = s["heading"].strip()
        sub_body = s["content"].strip()
        if sub_body:
            body_parts.append(f"### {sub_h}\n\n{sub_body}")
        else:
            body_parts.append(f"### {sub_h}")
        for p in s.get("pic_ids", []):
            if p not in seen_pics:
                seen_pics.add(p)
                all_pics.append(p)
        if "section_id" in s:
            merged_from.append(s["section_id"])

    merged_body = "\n\n".join(body_parts)

    merged_section = {
        "heading": parent_heading,
        "heading_level": max(2, group[0].get("heading_level", 3) - 1),  # 提升一级
        "breadcrumb": parent_bc,
        "content": merged_body,
        "pic_ids": all_pics,
        "section_id": group[0].get("section_id", "merged") + "_grouped",
        "sibling_step_merged_from": merged_from,
    }
    return merged_section


# ═══════════════════════════════════════════════════════════
# 4b. 阶段 0：空父节点丢弃
# ═══════════════════════════════════════════════════════════

def drop_empty_parents(sections: list) -> tuple:
    """丢弃仅作目录容器、自身无正文的标题节点。"""
    filtered = []
    dropped = 0
    for sec in sections:
        content_no_pic = re.sub(r'<PIC:[^>]+>', '', sec["content"]).strip()
        has_pic = bool(sec.get("pic_ids"))
        if len(content_no_pic) < EMPTY_PARENT_THRESHOLD and not has_pic:
            dropped += 1
            continue
        filtered.append(sec)
    return filtered, dropped


# ═══════════════════════════════════════════════════════════
# 5. 阶段 2：超长 section 切分
# ═══════════════════════════════════════════════════════════

def split_long_sections(sections: list, lang: str) -> list:
    """超长 section → 按段落/行/句子切分，阈值取自 chunk_type。"""
    result = []
    for sec in sections:
        heading = sec.get("heading", "")
        max_threshold = get_max_threshold(lang, sec["content"], heading)
        sec["chunk_type"] = get_chunk_type(sec["content"], heading, lang)

        if len(sec["content"].strip()) <= max_threshold:
            result.append(sec)
        else:
            chunks = _split_section(sec, max_threshold, lang)
            for c in chunks:
                c["chunk_type"] = sec["chunk_type"]
            result.extend(chunks)
    return result


def _split_section(section: dict, max_len: int, lang: str) -> list:
    """切分单个超长 section。"""
    content = section["content"]
    paragraphs = _split_into_paragraphs(content)

    if len(paragraphs) == 1 and len(paragraphs[0]) > max_len:
        paragraphs = _split_into_lines(content)

    expanded = []
    for para in paragraphs:
        if len(para) > max_len:
            expanded.extend(_split_into_sentences(para, lang))
        else:
            expanded.append(para)
    paragraphs = expanded

    chunks_content = _greedy_merge_paragraphs(paragraphs, max_len)

    all_section_pics = set(section.get("pic_ids", []))
    content_pics = set(extract_pic_ids(section["content"]))
    heading_only_pics = all_section_pics - content_pics

    result = []
    for idx, chunk_text in enumerate(chunks_content):
        chunk_pics = extract_pic_ids(chunk_text)
        if idx == 0 and heading_only_pics:
            chunk_pics = list(heading_only_pics) + chunk_pics

        chunk_sec = {
            "heading": section["heading"],
            "heading_level": section["heading_level"],
            "breadcrumb": section["breadcrumb"],
            "content": chunk_text.strip(),
            "pic_ids": chunk_pics,
            "split_index": idx,
            "split_total": len(chunks_content),
        }
        if "section_id" in section:
            chunk_sec["source_section_id"] = section["section_id"]
        if "merged_from" in section:
            chunk_sec["merged_from"] = section["merged_from"]
        result.append(chunk_sec)
    return result


def _split_into_paragraphs(text: str) -> list:
    return [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]


def _split_into_lines(text: str) -> list:
    return [l.strip() for l in text.split('\n') if l.strip()]


def _split_into_sentences(text: str, lang: str) -> list:
    """按句号切分。"""
    if lang == "zh":
        parts = re.split(r'([。！？])', text)
    else:
        parts = re.split(r'(\.\s|\!\s|\?\s)', text)

    sentences = []
    current = ""
    for part in parts:
        current += part
        if re.match(r'[。！？]$', part) or re.match(r'[\.\!\?]\s?$', part):
            sentences.append(current.strip())
            current = ""
    if current.strip():
        sentences.append(current.strip())
    return [s for s in sentences if s]


def _greedy_merge_paragraphs(paragraphs: list, max_len: int) -> list:
    """贪心合并段落为 chunk。"""
    if not paragraphs:
        return []

    chunks = []
    current_paras = []
    current_len = 0

    for para in paragraphs:
        para_len = len(para)
        if current_len + para_len + 2 <= max_len or not current_paras:
            current_paras.append(para)
            current_len += para_len + 2
        else:
            chunks.append("\n\n".join(current_paras))
            overlap_para = current_paras[-1] if len(current_paras[-1]) < max_len * 0.3 else None
            current_paras = []
            current_len = 0
            if overlap_para:
                current_paras.append(overlap_para)
                current_len = len(overlap_para) + 2
            current_paras.append(para)
            current_len += para_len + 2

    if current_paras:
        last_chunk = "\n\n".join(current_paras)
        if chunks and len(last_chunk) < max_len * 0.15:
            chunks[-1] = chunks[-1] + "\n\n" + last_chunk
        else:
            chunks.append(last_chunk)
    return chunks


# ═══════════════════════════════════════════════════════════
# 6. 阶段 3：构造最终 chunk 对象
# ═══════════════════════════════════════════════════════════

def build_final_chunks(sections: list, manual: dict) -> list:
    """为每个 section 生成最终 chunk。"""
    product_name = manual["product_name"]
    manual_id = manual["manual_id"]
    language = manual["language"]

    chunks = []
    for i, sec in enumerate(sections):
        content_raw = sec["content"].strip()
        pic_ids = sec.get("pic_ids", extract_pic_ids(sec["content"]))
        if not content_raw and not pic_ids:
            continue

        if "split_index" in sec:
            chunk_id = f"{manual_id}_c{i:03d}_p{sec['split_index']}"
        else:
            chunk_id = f"{manual_id}_c{i:03d}"

        breadcrumb = sec["breadcrumb"]
        breadcrumb_short = breadcrumb
        if breadcrumb_short.startswith(product_name):
            breadcrumb_short = breadcrumb_short[len(product_name):].strip(" >")

        heading_text = sec.get("heading", "").strip()

        prefix_parts = [f"[产品：{product_name}]"]
        if breadcrumb_short:
            prefix_parts.append(f"[章节：{breadcrumb_short}]")
        if heading_text:
            prefix_parts.append(f"[标题：{heading_text}]")
        prefix = " ".join(prefix_parts)

        content_for_embedding = f"{prefix}\n{content_raw}"

        if heading_text and heading_text not in content_raw:
            content_raw = f"## {heading_text}\n\n{content_raw}"

        chunk_type = sec.get("chunk_type") or get_chunk_type(
            content_raw, sec.get("heading", ""), language
        )

        chunk = {
            "content_for_embedding": content_for_embedding,
            "content_raw": content_raw,
            "metadata": {
                "chunk_id": chunk_id,
                "manual_id": manual_id,
                "product_name": product_name,
                "product_detail": manual.get("product_detail", ""),
                "language": language,
                "breadcrumb": breadcrumb,
                "heading": sec["heading"],
                "heading_level": sec["heading_level"],
                "pic_ids": pic_ids,
                "chunk_type": chunk_type,
            }
        }

        if "merged_from" in sec:
            chunk["metadata"]["merged_from"] = sec["merged_from"]
        if "split_index" in sec:
            chunk["metadata"]["split_index"] = sec["split_index"]
            chunk["metadata"]["split_total"] = sec["split_total"]
        if "source_section_id" in sec:
            chunk["metadata"]["source_section_id"] = sec["source_section_id"]

        chunks.append(chunk)
    return chunks


# ═══════════════════════════════════════════════════════════
# 7. 主流程
# ═══════════════════════════════════════════════════════════

def process_manual(manual: dict) -> tuple:
    """处理单本手册：丢弃空父 → 合并短 → 切分长 → 二次合并 → 构造 chunk。"""
    import copy
    lang = manual["language"]
    sections = copy.deepcopy(manual["sections"])

    original_count = len(sections)

    # 阶段 0.5：先合并姊妹步骤（避免被空父丢弃误伤）
    sections, sibling_groups = merge_sibling_steps(sections)

    sections, dropped_n = drop_empty_parents(sections)
    sections = merge_short_sections(sections, lang)
    sections = [s for s in sections if s["content"].strip() or s["pic_ids"]]
    after_merge_count = len(sections)

    sections = split_long_sections(sections, lang)
    sections = merge_short_sections(sections, lang)
    sections = [s for s in sections if s["content"].strip() or s["pic_ids"]]
    after_split_count = len(sections)

    chunks = build_final_chunks(sections, manual)

    stats = {
        "manual_id": manual["manual_id"],
        "original_sections": original_count,
        "sibling_step_groups_merged": sibling_groups,
        "dropped_empty_parents": dropped_n,
        "after_merge": after_merge_count,
        "after_split": after_split_count,
        "final_chunks": len(chunks),
    }
    return chunks, stats


# ═══════════════════════════════════════════════════════════
# 8. 验证 + 诊断
# ═══════════════════════════════════════════════════════════

def validate_chunks(all_chunks: list, manuals: list, images_dir=None):
    print("\n" + "=" * 70)
    print("  Step 3 v2 分块验证报告")
    print("=" * 70)

    # 验证 1：长度分布
    print("\n  [验证1] 长度分布")
    zh_lens = sorted([len(c["content_raw"]) for c in all_chunks if c["metadata"]["language"] == "zh"])
    en_lens = sorted([len(c["content_raw"]) for c in all_chunks if c["metadata"]["language"] == "en"])

    def _pct(arr, label):
        if not arr:
            print(f"    {label}: 无数据")
            return
        n = len(arr)
        print(f"    {label}: n={n}")
        for p in [0, 25, 50, 75, 90, 95, 100]:
            idx = min(int(n * p / 100), n - 1)
            print(f"      P{p:3d}: {arr[idx]:>5} 字符")

    _pct(zh_lens, "中文 chunks")
    _pct(en_lens, "英文 chunks")

    # 异常检测
    empty = [c for c in all_chunks if not c["content_raw"].strip() and not c["metadata"]["pic_ids"]]
    too_short = [c for c in all_chunks if 0 < len(c["content_raw"].strip()) < get_min_threshold(c["metadata"]["language"]) * 0.8]
    too_long = [c for c in all_chunks if len(c["content_raw"]) > get_max_threshold(c["metadata"]["language"], c["content_raw"], c["metadata"].get("heading", "")) * 1.5]

    if empty:
        print(f"\n    [FAIL] {len(empty)} 个空 chunk")
    else:
        print(f"\n    [OK] 无空 chunk")
    if too_short:
        print(f"    [WARN] {len(too_short)} 个 chunk 过短（< {get_min_threshold('zh')*0.8:.0f}/{get_min_threshold('en')*0.8:.0f}）")
    else:
        print(f"    [OK] 无过短 chunk")
    if too_long:
        print(f"    [WARN] {len(too_long)} 个 chunk 过长（> 阈值的 150%）")
        for c in too_long[:3]:
            print(f"      {c['metadata']['chunk_id']}: {len(c['content_raw'])} 字符 [{c['metadata'].get('chunk_type','?')}] - {c['metadata']['heading'][:30]}")
    else:
        print(f"    [OK] 无过长 chunk")

    # 验证 2：PIC 完整性
    print(f"\n  [验证2] PIC 完整性")
    step1_pics = set()
    for m in manuals:
        for sec in m["sections"]:
            step1_pics.update(sec["pic_ids"])
    step2_pics = set()
    for c in all_chunks:
        step2_pics.update(c["metadata"]["pic_ids"])
    lost = step1_pics - step2_pics
    if lost:
        print(f"    [FAIL] 丢失 {len(lost)} 个 PIC: {sorted(lost)[:10]}")
    else:
        print(f"    [OK] 全部 {len(step1_pics)} 个 PIC 保留")

    # 验证 3：chunk_type 分布
    print(f"\n  [验证3] chunk_type 分布")
    type_count = defaultdict(int)
    for c in all_chunks:
        type_count[c["metadata"].get("chunk_type", "?")] += 1
    total = sum(type_count.values())
    for t in ["steps", "list", "normal", "?"]:
        if type_count[t]:
            print(f"    {t:<8}: {type_count[t]:>5} ({100*type_count[t]/total:.1f}%)")

    # 验证 4：合并/切分统计
    merged = [c for c in all_chunks if "merged_from" in c["metadata"]]
    merged_src = sum(len(c["metadata"]["merged_from"]) for c in merged)
    split = [c for c in all_chunks if "split_index" in c["metadata"]]
    print(f"\n  [验证4] 合并: {merged_src} sections → {len(merged)} chunks  |  切分: {len(split)} 个 split chunk")

    # 汇总
    print(f"\n  {'─' * 60}")
    print(f"  汇总: {sum(len(m['sections']) for m in manuals)} sections → {len(all_chunks)} chunks")
    print(f"  中文: {len([c for c in all_chunks if c['metadata']['language']=='zh'])} chunks")
    print(f"  英文: {len([c for c in all_chunks if c['metadata']['language']=='en'])} chunks")
    print("=" * 70)


def print_per_manual_summary(all_chunks, manuals):
    print("\n" + "=" * 70)
    print("  各手册分块明细")
    print("=" * 70)
    chunks_by_manual = defaultdict(list)
    for c in all_chunks:
        chunks_by_manual[c["metadata"]["manual_id"]].append(c)

    print(f"\n  {'Manual':<10} {'Lang':<5} {'#Sec':<6} {'#Chk':<6} {'avg':<5} "
          f"{'med':<5} {'max':<6} {'#Mer':<5} {'#Spl':<5}")
    print("  " + "-" * 64)
    for m in manuals:
        chunks = chunks_by_manual.get(m["manual_id"], [])
        lens = sorted([len(c["content_raw"]) for c in chunks])
        if not lens:
            continue
        mer = sum(1 for c in chunks if "merged_from" in c["metadata"])
        spl = sum(1 for c in chunks if "split_index" in c["metadata"])
        avg = sum(lens) // max(1, len(lens))
        print(f"  {m['manual_id']:<10} {m['language']:<5} {len(m['sections']):<6} "
              f"{len(chunks):<6} {avg:<5} {lens[len(lens)//2]:<5} {lens[-1]:<6} {mer:<5} {spl:<5}")


def main():
    print(f"[Step 3 v2] 智能分块（v2 阈值 + 清单/步骤识别 + 空父丢弃 + 姊妹步骤合并）")

    if not PARSED_MANUALS_FILE.exists():
        print(f"  [ERROR] 未找到 Step2 输出: {PARSED_MANUALS_FILE}")
        sys.exit(1)

    with open(PARSED_MANUALS_FILE, 'r', encoding='utf-8') as f:
        manuals = json.load(f)
    print(f"  加载 {len(manuals)} 个手册的解析结果")

    all_chunks = []
    all_stats = []
    for m in manuals:
        chunks, stats = process_manual(m)
        all_chunks.extend(chunks)
        all_stats.append(stats)

    total_dropped = sum(s["dropped_empty_parents"] for s in all_stats)
    total_sibling = sum(s.get("sibling_step_groups_merged", 0) for s in all_stats)
    print(f"  生成 {len(all_chunks)} 个 chunks（丢弃 {total_dropped} 空父节点，合并 {total_sibling} 组姊妹步骤）")

    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHUNKS_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    print(f"  ✓ 已保存: {CHUNKS_FILE}")

    validate_chunks(all_chunks, manuals, IMAGES_DIR)
    print_per_manual_summary(all_chunks, manuals)

    print(f"\n[Step 3] 完成! 共 {len(all_chunks)} 个 chunks。")


if __name__ == "__main__":
    main()