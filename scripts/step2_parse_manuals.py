"""
Step 2: 手册解析 — 将 40 个清洗后的 md 手册解析为结构化 JSON

v2 (面包屑自动重建版)
==========================
重要变更：
  - 面包屑**只来自 HeadingStack**（H1-H4 自动推断）
  - 旧 HTML 注释 `<!-- A > B > C -->` 被视为**陈旧元数据**，
    不再用于构建面包屑；保留下来仅用于**诊断比对**
  - 标题层级最深到 H4
  - 新增：pre-H2 内容（封面/前言/H1后段落）合成为 intro section，
    确保 ManualXX_0 类 PIC 不丢失
  - 新增：标题行内 PIC 归入该 section 的 pic_ids
  - 新增：面包屑差异诊断报告（HTML 注释 vs HeadingStack）

输出文件：
  data/processed/parsed_manuals.json         # 主输出（与 step3 接口兼容）
  data/processed/breadcrumb_diff_report.json # 诊断报告
"""

import re
import json
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import ACTIVE_MANUALS_DIR as MANUALS_DIR, PARSED_MANUALS_FILE, IMAGES_DIR


# ═══════════════════════════════════════════════════════════
# 1. 基础工具
# ═══════════════════════════════════════════════════════════
PIC_RE = re.compile(r'<PIC:([^>]+)>')
HTML_COMMENT_RE = re.compile(r'<!--\s*(.+?)\s*-->', re.DOTALL)
HEADING_RE = re.compile(r'^(#{1,6})\s+(.+)')


def detect_language(text: str) -> str:
    """通过中文字符占比判断语言。阈值 5%。"""
    if not text:
        return "en"
    chinese_chars = sum(1 for c in text if '一' <= c <= '鿿')
    ratio = chinese_chars / max(len(text), 1)
    return "zh" if ratio > 0.05 else "en"


def strip_pics(text: str) -> str:
    return PIC_RE.sub('', text)


def extract_pic_ids(text: str) -> list:
    """提取 <PIC:xxx>，保序去重。"""
    pics = PIC_RE.findall(text)
    seen, out = set(), []
    for p in pics:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


# ═══════════════════════════════════════════════════════════
# 2. 产品名提取（沿用 v1 逻辑）
# ═══════════════════════════════════════════════════════════
_NAME_NOISE_PATTERNS = [
    r'用户与维护手册', r'驾驶练习指南', r'快速入门指南',
    r'使用说明书?', r'用户指南', r'用户手册', r'安装指南',
    r'操作手册', r'维护手册', r'安装手册',
    r'手册', r'书册', r'指南', r'说明书',
    r"Owner'?s?\s*Manual", r'Use\s+and\s+Care\s+(?:Manual|Guide)',
    r'Getting\s+Started\s+Guide', r'Installation\s+Guide',
    r'Quick\s+Start\s+Guide', r'User\s*Manual', r'User\s*Guide',
    r'\bManual\b', r'\bGuide\b',
    r'（在此处粘贴保修标签）', r'\(.*?保修.*?\)',
]


def clean_product_name(raw_name: str) -> str:
    """统一清洗产品名称。"""
    name = strip_pics(raw_name)
    for pattern in _NAME_NOISE_PATTERNS:
        name = re.sub(pattern, '', name, flags=re.IGNORECASE)
    name = re.sub(r'[（()）\[\]]', ' ', name)
    name = re.sub(r'\s+', ' ', name).strip()
    name = name.strip('—- ·:：,，.')
    if len(name) > 50:
        name = name[:50].strip()
    return name


def extract_product_name_from_filename(filename: str) -> str:
    """从文件名提取通用产品名（最贴近用户提问用词）。"""
    stem = Path(filename).stem
    stem = re.sub(r'[_\s]*(en|zh|cn)$', '', stem, flags=re.IGNORECASE)
    stem = re.sub(r'(手册|书册|说明书|指南)$', '', stem)
    stem = stem.replace('_', ' ')
    stem = re.sub(r'(\d)([a-zA-Z])', r'\1 \2', stem)
    stem = re.sub(r'\s+', ' ', stem).strip()
    return stem


def extract_product_detail(first_heading: str, html_comments: list) -> str:
    """提取品牌+型号官方名（辅助信息）。"""
    candidates = []
    if html_comments:
        root = html_comments[0].split(">")[0].strip()
        cleaned = clean_product_name(root)
        if cleaned and len(cleaned) > 1:
            candidates.append(cleaned)
    if first_heading:
        cleaned_heading = clean_product_name(first_heading)
        if cleaned_heading and len(cleaned_heading) > 1:
            candidates.append(cleaned_heading)
    generic = {'用户与维护', '用户', 'User', '手册', '说明书', ''}
    for c in candidates:
        if c not in generic:
            return c
    return candidates[0] if candidates else ""


def extract_product_name(first_heading: str, html_comments: list, filename: str) -> str:
    """提取通用产品名（文件名优先）。"""
    if filename:
        from_filename = extract_product_name_from_filename(filename)
        if from_filename and len(from_filename) > 1:
            return from_filename
    detail = extract_product_detail(first_heading, html_comments)
    return detail if detail else "Unknown Product"


# ═══════════════════════════════════════════════════════════
# 3. Manual ID 提取
# ═══════════════════════════════════════════════════════════
def extract_manual_id(text: str, filename: str) -> str:
    """从 PIC 引用中提取 Manual ID（如 Manual28）。无则用文件名兜底。"""
    matches = re.findall(r'<PIC:(Manual\d+)', text)
    if matches:
        # 取出现次数最多的（防止偶然的脏 PIC 干扰）
        from collections import Counter
        return Counter(matches).most_common(1)[0][0]
    stem = Path(filename).stem
    return stem[:20]


# ═══════════════════════════════════════════════════════════
# 4. 面包屑：HeadingStack（唯一来源）
# ═══════════════════════════════════════════════════════════
class HeadingStack:
    """
    维护标题层级栈（H1 → H4），用于为每个 section 自动生成面包屑。

    工作原理：
      遇到 # H1  → 栈变为 [H1]
      遇到 ## H2 → 栈变为 [H1, H2]
      遇到 ### H3 → 栈变为 [H1, H2, H3]
      遇到 ## H2b（同级）→ 回退到 [H1, H2b]
      遇到 ## H2c 在 ### H3 之后 → [H1, H2c]（先弹出 H3，再压入 H2c）

    清洗后手册标题最深到 H4，但代码允许到 H6 以防意外。
    """
    MAX_HEADING_LEN = 80  # 超长标题视为正文误标

    def __init__(self):
        self.stack: list[tuple[int, str]] = []  # [(level, text), ...]

    def push(self, level: int, heading: str):
        # 弹出所有 ≥ 当前级别的标题
        while self.stack and self.stack[-1][0] >= level:
            self.stack.pop()
        if len(heading) > self.MAX_HEADING_LEN:
            heading = heading[:self.MAX_HEADING_LEN].strip() + "…"
        self.stack.append((level, heading))

    def get_path(self, exclude_h1: bool = True) -> list:
        """返回当前栈中的标题（不含 H1，因为 H1 = 产品标题，由 product_name 替代）。"""
        if exclude_h1:
            return [h for lv, h in self.stack if lv >= 2]
        return [h for _, h in self.stack]

    def get_breadcrumb(self, product_name: str) -> str:
        """组装面包屑：product_name > H2 > H3 > H4 ..."""
        path = [product_name] + self.get_path(exclude_h1=True)
        return ' > '.join(path)


# ═══════════════════════════════════════════════════════════
# 5. 标题解析
# ═══════════════════════════════════════════════════════════
def parse_heading_line(line: str):
    """解析 Markdown 标题行。返回 (level, raw_heading) 或 None。"""
    m = HEADING_RE.match(line.strip())
    if m:
        level = len(m.group(1))
        heading = m.group(2).strip()
        return level, heading
    return None


def clean_heading_text(heading: str) -> str:
    """清理标题文本：去 PIC、去多余空白。"""
    cleaned = strip_pics(heading)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


# ═══════════════════════════════════════════════════════════
# 6. Section 内容清洗
# ═══════════════════════════════════════════════════════════
def clean_section_content(text: str) -> str:
    """
    清洗 section 正文：
      - 去掉 HTML 注释（旧面包屑都在这里）
      - 保留 PIC 标记（生成阶段需要）
      - 合并 3+ 连续空行
    """
    text = HTML_COMMENT_RE.sub('', text)
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# ═══════════════════════════════════════════════════════════
# 7. 单本手册解析
# ═══════════════════════════════════════════════════════════
def parse_manual(filepath: Path) -> dict:
    """
    解析单本手册。

    核心改动 vs v1：
      - 面包屑由 HeadingStack 在 flush_section 时实时生成
      - 旧 HTML 注释只用于诊断比对，不参与构建
      - 收集 pre-H2 正文为合成 intro section
      - 标题行 PIC 收编到 section 的 pic_ids
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        raw_content = f.read()

    language = detect_language(raw_content)
    manual_id = extract_manual_id(raw_content, filepath.name)
    all_html_comments = HTML_COMMENT_RE.findall(raw_content)

    lines = raw_content.replace('\r\n', '\n').replace('\r', '\n').split('\n')

    heading_stack = HeadingStack()
    sections = []
    breadcrumb_diffs = []  # 诊断：HTML注释 vs HeadingStack

    # 当前 section 的累积状态
    current = None  # type: dict | None
    pending_html_breadcrumb = None  # 紧邻标题前的 HTML 注释（用于比对）
    first_heading = None
    pre_h2_buffer = []  # 收集 H1 之后、第一个 H2 之前的正文

    def open_section(level: int, raw_heading: str, html_bc: str | None):
        nonlocal current
        heading_clean = clean_heading_text(raw_heading)
        heading_stack.push(level, heading_clean)
        # 标题行内的 PIC（如 `### 高度调节 <PIC:Manual02_11>`）
        heading_pics = extract_pic_ids(raw_heading)
        current = {
            "heading": heading_clean,
            "heading_level": level,
            "heading_raw": raw_heading,  # 含 PIC 的原始标题，供 step3 决策
            "heading_pics": heading_pics,
            "html_breadcrumb_raw": html_bc,  # 来自紧邻 HTML 注释，仅诊断用
            "_body_lines": [],
        }

    def close_section(product_name_hint: str | None = None):
        """落盘当前 section。product_name 在所有手册解析完成后才统一写入。"""
        nonlocal current
        if current is None:
            return
        body_raw = '\n'.join(current["_body_lines"])
        content = clean_section_content(body_raw)
        # 合并 heading_pics + body 中的 PIC，保序去重
        body_pics = extract_pic_ids(body_raw)
        all_pics = list(dict.fromkeys(current["heading_pics"] + body_pics))

        # HeadingStack 生成的面包屑（path 部分，最终 product_name 在外层拼接）
        path_from_stack = heading_stack.get_path(exclude_h1=True)

        section = {
            "heading": current["heading"],
            "heading_level": current["heading_level"],
            "heading_pics": current["heading_pics"],
            # 面包屑：暂存 path（product_name 在 manual 层统一拼接）
            "_breadcrumb_path": path_from_stack,
            # 诊断：保留旧 HTML 注释原文，用于对比
            "_html_breadcrumb_raw": current["html_breadcrumb_raw"],
            "content": content,
            "pic_ids": all_pics,
        }
        sections.append(section)
        current = None

    for line in lines:
        stripped = line.strip()

        # ── 检测 HTML 注释（旧面包屑，仅记录） ──
        if stripped.startswith('<!--') and '-->' in stripped:
            m = HTML_COMMENT_RE.search(stripped)
            if m:
                content_in_comment = m.group(1).strip()
                # 看起来像面包屑（含 ' > '）才记录
                if ' > ' in content_in_comment or '&gt;' in content_in_comment:
                    pending_html_breadcrumb = content_in_comment
            # 注释行本身不写入 body（清洗阶段已弃用，避免污染）
            if current is None:
                # H2 之前：忽略
                pass
            else:
                # 不加入 _body_lines，避免污染 content
                pass
            continue

        # ── 检测标题行 ──
        heading_info = parse_heading_line(stripped)
        if heading_info:
            level, raw_heading = heading_info

            # 启发式：超长"标题"实为正文被错误标记为 #
            heading_text_clean = strip_pics(raw_heading).strip()
            if len(heading_text_clean) > 100:
                # 当作正文处理
                if current is not None:
                    current["_body_lines"].append(line)
                else:
                    pre_h2_buffer.append(line)
                pending_html_breadcrumb = None
                continue

            if level == 1:
                # H1 = 产品标题，不创建 section（其文字进入 first_heading）
                close_section()
                if first_heading is None:
                    first_heading = raw_heading
                heading_stack.push(1, clean_heading_text(raw_heading))
                pending_html_breadcrumb = None
                # H1 行内的 PIC 需要保留（如 `# product <PIC:ManualXX_0>`）
                # → 把整行原样写入 pre_h2_buffer，让 intro section 捕获
                h1_pics_in_line = extract_pic_ids(raw_heading)
                if h1_pics_in_line:
                    # 只塞 PIC 标记，避免 H1 文本污染 intro 正文
                    pre_h2_buffer.append(' '.join(f'<PIC:{p}>' for p in h1_pics_in_line))
                continue

            # H2-H6：先关闭当前 section，再开新的
            close_section()
            open_section(level, raw_heading, pending_html_breadcrumb)
            pending_html_breadcrumb = None
            continue

        # ── 普通正文行 ──
        if current is None:
            # 还未进入第一个 H2 / 在 H1 之后
            pre_h2_buffer.append(line)
        else:
            current["_body_lines"].append(line)

    # 收尾
    close_section()

    # ── 处理 pre-H2 buffer：若有内容（含 PIC），合成 intro section ──
    pre_text_raw = '\n'.join(pre_h2_buffer).strip()
    if pre_text_raw:
        pre_content = clean_section_content(pre_text_raw)
        pre_pics = extract_pic_ids(pre_text_raw)
        # 去掉只剩空白或仅 HTML 注释的情况
        body_no_pics = strip_pics(pre_content).strip()
        if (len(body_no_pics) >= 20) or pre_pics:
            intro_section = {
                "heading": "Cover" if language == 'en' else "封面",
                "heading_level": 2,  # 视为 H2 级
                "heading_pics": [],
                "_breadcrumb_path": [],   # path 为空，仅 product_name 一层
                "_html_breadcrumb_raw": None,
                "content": pre_content,
                "pic_ids": pre_pics,
            }
            # 插入到最前面
            sections.insert(0, intro_section)

    # ── 产品名提取 ──
    product_name = extract_product_name(
        first_heading or filepath.stem,
        all_html_comments,
        filename=filepath.name
    )
    product_detail = extract_product_detail(
        first_heading or filepath.stem,
        all_html_comments
    )

    # ── 最终面包屑组装 + 诊断比对 ──
    for sec in sections:
        path = sec.pop("_breadcrumb_path")
        sec["breadcrumb"] = ' > '.join([product_name] + path) if path else product_name

        # 诊断：对比 HTML 注释 vs HeadingStack
        html_raw = sec.pop("_html_breadcrumb_raw")
        if html_raw:
            # 规范化两边后对比
            html_parts = [p.strip() for p in re.split(r'\s*>\s*', html_raw) if p.strip()]
            # 替换根节点为 product_name 后对比
            if html_parts:
                html_parts[0] = product_name
            html_normalized = ' > '.join(html_parts)
            if html_normalized.lower() != sec["breadcrumb"].lower():
                breadcrumb_diffs.append({
                    "manual_id": manual_id,
                    "heading": sec["heading"],
                    "html_breadcrumb": html_normalized,
                    "stack_breadcrumb": sec["breadcrumb"],
                })
        sec["breadcrumb_source"] = "stack_with_html_match" if html_raw else "stack_only"

    # ── 给 section 编号 ──
    for i, sec in enumerate(sections):
        sec["section_id"] = f"{manual_id}_s{i:03d}"

    return {
        "manual_id": manual_id,
        "filename": filepath.name,
        "product_name": product_name,
        "product_detail": product_detail,
        "language": language,
        "total_sections": len(sections),
        "total_pics": len(set(p for s in sections for p in s["pic_ids"])),
        "total_chars": sum(len(s["content"]) for s in sections),
        "sections": sections,
        "_breadcrumb_diffs": breadcrumb_diffs,
    }


# ═══════════════════════════════════════════════════════════
# 8. 全局诊断报告
# ═══════════════════════════════════════════════════════════
def print_diagnostic_summary(manuals: list, images_dir: Path = None):
    print("\n" + "=" * 72)
    print("  全局诊断统计")
    print("=" * 72)

    # ── 1. 面包屑覆盖率 ──
    total_secs = sum(m["total_sections"] for m in manuals)
    empty_bc = sum(1 for m in manuals for s in m["sections"] if not s["breadcrumb"])
    print(f"\n  [1] 面包屑覆盖率")
    print(f"      总 section: {total_secs}  |  空面包屑: {empty_bc}")
    if empty_bc == 0:
        print(f"      ✓ 所有 section 均由 HeadingStack 自动生成面包屑")

    # ── 2. 面包屑深度分布 ──
    depths = []
    for m in manuals:
        for s in m["sections"]:
            depths.append(s["breadcrumb"].count(' > ') + 1)
    if depths:
        depths.sort()
        n = len(depths)
        print(f"\n  [2] 面包屑深度分布")
        print(f"      min={depths[0]}, p25={depths[n//4]}, p50={depths[n//2]}, "
              f"p75={depths[3*n//4]}, p90={depths[int(n*0.9)]}, max={depths[-1]}")

    # ── 3. HeadingStack vs 旧 HTML 注释 差异 ──
    all_diffs = []
    for m in manuals:
        all_diffs.extend(m.get("_breadcrumb_diffs", []))
    print(f"\n  [3] HeadingStack vs 旧 HTML 注释 差异")
    print(f"      共 {len(all_diffs)} 处差异（已采用 HeadingStack 版本）")
    if all_diffs:
        # 按 manual 分组展示前几个
        by_manual = defaultdict(list)
        for d in all_diffs:
            by_manual[d["manual_id"]].append(d)
        for mid, diffs in list(by_manual.items())[:5]:
            print(f"        {mid}: {len(diffs)} 处差异，示例:")
            for d in diffs[:2]:
                print(f"          标题: {d['heading']}")
                print(f"            HTML: {d['html_breadcrumb']}")
                print(f"           Stack: {d['stack_breadcrumb']}")

    # ── 4. 面包屑重复（同一手册内）──
    print(f"\n  [4] 同手册内面包屑重复")
    dup_total = 0
    for m in manuals:
        bc_counts = defaultdict(int)
        for sec in m["sections"]:
            bc_counts[sec["breadcrumb"]] += 1
        dups = {bc: cnt for bc, cnt in bc_counts.items() if cnt > 1}
        if dups:
            dup_total += len(dups)
    print(f"      共 {dup_total} 组重复（section_id 已自增，不影响检索）")

    # ── 5. PIC 命名格式分布 ──
    print(f"\n  [5] PIC 命名格式分布")
    all_pic_ids = set()
    pic_format_counts = defaultdict(int)
    for m in manuals:
        for sec in m["sections"]:
            for pic_id in sec["pic_ids"]:
                all_pic_ids.add(pic_id)
                if re.match(r'^Manual\d+_\d+$', pic_id):
                    pic_format_counts["ManualXX_NN"] += 1
                else:
                    pic_format_counts["产品名_NN"] += 1
    for fmt, cnt in sorted(pic_format_counts.items(), key=lambda x: -x[1]):
        print(f"      {fmt}: {cnt} 个")
    print(f"      去重后总 PIC 数: {len(all_pic_ids)}")

    # ── 6. 标题行 PIC 统计 ──
    heading_pic_total = sum(len(s["heading_pics"]) for m in manuals for s in m["sections"])
    print(f"\n  [6] 标题行内 PIC 收编")
    print(f"      共 {heading_pic_total} 个 PIC 来自标题行（已归入对应 section 的 pic_ids）")

    # ── 7. PIC 文件匹配 ──
    print(f"\n  [7] PIC 文件匹配率")
    if images_dir and images_dir.exists():
        existing = set(f.stem for f in images_dir.iterdir() if f.is_file())
        matched = sum(1 for p in all_pic_ids if p in existing)
        unmatched = all_pic_ids - existing
        print(f"      引用: {len(all_pic_ids)}  |  匹配: {matched}  |  未匹配: {len(unmatched)}")
        if unmatched:
            print(f"      未匹配 PIC ID（前10）：")
            for pid in sorted(unmatched)[:10]:
                print(f"        - {pid}")
    else:
        print(f"      ⚠ images 目录不存在，跳过文件匹配")
        print(f"      引用 PIC 总数: {len(all_pic_ids)}")

    print("\n" + "=" * 72)


def print_per_manual_summary(manuals: list):
    """逐本简表。"""
    print("\n" + "=" * 72)
    print(f"  {'Manual':<10} {'Lang':<5} {'#Sec':<6} {'#PIC':<6} {'#Char':<8} {'Product':<20}")
    print("=" * 72)
    for m in manuals:
        print(f"  {m['manual_id']:<10} {m['language']:<5} {m['total_sections']:<6} "
              f"{m['total_pics']:<6} {m['total_chars']:<8} {m['product_name'][:20]:<20}")
    print("=" * 72)


def print_sample_sections(manual: dict, n: int = 5):
    print(f"\n  抽样: {manual['manual_id']} - {manual['product_name']}（前 {n} 个 section）")
    print("  " + "-" * 68)
    for sec in manual["sections"][:n]:
        print(f"  [{sec['section_id']}] L{sec['heading_level']} | "
              f"{sec['heading'][:40]}")
        print(f"    BC: {sec['breadcrumb']}")
        print(f"    PICs: {sec['pic_ids'][:4]}{'…' if len(sec['pic_ids'])>4 else ''}")
        preview = sec['content'][:80].replace('\n', ' ↵ ')
        print(f"    Body: {preview}...")
        print()


# ═══════════════════════════════════════════════════════════
# 9. 主函数
# ═══════════════════════════════════════════════════════════
def main():
    print(f"[Step 2 v2] 解析手册（HeadingStack 自动重建面包屑）...")
    print(f"  手册目录: {MANUALS_DIR}")

    md_files = sorted(MANUALS_DIR.glob("*.md"))
    if not md_files:
        print(f"\n  [ERROR] {MANUALS_DIR} 中无 .md 文件")
        sys.exit(1)

    print(f"  找到 {len(md_files)} 个手册\n")

    parsed_manuals = []
    for f in md_files:
        try:
            m = parse_manual(f)
            parsed_manuals.append(m)
        except Exception as e:
            print(f"  [ERROR] 解析失败: {f.name} — {e}")
            raise

    # ── 保存主输出（去掉诊断字段） ──
    PARSED_MANUALS_FILE.parent.mkdir(parents=True, exist_ok=True)
    main_output = []
    diff_report = []
    for m in parsed_manuals:
        diff_report.extend(m.get("_breadcrumb_diffs", []))
        m_clean = {k: v for k, v in m.items() if not k.startswith("_")}
        main_output.append(m_clean)
    with open(PARSED_MANUALS_FILE, 'w', encoding='utf-8') as f:
        json.dump(main_output, f, ensure_ascii=False, indent=2)
    print(f"\n  ✓ 主输出: {PARSED_MANUALS_FILE}")

    # ── 保存诊断报告 ──
    diff_file = PARSED_MANUALS_FILE.parent / "breadcrumb_diff_report.json"
    with open(diff_file, 'w', encoding='utf-8') as f:
        json.dump({
            "total_diffs": len(diff_report),
            "by_manual": {
                m["manual_id"]: len(m.get("_breadcrumb_diffs", []))
                for m in parsed_manuals if m.get("_breadcrumb_diffs")
            },
            "diffs": diff_report,
        }, f, ensure_ascii=False, indent=2)
    print(f"  ✓ 面包屑差异报告: {diff_file}")

    # ── 打印汇总 ──
    print_per_manual_summary(parsed_manuals)
    images_dir = IMAGES_DIR if IMAGES_DIR.exists() else None
    print_diagnostic_summary(parsed_manuals, images_dir)

    # 抽样
    for m in parsed_manuals[:2]:
        print_sample_sections(m, n=4)

    print(f"\n[Step 2] 完成! 共解析 {len(parsed_manuals)} 个手册。")


if __name__ == "__main__":
    main()
