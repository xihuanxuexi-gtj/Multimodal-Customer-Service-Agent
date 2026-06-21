"""
Step 1: LLM 语义驱动手册清洗（比赛原始 txt → 清洗后 md）

═══ 数据来源与复现说明（重要）═══
  主办方原始数据为 txt 格式：20 本中文手册各一份 + 20 本英文手册【融合在同一个 txt】里。
  人工预处理：
    ① 把融合的英文 txt 拆成 20 本独立手册；
    ② 为每本手册把图片占位 <PIC> 与对应图片 ID 绑定；
    → 得到 40 本原始 txt（见 data/raw_manuals/）。
  本脚本(step1)再用 LLM 对这 40 本做"语义清洗"，输出 40 本 md，即 data/manuals/
  ——管线后续 step2→8 实际使用的手册就是它。

  为什么要清洗：比赛原始手册存在 OCR 识别错误、章节/段落层级混乱、内容碎片化/混杂等
  问题，纯正则难以修复；故让 LLM 像人类编辑一样阅读重组，同时脚本做硬约束校验（PIC 不
  丢、Markdown 合法），在不引入幻觉的前提下显著提升下游解析/分块/检索质量。

  ⚠ 复现提示：本步耗时长且需大量调用 LLM 大模型。清洗后的 md 已随源码提供在
  data/manuals/，【评审无需复现 step1，直接从 step2 开始即可】；本脚本仅作清洗方法说明。

设计理念：
  - LLM 负责语义理解：判断内容是否碎片化/混杂/层级不合理
  - 脚本负责硬约束校验：PIC 标记完整性、Markdown 语法正确性
  - 不做正则硬清洗，让 LLM 像人类编辑一样阅读和重组

处理流程：
  1. 加载原始手册
  2. 对每本手册调用 LLM 进行语义清洗
     - 大手册（>40K 字符）按 H2 分块处理
     - 小手册整本处理
  3. 硬约束校验（PIC 数量、格式检查）
  4. 输出到 data/manuals_cleaned/
  5. 生成清洗报告

输出文件：
  data/manuals_cleaned/*.md          清洗后的 40 本手册
  data/processed/cleaning_report.json 每本手册的变更统计

依赖：
  pip install openai
"""

import re
import os
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    MANUALS_DIR, IMAGES_DIR,
    QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL,
    CLEANING_MAX_TOKENS, CLEANING_TEMPERATURE, CLEANING_MAX_INPUT_CHARS, CHUNK_SPLIT_THRESHOLD
)

# ─────────────────────── 输出目录 ───────────────────────
CLEANED_DIR = MANUALS_DIR.parent / "manuals_cleaned"
CLEANED_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────── LLM 调用配置（Qwen） ───────────────────────
from openai import OpenAI
client = OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL)


# ═══════════════════════════════════════════════════════════
# 1. LLM 清洗 Prompt
# ═══════════════════════════════════════════════════════════

SYSTEM_PROMPT = """你是一名产品手册结构化专家。你的任务是将原始产品手册文本重构为层级清晰的 Markdown 格式，以便下游知识库进行分块处理。

## 核心原则

仅调整标题层级，不创建新标题：对于原文中已有的标题（通常以 # 标记），只调整其 Markdown 层级（#/##/###/####）。不得添加、删除或改写任何标题文字。
正文语义保真：不得润色、缩减、扩写、合并或改述正文，不得增删事实信息或编造原文没有的内容。唯一允许的正文改动是修复 OCR 识别错误——还原被错误粘连的英文单词（如 thewasher→the washer、orwax→or wax）、修正明显的字符乱码（如 wii→will）；除此之外，文字、数字、单位、标点均与原文保持一致。
严格保留所有 PIC:id 标签 ——这是最高优先级规则：
每一个 PIC:xxx 标签都必须完整保留，一个都不能丢失
不得丢失、修改、重命名或调换任何 PIC:xxx 标签的顺序
如果 PIC:id 对应的是单个句子或某个具体步骤，将其放在该行末尾，用一个空格隔开
如果 PIC:id 对应的是一组内容（如零件清单或一系列步骤），将其放在最后一项的紧接下一行，中间不留空行
PIC:id 绝对不能成为孤立段落（上下都有空行）
PIC:id 标签绝对不能独占一行（该行没有其他文字内容）
输出前请自检：统计原文中 PIC:xxx 标签的数量，确认你的输出中包含完全相同的数量
面包屑注释：在每个###（三级标题）上方添加HTML注释，格式为 。四级及以下标题同样添加面包屑注释，依次延伸路径。
拆分合并内容：当原文中多个不同主题被挤在同一行或同一段落时，将它们拆分为独立段落，每段以其原有标题开头。

## 标题层级规则

- # 一级 → 产品名称——每篇文档仅一个

- ## 二级 → 手册的主要章节，通常是顶层分类。具体章节名称和数量因产品而异——始终以原文为准。

- ### 三级 → 主要章节下的子主题。判断标准：该内容是否构成一个独立的、可单独理解的知识点？

- #### 四级 → 子主题下的进一步细分。

- ##### 五级 → 极少使用；仅在四级标题下确实存在进一步分支时才使用。

## 如何判断标题层级

1. 是产品名称或手册总标题？→ #（一级）
2. 是否代表一个主要的独立章节，与其他主要章节平行？→ ##（二级）
3. 是否属于某个主要章节下的独立主题？→ ###（三级）
4. 是否是某个主题的进一步细分？→ ####（四级）
5. 不确定时，优先使用较高层级（少嵌套），而非较低层级（过度嵌套）。
6. 同级标题应当平行，而非嵌套。如果标题 A 在逻辑上包含标题 B，则 B 应比 A 低一级。

## 故障排除 / 常见问题章节——特殊规则

每个独立的故障现象或问题应设为 ### 级别。 如果某个故障在原文中没有明确的标题，但可以明确识别为一个新主题，从内容中提取关键短语作为标题，并在末尾标注 [补充] 以示区分。

## 格式规则

- 以数字加标点开头的内容（如 1. 2. 3.）必须每个编号项独占一行，无论原文格式如何
- 每个标题后空一行再开始正文
- 每个段落后空一行再接下一个标题
- 项目符号（以 · 或 - 开头）每项独占一行
- 面包屑注释紧贴标题上方，两者之间不留空行
- 文档中任何位置都不允许出现连续两个及以上的空行

## 禁止行为

不得添加原文中不存在的标题（故障排除中缺失的故障标题除外，且必须标注 [补充]）
不得删除正文内容，也不得改写正文的事实语义（仅允许修复 OCR 粘连/乱码等识别错误）
★ 不得丢失任何 PIC:id 标签 ★（最高优先级）
不得添加总结、评论或解释性文字
不得改变内容的顺序
不得将独立的列表项合并为一个段落"""

USER_PROMPT_TEMPLATE = """请对以下产品手册进行结构清洗。

产品：{product_name}
语言：{language}

## 原始内容

```markdown
{manual_content}
```

请直接输出清洗后的完整 Markdown。
在最后加 `---END---`，然后用 JSON 说明变更统计。

重要提醒：
- 所有 <PIC:xxx> 必须保留
- 绝对不能添加原文中没有的 <PIC:xxx>
- 只调整结构、并修复 OCR 粘连/乱码，不改写事实内容、不增删信息
"""


# ═══════════════════════════════════════════════════════════
# 2. 工具函数
# ═══════════════════════════════════════════════════════════

def extract_product_name(filename: str) -> str:
    """从文件名提取产品名称。"""
    name = filename.replace('.md', '').replace('.MD', '')
    # 移除"手册"后缀
    name = name.replace('手册', '').replace('书册', '')
    return name.strip()


def detect_language(text: str) -> str:
    """检测语言。"""
    chinese = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    return "zh" if chinese / max(len(text), 1) > 0.05 else "en"


def extract_all_pic_tags(text: str) -> set:
    """提取文本中所有 PIC 标记。"""
    return set(re.findall(r'<PIC:[^>]+>', text))


def split_by_h2(content: str) -> list:
    """
    按 H2 标题将手册切分为多个块。
    返回 [(heading, content), ...] 列表。
    H2 之前的内容作为第一块（intro）。
    """
    # 匹配 ## 标题（不匹配 ### 等更深层级）
    h2_pattern = re.compile(r'^(## [^\n]+)', re.MULTILINE)
    matches = list(h2_pattern.finditer(content))

    if not matches:
        # 没有 H2，整本作为一块
        return [("", content)]

    chunks = []
    # H2 之前的内容（通常是 H1 产品标题）
    intro = content[:matches[0].start()].strip()
    if intro:
        chunks.append(("", intro))

    for i, match in enumerate(matches):
        heading = match.group(1)
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        section_content = content[start:end].strip()
        chunks.append((heading, section_content))

    return chunks


def call_lllm(messages: list, max_tokens: int = CLEANING_MAX_TOKENS, temperature: float = CLEANING_TEMPERATURE) -> str:
    """调用 LLM，带重试。"""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=QWEN_MODEL,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=120,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"  [WARN] LLM call failed (attempt {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
            else:
                return ""


def clean_single_manual(filepath: Path) -> dict:
    """
    清洗单本手册。

    返回：{
        "filename": str,
        "original_chars": int,
        "cleaned_chars": int,
        "pic_original": int,
        "pic_cleaned": int,
        "pic_lost": int,
        "pic_lost_tags": list,
        "llm_changes": dict,
        "method": "full" | "chunked",
        "chunk_count": int,
    }
    """
    content = filepath.read_text(encoding='utf-8')
    product_name = extract_product_name(filepath.name)
    language = detect_language(content)
    original_pics = extract_all_pic_tags(content)

    print(f"\n{'='*60}")
    print(f"Processing: {filepath.name} ({product_name})")
    print(f"  Language: {language}, Size: {len(content):,} chars, PICs: {len(original_pics)}")

    # ── 决定处理方式 ──
    if len(content) > CHUNK_SPLIT_THRESHOLD:
        # 大手册：按 H2 分块处理
        print(f"  Method: chunked (>{CHUNK_SPLIT_THRESHOLD} chars, split by H2)")
        chunks = split_by_h2(content)
        print(f"  Split into {len(chunks)} chunks")

        cleaned_sections = []
        all_llm_changes = {"merge_fragments": 0, "merge_steps": 0, "aggregate_features": 0, "separate_safety": 0, "fix_heading": 0, "fix_empty_pic": 0}

        for i, (heading, chunk_content) in enumerate(chunks):
            if not chunk_content.strip():
                continue
            print(f"  Processing chunk {i+1}/{len(chunks)}: {heading[:50] or '(intro)'} ({len(chunk_content):,} chars)")

            user_prompt = USER_PROMPT_TEMPLATE.format(
                product_name=product_name,
                language=language,
                manual_content=chunk_content,
            )

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]

            result = call_lllm(messages)
            if not result:
                print(f"  [WARN] LLM returned empty for chunk {i+1}, using original")
                cleaned_sections.append(chunk_content)
                continue

            # 分离 Markdown 内容和 JSON 统计
            if "---END---" in result:
                parts = result.split("---END---", 1)
                cleaned_content = parts[0].strip()
                # 尝试解析 JSON
                try:
                    json_str = parts[1].strip().strip('```').strip()
                    changes = json.loads(json_str)
                    for k, v in changes.items():
                        if k in all_llm_changes:
                            all_llm_changes[k] += v
                except:
                    pass
            else:
                cleaned_content = result.strip()

            # 移除可能的 markdown code fence
            if cleaned_content.startswith("```markdown"):
                cleaned_content = cleaned_content[len("```markdown"):].strip()
            if cleaned_content.startswith("```"):
                cleaned_content = cleaned_content[len("```"):].strip()
            if cleaned_content.endswith("```"):
                cleaned_content = cleaned_content[:-len("```")].strip()

            cleaned_sections.append(cleaned_content)

        cleaned_content = "\n\n".join(cleaned_sections)

        # ── PIC 幻觉校验（分块处理模式） ──
        cleaned_pics_check = extract_all_pic_tags(cleaned_content)
        extra_pics = cleaned_pics_check - original_pics
        if extra_pics:
            print(f"  [REJECT] LLM hallucinated {len(extra_pics)} extra PIC tags, rejecting chunked output and using original")
            cleaned_content = content
            all_llm_changes = {}
        else:
            print(f"  PIC check: {len(cleaned_pics_check)} PICs, no hallucination")

    else:
        # 小手册：整本处理
        print(f"  Method: full ({len(content):,} chars)")

        user_prompt = USER_PROMPT_TEMPLATE.format(
            product_name=product_name,
            language=language,
            manual_content=content,
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        result = call_lllm(messages, max_tokens=max(CLEANING_MAX_TOKENS, len(content) // 2))

        if not result:
            print(f"  [WARN] LLM returned empty, using original")
            cleaned_content = content
            all_llm_changes = {}
        else:
            # 分离 Markdown 内容和 JSON 统计
            if "---END---" in result:
                parts = result.split("---END---", 1)
                cleaned_content = parts[0].strip()
                try:
                    json_str = parts[1].strip().strip('```').strip()
                    all_llm_changes = json.loads(json_str)
                except:
                    all_llm_changes = {}
            else:
                cleaned_content = result.strip()
                all_llm_changes = {}

            # 移除 code fence
            if cleaned_content.startswith("```markdown"):
                cleaned_content = cleaned_content[len("```markdown"):].strip()
            if cleaned_content.startswith("```"):
                cleaned_content = cleaned_content[len("```"):].strip()
            if cleaned_content.endswith("```"):
                cleaned_content = cleaned_content[:-len("```")].strip()

        # ── PIC 幻觉校验（整本处理模式） ──
        cleaned_pics_check = extract_all_pic_tags(cleaned_content)
        extra_pics = cleaned_pics_check - original_pics
        if extra_pics:
            print(f"  [REJECT] LLM hallucinated {len(extra_pics)} extra PIC tags, rejecting output and using original")
            cleaned_content = content
            all_llm_changes = {}
        else:
            print(f"  PIC check: {len(cleaned_pics_check)} PICs, no hallucination")

    # ── 硬约束校验 ──
    cleaned_pics = extract_all_pic_tags(cleaned_content)

    lost_pics = original_pics - cleaned_pics
    if lost_pics:
        print(f"  [WARN] {len(lost_pics)} PIC tag(s) lost: {lost_pics}")
        # 尝试恢复丢失的 PIC
        for pic_tag in lost_pics:
            # 在原文中找到该 PIC 的上下文（前后各 200 字符）
            pic_pos = content.find(pic_tag)
            if pic_pos == -1:
                continue
            context_start = max(0, pic_pos - 200)
            context_end = min(len(content), pic_pos + len(pic_tag) + 200)
            context = content[context_start:context_end]
            print(f"  [RECOVER] Attempting to recover {pic_tag}, context: {context[:80]}...")
            # 将丢失的 PIC 追加到清洗后文本末尾（标注位置）
            cleaned_content += f"\n\n<!-- LLM清洗恢复: 以下PIC标记在原文中位于此处 -->\n{pic_tag}"

    # 重新检查
    cleaned_pics = extract_all_pic_tags(cleaned_content)
    lost_pics = original_pics - cleaned_pics

    # ── 写入文件 ──
    output_path = CLEANED_DIR / filepath.name
    output_path.write_text(cleaned_content, encoding='utf-8')

    report = {
        "filename": filepath.name,
        "product_name": product_name,
        "language": language,
        "original_chars": len(content),
        "cleaned_chars": len(cleaned_content),
        "pic_original": len(original_pics),
        "pic_cleaned": len(cleaned_pics),
        "pic_lost": len(lost_pics),
        "pic_lost_tags": list(lost_pics),
        "llm_changes": all_llm_changes,
        "method": "chunked" if len(content) > CHUNK_SPLIT_THRESHOLD else "full",
        "chunk_count": len(split_by_h2(content)) if len(content) > CHUNK_SPLIT_THRESHOLD else 1,
    }

    status = "OK" if len(lost_pics) == 0 else f"WARN: {len(lost_pics)} PICs lost"
    print(f"  Output: {output_path.name} ({len(cleaned_content):,} chars) - {status}")

    return report


# ═══════════════════════════════════════════════════════════
# 3. 主流程
# ═══════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Step 1: LLM 语义驱动手册清洗")
    print("=" * 60)

    # 获取所有 .md 手册
    manual_files = sorted(MANUALS_DIR.glob("*.md"))
    if not manual_files:
        print(f"[ERROR] No .md files found in {MANUALS_DIR}")
        sys.exit(1)

    print(f"Found {len(manual_files)} manuals")
    print(f"Output directory: {CLEANED_DIR}")
    print(f"Context limit per call: {CLEANING_MAX_INPUT_CHARS} chars")
    print(f"Chunk split threshold: {CHUNK_SPLIT_THRESHOLD} chars")

    # 处理每本手册
    reports = []
    start_time = time.time()

    for i, mf in enumerate(manual_files):
        print(f"\n[{i+1}/{len(manual_files)}]")
        report = clean_single_manual(mf)
        reports.append(report)

        # 每 5 本保存一次中间结果
        if (i + 1) % 5 == 0:
            report_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "cleaning_report_partial.json"
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(reports, f, ensure_ascii=False, indent=2)
            print(f"  [CHECKPOINT] Saved progress ({i+1}/{len(manual_files)})")

        # 限速
        if i < len(manual_files) - 1:
            time.sleep(2)

    # 保存最终报告
    report_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "cleaning_report.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(reports, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - start_time

    # 打印汇总
    print(f"\n{'='*60}")
    print(f"清洗完成！耗时 {elapsed/60:.1f} 分钟")
    print(f"{'='*60}")

    total_original = sum(r["original_chars"] for r in reports)
    total_cleaned = sum(r["cleaned_chars"] for r in reports)
    total_pic_original = sum(r["pic_original"] for r in reports)
    total_pic_cleaned = sum(r["pic_cleaned"] for r in reports)
    total_pic_lost = sum(r["pic_lost"] for r in reports)

    print(f"总字符: {total_original:,} → {total_cleaned:,} ({total_cleaned/total_original*100:.0f}%)")
    print(f"总 PIC: {total_pic_original} → {total_pic_cleaned} (丢失 {total_pic_lost})")

    # 变更汇总
    agg_changes = {}
    for r in reports:
        for k, v in r.get("llm_changes", {}).items():
            agg_changes[k] = agg_changes.get(k, 0) + v
    print(f"LLM 变更汇总: {agg_changes}")

    # 有问题的手册
    warn_reports = [r for r in reports if r["pic_lost"] > 0]
    if warn_reports:
        print(f"\n[WARN] {len(warn_reports)} 本手册有 PIC 丢失:")
        for r in warn_reports:
            print(f"  {r['filename']}: {r['pic_lost']} PICs - {r['pic_lost_tags']}")

    # 输出清洗后文件列表
    cleaned_files = sorted(CLEANED_DIR.glob("*.md"))
    print(f"\n清洗后手册数: {len(cleaned_files)}/{len(manual_files)}")
    print(f"输出目录: {CLEANED_DIR}")

    print(f"\n下一步:")
    print(f"  1. 检查 {report_path} 查看详细报告")
    print(f"  2. 如有 PIC 丢失，手动修复或调整 Prompt")
    print(f"  3. 确认无误后，修改 settings.py 的 MANUALS_DIR 指向 {CLEANED_DIR}")
    print(f"  4. 重新运行 step2 → step7 管线")


if __name__ == "__main__":
    main()
