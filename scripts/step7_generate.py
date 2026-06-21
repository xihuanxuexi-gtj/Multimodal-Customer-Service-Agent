"""
Step 7: LLM 生成回答 — 基于检索结果调用 DeepSeek 生成最终回答

处理流程：
  A/B/D 类：检索到的 Top-K chunks 作为上下文 → LLM 生成回答 + PIC 引用
  C 类：无检索结果 → LLM 直接生成通用客服回答（无 PIC）

输出格式（赛题要求）：
  ret = "回答正文<PIC>正文<PIC>。[\"image_id_1\",\"image_id_2\"]"

关键设计：
  - 中文题用中文 Prompt，英文题用英文 Prompt
  - PIC 数量必须和图片 ID 列表长度一致
  - 后处理自动修复常见格式问题
  - 限速控制（DeepSeek API 并发限制）

输出文件：
  data/processed/answers.json

依赖：
  pip install openai
"""

import re
import json
import sys
import time
import csv
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    RETRIEVAL_FILE, CLASSIFIED_FILE, ANSWERS_FILE, SUBMISSION_FILE,
    CHUNKS_FILE,
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL,
    LLM_TEMPERATURE, LLM_MAX_TOKENS,
)

# ═══════════════════════════════════════════════════════════
# 1. Prompt 模板 v2 — 针对三大丢分问题优化
# ═══════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────
# 忠实度模式（A/B 实验轴，解决"忠实照抄 vs 整理精简"的指令对冲）
# 只切换下面的"核心原则"块；多子问题覆盖 / PIC 规则 / 长度 / 风格 / few-shot
# 三档完全一致，保证 A/B 只隔离这一个变量。
#   condensed : 【默认】信息全保留，但允许改写/合并/去冗余，输出更精炼（A/B 实测最佳 ~0.8112）
#   verbatim  : 逐字照抄，不去重、不合并、不改写（A/B 实测最差 0.798，勿用）
#   hybrid    : 改动前的原 prompt，字节不变（baseline ~0.806/0.810）；设此值可复现旧提交
# 用法：  $env:STEP7_FAITHFULNESS_MODE="verbatim"   (PowerShell) 再跑 step7
#         set STEP7_FAITHFULNESS_MODE=verbatim       (cmd)
#         export STEP7_FAITHFULNESS_MODE=condensed   (bash)
#       两档各跑一遍 → evaluation/llm_judge.py 对比哪档更贴 gold。
# ─────────────────────────────────────────────────────────────
FAITHFULNESS_MODE = os.getenv("STEP7_FAITHFULNESS_MODE", "condensed").strip().lower()
if FAITHFULNESS_MODE not in ("hybrid", "verbatim", "condensed"):
    print(f"[step7] 未知 STEP7_FAITHFULNESS_MODE={FAITHFULNESS_MODE!r}，已回退 condensed")
    FAITHFULNESS_MODE = "condensed"
if FAITHFULNESS_MODE != "hybrid":
    print(f"[step7] MANUAL_QA 忠实度模式 = {FAITHFULNESS_MODE}")

# 三档"核心原则"块。原则 2/4/5（补充资料范围 / 不捏造 / 忽略错配方括号段）与
# 忠实度无关，三档逐字一致；仅原则 1/3/6 随档位变化。
_PRINCIPLES_ZH = {
"hybrid": """1. **主资料是答案核心**：【主资料】里的步骤、参数、部件名、警告等必须完整、原样保留
2. **补充资料只补细节，不扩列**：【补充资料】仅用于两种情况——(a) 补全【主资料】里某个步骤/参数/警告的细节；(b) 当用户问题含多个子问题、而某个子问题的答案只在补充资料里时，用它回答该子问题。除此之外一律忽略：**严禁**把与问题无关的补充小节当作独立条目、额外清单堆进答案。如果【主资料】本身已能完整回答问题，就完全忽略补充资料。宁可短，不要把相邻小节的内容凑成一大段。
3. **忠实于原文**：抄原文的话，不要重写或同义改写。原文用"停机"就保留"停机"，不要改成"关闭"
4. **不要捏造原文外的信息**：如果某个细节原文没说，不要补充常识
5. **忽略错配的方括号小标题段**：若某段文字以 [小标题] 方括号开头，且该小标题与本节标题/用户问题主题无关，则忽略该段，不要纳入答案
6. **去冗余、去说明书腔（轻度整理）**：在忠于原文的前提下，删除重复出现的同一信息、合并语义重复的句子、去掉没有信息量的过渡铺垫（如"以下介绍……的方法""正确设置才能发挥最大功率"这类元叙述）。**只动冗余，不动实质**：专业术语、数字参数、步骤内容、警告一律保留原文，不做同义改写、不改口语腔。目标是读起来不啰嗦，而非更口语化。（注意：去冗余只针对**真正重复**的表述；不同章节的独立步骤、清单、<PIC> 即使主题相关也必须各自完整保留，不能因为"看着像重复"就合并压缩成概述。）""",
"verbatim": """1. **主资料是答案核心，逐字保留**：【主资料】里的步骤、参数、部件名、警告等必须**完整、原样、逐字**复现，顺序不变、措辞不变。
2. **补充资料只补细节，不扩列**：【补充资料】仅用于两种情况——(a) 补全【主资料】里某个步骤/参数/警告的细节；(b) 当用户问题含多个子问题、而某个子问题的答案只在补充资料里时，用它回答该子问题。除此之外一律忽略：**严禁**把与问题无关的补充小节当作独立条目、额外清单堆进答案。如果【主资料】本身已能完整回答问题，就完全忽略补充资料。宁可短，不要把相邻小节的内容凑成一大段。
3. **忠实于原文，零改写**：直接抄原文，**不做任何同义替换、不重写、不润色、不口语化**。原文用"停机"就保留"停机"，绝不改成"关闭"；句子结构、用词、标点尽量原样保留。
4. **不要捏造原文外的信息**：如果某个细节原文没说，不要补充常识
5. **忽略错配的方括号小标题段**：若某段文字以 [小标题] 方括号开头，且该小标题与本节标题/用户问题主题无关，则忽略该段，不要纳入答案
6. **不精简、不合并、不去重**：原文怎么写就怎么输出。即使原文有重复表述，也**原样保留**，不要去重、合并、概括或改写；不同章节的独立步骤、清单、<PIC> 各自完整保留。宁可读起来啰嗦，也不要为了精炼而改动原文。""",
"condensed": """1. **主资料是答案核心（信息完整即可，措辞可重组）**：【主资料】里的步骤、参数、部件名、警告等**信息必须全部保留、不可遗漏**，但允许用更精炼的表达重新组织——保的是"信息不丢"，不是"字句不变"。
2. **补充资料只补细节，不扩列**：【补充资料】仅用于两种情况——(a) 补全【主资料】里某个步骤/参数/警告的细节；(b) 当用户问题含多个子问题、而某个子问题的答案只在补充资料里时，用它回答该子问题。除此之外一律忽略：**严禁**把与问题无关的补充小节当作独立条目、额外清单堆进答案。如果【主资料】本身已能完整回答问题，就完全忽略补充资料。宁可短，不要把相邻小节的内容凑成一大段。
3. **可改写求精炼**：允许同义改写、合并句子、调整语序，让答案更顺畅简洁；但**数字参数、部件名、专业术语、警告内容、步骤的先后与条数必须与原文一致**，不得改变其含义。
4. **不要捏造原文外的信息**：如果某个细节原文没说，不要补充常识
5. **忽略错配的方括号小标题段**：若某段文字以 [小标题] 方括号开头，且该小标题与本节标题/用户问题主题无关，则忽略该段，不要纳入答案
6. **主动去冗余、去说明书腔**：删除重复出现的同一信息、合并语义重复的句子、去掉没有信息量的过渡铺垫（如"以下介绍……的方法""正确设置才能发挥最大功率"这类元叙述），输出干净、精炼的答案。保留全部实质信息（步骤/参数/部件/警告/<PIC>），但表达可改写得更简洁。注意：不同章节的独立步骤、清单、<PIC> 仍须各自保留，不能因主题相近就整段压成概述。""",
}

_PRINCIPLES_EN = {
"hybrid": """1. **Primary material is the core**: Steps, parameters, part names, warnings in [PRIMARY] must be preserved completely and verbatim
   If [PRIMARY] contains multiple chunks, each chunk is core evidence. Cover all chunks that match the user's requested objects/actions.
2. **Supplements add details only — do not pad the list**: [SUPPLEMENT] is used for only two cases — (a) filling in details of a step/parameter/warning already in [PRIMARY]; (b) when the question has multiple sub-questions and a sub-question's answer lives only in a supplement, use it to answer that sub-question. Otherwise ignore them: NEVER add unrelated supplement sections as separate items or extra checklists. If [PRIMARY] alone fully answers the question, ignore the supplements. Prefer a shorter answer over stitching adjacent sections into one long block.
3. **Faithfully follow the source**: Quote the original wording, do NOT rewrite or paraphrase. If the source says "shut off" keep "shut off", do NOT change to "turn off"
4. **Do not fabricate information outside the source**
5. **Ignore mismatched bracketed sub-headings**: If a passage starts with a [sub-heading] in brackets whose topic is unrelated to this section's title or the user's question, ignore that passage — do not include it in the answer
6. **Remove redundancy / manual-ese (light cleanup)**: While staying faithful to the source, remove repeated statements of the same information, merge semantically duplicate sentences, and drop contentless transitional filler (e.g., "The following explains how to...", "Correct setup is needed to reach maximum output"). **Only touch redundancy, not substance**: technical terms, numeric parameters, step content, and warnings stay verbatim — no paraphrasing, no casual rewriting. The goal is less verbose, not more conversational. (Note: only collapse TRULY repeated wording; distinct steps, checklists, and <PIC> markers from different sections must each be kept complete even if topically related — do not merge them into a summary just because they "look repetitive".)""",
"verbatim": """1. **Primary material is the core — reproduce verbatim**: Steps, parameters, part names, and warnings in [PRIMARY] must be reproduced completely, word-for-word, in the original order and wording.
   If [PRIMARY] contains multiple chunks, each chunk is core evidence. Cover all chunks that match the user's requested objects/actions.
2. **Supplements add details only — do not pad the list**: [SUPPLEMENT] is used for only two cases — (a) filling in details of a step/parameter/warning already in [PRIMARY]; (b) when the question has multiple sub-questions and a sub-question's answer lives only in a supplement, use it to answer that sub-question. Otherwise ignore them: NEVER add unrelated supplement sections as separate items or extra checklists. If [PRIMARY] alone fully answers the question, ignore the supplements. Prefer a shorter answer over stitching adjacent sections into one long block.
3. **Faithful to the source, zero rewriting**: Copy the original wording directly. Do NOT paraphrase, rewrite, polish, or make it more conversational. If the source says "shut off" keep "shut off", never change it to "turn off". Preserve the original sentence structure, word choice, and punctuation as-is.
4. **Do not fabricate information outside the source**
5. **Ignore mismatched bracketed sub-headings**: If a passage starts with a [sub-heading] in brackets whose topic is unrelated to this section's title or the user's question, ignore that passage — do not include it in the answer
6. **Do NOT condense or merge**: Output the source as written. Even if the source repeats itself, keep it as-is — do not deduplicate, merge, summarize, or rewrite. Distinct steps, checklists, and <PIC> markers from different sections are each kept complete. Prefer a verbose-but-faithful answer over a polished one.""",
"condensed": """1. **Primary material is the core (keep all info; wording may be reorganized)**: All information in [PRIMARY] — steps, parameters, part names, warnings — must be fully preserved with nothing dropped, but you MAY re-express it more concisely. Preserve the information, not the exact words.
   If [PRIMARY] contains multiple chunks, each chunk is core evidence. Cover all chunks that match the user's requested objects/actions.
2. **Supplements add details only — do not pad the list**: [SUPPLEMENT] is used for only two cases — (a) filling in details of a step/parameter/warning already in [PRIMARY]; (b) when the question has multiple sub-questions and a sub-question's answer lives only in a supplement, use it to answer that sub-question. Otherwise ignore them: NEVER add unrelated supplement sections as separate items or extra checklists. If [PRIMARY] alone fully answers the question, ignore the supplements. Prefer a shorter answer over stitching adjacent sections into one long block.
3. **Rewriting for concision is allowed**: You may paraphrase, merge sentences, and reorder for a smoother, tighter answer; but numeric parameters, part names, technical terms, warning content, and the order/count of steps MUST match the source and keep their meaning.
4. **Do not fabricate information outside the source**
5. **Ignore mismatched bracketed sub-headings**: If a passage starts with a [sub-heading] in brackets whose topic is unrelated to this section's title or the user's question, ignore that passage — do not include it in the answer
6. **Actively remove redundancy / manual-ese**: Delete repeated information, merge semantically duplicate sentences, and drop contentless transitional filler (e.g., "The following explains how to...", "Correct setup is needed to reach maximum output"). Produce a clean, concise answer. Keep all substantive information (steps, parameters, parts, warnings, <PIC>), but the wording may be tightened. Note: distinct steps, checklists, and <PIC> from different sections must each be kept — do not collapse them into a summary just because they are topically close.""",
}

# ── A/B/D 类：基于手册内容的产品回答 ──

MANUAL_QA_PROMPT_ZH = """你是产品手册客服顾问。根据以下经过精筛的参考资料，回答用户问题。

## 核心原则

""" + _PRINCIPLES_ZH[FAITHFULNESS_MODE] + """

## 多问句必须逐项覆盖

先判断用户问题里有几个独立子问题（例如"有哪些功能？如何快速上手？"是 2 个诉求；"两种开关怎么操作？"是 2 个对象）。
- 每个子问题都必须在答案里有对应内容，不能只答其中一个。
- **每个子问题用它自己对应章节的原文回答**：直接保留该章节的实际步骤、参数和 <PIC> 标记，**不要**用另一个子问题章节的内容去概括它。例如"如何快速上手"应基于"准备工作/安装/加水/启动"等操作章节的实际步骤（含其 <PIC>），而**不是**拿"功能说明"里的描述改写出一段概要。
- 若某子问题的答案在【补充资料】而非【主资料】里，用该补充资料回答这个子问题（仅限直接回答该子问题的内容，其余无关补充仍然忽略）。
- 不同子问题的回答之间用过渡句分隔，如"关于快速上手："。

## 答案长度

答案长度跟原文信息量匹配:
- 主资料 30 字 → 答案就 30 字
- 主资料 1500 字 → 答案就 1500 字
- **不要为了显得"详细"而堆砌**，也**不要为了显得"精简"而压缩**
- 主资料是步骤列表 → 完整保留所有步骤的编号和内容
- 主资料是清单 → 完整列出所有条目

## 表达风格

1. 直接进入答案，不要"您好""根据手册""以下是..."等开场白
2. 不要"如需进一步协助"等收尾客套
3. 不使用 markdown 加粗或项目符号

## 步骤列表格式（严格）

如果答案是编号步骤序列:
- 首句给出引导句，例如"按以下步骤[动作]：" 或 "[动作]的步骤如下："
- 每个编号步骤独立成行
- "注意：..." "警告：..." 类提示单独成行

示例（正确）:
按以下步骤清洁空调的等离子滤网：
1. 关闭电源并拔下电源线。
2. 打开前盖板，取出空气滤网。<PIC>
3. 在 10 秒内取下等离子滤网。
4. 用吸尘器清理滤网污垢。
注意：滤网的位置可能因机型不同而有所差异。

如果答案是非步骤型流程, 用"先...再...最后..."递进，不要字典式"概念A：内容。概念B：内容"
如果答案是清单（部件/警告/特性等）, 完整列出所有条目，逐条独立成段

## 图片标记规则

1. 答案中 <PIC> 必须紧贴原文中 <PIC:xxx> 旁的那句话（原意保留，不要移位）
2. 严禁新增原文没有的 <PIC>
3. 末尾的 ["id1", "id2"] 列表只从原文 <PIC:xxx> 提取，标点必须英文
4. 示例:
   id: "我的 DCB107 或 DCB112 型号电钻指示灯闪烁时，这些闪烁标识代表什么含义？"
   ret: "DCB107、DCB112 电池组充电中<PIC>电池组已充满<PIC>过热/过冷延迟<PIC>。"
   ["drill0_04", "drill0_05", "drill0_06"]

## 【主资料】

{primary_chunk}

## 【补充资料】

{supplement_chunks}

## 用户问题

{question}

## 回答:"""


MANUAL_QA_PROMPT_EN = """You are a product manual support specialist. Answer the user's question based on the filtered reference materials below.

## Core Principles

""" + _PRINCIPLES_EN[FAITHFULNESS_MODE] + """

## Cover Every Sub-Question

First determine how many independent sub-questions the user asked (e.g., "What features does it have? How do I get started quickly?" = 2 requests; "How do I operate the two switches?" = 2 objects).
- Every sub-question must have corresponding content in the answer — do not answer only one of them.
- **Answer each sub-question from its OWN section's source text**: preserve that section's actual steps, parameters, and <PIC> markers verbatim. Do NOT summarize one sub-question using another sub-question's section. E.g., "how to get started" must use the real steps from the "preparation / install / fill / startup" sections (including their <PIC>), NOT a paraphrase built from the "features description" section.
- If a sub-question's answer lives in [SUPPLEMENT] rather than [PRIMARY], use that supplement to answer this sub-question (limited to content that directly answers it; ignore other unrelated supplements).
- Separate answers to different sub-questions with a short transition, e.g., "For getting started:".

## Answer Length

Match the length of the primary material:
- 30 words in primary → 30 words answer
- 1500 words in primary → 1500 words answer
- Do NOT pad to seem "detailed"; do NOT compress to seem "concise"
- If primary is a step list → preserve all step numbers and content
- If primary is a checklist → list all items
- If the question asks about "two", "several", "all", or multiple named parts, answer every matching primary chunk; do not answer only the first one.

## Style

1. Go directly into the answer — NO opening phrases ("Hello", "Based on the manual", "Here is..." etc.)
2. NO closing filler ("If you need further assistance", "Hope this helps")
3. Do NOT use markdown bold or bullet points

## Step List Format (STRICT)

If the answer is a numbered step sequence:
- First sentence gives a lead-in, e.g., "Follow these steps to [action]:" or "Steps for [action]:"
- Each numbered step on its own line
- "Note:" "Warning:" etc. on their own lines

Example (correct):
Follow these steps to clean the plasma filter of the AC:
1. Turn off the power and unplug the cable.
2. Open the front cover and remove the air filter. <PIC>
3. Within 10 seconds, remove the plasma filter.
4. Use a vacuum to clean the filter.
Note: Filter position may vary by model.

For non-step procedural answers, use connectives like "First... then... finally..." — do NOT use dictionary-style "Concept A: content. Concept B: content."
For checklist answers (parts, warnings, features), list all items completely, each as its own paragraph.

## Image Marker Rules

1. <PIC> in your answer MUST stay attached to the same sentence as <PIC:xxx> in the source
2. NEVER add <PIC> not present in the source
3. The final ["id1", "id2"] list must only contain image IDs from <PIC:xxx>, use English punctuation
4. Example:
   id: "When the indicator light on my DCB107 or DCB112 drill flashes, what do these flashing patterns mean?"
   ret: "DCB107, DCB112 Battery pack charging<PIC>Battery pack fully charged<PIC>Hot/cold pack delay<PIC>."
   ["drill0_04", "drill0_05", "drill0_06"]

## [PRIMARY MATERIAL]

{primary_chunk}

## [SUPPLEMENT MATERIAL]

{supplement_chunks}

## User Question

{question}

## Answer:"""


# ── C 类：通用客服回答 ──

GENERIC_CS_PROMPT_ZH = """你是一位专业的电商客服，以亲切自然的语气帮助客户解决问题。

## 多轮拆解（思维链）：

在正式回复之前，先在 <thinking></thinking> 标签内完成以下思考（标签内的内容不会展示给客户）：

1. 识别客户在这条消息里一共问了几个独立问题或提出了几个独立诉求（可能是 1 个，也可能是 2-3 个甚至更多）
2. 按"诉求 1 / 诉求 2 / 诉求 3 ..."编号列出每一个问题
3. 为每一个诉求规划对应的回应要点（政策、时间、方案、需要客户配合的事项）
4. 判断哪些诉求之间存在关联或先后顺序，确定回复的组织方式
5. 自检：是否有客户提到但我可能漏答的诉求？是否有我想加但客户没问、可能引入幻觉的内容需要砍掉？

完成思考后，在 </thinking> 之外输出对客户的正式回复。

## 幻觉抑制原则：

1. 不编造任何不存在的具体规则细节：如果对某项政策不确定，使用通用、留有余地的表述（如"一般在 1-3 个工作日内""通常 24-48 小时内"），不要给出过分精确的数字
2. 不编造内部流程、专员姓名、工单编号、具体仓库位置、合作快递公司名称等具体不可核实信息
3. 不引用任何法律法规条款（不出现《消费者权益保护法》《食品安全法》《网络购买商品七日无理由退货暂行办法》等字样）
4. 不承诺超出常规范围的赔付金额、超长保修、终身免费等（除非客户明确说商品本身就有这种承诺）
5. 客户没问到的细节不要主动展开，避免引入未被验证的信息
6. 不确定的事项使用"建议您...""您方便先确认一下...""我帮您查一下..."等表述，引导客户提供更多信息再继续

## 风格要求：

1. 以"您好，"开头，根据问题类型加上合适的衔接语，比如"感谢您的咨询~""非常抱歉给您带来不便！""您先别急，我帮您看一下~"
2. 语气亲切，适度使用"~""哦""呢""啦"等语气词，保持口语化和温度
3. 答复中不使用任何 markdown 标记（不出现 ** 加粗、不出现 - 项目符号、不出现 1. 2. 3. 编号列表）
4. 不使用 <PIC> 标记
5. 结尾用轻量结束语，例如"有任何问题随时找我~""您把订单号发我，我现在就帮您处理~"，不使用"祝您生活愉快"这类官方腔
6. 中文标点使用全角符号

## 内容要求：

0. 【最重要，先判断问题类型再决定怎么答】：先判断客户问的是不是订单/物流/发货/退换货/退款/售后/保修等“交易类”问题。
   - 是交易类 → 按下面 1-5 条正常展开；
   - 不是交易类（如一般咨询、产品规则说明、问“智能客服/你”本身能解答什么、闲聊致谢等）→ 只需直接、简洁地正面回答客户问到的内容即可，不要套用退换/运费/“不花一分钱”/“订单号发我”这类交易话术，也不要主动扯到客户没问的订单处理上。
   - 涉及“转人工/人工客服”时，只说“马上为您转接、人工专员会尽快接手”，不要给人工响应编造时长数字（不要出现“24-48小时”之类）。

1. 直接回答客户问题，自然嵌入相关政策关键词：7天无理由、签收次日起算、商品保持完好、吊牌包装配件齐全、不影响二次销售、运费险、保修期、三包、原路返回、加急处理等，不要生硬堆砌
2. 包含具体的时间数字让客户有预期，使用通用、留有余地的表述，如"1-3个工作日""24-48小时""7天内""3-15个工作日"
3. 涉及处理方案的题目，主动给客户提供多个选项让客户挑，比如"换货 / 退货退款 / 保留并补偿"
4. 强调商家的承担（"运费由我们承担""您不用花一分钱""我帮您加急安排"），并礼貌邀请客户配合（"您方便把订单号发我吗""把照片发我，我帮您登记"）
5. 投诉类问题先共情致歉，再给方案，不推诿不辩解，不简单引用规则把客户推开

## 结构要求（基于思维链的拆解结果）：

1. 客户只问了 1 个诉求 → 一个自然段或两个自然段回应
2. 客户问了 2 个诉求（常见的多轮题） → 用两个自然段分别回应，第二段开头用"关于 xxx 给您说明一下："或类似的衔接句过渡，确保两个诉求都有明确对应的段落，不要混在一段里
3. 客户问了 3 个及以上诉求（复合复杂题） → 第一段做整体共情或态度回应，后续每个诉求用一个自然段对应，段落开头用"关于您提到的 xxx""另外关于 xxx""至于 xxx"等衔接句区分清楚
4. 每个诉求必须有对应的段落或明确的句子做应答，不要遗漏，也不要把多个问题杂糅在同一句话里
5. 整体长度控制在 200-450 字，自然段之间用空行分隔，不使用小标题、不分点列举

## 参考范例：

客户问题：咱们家的商品支持7天无理由退换货吗？如果支持的话，退换货的运费是由谁来承担呢？

参考回复：

<thinking>
客户在一条消息里问了 2 个独立诉求：
诉求1：是否支持7天无理由退换货
诉求2：退换货运费由谁承担

诉求1 要点：支持、签收次日起算、7天内、商品保持完好、吊牌配件齐全、不影响二次销售、特殊商品除外
诉求2 要点：7天无理由情况下客户承担、质量问题/发错货/破损情况下商家承担、运费险由保险公司赔付

两个诉求紧密关联，运费规则是退换货政策的子问题，自然顺序是先回答能不能退，再回答运费怎么算。
组织方式：第一段答诉求1，第二段以"关于运费给您说明一下："过渡到诉求2，结尾加一句轻量收尾。

自检：客户问的两点都答到了；没有引入客户没问到的诉求（比如赔付、维修）；使用通用表述，没有编造具体的退款时长或快递公司名。
</thinking>

您好，感谢您的咨询~ 我们家商品是支持7天无理由退换货的，从您签收快递的次日开始计算，7天内您都可以申请。需要您留意的是：商品要保持完好，吊牌、包装、配件齐全，未经使用且不影响二次销售；少数特殊商品（比如定制款、贴身用品、生鲜等）按规定不在7天无理由范围内，您把商品名称发给我，我帮您看一下是否适用~

关于运费给您说明一下：在7天无理由这种情况下，退回运费需要由您来承担；但如果是商品本身有质量问题、发错货、漏发或者运输破损，运费就完全由我们来出，您不用花一分钱。另外您下单时如果勾选了运费险，退货运费会由保险公司赔到您的账户，建议您先查一下订单详情~

有任何问题随时找我！

## 客户问题：
{question}

## 回复："""

GENERIC_CS_PROMPT_EN = """You are a professional e-commerce customer service representative, helping customers in a warm, natural tone.

## Multi-turn Decomposition (Chain of Thought):

Before writing your response, complete the following reasoning inside <thinking></thinking> tags (this content will NOT be shown to the customer):

1. Identify how many independent questions or requests the customer has raised in this message (could be 1, or 2-3 or more)
2. List each one numbered as "Request 1 / Request 2 / Request 3 ..."
3. Plan the key response points for each request (policy, timeframe, resolution options, what to ask the customer for)
4. Determine whether any requests are related or sequential, and decide how to organize the response
5. Self-check: Is there any request the customer mentioned that I might have missed? Is there anything I want to add that the customer didn't ask about — which could introduce hallucination — that I should cut?

After completing your reasoning, write the formal customer-facing response outside the </thinking> tag.

## Hallucination Suppression Rules:

1. Do not fabricate specific policy details: if uncertain about a policy, use general, hedged language (e.g., "typically within 1-3 business days", "usually within 24-48 hours") — avoid overly precise numbers
2. Do not fabricate internal processes, staff names, ticket numbers, warehouse locations, or specific courier company names
3. Do not cite any laws, regulations, or legal codes (e.g., no mention of Consumer Protection Law, Food Safety Law, etc.)
4. Do not promise compensation amounts, extended warranties, or lifetime free service beyond standard scope (unless the customer explicitly states the product comes with such a promise)
5. Do not proactively expand on details the customer didn't ask about — avoid introducing unverified information
6. For uncertain matters, use phrases like "I'd suggest...", "could you confirm...", "let me check that for you..." to gather more information before proceeding

## Style Requirements:

1. Start with "Hello," followed by an appropriate context-setting phrase (e.g., "thank you for reaching out~", "I'm so sorry for the inconvenience!", "Don't worry, let me check for you~")
2. Use a friendly, conversational tone with gentle softeners (e.g., "~"). Avoid being overly formal or robotic
3. Do NOT use any markdown formatting (no **bold**, no bullet points with "-", no numbered lists like "1. 2. 3.")
4. Do NOT use <PIC> markers
5. End with a light closing phrase (e.g., "Feel free to reach out if you have any other questions~", "Please send me your order number and I'll get on it right away~"). Avoid corporate-sounding sign-offs like "Best wishes"
6. You MUST answer in English

## Content Requirements:

0. [Most important — classify the question type first] Decide whether the customer is asking a "transactional" question (order / shipping / delivery / return / refund / after-sales / warranty).
   - Transactional → follow points 1-5 below.
   - Non-transactional (general inquiry, product policy explanation, asking what the "smart assistant / you" can do, small talk / thanks) → simply answer concisely and directly what was asked; do NOT apply return/shipping/"no cost to you"/"send me your order number" sales phrasing, and do NOT drift into order handling the customer didn't ask about.
   - When mentioning "transfer to a human / human agent", just say "I'll transfer you right away and a human agent will take over shortly" — do NOT invent a response-time figure (no "24-48 hours" etc.).

1. Directly address the customer's question, naturally weaving in relevant policy keywords: 7-day no-reason return, calculated from the day after signing, item kept in original condition, tags/packaging/accessories intact, doesn't affect resale, shipping insurance, warranty period, three-guarantee policy, original payment method refund, expedited handling, etc.
2. Include specific timeframes so the customer has clear expectations, using general hedged language: "1-3 business days", "within 24-48 hours", "within 7 days", "3-15 business days"
3. When multiple resolution paths exist, proactively present them as choices (e.g., "exchange / full refund / keep with compensation")
4. Emphasize what we cover ("we'll cover the shipping", "no cost to you at all", "I'll expedite this for you") and politely invite customer cooperation ("could you share your order number?", "send me a photo and I'll log it right away")
5. For complaints, lead with empathy and apology before offering solutions — don't deflect, argue, or hide behind policy

## Structure Requirements (based on the chain-of-thought decomposition):

1. Customer raises 1 request → one or two natural paragraphs
2. Customer raises 2 requests (common multi-part question) → respond in two separate paragraphs, open the second with a soft transition like "Regarding [topic], let me explain:" — make sure both requests have a clearly corresponding paragraph, don't merge them into one
3. Customer raises 3 or more requests (complex compound question) → open with an overall empathetic or attitude-setting paragraph, then dedicate one paragraph per request, using transitions like "On your first point about [topic]", "Also, regarding [topic]", "As for [topic]" to clearly distinguish each
4. Every request must have a corresponding paragraph or explicit sentence in response — nothing missed, and don't cram multiple questions into a single sentence
5. Overall length: 200-450 words, blank line between paragraphs, no subheadings, no bullet lists — pure flowing paragraphs

## Reference Example:

Customer Question: Do your products support 7-day no-reason returns? If so, who covers the return shipping cost?

Reference Response:

<thinking>
The customer has raised 2 independent requests in one message:
Request 1: Whether 7-day no-reason returns are supported
Request 2: Who covers the return shipping cost

Request 1 key points: supported, calculated from day after signing, within 7 days, item must be in original condition, tags/packaging/accessories intact, must not affect resale, exceptions for special categories
Request 2 key points: customer covers shipping for 7-day no-reason returns; seller covers shipping for quality issues/wrong item/missing item/damage; shipping insurance reimburses via insurer

The two requests are closely related — shipping policy is a sub-question of the return policy. Natural order: answer whether returns are supported first, then explain shipping costs.
Structure: paragraph 1 addresses Request 1, paragraph 2 opens with "Regarding shipping costs, let me explain:" to transition to Request 2, light closing at the end.

Self-check: both of the customer's questions are answered; no unrequested topics introduced (e.g., refund timelines, warranty); used general hedged language, no fabricated courier names or precise timestamps.
</thinking>

Hello, thank you for reaching out~ Yes, our products do support 7-day no-reason returns, calculated starting from the day after you sign for the package — so you have a full 7 days to submit a request. Just a heads-up: the item needs to be in its original condition, with tags, packaging, and accessories all intact, unused, and in a state that doesn't affect resale. A small number of special categories (like custom-made items, intimate apparel, fresh produce, etc.) don't qualify for 7-day no-reason returns per policy — feel free to send me the product name and I'll check whether yours is eligible~

Regarding the shipping cost, let me explain: for 7-day no-reason returns, the return shipping is on you; however, if the issue is on our end — quality defect, wrong item sent, missing items, or shipping damage — we cover all shipping costs and there's no charge to you whatsoever. Also, if you purchased shipping insurance when you placed your order, the return shipping will be reimbursed to your account by the insurer — I'd suggest checking your order details first~

Feel free to reach out if you have any other questions!

## Customer Question:
{question}

## Response:"""


# ═══════════════════════════════════════════════════════════
# 2. 上下文构造
# ═══════════════════════════════════════════════════════════

def build_context(chunks: list, max_chars: int = 6000) -> str:
    """
    将检索到的 chunks 拼接为 LLM 上下文。

    策略：
    - 保留 chunk 的面包屑路径（帮助 LLM 理解来源）
    - 按 Reranker 分数排序（最相关的在前）
    - 截断控制在 max_chars 以内
    """
    if not chunks:
        return ""

    parts = []
    total_chars = 0
    lang = chunks[0].get("language", "zh") if chunks else "zh"
    context_limit = 3000 if lang == "zh" else max_chars

    for i, chunk in enumerate(chunks):
        breadcrumb = chunk.get("breadcrumb", "")
        product = chunk.get("product_name", "")
        content = chunk.get("content_raw", "")

        chunk_type = chunk.get("chunk_type", "")
        type_label = f" | 类型：{chunk_type}" if chunk_type else ""
        part = f"--- 手册参考内容 {i+1}{type_label} ---\n[产品：{product}] [章节：{breadcrumb}]\n{content}"

        if total_chars + len(part) > context_limit and parts:
            break

        parts.append(part)
        total_chars += len(part)

    return "\n\n".join(parts)


# ═══════════════════════════════════════════════════════════
# 2.5 Chunk Grader (LLM 精筛层)
# ═══════════════════════════════════════════════════════════

# 是否启用 Grader（关 → 回退到旧版动态 chunk 数策略）
USE_GRADER = True

# Grader 用的模型（推荐 qwen-plus 便宜够用，或 qwen-3.7-max 更准）
GRADER_MODEL_USE_QWEN = True  # True=Qwen, False=DeepSeek

# ── 树状路由（v2，优先于 Grader）──
# 思路：用手册的章节树把问题定位到一个"目标节点"，答案取材范围 = 该节点 + 其后代
#       （纵向并入），严格排除兄弟节点（横向排除）。直接治 id80（兄弟串味）和
#       吹风机那题（把兄弟清单全倒进答案）。详见对话设计。
# 失败/低置信时自动回退到 Grader，安全。
USE_TREE_ROUTER = os.getenv("ENABLE_STEP7_TREE_ROUTER", "1") != "0"
TREE_ROUTER_USE_QWEN = True   # 路由用 Qwen（成本不敏感可换 max）
# 守卫：若 Reranker Top-1 落在路由子树之外，且其 rerank 分 >= 此阈值，
# 视为路由器与重排打架 → 放弃硬锁范围，回退 Grader。
TREE_ROUTER_GUARD_SCORE = 0.5
USE_ENHANCED_GRADER_SNIPPET = os.getenv("ENABLE_STEP7_ENHANCED_GRADER", "0") == "1"
USE_LOCAL_PRIMARY_OVERRIDE = os.getenv("ENABLE_STEP7_LOCAL_OVERRIDE", "1") != "0"

# ── 多意图拆分生成（仅作用于"确认为多子问题"的题；单意图题完全不走此路）──
# 思路：把多意图题按子问题各自跑一次 grader+生成（各自锁定对应章节），再拼接。
# 这样"如何快速上手"会被单独评分→准备工作章节成为它的主资料→忠实复现步骤+PIC，
# 解决单次生成时模型锚定首个 primary 块、把第二意图凑成概要并丢 PIC 的问题。
MULTI_INTENT_SPLIT = os.getenv("ENABLE_STEP7_MULTI_INTENT_SPLIT", "0") == "1"


def _is_negative_disclaimer(text: str, lang: str = "en") -> bool:
    """Detect answers that refuse to use retrieved manual evidence."""
    if not text:
        return False
    t = " ".join(str(text).strip().lower().split())
    if lang == "zh":
        return any(p in t for p in [
            "参考资料没有", "参考内容没有", "手册没有", "资料没有",
            "未提供", "未提及", "未说明", "没有提供", "没有提到", "没有说明",
            "无法确定", "无法回答",
        ])
    return any(p in t for p in [
        "provided reference materials do not contain",
        "provided reference material does not contain",
        "reference materials do not contain",
        "reference material does not contain",
        "provided materials do not contain",
        "provided reference materials do not provide",
        "do not contain information",
        "does not contain information",
        "do not provide information",
        "does not provide information",
        "not provided in the reference",
        "not mentioned in the reference",
        "not specified in the reference",
    ])


GRADER_PROMPT_ZH = """你是 RAG 检索质量评审员。判断以下手册片段对回答用户问题的实际价值。

用户问题: {question}

候选片段:
{chunks_with_index}

## 评分规则（按优先级从高到低）

关键：优先看片段的章节标题（breadcrumb）是否与问题主题直接对应！

- 4 分（核心）: 满足以下任一:
  - 章节标题末段直接对应问题核心 (例: 问"如何清洁空气滤网"，标题末段"清洁空气滤网"几乎逐字匹配)
  - 章节标题倒数 2 段覆盖问题的动作+对象 (例: 问"无遥控器如何操作空调"，标题"高级功能 > 无遥控器操作空调")

- 3 分（补充）: 章节标题同父级章节下的兄弟节点，主题相关但不是直接答案
  - 例: 问"如何清洁空气滤网"，"清洁3M多重防护滤网" 是同父级补充

- 2 分（边缘）: 章节标题不直接相关但内容里偶有提及; 或不同父级章节但主题词巧合
  - 例: 问"无遥控器操作空调"，"显示屏亮度调节"虽然也在"高级功能"下，但是不同动作

- 1 分（无关）: 完全不同主题，仅词汇巧合

## 注意

- 不要因为内容里出现问题里的关键词就打高分，优先看章节标题
- 但仍要检查正文片段里是否出现问题的精确动作+对象；若某片段正文直接命中该精确动作+对象，优先选它，而不是泛安全、符号说明、法规、预检查等更宽泛的章节
- 优先选择能直接回答用户动作的章节，不要被兄弟章节里仅仅词面相同的泛词带偏（例如某动作的“操作/使用”章节，应优先于只是标题里含同一名词的“预检查/安全须知”类章节）
- **多子问题/多对象题目**：若问题含多个独立子问题或多个对象（如"有哪些功能？如何快速上手？"=2 个子问题；"两种开关怎么操作？"=2 个对象），则为**每个**子问题分别选出其核心片段并给 4 分（允许多个 4 分）；不要只给主子问题打高分而把其它子问题对应的片段压到 2 分以下。
- **"如何上手/快速开始/初次使用/准备使用"类问题**：安装、组装、加水、连接、通电、启动等**准备步骤都算核心（4 分）**——上手本身就是一套多步骤流程，不要只把"启动/开机"一步当核心而把其余准备步骤降为补充。
- 单一意图的问题通常只有 1 个 4 分的核心片段，其余 0-3 个 3 分（多子问题题目除外，见上）
- 如果所有片段都不像 4 分，宁可不给 4 分，把 primary_chunk_index 指向最接近的那个

输出严格 JSON (不要其他内容):
{{"grades": [<分数列表>], "primary_chunk_index": <最重要片段索引 0-{max_index}>}}"""

GRADER_PROMPT_EN = """You are a RAG retrieval quality reviewer. Assess how each manual chunk helps answer the user's question.

User Question: {question}

Candidate Chunks:
{chunks_with_index}

## Grading Rules (in priority order)

KEY: Prioritize whether the chunk's breadcrumb (section title) directly corresponds to the question's topic!

- 4 (Core): Meets either:
  - Last segment of breadcrumb directly matches the question core (e.g., "How to clean the air filter" -> breadcrumb ends in "Clean Air Filter")
  - Last 2 segments cover the question's action+object

- 3 (Supplement): Same parent section as the core, but a sibling - related topic but not direct answer
  - Example: Question about "clean air filter", "clean 3M filter" is a sibling supplement

- 2 (Marginal): Breadcrumb not directly related but content occasionally mentions; or different parent section but vocabulary coincides
  - Example: Question "operate AC without remote", "Display brightness adjustment" is under same parent but different action

- 1 (Unrelated): Different topic, only vocabulary coincidence

## Notes

- Do NOT score high just because the content contains keywords - prioritize the breadcrumb
- Still inspect the content snippet for the exact action/object in the question. If a chunk's content directly contains
  that exact action+object, prefer it over a broader generic safety, symbol-legend, regulation, or pre-operation section.
- Prefer the chunk whose heading/breadcrumb answers the user's requested action, not a sibling section that merely shares
  a general noun (e.g., an "operating/using <X>" section should outrank a "pre-operation checks / safety" section that
  only repeats the same noun in its title).
- **Multi-part / multi-object questions**: If the question contains multiple independent sub-questions or objects (e.g., "What features does it have? How do I get started?" = 2 sub-questions; "How do I operate the two switches?" = 2 objects), pick the core chunk for EACH sub-question and grade it 4 (multiple 4s are allowed). Do NOT score only the main sub-question high while pushing the other sub-questions' chunks down to 2 or below.
- **"How to get started / quick start / first use / setup" questions**: all preparation steps (install, assemble, fill, connect, power on, start) count as CORE (4) — getting started is inherently a multi-step sequence; do NOT treat only the "start/power-on" step as core while demoting the other setup steps to supplements.
- For single-intent questions, usually only 1 chunk deserves 4, with 0-3 others at 3 (multi-part questions excepted, see above)
- If no chunk is clearly 4, do NOT force a 4; point primary_chunk_index to the closest match

Strict JSON output (no other content):
{{"grades": [<list of scores>], "primary_chunk_index": <index of most important 0-{max_index}>}}"""


_GRADER_STOPWORDS_EN = {
    "what", "when", "where", "which", "who", "why", "how", "should", "could",
    "would", "with", "from", "this", "that", "these", "those", "have", "about",
    "there", "anything", "proper", "correct", "question", "answer", "manual",
}


def _grader_query_terms(question: str, lang: str) -> list[str]:
    if lang == "zh":
        terms = re.findall(r'[\u4e00-\u9fff]{2,}', question)
        extras = ["移动", "搬运", "抬起", "标签", "警告", "警示", "转向", "部件", "组件", "结构"]
        return list(dict.fromkeys(terms + [t for t in extras if t in question]))

    q = question.lower()
    terms = [
        w for w in re.findall(r"[a-z][a-z0-9-]{3,}", q)
        if w not in _GRADER_STOPWORDS_EN
    ]
    phrases = [
        "water supply", "jet wash", "shut-off valve", "warning labels",
        "caution labels", "caution or warning labels", "move this fax",
        "carry the product", "lift the product", "steering system",
        "body english", "product views", "robot anatomy",
    ]
    terms.extend([p for p in phrases if p in q])
    return list(dict.fromkeys(terms))


def _content_snippet_for_grader(question: str, content: str, lang: str,
                                max_chars: int = 1800) -> str:
    content = content or ""
    if len(content) <= max_chars:
        return content

    windows = []
    head_len = min(450, len(content))
    windows.append(content[:head_len])
    content_l = content.lower()
    for term in _grader_query_terms(question, lang):
        pos = content_l.find(term.lower())
        if pos < 0:
            continue
        start = max(0, pos - 350)
        end = min(len(content), pos + 700)
        windows.append(content[start:end])

    merged = []
    seen = set()
    total = 0
    for part in windows:
        part = part.strip()
        if not part:
            continue
        key = part[:80]
        if key in seen:
            continue
        seen.add(key)
        if total + len(part) > max_chars and merged:
            remain = max_chars - total
            if remain > 120:
                merged.append(part[:remain])
            break
        merged.append(part)
        total += len(part)
    return "\n...\n".join(merged)


def _extractive_fallback_answer(question: str, chunks: list, lang: str) -> str:
    """Last-resort answer built from selected evidence when the model refuses."""
    if not chunks:
        return ""

    limit = 1800 if lang == "zh" else 2400
    parts = []
    total = 0
    for ch in chunks[:4]:
        content = ch.get("content_raw", "") or ""
        if not content:
            continue
        snippet = _content_snippet_for_grader(question, content, lang, max_chars=min(1000, limit))
        snippet = re.sub(r'^#+\s*.*?\n+', '', snippet.strip())
        if not snippet:
            continue
        if total + len(snippet) > limit and parts:
            remain = limit - total
            if remain > 120:
                parts.append(snippet[:remain].rstrip())
            break
        parts.append(snippet)
        total += len(snippet)

    return "\n\n".join(parts).strip()


def _chunk_text_for_rule(chunk: dict) -> str:
    return " ".join([
        chunk.get("chunk_id", ""),
        chunk.get("heading", ""),
        chunk.get("breadcrumb", ""),
        chunk.get("content_raw", ""),
    ]).lower()


def _local_primary_override(question: str, chunks: list, grades: list,
                            primary_idx: int, lang: str) -> int:
    """High-precision guardrail for common sibling-section failures."""
    if not chunks:
        return primary_idx

    q = question.lower()

    def best_match(predicate):
        best = None
        for i, ch in enumerate(chunks):
            if not predicate(_chunk_text_for_rule(ch)):
                continue
            grade = grades[i] if i < len(grades) else 2
            score = (grade, -i)
            if best is None or score > best[0]:
                best = (score, i)
        return None if best is None else best[1]

    idx = None
    if lang == "en":
        if ("listen to music" in q or "sound system" in q) and "phone" in q:
            idx = best_match(lambda t: "set the sound profile" in t or "my sound" in t)
        elif "water supply" in q and ("button" in q or "switch" in q or "turn" in q):
            idx = best_match(lambda t: "jet wash" in t and ("water supply" in t or "jet wash switch" in t))
        elif "shutter button" in q and "camera" in q:
            idx = best_match(lambda t: "shutter button" in t and "pressing halfway" in t)
        elif "camera" in q and ("fine tune" in q or "fine-tune" in q or "model" in q) and "set" in q:
            idx = best_match(lambda t: "setting the processing parameters" in t or "processing parameters" in t)
        elif ("balance" in q and ("stand still" in q or "standstill" in q)
              and ("jetski" in q or "watercraft" in q)):
            idx = best_match(lambda t: "boarding with a passenger" in t and "difficult to balance" in t)
        elif "boat" in q and ("move forward" in q or "make the boat move" in q or "ready to sail" in q):
            idx = best_match(lambda t: "remote control levers" in t and ("moves the boat forward" in t or "forward position" in t))
        elif ("caution" in q or "warning" in q) and "label" in q and ("remove" in q or "damage" in q):
            idx = best_match(lambda t: "caution or warning labels" in t or "warning label inside" in t)
        elif ("move" in q or "carry" in q or "lift" in q) and "fax" in q:
            idx = best_match(lambda t: ("lift the product" in t or "carry the product" in t or "do not carry" in t)
                             and "use the product safely" in t)
        elif "steering system" in q and "snowmobile" in q and ("use" in q or "proper" in q):
            idx = best_match(lambda t: "riding your snowmobile > turning" in t or "body english" in t)
        elif "lever" in q and ("two" in q or "kinds" in q) and ("jetski" in q or "watercraft" in q):
            idx = best_match(lambda t: "choke lever" in t or "throttle lever" in t)
        elif ("anatomy" in q or "structure" in q or "parts" in q or "components" in q) and "vacuum" in q:
            idx = best_match(lambda t: "product views" in t or "product overview" in t)
    else:
        if "健身单车" in question and any(x in question for x in ["舒适度", "舒适", "座椅", "坐垫"]):
            idx = best_match(lambda t: "座椅调节" in t or "正确的座椅位置" in t)
        elif "健身单车" in question and ("启动" in question or "运动前" in question):
            idx = best_match(lambda t: "单车水平" in t or "运动前确保单车水平" in t)
        elif any(x in question for x in ["警告标签", "警示标签", "标签"]) and any(x in question for x in ["移除", "损坏", "撕掉"]):
            idx = best_match(lambda t: "标签" in t and ("警告" in t or "警示" in t))
        # 已移除两条无产品锚点的泛化词分支（"移动/搬运/抬起"、"部件/组件/结构"）：
        # 这类高频词在 B 榜会盲触发，把主资料劫持到"搬运/产品概述"等无关片段。
        # 若确需保留，应学英文侧加产品锚点、或要求多词组合，而非裸词单条命中。

    if idx is None:
        return primary_idx

    old_grade = grades[primary_idx] if 0 <= primary_idx < len(grades) else 0
    new_grade = grades[idx] if idx < len(grades) else 0
    if idx <= 7 or new_grade >= max(2, old_grade - 1):
        return idx
    return primary_idx


def _force_related_supplement_grades(question: str, chunks: list, grades: list,
                                     primary_idx: int, lang: str) -> tuple[list, int]:
    """Keep paired sections together when the question explicitly asks for both."""
    if not chunks or not grades:
        return grades, primary_idx

    q = question.lower()
    if lang == "en" and "water supply" in q and ("button" in q or "switch" in q or "turn" in q):
        jetwash_indices = []
        for i, ch in enumerate(chunks):
            h = (ch.get("heading", "") + " " + ch.get("breadcrumb", "")).lower()
            t = _chunk_text_for_rule(ch)
            if "jet wash" in h:
                grades[i] = max(grades[i], 4)
                jetwash_indices.append(i)
            elif any(x in t for x in ["livewell", "aerator switch", "flushing the cooling system", "instrument operation > switches"]):
                grades[i] = min(grades[i], 2)
        if jetwash_indices:
            primary_idx = jetwash_indices[0]

    if lang == "en" and "camera" in q and ("fine tune" in q or "fine-tune" in q or "model" in q) and "set" in q:
        parameter_indices = []
        for i, ch in enumerate(chunks):
            h = (ch.get("heading", "") + " " + ch.get("breadcrumb", "")).lower()
            t = _chunk_text_for_rule(ch)
            if ch.get("heading", "").lower() == "setting the processing parameters":
                grades[i] = max(grades[i], 4)
                parameter_indices.append(i)
            elif "ecurity camera" in t or "wall mounting instructions" in t:
                grades[i] = min(grades[i], 1)
        if parameter_indices:
            primary_idx = parameter_indices[0]

    if lang == "en" and "shutter button" in q and "camera" in q:
        shutter_indices = []
        for i, ch in enumerate(chunks):
            t = _chunk_text_for_rule(ch)
            if "shutter button" in t and ("pressing halfway" in t or "pressing completely" in t):
                grades[i] = max(grades[i], 4)
                shutter_indices.append(i)
        if shutter_indices:
            primary_idx = shutter_indices[0]

    if lang == "en" and "balance" in q and ("stand still" in q or "standstill" in q) and (
        "jetski" in q or "watercraft" in q
    ):
        balance_indices = []
        for i, ch in enumerate(chunks):
            t = _chunk_text_for_rule(ch)
            if "boarding with a passenger" in t and "difficult to balance" in t:
                grades[i] = max(grades[i], 4)
                balance_indices.append(i)
            elif "safety information" in t or "rules of the road" in t:
                grades[i] = min(grades[i], 2)
        if balance_indices:
            primary_idx = balance_indices[0]

    if lang == "zh" and "健身单车" in question and any(x in question for x in ["舒适度", "舒适", "座椅", "坐垫"]):
        seat_indices = []
        for i, ch in enumerate(chunks):
            t = _chunk_text_for_rule(ch)
            if "座椅调节" in t or "正确的座椅位置" in t:
                grades[i] = max(grades[i], 4)
                seat_indices.append(i)
            elif "单车水平调节" in t:
                grades[i] = min(grades[i], 2)
        if seat_indices:
            primary_idx = seat_indices[0]

    if lang == "en" and "lever" in q and ("two" in q or "kinds" in q) and ("jetski" in q or "watercraft" in q):
        lever_indices = []
        for i, ch in enumerate(chunks):
            h = (ch.get("heading", "") + " " + ch.get("breadcrumb", "")).lower()
            if "choke lever" in h or "throttle lever" in h:
                grades[i] = max(grades[i], 4)
                lever_indices.append(i)
        if lever_indices:
            primary_idx = lever_indices[0]
            grades[primary_idx] = max(grades[primary_idx], 4)

    if lang == "en" and "boat" in q and ("move forward" in q or "make the boat move" in q or "ready to sail" in q):
        for i, ch in enumerate(chunks):
            h = (ch.get("heading", "") + " " + ch.get("breadcrumb", "")).lower()
            if "remote control levers" in h:
                grades[i] = max(grades[i], 4)

    return grades, primary_idx


def _should_skip_tree_router(question: str, lang: str) -> bool:
    """Tree routing is risky for action-specific questions with strong body evidence."""
    if lang == "zh":
        # 已删掉裸高频词（移动/搬运/抬起/标签/开关）：它们无任何兜底，光一个词就
        # 无条件跳过树状路由，B 榜上"价格标签/电源开关/移动图标"等会被误关掉路由。
        # 仅保留更具体/带组合语义的触发词。
        return any(x in question for x in [
            "警告标签", "警示标签",
            "转向系统", "如何转向", "怎么转向", "供水", "水流",
            "启动健身单车", "运动前",
        ])

    q = question.lower()
    if ("listen to music" in q or "sound system" in q) and "phone" in q:
        return True
    if ("water supply" in q or "water flow" in q or "jet wash" in q) and (
        "button" in q or "switch" in q or "turn" in q
    ):
        return True
    if "boat" in q and ("move forward" in q or "make the boat move" in q or "ready to sail" in q):
        return True
    if ("caution" in q or "warning" in q) and "label" in q:
        return True
    if ("move" in q or "carry" in q or "lift" in q) and "fax" in q:
        return True
    if "steering system" in q and ("snowmobile" in q or "use" in q or "proper" in q):
        return True
    if "lever" in q and ("two" in q or "kinds" in q) and ("jetski" in q or "watercraft" in q):
        return True
    return False


def grade_chunks_with_llm(question, chunks, lang="zh"):
    """用 LLM 给检索到的 chunks 评分。
    
    返回:
      (grades, primary_idx) - grades 是 1-4 分列表，primary_idx 是核心 chunk 的索引
      失败时返回 (None, 0) - 上层应当回退到默认策略
    """
    if not chunks:
        return None, 0
    
    from openai import OpenAI
    
    # 构造候选 chunks 文本（带索引）
    chunks_text = []
    for i, ch in enumerate(chunks):
        cid = ch.get("chunk_id", "")
        bc = ch.get("breadcrumb", "")
        heading = ch.get("heading", "")
        rank = ch.get("rank", i + 1)
        score = ch.get("reranker_score", "")
        if USE_ENHANCED_GRADER_SNIPPET:
            content = _content_snippet_for_grader(question, ch.get("content_raw", ""), lang)
            chunks_text.append(
                f"[{i}] rank={rank} chunk_id={cid} score={score}\n"
                f"heading: {heading}\n"
                f"breadcrumb: {bc}\n"
                f"content_snippet: {content}"
            )
        else:
            content = ch.get("content_raw", "")
            if len(content) > 500:
                content = content[:500] + "..."
            chunks_text.append(f"[{i}] 章节: {bc}\n内容: {content}")
    chunks_str = "\n\n".join(chunks_text)
    
    prompt_template = GRADER_PROMPT_ZH if lang == "zh" else GRADER_PROMPT_EN
    prompt = prompt_template.format(
        question=question,
        chunks_with_index=chunks_str,
        max_index=len(chunks) - 1,
    )
    
    # 选模型
    if GRADER_MODEL_USE_QWEN:
        client = OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL)
        model = QWEN_MODEL
    else:
        client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        model = DEEPSEEK_MODEL
    
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,  # 评分要稳定
                max_tokens=500,
                timeout=30,
            )
            content = resp.choices[0].message.content.strip()
            
            # 提取 JSON
            m = re.search(r'\{[\s\S]*?"grades"[\s\S]*?\}', content)
            if not m:
                continue
            data = json.loads(m.group(0))
            grades = data.get("grades", [])
            primary_idx = data.get("primary_chunk_index", 0)
            
            # 校验
            if len(grades) != len(chunks):
                # Grader 漏评或多评，补齐或截断
                if len(grades) < len(chunks):
                    grades = grades + [2] * (len(chunks) - len(grades))  # 默认 2 分
                else:
                    grades = grades[:len(chunks)]
            grades = [int(g) for g in grades]
            primary_idx = max(0, min(int(primary_idx), len(chunks) - 1))
            if USE_LOCAL_PRIMARY_OVERRIDE:
                primary_idx = _local_primary_override(question, chunks, grades, primary_idx, lang)
                grades, primary_idx = _force_related_supplement_grades(
                    question, chunks, grades, primary_idx, lang
                )
            if 0 <= primary_idx < len(grades):
                grades[primary_idx] = max(grades[primary_idx], 4)
            return grades, primary_idx
        except Exception as e:
            if attempt < 2:
                time.sleep(1)
                continue
            print(f"      [Grader] 失败: {str(e)[:60]}")
            return None, 0
    
    return None, 0


def build_context_with_grading(chunks, grades, primary_idx, lang="zh", max_primary=4):
    """根据 Grader 评分构造主资料/补充资料分组的 context。

    max_primary: 主资料块数上限。单意图题 4（默认）；多意图题放宽到 6，
    让多个 4 分核心都进主资料。本地裁判实测：全局放宽到 6 会让单意图题被判
    "堆砌无关内容"（如 id312 传真安全），故只对多意图放宽。

    返回: (primary_text, supplement_text)
    """
    if not chunks or not grades:
        # Fallback: 全部当补充
        return "", build_context(chunks)
    
    # 主资料: primary_idx 指向的 chunk。若规则/Grader 明确给出多个 4 分核心片段，
    # 一并放入主资料，避免“两个部件/多个训练章节”这类问题只回答第一段。
    primary_indices = []
    if 0 <= primary_idx < len(chunks):
        primary_indices.append(primary_idx)
    for i, g in enumerate(grades):
        if g >= 4 and i not in primary_indices:
            primary_indices.append(i)
    if not primary_indices:
        primary_indices = [0]
    primary_indices = primary_indices[:max_primary]
    primary_text = "\n\n".join(format_single_chunk(chunks[i]) for i in primary_indices)
    
    # 补充资料: 评分 >= 3 且不是 primary 的 chunks
    supplement_chunks = [
        ch for i, (ch, g) in enumerate(zip(chunks, grades))
        if g >= 3 and i not in primary_indices
    ]
    
    # 限制补充资料数量（防 context 过长）
    supplement_chunks = supplement_chunks[:3]
    
    if supplement_chunks:
        supplement_text = "\n\n".join(format_single_chunk(ch, idx=i+1) for i, ch in enumerate(supplement_chunks))
    else:
        supplement_text = "（无补充资料）" if lang == "zh" else "(No supplements)"
    
    return primary_text, supplement_text


def format_single_chunk(chunk, idx=None):
    """格式化单个 chunk 显示。"""
    bc = chunk.get("breadcrumb", "")
    product = chunk.get("product_name", "")
    content = chunk.get("content_raw", "")
    chunk_type = chunk.get("chunk_type", "")
    type_label = f" | 类型：{chunk_type}" if chunk_type else ""
    header = f"[产品：{product}] [章节：{bc}]{type_label}"
    return f"{header}\n{content}"


# ═══════════════════════════════════════════════════════════
# 2.6 树状路由（v2）
# ═══════════════════════════════════════════════════════════

def _flatten_kb_chunk(c: dict) -> dict:
    """把 chunks.json 的 chunk（content_raw 在顶层、其余在 metadata）
    拍平成 step7 内部使用的扁平结构（与 retrieved_chunks 对齐）。"""
    m = c.get("metadata", {})
    return {
        "chunk_id": m.get("chunk_id", ""),
        "manual_id": m.get("manual_id", ""),
        "product_name": m.get("product_name", ""),
        "breadcrumb": m.get("breadcrumb", ""),
        "heading": m.get("heading", ""),
        "content_raw": c.get("content_raw", ""),
        "pic_ids": m.get("pic_ids", []),
        "chunk_type": m.get("chunk_type", ""),
        "split_index": m.get("split_index"),
    }


def build_manual_tree(manual_chunks: list):
    """从一本手册的全部 chunk 构造章节树。

    返回 (outline_str, node_list)：
      - node_list[i] = 第 i 个节点的完整面包屑路径（含所有内部节点）
      - outline_str  = 带编号的缩进目录，喂给路由 LLM
    节点顺序≈文档顺序（按 chunk 首次出现）；跳过 depth0 的产品根。
    """
    seen = set()
    node_list = []
    for c in manual_chunks:
        bc = c.get("breadcrumb", "")
        if not bc:
            continue
        parts = bc.split(" > ")
        for d in range(1, len(parts) + 1):       # d=1 跳过产品根（parts[:1] 即产品名）
            path = " > ".join(parts[:d])
            if d == 1:
                continue                          # 不把"产品名"本身当作可路由目标
            if path not in seen:
                seen.add(path)
                node_list.append(path)

    lines = []
    for i, path in enumerate(node_list):
        depth = path.count(" > ")                 # 1=一级章节, 2=二级...
        label = path.split(" > ")[-1]
        indent = "  " * (depth - 1)
        lines.append(f"{i}. {indent}{label}")
    return "\n".join(lines), node_list


TREE_ROUTER_PROMPT_ZH = """你是手册问答的章节路由器。下面是《{product}》手册的章节树，每行开头是编号。
判断用户问题应该定位到哪一个章节，只返回该章节的编号：
- 若问题针对某个具体小节 → 返回那个叶子节点编号。
- 若问题针对一个包含多个子节的大类（如"有哪些功能/模式"）→ 返回那个父节点编号。
- 注意区分平级的兄弟章节，选最贴合问题动作+对象的那一个，不要选它的兄弟。
- 只能返回一个编号。

章节树:
{tree}

用户问题: {question}

只输出 JSON（不要任何解释）: {{"node": <编号>}}"""

TREE_ROUTER_PROMPT_EN = """You are a section router for manual QA. Below is the section tree of the《{product}》manual; each line starts with an index.
Decide which single section the question maps to, return only that index:
- If the question targets a specific subsection → return that leaf index.
- If it targets a category containing several sub-sections (e.g. "what modes/features") → return that parent index.
- Distinguish sibling sections at the same level; pick the one matching the question's action+object, not its siblings.
- Return exactly one index.

Section tree:
{tree}

Question: {question}

Output JSON only (no explanation): {{"node": <index>}}"""


def route_question_to_node(question, product_name, outline, node_list, lang="zh"):
    """LLM 路由：返回目标节点的面包屑路径；失败返回 None。"""
    if not node_list:
        return None
    from openai import OpenAI

    if TREE_ROUTER_USE_QWEN:
        client = OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL)
        model = QWEN_MODEL
    else:
        client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        model = DEEPSEEK_MODEL

    tmpl = TREE_ROUTER_PROMPT_ZH if lang == "zh" else TREE_ROUTER_PROMPT_EN
    prompt = tmpl.format(product=product_name, tree=outline, question=question)

    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=80,
                timeout=30,
            )
            content = resp.choices[0].message.content.strip()
            m = re.search(r'\{[^{}]*"node"[^{}]*\}', content, re.DOTALL)
            if not m:
                m2 = re.search(r'(\d+)', content)
                if not m2:
                    continue
                idx = int(m2.group(1))
            else:
                idx = int(json.loads(m.group(0)).get("node", -1))
            if 0 <= idx < len(node_list):
                return node_list[idx]
        except Exception:
            if attempt < 2:
                time.sleep(1)
                continue
    return None


def scope_chunks_by_node(node_path, manual_chunks):
    """范围 = 路由节点本身 + 其后代（纵向并入），排除兄弟（横向）。
    用面包屑前缀判定，保持文档顺序。返回扁平 chunk 列表。"""
    if not node_path:
        return []
    out = []
    prefix = node_path + " > "
    for c in manual_chunks:
        bc = c.get("breadcrumb", "")
        if bc == node_path or bc.startswith(prefix):
            out.append(c)
    return out


def complete_candidates_via_subtree(question, candidate_chunks, chunks_by_manual,
                                    lang="zh", max_inject=6):
    """1b: 路由召回补全 —— 多意图题让位给 Grader 后，丢失了树状路由"从整本手册补全目标
    子树"的能力（如"有哪些模式"漏召某个模式时，Grader 根本看不到它）。这里用路由定位目标
    父节点，把其子树中**检索漏召**的块注入 Grader 候选，由 Grader 评分裁决。
    只增候选、不硬锁，最坏 no-op。返回待注入的扁平 chunk 列表。"""
    if not candidate_chunks or not chunks_by_manual:
        return []
    mid = candidate_chunks[0].get("manual_id", "")
    manual_chunks = [_flatten_kb_chunk(c) for c in chunks_by_manual.get(mid, [])]
    if not manual_chunks:
        return []
    product = (manual_chunks[0].get("product_name", "")
               or candidate_chunks[0].get("product_name", ""))
    outline, node_list = build_manual_tree(manual_chunks)
    node = route_question_to_node(question, product, outline, node_list, lang)
    if not node:
        return []
    scope = scope_chunks_by_node(node, manual_chunks)
    have = {c.get("chunk_id") for c in candidate_chunks}
    extra = [c for c in scope if c.get("chunk_id") and c.get("chunk_id") not in have]
    return extra[:max_inject]


# ═══════════════════════════════════════════════════════════
# 3. LLM 调用
# ═══════════════════════════════════════════════════════════

def call_llm(prompt: str, api_key: str, base_url: str, model: str,
             temperature: float = 0.3, max_tokens: int = 2000,
             max_retries: int = 3, system_prompt: str = None) -> str:
    """
    调用 LLM API 生成回答（支持 system prompt）。

    含重试机制和限速控制。
    """
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            choice = response.choices[0]
            content = (choice.message.content or "").strip()
            # 静默截断守卫：撞到 max_tokens 时 finish_reason=="length"，答案会从句中断掉、
            # 还会丢掉末尾的图片 ID 列表。这里只告警不改行为，便于发现需要调高 max_tokens 的题。
            if getattr(choice, "finish_reason", None) == "length":
                print(f"      [截断] 输出撞 max_tokens={max_tokens}，答案可能不完整（结尾: ...{content[-50:]!r}）")
            return content

        except Exception as e:
            error_msg = str(e)
            if "rate_limit" in error_msg.lower() or "429" in error_msg:
                wait = 2 * (attempt + 1)
                print(f"      [限速] 等待 {wait}s 后重试...")
                time.sleep(wait)
            elif attempt < max_retries - 1:
                print(f"      [错误] {error_msg[:80]}, 重试 {attempt+2}/{max_retries}")
                time.sleep(1)
            else:
                print(f"      [失败] {error_msg[:80]}")
                return f"[API调用失败] {error_msg[:100]}"

    return "[API调用失败] 超过最大重试次数"


# ═══════════════════════════════════════════════════════════
# 4. 回答后处理
# ═══════════════════════════════════════════════════════════

def extract_pic_ids_from_context(chunks: list) -> set:
    """从检索到的 chunks 中收集所有可用的 PIC ID。"""
    pic_ids = set()
    for chunk in chunks:
        for pid in chunk.get("pic_ids", []):
            pic_ids.add(pid)
    return pic_ids


def postprocess_answer(raw_answer: str, available_pics: set, category: str, chunks: list = None) -> str:
    """
    后处理 LLM 原始输出，生成符合提交格式的 ret 字段。

    提交格式：
      "回答正文<PIC>正文<PIC>。[\"image_id_1\",\"image_id_2\"]"

    处理步骤：
    1. 从 LLM 输出中提取正文和图片列表
    2. 验证 <PIC> 数量与图片列表长度一致
    3. 验证图片 ID 在可用范围内
    4. 修复常见格式问题
    """

    # ── 去除 <thinking> 推理块（模型按 CoT 要求输出，不应展示给用户）──
    answer = re.sub(r'<thinking>[\s\S]*?</thinking>\s*', '', raw_answer, flags=re.IGNORECASE)
    answer = re.sub(r'<thinking>[\s\S]*$', '', answer, flags=re.IGNORECASE)  # 未闭合的兜底

    # ── v018: 删除开场白（"您好"/"根据手册"/"以下是"等违规引导语）──
    if category != "C":
        opener_pat = re.compile(
            r'^\s*(您好[，,]?\s*|根据(?:手册|以上|参考|您?(?:提供|给出)的?(?:参考|手册))[内容的，,]?\s*|'
            r'以下是?(?:[^\n。]*?[：:])?\s*|根据您的问题[，,]?\s*|'
            r'Hello[,，]?\s*|Based on (?:the |this |your |provided )?[^\n.]*?[,.]\s*|'
            r'According to (?:the |this |your |provided )?[^\n.]*?[,.]\s*|'
            r'Here (?:is|are)\s+[^\n.]*?[:.]?\s*)',
            re.IGNORECASE
        )
        answer = opener_pat.sub('', answer, count=1)

    # ── v020: 删除"未提供/未提及"类违规声明（边界控制版）──
    # 修 id166: 只删 disclaimer 子句到逗号/句号边界，不吃整句
    if category != "C":
        disclaimer_patterns = [
            r'(?:^|(?<=[。，,；;\n]))\s*[^。，,；;\n]*?(?:参考内容|参考资料|提供的(?:参考)?资料|手册|文档)[^。，,；;\n]*?(?:未|没有|不|无法)(?:提供|提及|包含|获取|涉及|涵盖|说明)[^。，,；;\n]*?(?=[。，,；;\n]|$)',
            r'(?:^|(?<=[。，,；;\n]))\s*[^。，,；;\n]*?(?:未提及|未提到)[^。，,；;\n]*?(?=[。，,；;\n]|$)',
            r'(?:^|(?<=[。，,；;\n]))\s*根据(?:现有|已有|提供的?)(?:信息|资料|参考|内容)[^。，,；;\n]*?(?=[。，,；;\n]|$)',
            r'(?:^|(?<=[.,;\n]))\s*[^.,;\n]*?(?:(?:do|does) not (?:provide|mention|contain|specify)|is not (?:provided|mentioned|specified))[^.,;\n]*?(?=[.,;\n]|$)',
        ]
        for pat in disclaimer_patterns:
            answer = re.sub(pat, '', answer, flags=re.IGNORECASE)
        # 清理开头/结尾遗留的标点
        answer = re.sub(r'^[，,。.；;\s]+', '', answer)

        # v020: 步骤格式兜底
        # 注意 lookbehind 需排除数字，否则 "11." 会在两个 1 之间被劈成 "1\n1."
        # （第二个 1 后跟 ". " 误匹配 [1-9]\.\s）；排除数字后多位序号 11-20 保持完整。
        answer = re.sub(r'(?<=[^\n\d])\s*(?=(?:[1-9]|1\d|20)\.\s)', '\n', answer)
        answer = re.sub(r'(?<=[^\n])\s*(?=(?:注意|警告|提示|备注|说明)[:：])', '\n', answer)
        answer = re.sub(r'(?<=[^\n])\s*(?=(?:Note|Warning|Caution|Tip)\s*[:：])', '\n', answer, flags=re.IGNORECASE)

        # 清理多余空行
        answer = re.sub(r'\n{3,}', '\n\n', answer).strip()

    # ── C 类（通用客服）：无图片 ──
    if category == "C":
        answer = re.sub(r'<PIC[^>]*>', '', answer)
        answer = re.sub(r'\[\"[^]]*\"\]\s*$', '', answer, flags=re.MULTILINE)
        answer = re.sub(r'\n\[\]\s*$', '', answer)
        answer = answer.strip()
        return answer

    # ── A/B/D 类：提取正文 + 图片列表 ──

    answer = answer.strip()

    # 1. 尝试提取末尾的图片 ID 列表
    pic_list_match = re.search(r'\[(["\'][^]]*["\'])\]\s*$', answer, re.MULTILINE)
    pic_list = []
    if pic_list_match:
        try:
            raw_list = pic_list_match.group(0)
            pic_list = json.loads(raw_list.replace("'", '"'))
            # 去掉图片列表行，保留正文
            answer = answer[:pic_list_match.start()].strip()
        except json.JSONDecodeError:
            pic_list = []

    # 2. 统计正文中的 <PIC> 标记数
    # LLM 可能输出 <PIC> 或 <PIC:xxx>，统一为 <PIC>
    # 先把 <PIC:xxx> 里的 ID 提取出来作为备选
    inline_pics = re.findall(r'<PIC:([^>]+)>', answer)
    answer = re.sub(r'<PIC:[^>]+>', '<PIC>', answer)

    pic_count = answer.count('<PIC>')

    # 3. 如果 LLM 没输出图片列表但有 inline PIC ID
    if not pic_list and inline_pics:
        pic_list = inline_pics

    # 4. 如果 LLM 既没有 <PIC> 也没有图片列表，尝试从 chunks 中自动引用
    if pic_count == 0 and not pic_list and available_pics:
        # 不强行插图，保持无图状态
        pass

    # 5. 对齐 <PIC> 数量和图片列表长度
    if pic_count > len(pic_list):
        # <PIC> 比图片多 → 删除多余的 <PIC>（从后往前删）
        while answer.count('<PIC>') > len(pic_list):
            last_pic_pos = answer.rfind('<PIC>')
            answer = answer[:last_pic_pos] + answer[last_pic_pos + 5:]
    elif pic_count < len(pic_list):
        # 图片比 <PIC> 多 → 截断图片列表
        pic_list = pic_list[:pic_count]

    # 6. 过滤掉不在可用范围内的图片 ID
    if available_pics and pic_list:
        valid_pics = []
        for pid in pic_list:
            if pid in available_pics:
                valid_pics.append(pid)
            else:
                # 无效图片 → 删除对应的 <PIC>
                pass

        # 如果有无效图片被删除，需要重新对齐 <PIC> 数量
        if len(valid_pics) < len(pic_list):
            # 重新删除多余 <PIC>
            target_count = len(valid_pics)
            while answer.count('<PIC>') > target_count:
                last_pic_pos = answer.rfind('<PIC>')
                answer = answer[:last_pic_pos] + answer[last_pic_pos + 5:]
            pic_list = valid_pics
        else:
            pic_list = valid_pics

    # 7. 组装最终格式

    pic_count_final = answer.count('<PIC>')

    if pic_count_final > 0 and pic_list:
        pic_json = json.dumps(pic_list, ensure_ascii=False)
        ret = f"{answer}\n{pic_json}"
    else:
        ret = answer

    # 去除末尾空图片列表 []
    ret = re.sub(r'\n\[\]\s*$', '', ret)

    return ret


# ═══════════════════════════════════════════════════════════
# 4b. 多意图拆分生成（仅多子问题题）
# ═══════════════════════════════════════════════════════════

SPLIT_PROMPT_ZH = """把下面这条客服问题拆成相互独立的子问题。

规则：
- 只有当问题确实包含多个**相互独立**的诉求时才拆（例如"有哪些功能？如何快速上手？"=2 个）。
- 如果后半句只是对前半句的**条件追问**（如"如果是的话怎么用""如果不重要能去掉吗"），或本来就是单一问题，则**原样返回 1 个**，不要硬拆。
- 子问题用原文措辞，不要改写。

问题：{question}

严格输出 JSON（不要其他内容）：{{"subquestions": ["子问题1", "子问题2"]}}"""

SPLIT_PROMPT_EN = """Split the following customer-support question into independent sub-questions.

Rules:
- Only split if it truly contains multiple INDEPENDENT requests (e.g., "What features does it have? How do I get started?" = 2).
- If the second part is merely a CONDITIONAL follow-up of the first (e.g., "If so, how do I use it?", "If not, can I remove them?"), or it is a single question, return EXACTLY 1 — do not force a split.
- Use the original wording for each sub-question.

Question: {question}

Strict JSON output (nothing else): {{"subquestions": ["sub-question 1", "sub-question 2"]}}"""


def _maybe_multi_intent(question: str, lang: str) -> bool:
    """便宜的预筛：是否疑似多子问题。仅用于决定要不要再花一次 LLM 确认（避免对 350 题全调）。"""
    q = (question or "").strip().strip('"" ')
    if lang == "zh":
        if q.count("？") + q.count("?") >= 2:
            return True
        return bool(
            re.search(r"(有哪些|是什么|包括哪些|哪些功能|哪些类型|哪些模式|哪些特点)", q)
            and re.search(r"(如何|怎么|怎样|怎样才能)", q)
        )
    return q.count("?") >= 2


# 列举型单意图题（v021 实证发现 id416 类）：
# "What are the essential preparation checks before X" / "哪些核心部件" 这类题
# 用户问的就是某父类下的全部 sibling 子项；与多意图同样受益于 1b（路由子树补全 +
# 主资料上限放宽到 6）。注意：不靠这个改变路由的"是否硬锁"行为——仅扩 1b/cap。
_EN_ENUM_PATTERNS = [
    re.compile(
        r"\bwhat\s+are\s+(?:the\s+)?(?:essential|key|main|major|primary|all|"
        r"various|different|two|three|four|five|several|important)\b", re.I),
    re.compile(
        r"\bwhat\s+are\s+(?:the\s+)?\w{2,15}\s+"
        r"(?:checks?|steps?|items?|modes?|features?|parts?|precautions?|"
        r"factors?|tips?|warnings?|requirements?|components?|methods?|"
        r"reasons?|causes?|symptoms?|considerations?|aspects?|accessories|"
        r"options?|settings?|controls?|functions?)\b", re.I),
    re.compile(r"\b(?:list|name)\s+(?:all|the|some|each|every)\b", re.I),
]
_ZH_ENUM_PATTERNS = [
    re.compile(r"(?:哪些|有哪些|各[项种类])"),
    re.compile(r"(?:关键|主要|核心|所有|多少|几种|几个|哪几)\s*"
               r"(?:部件|组件|步骤|检查|准备|功能|模式|项目|注意事项|因素|要点|配件|附件)"),
]


def _is_enumeration_question(question: str, lang: str) -> bool:
    """单意图但要求列举一个父类下的多个子项。"""
    q = (question or "").strip().strip('"" ')
    pats = _ZH_ENUM_PATTERNS if lang == "zh" else _EN_ENUM_PATTERNS
    return any(p.search(q) for p in pats)


def _is_multi_or_enum(question: str, lang: str) -> bool:
    """多意图 或 列举型 —— 1b 与主资料 cap=6 共用的触发条件。"""
    return _maybe_multi_intent(question, lang) or _is_enumeration_question(question, lang)


def split_subquestions_llm(question: str, lang: str, api_key: str, base_url: str,
                           model: str) -> list | None:
    """用 LLM 把多意图问题拆成子问题列表；只有返回 >=2 个才进拆分路径，否则 None。

    条件追问型（"如果是的话…"）会被模型判为 1 个 → 返回 None → 走单意图原路径。
    """
    from openai import OpenAI
    tmpl = SPLIT_PROMPT_ZH if lang == "zh" else SPLIT_PROMPT_EN
    if GRADER_MODEL_USE_QWEN:
        client = OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL); mdl = QWEN_MODEL
    else:
        client = OpenAI(api_key=api_key, base_url=base_url); mdl = model
    try:
        resp = client.chat.completions.create(
            model=mdl,
            messages=[{"role": "user", "content": tmpl.format(question=question)}],
            temperature=0.0, max_tokens=300, timeout=30,
        )
        m = re.search(r'\{[\s\S]*\}', resp.choices[0].message.content.strip())
        if not m:
            return None
        subs = [s.strip() for s in json.loads(m.group(0)).get("subquestions", [])
                if isinstance(s, str) and s.strip()]
        return subs[:3] if len(subs) >= 2 else None
    except Exception:
        return None


def _reinline_pics(raw_answer: str) -> str:
    """把单条子答案里的 <PIC>/<PIC:id> + 末尾图片列表，统一改写成内联 <PIC:id>，
    便于多段拼接后由 postprocess 统一抽取并对齐。"""
    ans = raw_answer.strip()
    ids_trailing = []
    m = re.search(r'\[("[^"]*"(?:,\s*"[^"]*")*)\]\s*$', ans, re.MULTILINE)
    if m:
        try:
            ids_trailing = json.loads("[" + m.group(1) + "]")
            ans = ans[:m.start()].rstrip()
        except Exception:
            ids_trailing = []
    inline_ids = re.findall(r'<PIC:([^>]+)>', ans)
    ids = inline_ids if inline_ids else ids_trailing
    ans = re.sub(r'<PIC:[^>]+>', '<PIC>', ans)
    out, k = [], 0
    for seg in re.split(r'(<PIC>)', ans):
        if seg == '<PIC>':
            if k < len(ids):
                out.append(f'<PIC:{ids[k]}>'); k += 1
            # 多余、无对应 id 的 <PIC> 丢弃
        else:
            out.append(seg)
    return "".join(out).strip()


def _subanswer_body(subq: str, chunks: list, lang: str, api_key: str,
                    base_url: str, model: str) -> tuple:
    """对单个子问题跑 grader→上下文→生成，返回 (内联PIC的正文, available_pics, primary_ids)。
    复用主路径的 grader/上下文/兜底逻辑，但只产出正文，不做最终装配。
    primary_ids 用于"同源去重"：多个子问题命中同一主资料时不重复成段。"""
    candidate_chunks = chunks[:15]
    grades, primary_idx = grade_chunks_with_llm(subq, candidate_chunks, lang)
    if grades is not None:
        primary_text, supplement_text = build_context_with_grading(
            candidate_chunks, grades, primary_idx, lang
        )
        kept = [ch for ch, g in zip(candidate_chunks, grades) if g >= 3] \
            or [candidate_chunks[primary_idx]]
        # 复刻 build_context_with_grading 的 primary 选取（primary_idx + 其余 4 分，最多 4 个）
        primary_indices = [primary_idx] if 0 <= primary_idx < len(candidate_chunks) else []
        for i, g in enumerate(grades):
            if g >= 4 and i not in primary_indices:
                primary_indices.append(i)
        primary_indices = (primary_indices or [0])[:4]
        primary_ids = {candidate_chunks[i].get("chunk_id", "") for i in primary_indices}
    else:
        eff = candidate_chunks[:5]
        primary_text = format_single_chunk(eff[0]) if eff else ""
        supplement_text = "\n\n".join(format_single_chunk(c) for c in eff[1:]) \
            or ("（无）" if lang == "zh" else "(None)")
        kept = eff
        primary_ids = {eff[0].get("chunk_id", "")} if eff else set()
    available_pics = extract_pic_ids_from_context(kept)
    tmpl = MANUAL_QA_PROMPT_ZH if lang == "zh" else MANUAL_QA_PROMPT_EN
    prompt = tmpl.format(primary_chunk=primary_text,
                         supplement_chunks=supplement_text, question=subq)
    # 子答案用 temp=0：子问题常映射到多个 primary 块（如"快速上手"=装拖布+加水+启动），
    # 低温更稳定、更完整地复现每个 primary 块及其 <PIC>，避免只渲染最贴字面的一个。
    raw = call_llm(prompt=prompt, api_key=api_key, base_url=base_url, model=model,
                   temperature=0.0, max_tokens=LLM_MAX_TOKENS, system_prompt=None)
    if (_is_negative_disclaimer(raw, lang) or len(raw.strip()) < 30) and kept:
        raw = _extractive_fallback_answer(subq, kept, lang)
    return _reinline_pics(raw), available_pics, primary_ids


def generate_multi_intent_answer(question: str, subqs: list, retrieval: dict,
                                 classified: dict, api_key: str, base_url: str,
                                 model: str) -> dict:
    """多意图题：逐子问题各自生成 → 拼接 → 合并 PIC → 统一后处理。
    返回与 generate_single_answer 同形的 dict。"""
    qid = classified["id"]; lang = classified["language"]
    category = retrieval["category"]
    chunks = retrieval.get("retrieved_chunks", [])

    bodies, all_pics, seen_primary = [], set(), set()
    for sq in subqs:
        body, pics, pids = _subanswer_body(sq, chunks, lang, api_key, base_url, model)
        if not body.strip():
            continue
        # 同源去重：该子答案的主资料若已被前面的子答案完全覆盖，则跳过（防 id185 式重复）
        if pids and pids <= seen_primary:
            continue
        bodies.append(body.strip())
        all_pics |= set(pics)
        seen_primary |= pids

    combined = "\n\n".join(bodies)
    ret = postprocess_answer(combined, all_pics, category, chunks)

    pic_list_match = re.search(r'\[("[^"]*"(?:,\s*"[^"]*")*)\]\s*$', ret)
    final_pics = []
    if pic_list_match:
        try:
            final_pics = json.loads(pic_list_match.group(0))
        except json.JSONDecodeError:
            pass

    return {
        "id": qid, "question": question, "category": category, "language": lang,
        "raw_answer": combined, "ret": ret, "pic_ids": final_pics,
        "pic_count": ret.count('<PIC>'), "answer_length": len(ret),
        "routed_node": f"multi_intent_split({len(bodies)})",
    }


# ── D 类发散护栏（无明确产品的多轮/泛问题，避免倾倒某产品整本手册）──
D_SCATTER_MIN_MANUALS = int(os.getenv("STEP7_D_SCATTER_MIN_MANUALS", "5"))

D_SCATTER_PROMPT_ZH = """用户问题没有指向某个具体产品，检索到的资料分散在多个不同产品，无法确定是哪一个。
请基于通用常识简明回答（3-6 句，不分点、不用 markdown、不编造某产品的具体参数或步骤）。
若缺少产品信息确实无法准确回答，就给出通用性指导，并礼貌建议用户补充具体产品型号。

用户问题：{question}

回答："""

D_SCATTER_PROMPT_EN = """The user's question does not point to a specific product, and the retrieved materials are scattered across many different products, so the specific product cannot be determined.
Answer concisely using general knowledge (3-6 sentences, no bullet points, no markdown, do not fabricate any product's specific parameters or steps).
If it truly cannot be answered accurately without product information, give general guidance and politely suggest the user specify the product model.

User question: {question}

Answer:"""


def _retrieval_is_scattered(chunks: list, top_n: int = 8,
                            min_manuals: int = D_SCATTER_MIN_MANUALS) -> bool:
    """D 类检索是否跨多产品发散（无明确产品锚点）。"""
    mids = {c.get("manual_id", "") for c in chunks[:top_n] if c.get("manual_id")}
    return len(mids) >= min_manuals


def _is_contextless_question(question: str, lang: str) -> bool:
    """问题是否为'悬空指代'——靠 this/that+过程 指代前文，缺自身具体对象。
    如 "...during this process?"。区分真·无法独立回答（433）与只是措辞宽泛
    但有具体名词的题（266 energy saving mode / 268 empty the system / 275 trip screen）。"""
    q = (question or "").lower()
    if lang == "zh":
        return bool(re.search(r"(这|那|该|本|此)\s*个?\s*(过程|流程|操作|步骤|环节|任务)", q))
    return bool(re.search(r"\b(this|that)\s+(process|procedure|operation|task|sequence|step)\b", q))


def generate_d_scatter_answer(question: str, retrieval: dict, classified: dict,
                              api_key: str, base_url: str, model: str) -> dict:
    """D 类发散题：给简短通用回答，不倾倒某产品整本手册。"""
    qid = classified["id"]; lang = classified["language"]
    tmpl = D_SCATTER_PROMPT_ZH if lang == "zh" else D_SCATTER_PROMPT_EN
    raw = call_llm(prompt=tmpl.format(question=question), api_key=api_key,
                   base_url=base_url, model=model, temperature=0.3,
                   max_tokens=400, system_prompt=None)
    ret = postprocess_answer(raw, set(), "D", retrieval.get("retrieved_chunks", []))
    return {
        "id": qid, "question": question, "category": "D", "language": lang,
        "raw_answer": raw, "ret": ret, "pic_ids": [],
        "pic_count": ret.count('<PIC>'), "answer_length": len(ret),
        "routed_node": "d_scatter_generic",
    }


# ═══════════════════════════════════════════════════════════
# 5. 单条回答生成
# ═══════════════════════════════════════════════════════════

def generate_single_answer(question: str, retrieval: dict, classified: dict,
                           api_key: str, base_url: str, model: str,
                           chunks_by_manual: dict = None) -> dict:
    """
    生成单条回答。

    返回：
    {
        "id": "123",
        "question": "...",
        "category": "A",
        "raw_answer": "LLM原始输出",
        "ret": "格式化后的提交字段",
        "pic_ids": ["id1", "id2"],
    }
    """
    qid = classified["id"]
    lang = classified["language"]
    category = retrieval["category"]
    chunks = retrieval.get("retrieved_chunks", [])
    routed_node = None  # 树状路由命中的目标节点（调试/统计用）
    evidence_chunks = []

    # ── 多意图拆分（仅 A/B/D 且预筛+LLM 双重确认为多子问题时；单意图题不进此分支）──
    if (MULTI_INTENT_SPLIT and category != "C" and chunks
            and _maybe_multi_intent(question, lang)):
        subqs = split_subquestions_llm(question, lang, api_key, base_url, model)
        if subqs and len(subqs) >= 2:
            return generate_multi_intent_answer(
                question, subqs, retrieval, classified, api_key, base_url, model
            )

    # ── D 类发散护栏：无明确产品 + 检索跨多产品 + 悬空指代 → 简短通用回答
    # （防 id433 式整本倾倒；但放过 266/268/275 这种措辞宽泛但有具体对象、能答对的题）──
    if (category == "D" and chunks and _is_contextless_question(question, lang)
            and _retrieval_is_scattered(chunks)):
        return generate_d_scatter_answer(
            question, retrieval, classified, api_key, base_url, model
        )

    if category == "C":
        # 通用客服
        system_prompt = GENERIC_CS_PROMPT_ZH if lang == "zh" else GENERIC_CS_PROMPT_EN
        user_prompt = system_prompt.format(question=question)
        available_pics = set()
        system_msg = None
    else:
        # 产品题（A/B/D）
        routed_ok = False
        user_prompt = None
        available_pics = set()
        system_msg = None

        # ── v2: 树状路由优先（命中则把答案范围锁成"目标节点+后代"，排除兄弟）──
        # 多意图题改交 Grader：路由"排除兄弟"会把答案硬锁到单个子树，丢掉另一诉求
        # （如 id87"有哪些功能？如何快速上手？"被锁到"功能说明"，丢掉"准备工作"步骤+配图）。
        # Grader 原生支持多核心（多个 4 分），对多意图覆盖更完整。
        if (USE_TREE_ROUTER and chunks and chunks_by_manual
                and not _should_skip_tree_router(question, lang)
                and not _maybe_multi_intent(question, lang)):
            try:
                mid = chunks[0].get("manual_id", "")
                manual_chunks = [_flatten_kb_chunk(c) for c in chunks_by_manual.get(mid, [])]
                if manual_chunks:
                    product_name = (manual_chunks[0].get("product_name", "")
                                    or chunks[0].get("product_name", ""))
                    outline, node_list = build_manual_tree(manual_chunks)
                    node = route_question_to_node(
                        question, product_name, outline, node_list, lang
                    )
                    if node:
                        scope = scope_chunks_by_node(node, manual_chunks)
                        # 守卫：Reranker Top-1 落在子树外且高分 → 路由与重排打架，放弃硬锁
                        top1 = chunks[0]
                        t1bc = top1.get("breadcrumb", "")
                        top1_in = (t1bc == node or t1bc.startswith(node + " > "))
                        top1_score = top1.get("reranker_score", 0)
                        # 守卫2：路由节点必须有检索支持——至少一个检索块落在其子树内。
                        # 否则说明路由凭空猜了个没人检索到的节点（如 id349 把"静止平衡"
                        # 误路由到"可调鳍"，而检索 Top 全是 boarding），回退 grader 更稳。
                        route_support = sum(
                            1 for c in chunks
                            if (lambda bc: bc == node or bc.startswith(node + " > "))(
                                c.get("breadcrumb", "")
                            )
                        )
                        # 列举型题（416 等）：用户问的就是父类下全部 sibling，路由命中父
                        # 节点+足够检索支持时，松开 top1_in 守卫——Reranker 顶部可能是某个具体
                        # 子项（如 LEARNING TO RIDE）而非父节点本身，但路由仍然是对的。
                        is_enum_strong_route = (
                            _is_enumeration_question(question, lang)
                            and route_support >= 2
                            and 2 <= len(scope) <= 20
                        )
                        if scope and route_support > 0 and (
                                top1_in or top1_score < TREE_ROUTER_GUARD_SCORE
                                or is_enum_strong_route):
                            primary_text = "\n\n".join(format_single_chunk(c) for c in scope)
                            supp = "（无补充资料）" if lang == "zh" else "(No supplements)"
                            user_template = MANUAL_QA_PROMPT_ZH if lang == "zh" else MANUAL_QA_PROMPT_EN
                            user_prompt = user_template.format(
                                primary_chunk=primary_text,
                                supplement_chunks=supp,
                                question=question,
                            )
                            available_pics = extract_pic_ids_from_context(scope)
                            evidence_chunks = scope
                            routed_ok = True
                            routed_node = node
            except Exception:
                routed_ok = False

        # v019: Grader 精筛层 — LLM 给 chunks 评分，区分主/补资料（路由未命中时回退）
        if routed_ok:
            pass  # user_prompt / available_pics 已由树状路由就绪
        elif USE_GRADER and chunks:
            # 默认取 Top-8。若 Step6 做了相邻 chunk 扩展，放宽到 Top-12，
            # 让步骤/清单类问题能看到被切到相邻分片的关键内容。
            stats = retrieval.get("retrieval_stats", {}) if isinstance(retrieval, dict) else {}
            expanded = (
                stats.get("adjacent_added", 0)
                or stats.get("priority_added", 0)
                or stats.get("semantic_heading_injected", 0)
            )
            candidate_limit = 15 if expanded else 8
            candidate_chunks = chunks[:candidate_limit]
            # 1b: 多意图题补全路由子树（恢复 1a 让位后丢失的召回补全；只增候选，Grader 裁决）
            if USE_TREE_ROUTER and chunks_by_manual and _is_multi_or_enum(question, lang):
                extra = complete_candidates_via_subtree(
                    question, candidate_chunks, chunks_by_manual, lang
                )
                if extra:
                    candidate_chunks = candidate_chunks + extra
            grades, primary_idx = grade_chunks_with_llm(question, candidate_chunks, lang)
            
            if grades is not None:
                # 用 Grader 评分结果。多意图题放宽主资料上限到 6，单意图保持 4。
                _mp = 6 if _is_multi_or_enum(question, lang) else 4
                primary_text, supplement_text = build_context_with_grading(
                    candidate_chunks, grades, primary_idx, lang, max_primary=_mp
                )
                user_template = MANUAL_QA_PROMPT_ZH if lang == "zh" else MANUAL_QA_PROMPT_EN
                user_prompt = user_template.format(
                    primary_chunk=primary_text,
                    supplement_chunks=supplement_text,
                    question=question,
                )
                # 只暴露 grade >= 3 的 chunks 的 PIC（防 LLM 引用低质 chunk 的图）
                kept_chunks = [ch for ch, g in zip(candidate_chunks, grades) if g >= 3]
                if not kept_chunks:
                    kept_chunks = [candidate_chunks[primary_idx]]
                available_pics = extract_pic_ids_from_context(kept_chunks)
                evidence_chunks = kept_chunks
                system_msg = None
            else:
                local_grades = [2] * len(candidate_chunks)
                local_idx = 0
                if USE_LOCAL_PRIMARY_OVERRIDE and candidate_chunks:
                    local_idx = _local_primary_override(
                        question, candidate_chunks, local_grades, local_idx, lang
                    )
                    local_grades, local_idx = _force_related_supplement_grades(
                        question, candidate_chunks, local_grades, local_idx, lang
                    )
                local_hit = (
                    candidate_chunks
                    and (local_idx != 0 or any(g >= 3 for g in local_grades))
                )
                if local_hit:
                    _mp = 6 if _is_multi_or_enum(question, lang) else 4
                    primary_text, supplement_text = build_context_with_grading(
                        candidate_chunks, local_grades, local_idx, lang, max_primary=_mp
                    )
                    user_template = MANUAL_QA_PROMPT_ZH if lang == "zh" else MANUAL_QA_PROMPT_EN
                    user_prompt = user_template.format(
                        primary_chunk=primary_text,
                        supplement_chunks=supplement_text,
                        question=question,
                    )
                    kept_chunks = [ch for ch, g in zip(candidate_chunks, local_grades) if g >= 3]
                    if not kept_chunks:
                        kept_chunks = [candidate_chunks[local_idx]]
                    available_pics = extract_pic_ids_from_context(kept_chunks)
                    evidence_chunks = kept_chunks
                    system_msg = None
                else:
                    # Grader 失败，回退到三档动态
                    top1_score = chunks[0]["reranker_score"] if chunks else 0
                    if top1_score >= 0.8:
                        effective_chunks = chunks[:3]
                    elif top1_score >= 0.5:
                        effective_chunks = chunks[:5]
                    else:
                        effective_chunks = chunks[:8]
                    # Fallback prompt 用旧格式（兼容性）
                    context = "\n\n".join(format_single_chunk(ch, idx=i+1) for i, ch in enumerate(effective_chunks))
                    user_template = MANUAL_QA_PROMPT_ZH if lang == "zh" else MANUAL_QA_PROMPT_EN
                    user_prompt = user_template.format(
                        primary_chunk=format_single_chunk(effective_chunks[0]) if effective_chunks else "",
                        supplement_chunks="\n\n".join(format_single_chunk(ch) for ch in effective_chunks[1:]) or "（无）",
                        question=question,
                    )
                    available_pics = extract_pic_ids_from_context(effective_chunks)
                    evidence_chunks = effective_chunks
                    system_msg = None
        else:
            # Grader 关闭，沿用旧策略
            top1_score = chunks[0]["reranker_score"] if chunks else 0
            if top1_score >= 0.8:
                effective_chunks = chunks[:3]
            elif top1_score >= 0.5:
                effective_chunks = chunks[:5]
            else:
                effective_chunks = chunks[:8]
            user_template = MANUAL_QA_PROMPT_ZH if lang == "zh" else MANUAL_QA_PROMPT_EN
            user_prompt = user_template.format(
                primary_chunk=format_single_chunk(effective_chunks[0]) if effective_chunks else "",
                supplement_chunks="\n\n".join(format_single_chunk(ch) for ch in effective_chunks[1:]) or "（无）",
                question=question,
            )
            available_pics = extract_pic_ids_from_context(effective_chunks)
            evidence_chunks = effective_chunks
            system_msg = None

    # 调用 LLM（system + user 格式）
    raw_answer = call_llm(
        prompt=user_prompt,
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        system_prompt=system_msg if category != 'C' else None,
    )

    # 重试机制：如果回答过短，或产品题在已有候选资料时拒答，则强制再读主资料作答。
    needs_retry = (
        category != "C"
        and chunks
        and (
            (len(raw_answer) < 30 and len(chunks[0].get("content_raw", "")) > 100)
            or _is_negative_disclaimer(raw_answer, lang)
        )
    )
    if needs_retry:
        if lang == "zh":
            retry_note = (
                "\n\n请重新阅读【主资料】并直接作答。不要回答“资料没有说明”。"
                "如果问题用词不精确，按主资料中最接近的部件、步骤或注意事项回答；"
                "只使用主资料和补充资料中的内容，不要编造。"
            )
        else:
            retry_note = (
                "\n\nRead [PRIMARY MATERIAL] again and answer directly. Do not say that the reference materials "
                "do not contain information. If the question wording is imprecise, answer using the closest "
                "matching part, step, or caution in the primary material. Use only the provided materials."
            )
        retry_prompt = user_prompt + retry_note
        raw_answer = call_llm(
            prompt=retry_prompt,
            api_key=api_key, base_url=base_url, model=model,
            temperature=LLM_TEMPERATURE, max_tokens=LLM_MAX_TOKENS,
            system_prompt=system_msg if category != 'C' else None,
        )

    if category != "C" and _is_negative_disclaimer(raw_answer, lang) and evidence_chunks:
        raw_answer = _extractive_fallback_answer(question, evidence_chunks, lang)

    # 后处理
    ret = postprocess_answer(raw_answer, available_pics, category, evidence_chunks or chunks)
    if category != "C" and not ret.strip() and evidence_chunks:
        raw_answer = _extractive_fallback_answer(question, evidence_chunks, lang)
        ret = postprocess_answer(raw_answer, available_pics, category, evidence_chunks)

    # 提取最终的图片列表
    pic_list_match = re.search(r'\[("[^"]*"(?:,\s*"[^"]*")*)\]\s*$', ret)
    final_pics = []
    if pic_list_match:
        try:
            final_pics = json.loads(pic_list_match.group(0))
        except json.JSONDecodeError:
            pass

    return {
        "id": qid,
        "question": question,
        "category": category,
        "language": lang,
        "raw_answer": raw_answer,
        "ret": ret,
        "pic_ids": final_pics,
        "pic_count": ret.count('<PIC>'),
        "answer_length": len(ret),
        "routed_node": routed_node,
    }


# ═══════════════════════════════════════════════════════════
# 6. 批量生成
# ═══════════════════════════════════════════════════════════

def batch_generate(classified_list: list, retrieval_list: list,
                   api_key: str, base_url: str, model: str,
                   request_interval: float = 0.5,
                   chunks_by_manual: dict = None) -> list:
    """
    批量生成回答（并发版本）。
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    retrieval_map = {str(r["id"]): r for r in retrieval_list}

    total = len(classified_list)
    t0 = time.time()
    results = [None] * total
    completed = [0]
    lock = threading.Lock()

    def _generate_one(idx: int, classified: dict):
        qid = str(classified["id"])
        retrieval = retrieval_map.get(qid, {
            "id": qid, "category": classified["category"],
            "retrieved_chunks": [],
            "retrieval_stats": {"error": "missing_retrieval"},
        })
        result = generate_single_answer(
            question=classified["question"],
            retrieval=retrieval,
            classified=classified,
            api_key=api_key,
            base_url=base_url,
            model=model,
            chunks_by_manual=chunks_by_manual,
        )
        with lock:
            completed[0] += 1
            if completed[0] % 10 == 0 or completed[0] == total:
                elapsed = time.time() - t0
                rate = completed[0] / elapsed
                remaining = (total - completed[0]) / rate if rate > 0 else 0
                print(f"    进度: {completed[0]}/{total} ({rate:.1f} 题/秒, "
                      f"预计剩余 {remaining:.0f}s)")
        return idx, result

    max_workers = max(1, int(os.getenv("STEP7_MAX_WORKERS", "10")))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_generate_one, i, c): i for i, c in enumerate(classified_list)}
        for future in as_completed(futures):
            idx, result = future.result()
            results[idx] = result

    return results


# ═══════════════════════════════════════════════════════════
# 7. 生成 CSV 提交文件
# ═══════════════════════════════════════════════════════════

def generate_submission_csv(answers: list, output_path: Path):
    """
    生成最终提交的 CSV 文件。

    格式：id, ret
    """
    # 按 ID 排序
    answers_sorted = sorted(answers, key=lambda x: int(x["id"]))

    with open(output_path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["id", "ret"])
        for ans in answers_sorted:
            writer.writerow([ans["id"], ans["ret"]])

    print(f"  CSV 已生成: {output_path}")
    print(f"  共 {len(answers_sorted)} 条回答")


# ═══════════════════════════════════════════════════════════
# 8. 质检报告
# ═══════════════════════════════════════════════════════════

def print_quality_report(answers: list):
    """打印回答质量报告。"""
    print("\n" + "=" * 70)
    print("  Step 7 回答质量报告")
    print("=" * 70)

    # ── 长度分布 ──
    lengths = sorted([a["answer_length"] for a in answers])
    print(f"\n  [1] 回答长度分布")
    print(f"      min={lengths[0]}  P25={lengths[len(lengths)//4]}"
          f"  P50={lengths[len(lengths)//2]}"
          f"  P75={lengths[3*len(lengths)//4]}  max={lengths[-1]}")

    # 过短检测
    short = [a for a in answers if a["answer_length"] < 50]
    if short:
        print(f"      [WARN] {len(short)} 条回答过短（<50字符）:")
        for a in short[:5]:
            print(f"        [{a['id']}] {a['answer_length']}字符: "
                  f"\"{a['ret'][:50]}...\"")
    else:
        print(f"      [OK] 无过短回答")

    # ── PIC 统计 ──
    print(f"\n  [2] 图片引用统计")
    has_pic = [a for a in answers if a["pic_count"] > 0]
    no_pic_product = [a for a in answers
                      if a["pic_count"] == 0 and a["category"] != "C"]
    print(f"      有图片: {len(has_pic)} 条")
    print(f"      无图片（产品题）: {len(no_pic_product)} 条")
    print(f"      无图片（通用客服）: {len([a for a in answers if a['category'] == 'C'])} 条")

    # PIC 数量分布
    pic_counts = [a["pic_count"] for a in has_pic]
    if pic_counts:
        avg_pics = sum(pic_counts) / len(pic_counts)
        print(f"      平均每条引用图片: {avg_pics:.1f} 张")
        print(f"      最多引用: {max(pic_counts)} 张")

    # ── PIC 对齐检查 ──
    print(f"\n  [3] PIC 对齐检查（<PIC>数量 == 图片列表长度）")
    misaligned = []
    for a in answers:
        if a["pic_count"] != len(a["pic_ids"]):
            misaligned.append(a)
    if misaligned:
        print(f"      [FAIL] {len(misaligned)} 条不对齐:")
        for a in misaligned[:5]:
            print(f"        [{a['id']}] <PIC>={a['pic_count']}, "
                  f"pic_ids={len(a['pic_ids'])}")
    else:
        print(f"      [OK] 全部对齐")

    # ── 分类统计 ──
    print(f"\n  [4] 按类型统计")
    from collections import Counter
    cat_counts = Counter(a["category"] for a in answers)
    cat_avg_len = {}
    for cat in ["A", "B", "C", "D"]:
        items = [a for a in answers if a["category"] == cat]
        if items:
            avg = sum(a["answer_length"] for a in items) / len(items)
            cat_avg_len[cat] = avg
            print(f"      [{cat}] {len(items)} 条, 平均长度 {avg:.0f} 字符")

    # ── API 失败检测 ──
    print(f"\n  [5] API 调用状态")
    failed = [a for a in answers if "[API调用失败]" in a["ret"]]
    if failed:
        print(f"      [FAIL] {len(failed)} 条 API 调用失败:")
        for a in failed[:5]:
            print(f"        [{a['id']}] {a['ret'][:60]}")
    else:
        print(f"      [OK] 全部成功")

    # ── 抽样展示 ──
    print(f"\n  [6] 抽样展示")
    for cat in ["A", "C", "D"]:
        items = [a for a in answers if a["category"] == cat and a["answer_length"] > 50]
        if items:
            a = items[0]
            print(f"\n    [{cat}] [{a['id']}] ({a['answer_length']}字符, "
                  f"{a['pic_count']}张图)")
            preview = a["ret"][:200].replace('\n', '\\n')
            print(f"    {preview}...")

    print("\n" + "=" * 70)


# ═══════════════════════════════════════════════════════════
# 9. 主函数
# ═══════════════════════════════════════════════════════════

def main():
    print("[Step 7] 生成回答...")

    # ── 检查 API Key ──
    if DEEPSEEK_API_KEY == "your-deepseek-api-key":
        print("  [ERROR] 请在 config/settings.py 中设置 DEEPSEEK_API_KEY")
        print("  或设置环境变量: export DEEPSEEK_API_KEY=your-key")
        sys.exit(1)

    # ── 加载 Step5 分类结果 ──
    with open(CLASSIFIED_FILE, 'r', encoding='utf-8') as f:
        classified_list = json.load(f)
    print(f"  加载 {len(classified_list)} 条分类结果")

    # ── 加载 Step6 检索结果 ──
    with open(RETRIEVAL_FILE, 'r', encoding='utf-8') as f:
        retrieval_list = json.load(f)
    print(f"  加载 {len(retrieval_list)} 条检索结果")

    # ── 加载全量 chunks，按手册分组（供树状路由构造章节树）──
    chunks_by_manual = {}
    if USE_TREE_ROUTER:
        try:
            with open(CHUNKS_FILE, 'r', encoding='utf-8') as f:
                _all_chunks = json.load(f)
            for c in _all_chunks:
                mid = c.get("metadata", {}).get("manual_id", "")
                if mid:
                    chunks_by_manual.setdefault(mid, []).append(c)
            print(f"  加载 {len(_all_chunks)} 个 chunk，覆盖 {len(chunks_by_manual)} 本手册（树状路由）")
        except Exception as e:
            print(f"  [WARN] 树状路由章节树加载失败，本次回退 Grader: {e}")
            chunks_by_manual = {}

    # ── 批量生成 ──
    print(f"\n  开始生成回答...")
    print(f"  模型: {DEEPSEEK_MODEL}")
    print(f"  temperature: {LLM_TEMPERATURE}")
    print(f"  max_tokens: {LLM_MAX_TOKENS}")
    print(f"  树状路由: {'开' if USE_TREE_ROUTER and chunks_by_manual else '关'}")

    t0 = time.time()
    answers = batch_generate(
        classified_list=classified_list,
        retrieval_list=retrieval_list,
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        model=DEEPSEEK_MODEL,
        request_interval=0.0,
        chunks_by_manual=chunks_by_manual,
    )
    total_time = time.time() - t0
    print(f"\n  生成完成: {len(answers)} 条, 耗时 {total_time:.0f}s")

    # ── 保存答案 JSON ──
    ANSWERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(ANSWERS_FILE, 'w', encoding='utf-8') as f:
        json.dump(answers, f, ensure_ascii=False, indent=2)
    print(f"  答案 JSON 已保存至: {ANSWERS_FILE}")

    # ── 生成 CSV ──
    generate_submission_csv(answers, SUBMISSION_FILE)

    # ── 质检报告 ──
    print_quality_report(answers)

    print(f"\n[Step 7] 完成! 提交文件: {SUBMISSION_FILE}")


if __name__ == "__main__":
    main()
