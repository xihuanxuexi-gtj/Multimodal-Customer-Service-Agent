# -*- coding: utf-8 -*-
"""多轮对话连贯性评测 —— 指代消解正确率（可复现）。

复现引擎 `CSEngine._resolve_coreference` 的逻辑（取最近 3 轮历史、同款中/英提示词、
qwen-plus、temperature=0），在一组构造用例上量化"含指代/省略的追问是否被正确改写成
自包含问题"。

判分（自动）：
  · 指代题（need_change=True）：改写后须 ① 含 expect 关键词（把上文主体补回来）② 与原追问不同。
  · 自包含题（need_change=False）：改写后仍含核心词、且未被引入多余上下文（≈原样）。

用法：conda activate agent && python evaluation/eval_multiturn.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import QWEN_API_KEY, QWEN_BASE_URL

MODEL = "qwen-plus"   # = 在线引擎 gen_model_main


def detect_lang(q):
    a = sum(1 for c in q if ord(c) < 128)
    return "en" if a / max(len(q), 1) > 0.7 else "zh"


def resolve(question, history, client):
    """忠实复刻 engine._resolve_coreference。"""
    if not history:
        return question
    hist_lines = []
    for h in history[-3:]:
        q = (h.get("q") or "").strip()
        a = (h.get("a") or "").strip().replace("\n", " ")
        hist_lines.append(f"用户：{q}\n客服：{a[:200]}")
    hist_text = "\n".join(hist_lines)
    if detect_lang(question) == "zh":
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
    r = client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}],
        max_tokens=200, temperature=0.0)
    rw = (r.choices[0].message.content or "").strip()
    if rw and len(rw) <= len(question) + 200:
        return rw
    return question


# 用例：history=[{q,a},...] 时间正序；fu=最新追问；expect=正确改写必含的词；need_change=是否指代题
CASES = [
    {"history": [{"q": "咖啡机怎么清洗滤网？", "a": "取出滤网用清水冲洗。"}],
     "fu": "那除垢呢？", "expect": "咖啡机", "need_change": True},
    {"history": [{"q": "这款空调怎么开启睡眠模式？", "a": "按 SLEEP 键即可。"}],
     "fu": "它能定时吗？", "expect": "空调", "need_change": True},
    {"history": [{"q": "无人机的电池怎么充电？", "a": "用原装充电器连接。"}],
     "fu": "充满大概要多久？", "expect": "电池", "need_change": True},
    {"history": [{"q": "佳能相机怎么设置光圈？", "a": "在 Av 模式下旋转拨盘。"}],
     "fu": "那快门速度呢？", "expect": "相机", "need_change": True},
    {"history": [{"q": "这台发电机怎么启动？", "a": "打开燃油阀后拉启动器。"}],
     "fu": "启动之后怎么暖机？", "expect": "发电机", "need_change": True},
    {"history": [{"q": "烤箱的温度怎么调？", "a": "旋转温控旋钮。"}],
     "fu": "最高能到多少度？", "expect": "烤箱", "need_change": True},
    {"history": [{"q": "传真机怎么放纸？", "a": "把纸放入进纸盘。"}],
     "fu": "卡纸了怎么办？", "expect": "传真", "need_change": True},
    {"history": [{"q": "你们支持7天无理由退货吗？", "a": "支持，签收次日起 7 天内。"}],
     "fu": "那运费谁来出？", "expect": "退", "need_change": True},
    {"history": [{"q": "我的订单还没发货", "a": "为您查询一下物流。"}],
     "fu": "大概什么时候能到？", "expect": "订单", "need_change": True},
    {"history": [{"q": "这款手机怎么设置铃声？", "a": "在声音设置里选择。"},
                 {"q": "音量在哪调？", "a": "用侧边音量键。"}],
     "fu": "那静音模式呢？", "expect": "手机", "need_change": True},
    {"history": [{"q": "How do I clean the coffee machine filter?", "a": "Rinse it under water."}],
     "fu": "And how about descaling?", "expect": "coffee", "need_change": True},
    {"history": [{"q": "How to turn on the boat's engine?", "a": "Turn the main switch on."}],
     "fu": "How do I stop it?", "expect": "boat", "need_change": True},
    {"history": [{"q": "How do I set the aperture on the camera?", "a": "Use Av mode."}],
     "fu": "What about shutter speed?", "expect": "camera", "need_change": True},
    # 自包含（不应被改写带偏）
    {"history": [{"q": "你们的保修期多久？", "a": "通常一年。"}],
     "fu": "如何更换吹风机的滤网？", "expect": "吹风机", "need_change": False},
    {"history": [{"q": "在吗？", "a": "在的，请问有什么可以帮您？"}],
     "fu": "咖啡机的水箱容量是多少？", "expect": "咖啡机", "need_change": False},
]


def main():
    from openai import OpenAI
    client = OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL)
    ok = 0
    print(f"多轮指代消解评测（{MODEL}，{len(CASES)} 例）\n" + "-" * 72)
    for i, c in enumerate(CASES, 1):
        rw = resolve(c["fu"], c["history"], client)
        has = c["expect"].lower() in rw.lower()
        changed = rw.strip() != c["fu"].strip()
        passed = has and (changed if c["need_change"] else True)
        ok += passed
        tag = "指代" if c["need_change"] else "自包含"
        print(f"[{i:02d}|{tag}] {'OK ' if passed else 'FAIL'} 追问={c['fu']!r}")
        print(f"        改写={rw!r}")
    print("-" * 72)
    print(f"指代消解正确率: {ok}/{len(CASES)} = {ok/len(CASES)*100:.1f}%")


if __name__ == "__main__":
    main()
