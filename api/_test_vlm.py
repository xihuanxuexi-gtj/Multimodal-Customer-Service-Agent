"""
P0.5 VLM 方法测试：直接测 CSEngine.understand_images（真实 Qwen-VL 调用），
通过 __new__ 绕过 __init__（不加载 BGE-M3 / Reranker / FAISS），秒级。
运行：PYTHONIOENCODING=utf-8 D:\\anaconda\\envs\\agent\\python.exe api/_test_vlm.py
"""
import sys, io, base64
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from config.settings import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL
from openai import OpenAI
from api.engine import CSEngine
from PIL import Image, ImageDraw


def make_img(lines):
    """造一张带文字的测试图，返回 data URI。"""
    img = Image.new("RGB", (360, 220), (245, 245, 245))
    d = ImageDraw.Draw(img)
    d.rectangle([16, 16, 344, 204], outline=(200, 0, 0), width=5)
    for i, line in enumerate(lines):
        d.text((40, 60 + 30 * i), line, fill=(0, 0, 0))
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ── 绕过 __init__，仅装配 VLM 所需的最小状态 ──
e = CSEngine.__new__(CSEngine)
e._log = print
e.vlm_model = "qwen3-vl-plus"
e._oai = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

passed = failed = 0
def check(name, cond):
    global passed, failed
    if cond: passed += 1; print(f"  ✅ {name}")
    else:    failed += 1; print(f"  ❌ {name}")

# 1) 单图中文：应返回非空、像样的描述
img1 = make_img(["Model: DCB107", "indicator BLINKING"])
d1 = e.understand_images("这个指示灯闪烁代表什么", [img1], "zh")
print("  desc(zh):", d1)
check("单图返回非空描述", isinstance(d1, str) and len(d1) > 5)

# 2) 单图英文：lang=en 时用英文 prompt，描述应为英文
d2 = e.understand_images("what does this blinking light mean", [img1], "en")
print("  desc(en):", d2)
check("英文模式返回非空描述", isinstance(d2, str) and len(d2) > 5)

# 3) 空图列表 → 空串（不发起调用）
check("空图列表 → 空串", e.understand_images("x", [], "zh") == "")

# 4) fail-open：非法 base64 不应抛异常（返回 str）
bad = "data:image/png;base64,not_valid_base64@@@"
try:
    d4 = e.understand_images("看图", [bad], "zh")
    check("坏图 fail-open（不抛异常、返回 str）", isinstance(d4, str))
except Exception as ex:
    check(f"坏图 fail-open（实际抛了 {type(ex).__name__}）", False)

print(f"\nP0.5 VLM 方法测试：{passed} 通过 / {failed} 失败")
sys.exit(1 if failed else 0)
