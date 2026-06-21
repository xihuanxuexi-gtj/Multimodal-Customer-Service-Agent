"""
P0.6 多轮指代消解方法测试：直接测 CSEngine._resolve_coreference（真实 LLM 改写），
通过 __new__ 绕过 __init__（不加载检索模型），秒级。
运行：PYTHONIOENCODING=utf-8 D:\\anaconda\\envs\\agent\\python.exe api/_test_multiturn.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from config.settings import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL
from openai import OpenAI
from api.engine import CSEngine

# ── 绕过 __init__，仅装配指代消解所需的最小状态 ──
e = CSEngine.__new__(CSEngine)
e._log = print
e.gen_model_main = "qwen-turbo"
e._oai = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

passed = failed = 0
def check(name, cond):
    global passed, failed
    if cond: passed += 1; print(f"  ✅ {name}")
    else:    failed += 1; print(f"  ❌ {name}")

# 1) 指代追问：历史谈"退款流程"，追问"刚才说的再详细点" → 改写应自包含、含退款语义
hist = [{"q": "我想退货怎么操作？", "a": "您好，退款流程是：1 进入订单；2 选择退货；3 等待审核。"}]
q1 = "刚才说的流程能再详细点吗？"
r1 = e._resolve_coreference(q1, hist)
print("  rewrite1:", r1)
check("指代追问被改写（≠原句）", r1 != q1)
check("改写后保留'退款/退货'语义", ("退款" in r1 or "退货" in r1 or "退" in r1))

# 2) 已自包含问题 + 无关历史 → 应保留自身核心，不被历史带偏
hist2 = [{"q": "咖啡机怎么清洁？", "a": "取出滤网，温水冲洗后晾干。"}]
q2 = "健身追踪器的表带有哪些尺寸可选？"
r2 = e._resolve_coreference(q2, hist2)
print("  rewrite2:", r2)
check("自包含问题保留'表带/尺寸'核心", ("表带" in r2 or "尺寸" in r2))

# 3) 空历史 → 原样返回（不发起 LLM 调用）
check("空历史原样返回", e._resolve_coreference("随便一句", []) == "随便一句")

print(f"\nP0.6 指代消解方法测试：{passed} 通过 / {failed} 失败")
sys.exit(1 if failed else 0)
