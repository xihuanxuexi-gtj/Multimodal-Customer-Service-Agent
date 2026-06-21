"""
P0.5 端到端冒烟：加载真引擎（BGE-M3 + 微调 Reranker + FAISS），验证
  (1) 文本主链路无回归；
  (2) 多模态链路：把"DCB107"只写在图片里、不写进文字，VLM 读图 → 融合 → RAG
      应能检索到 DCB107 充电指示灯章节并给出含 <PIC> 的答案（即赛题样例①场景）。
运行：PYTHONIOENCODING=utf-8 D:\\anaconda\\envs\\agent\\python.exe api/_smoke_vlm.py
"""
import sys, io, time, base64
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.engine import CSEngine
from PIL import Image, ImageDraw


def make_img(lines):
    img = Image.new("RGB", (360, 220), (245, 245, 245))
    d = ImageDraw.Draw(img)
    d.rectangle([16, 16, 344, 204], outline=(200, 0, 0), width=5)
    for i, line in enumerate(lines):
        d.text((40, 60 + 30 * i), line, fill=(0, 0, 0))
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


t0 = time.time()
eng = CSEngine()
print(f"\n[smoke] 引擎加载耗时 {time.time() - t0:.1f}s\n")

# (1) 文本主链路（回归）
t = time.time()
r1 = eng.answer("如何清洁咖啡机的滤网？", qid="smoke_text")
print(f"--- 文本题 ({time.time()-t:.1f}s) cat={r1.get('category')} ---")
print(r1.get("ret", "")[:400], "\n")

# (2) 多模态：型号只在图里
img = make_img(["DCB107", "indicator: BLINKING"])
t = time.time()
r2 = eng.answer("这个充电器的指示灯一直在闪，是什么意思？", qid="smoke_vlm", images=[img])
dt = time.time() - t
print(f"--- 多模态题 ({dt:.1f}s) cat={r2.get('category')} ---")
print(r2.get("ret", "")[:600], "\n")

ret2 = r2.get("ret", "")
print("[smoke] 多模态结果检查：")
print(f"  - 时延 < 30s（多模态超时）: {'✅' if dt < 30 else '❌'} ({dt:.1f}s)")
print(f"  - 答案非空: {'✅' if ret2.strip() else '❌'}")
hit = any(k in ret2 for k in ["充电", "电池", "闪烁", "DCB"])
print(f"  - 命中充电/电池相关内容（图里型号驱动检索）: {'✅' if hit else '⚠️ 需人工看'}")
print(f"  - 含 <PIC> 配图引用: {'✅' if '<PIC>' in ret2 else '⚠️ 视检索而定'}")

# (3) 多轮记忆：真引擎 2 轮，第 2 轮用指代追问，必须靠历史补全产品（P0.6 端到端）
hist = []
mq1 = "DCB107 充电器的指示灯闪烁是什么意思？"
m1 = eng.answer(mq1, qid="mt", history=hist)
hist.append({"q": mq1, "a": m1.get("ret", "")})
t = time.time()
mq2 = "那它充满电之后呢？"   # "它/那"指代 DCB107、省略"充电器" → 不靠历史无法检索
m2 = eng.answer(mq2, qid="mt", history=hist)
a2 = m2.get("ret", "")
print(f"\n--- 多轮第 2 轮 ({time.time()-t:.1f}s) cat={m2.get('category')} ---")
print(f"  Q1: {mq1}")
print(f"  Q2(追问): {mq2}")
print(f"  A2: {a2[:280]}")
print("[smoke] 多轮结果检查：")
print(f"  - 追问答案非空: {'✅' if a2.strip() else '❌'}")
print(f"  - 命中充电/充满/电池/灯（指代消解+检索生效）: "
      f"{'✅' if any(k in a2 for k in ['充', '电', '灯', '满']) else '⚠️ 需人工看'}")
