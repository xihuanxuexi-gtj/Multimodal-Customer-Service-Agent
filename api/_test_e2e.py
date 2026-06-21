"""
P0.8 端到端 live 测试：真起 uvicorn（独立子进程），用 HTTP 打 /health、/chat、/images，
覆盖 鉴权 / 文本 / 多模态(base64) / 多轮 / 错误码 / 并发，验证全栈与串行锁不串数据。
自带启停，跑完自动关服务。
运行：PYTHONIOENCODING=utf-8 D:\\anaconda\\envs\\agent\\python.exe api/_test_e2e.py
"""
import sys, os, time, io, base64, subprocess, threading
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parent.parent
PORT = 8077                      # 用非默认端口，避免与已运行的服务冲突
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = os.getenv("KAFU_API_TOKEN", "sk_customer_20260304")
AUTH = {"Authorization": f"Bearer {TOKEN}"}

passed = failed = 0
def check(name, cond):
    global passed, failed
    if cond: passed += 1; print(f"  ✅ {name}")
    else:    failed += 1; print(f"  ❌ {name}")

def make_png(lines):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (360, 220), (245, 245, 245)); d = ImageDraw.Draw(img)
    d.rectangle([16, 16, 344, 204], outline=(200, 0, 0), width=5)
    for i, l in enumerate(lines): d.text((40, 60 + 30 * i), l, fill=(0, 0, 0))
    buf = io.BytesIO(); img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

# ── 启动 uvicorn 子进程（用当前 agent python，确保 GPU 环境）──
env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"
print(f"[e2e] 启动 uvicorn (port {PORT}) ...")
proc = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
    cwd=str(ROOT), env=env)
try:
    # ── 轮询 /health 直到就绪（最多 240s，含引擎加载 + 预热）──
    ready = False
    for _ in range(240):
        if proc.poll() is not None:
            print("[e2e] ❌ 服务进程提前退出，启动失败"); break
        try:
            r = httpx.get(f"{BASE}/health", timeout=2.0)
            if r.status_code == 200 and r.json()["data"]["ready"]:
                ready = True; break
        except Exception:
            pass
        time.sleep(1)
    check("服务启动并 /health ready", ready)
    if not ready:
        raise SystemExit(1)

    # ── 鉴权 ──
    check("无 token → 401",
          httpx.post(f"{BASE}/chat", json={"question": "你好"}, timeout=90).status_code == 401)

    # ── 文本 ──
    r = httpx.post(f"{BASE}/chat", json={"question": "如何清洁咖啡机的滤网？"}, headers=AUTH, timeout=90)
    j = r.json()
    check("文本 200 + code0 + answer 非空",
          r.status_code == 200 and j["code"] == 0 and bool(j["data"]["answer"].strip()))
    check("文本含 <PIC> 或图片ID 列表",
          "<PIC>" in j["data"]["answer"] or "[" in j["data"]["answer"])
    check("回传 session_id 自动生成", j["data"]["session_id"].startswith("kf_session_"))

    # ── 多模态：型号只在图里（base64 输入）──
    img = make_png(["Model: DCB107", "indicator BLINKING"])
    t = time.time()
    r = httpx.post(f"{BASE}/chat",
                   json={"question": "这个充电器的指示灯一直在闪，是什么意思？", "images": [img]},
                   headers=AUTH, timeout=90)
    dt = time.time() - t
    j = r.json()
    check(f"多模态 200 且 < 30s ({dt:.1f}s)", r.status_code == 200 and dt < 30)
    check("多模态命中 充电/电池/DCB/闪",
          any(k in j["data"]["answer"] for k in ["充电", "电池", "DCB", "闪"]))

    # ── 多轮：第 2 轮指代追问 ──
    sid = "kf_e2e_mt"
    httpx.post(f"{BASE}/chat",
               json={"question": "DCB107 充电器指示灯闪烁是什么意思？", "session_id": sid},
               headers=AUTH, timeout=90)
    r = httpx.post(f"{BASE}/chat", json={"question": "那它充满电之后呢？", "session_id": sid},
                   headers=AUTH, timeout=90)
    check("多轮第 2 轮 200 + 非空",
          r.status_code == 200 and bool(r.json()["data"]["answer"].strip()))

    # ── 错误码：非法 base64 → 400 ──
    check("非法 base64 → 400",
          httpx.post(f"{BASE}/chat",
                     json={"question": "看图", "images": ["data:image/png;base64,@@@notb64@@@"]},
                     headers=AUTH, timeout=90).status_code == 400)

    # ── 静态图 ──
    ri = httpx.get(f"{BASE}/images/drill0_04", timeout=10)
    check("GET /images/drill0_04 → 200 image/*",
          ri.status_code == 200 and ri.headers.get("content-type", "").startswith("image/"))

    # ── 并发：N 路不同 session 同时打，验证 session_id 不串、无 500 ──
    N = 4
    results = {}
    def worker(k):
        s = f"kf_cc_{k}"
        try:
            r = httpx.post(f"{BASE}/chat",
                           json={"question": f"并发问题{k}：如何清洁滤网？", "session_id": s},
                           headers=AUTH, timeout=180)
            results[k] = (r.status_code,
                          r.json()["data"]["session_id"] if r.status_code == 200 else None)
        except Exception as e:
            results[k] = (-1, repr(e))
    ths = [threading.Thread(target=worker, args=(k,)) for k in range(N)]
    t = time.time()
    for th in ths: th.start()
    for th in ths: th.join()
    dt = time.time() - t
    check(f"并发 {N} 路全部 200（{dt:.1f}s）",
          all(results[k][0] == 200 for k in range(N)))
    check("并发 session_id 不串（无数据混淆）",
          all(results[k][1] == f"kf_cc_{k}" for k in range(N)))

finally:
    print("[e2e] 关闭 uvicorn ...")
    proc.terminate()
    try: proc.wait(timeout=10)
    except Exception: proc.kill()

print(f"\nP0.8 端到端测试：{passed} 通过 / {failed} 失败")
sys.exit(1 if failed else 0)
