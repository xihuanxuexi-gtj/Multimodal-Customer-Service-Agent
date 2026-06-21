"""
P0.2 API 层单元测试：用 mock 引擎（不加载模型）验证鉴权 / 校验 / 错误码 / 封装。
从 multimodal-agent/ 运行：python api/_test_api_layer.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import api.main as m


class FakeEngine:
    """假引擎：不加载模型，直接回显，验证 API 层逻辑用。

    answer() 签名与真引擎一致（含 images / history），并回显收到的图片张数与历史轮数，
    用于验证 P0.5 的 images 透传契约与 P0.6 的多轮历史透传契约。
    """
    def answer(self, question, qid="live", images=None, history=None):
        n = len(images or [])
        h = len(history or [])
        ret = (f"[mock] {question}"
               + (f" [+{n}img]" if n else "")
               + (f" [h{h}]" if h else ""))
        return {"ret": ret, "category": "A", "pic_count": 0}


# 预先注入 mock，lifespan 会跳过真实加载
m._engine = FakeEngine()

from fastapi.testclient import TestClient

TOKEN = m.config.API_TOKEN
AUTH = {"Authorization": f"Bearer {TOKEN}"}

# 合法的最小 PNG（1x1）data URI，用于图片相关用例
VALID_PNG = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAf"
             "FcSJAAAAC0lEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")

passed = failed = 0
def check(name, cond):
    global passed, failed
    if cond:
        passed += 1; print(f"  ✅ {name}")
    else:
        failed += 1; print(f"  ❌ {name}")

with TestClient(m.app) as client:
    # 1) 正常请求
    r = client.post("/chat", json={"question": "你好"}, headers=AUTH)
    j = r.json()
    check("正常请求 200 + code=0", r.status_code == 200 and j["code"] == 0)
    check("返回 answer/session_id/timestamp",
          set(j["data"]) >= {"answer", "session_id", "timestamp"})
    check("answer 来自引擎", j["data"]["answer"] == "[mock] 你好")
    check("未传 session_id 时自动生成", j["data"]["session_id"].startswith("kf_session_"))

    # 2) 传入 session_id 应原样回传
    r = client.post("/chat", json={"question": "再问", "session_id": "kf_abc"}, headers=AUTH)
    check("session_id 原样回传", r.json()["data"]["session_id"] == "kf_abc")

    # 3) 缺失 token → 401
    r = client.post("/chat", json={"question": "你好"})
    check("缺 token → 401 + code=401", r.status_code == 401 and r.json()["code"] == 401)

    # 4) 错误 token → 401
    r = client.post("/chat", json={"question": "你好"}, headers={"Authorization": "Bearer wrong"})
    check("错 token → 401", r.status_code == 401)

    # 5) 非 Bearer 格式 → 401
    r = client.post("/chat", json={"question": "你好"}, headers={"Authorization": TOKEN})
    check("非 Bearer 格式 → 401", r.status_code == 401)

    # 6) question 缺失 → 400
    r = client.post("/chat", json={}, headers=AUTH)
    check("缺 question → 400 + code=400", r.status_code == 400 and r.json()["code"] == 400)

    # 7) question 空字符串 → 400
    r = client.post("/chat", json={"question": ""}, headers=AUTH)
    check("空 question → 400", r.status_code == 400)

    # 8) question 纯空白 → 400
    r = client.post("/chat", json={"question": "   "}, headers=AUTH)
    check("空白 question → 400", r.status_code == 400)

    # 9) images 超 3 张 → 400
    r = client.post("/chat", json={"question": "看图", "images": ["a", "b", "c", "d"]}, headers=AUTH)
    check("images>3 → 400", r.status_code == 400)

    # 10) 合法 1 张图：验证 200，且 images 已透传到引擎（P0.5 透传契约）
    r = client.post("/chat", json={"question": "看图", "images": [VALID_PNG]}, headers=AUTH)
    check("合法图片请求 → 200 且 image 透传引擎",
          r.status_code == 200 and "[+1img]" in r.json()["data"]["answer"])

    # 10b) 非法 base64 → 400（P0.4 完整解码校验）
    r = client.post("/chat", json={"question": "看图", "images": ["data:image/png;base64,@@@not_base64@@@"]}, headers=AUTH)
    check("非法 base64 图片 → 400", r.status_code == 400)

    # 10c) 缺 data:image 前缀 → 400（赛题规定图片须带完整前缀）
    r = client.post("/chat", json={"question": "看图", "images": ["iVBORw0KGgo="]}, headers=AUTH)
    check("缺 data:image 前缀 → 400", r.status_code == 400)

    # 11) 非 JSON 体 → 400
    r = client.post("/chat", data="not json", headers={**AUTH, "Content-Type": "application/json"})
    check("非法 JSON → 400", r.status_code == 400)

    # 12) /health
    r = client.get("/health")
    check("/health → ready=True", r.status_code == 200 and r.json()["data"]["ready"] is True)

    # 13) 多轮记忆（P0.6）：同一 session_id 第 2 次请求，引擎应收到上一轮历史
    sid = "kf_mem_001"
    client.post("/chat", json={"question": "第一轮", "session_id": sid}, headers=AUTH)
    r = client.post("/chat", json={"question": "第二轮", "session_id": sid}, headers=AUTH)
    check("多轮：第 2 轮引擎收到 1 轮历史 [h1]", "[h1]" in r.json()["data"]["answer"])
    # 不同 session 互相隔离（新会话不应带历史）
    r2 = client.post("/chat", json={"question": "新会话", "session_id": "kf_mem_other"}, headers=AUTH)
    check("多轮：不同 session 隔离（无 [h]）", "[h" not in r2.json()["data"]["answer"])

    # 14) 静态图端点（P0.7）：真实文件 data/images/drill0_04.png
    r = client.get("/images/drill0_04")
    check("GET /images/drill0_04 → 200 + image/*",
          r.status_code == 200 and r.headers.get("content-type", "").startswith("image/"))
    r = client.get("/images/no_such_img_xyz")
    check("不存在图片 → 404", r.status_code == 404)
    r = client.get("/images/bad.name")  # 带点 → 不过白名单
    check("非法 image_id（带点）→ 400", r.status_code == 400)

    # 15) X-Request-Id 回显（对齐《接口定义》可选追溯头）
    r = client.post("/chat", json={"question": "你好"}, headers={**AUTH, "X-Request-Id": "kf_req_abc123"})
    check("传入 X-Request-Id → 原样回显响应头", r.headers.get("x-request-id") == "kf_req_abc123")
    r = client.post("/chat", json={"question": "你好"}, headers=AUTH)
    check("未传 X-Request-Id → 自动生成并回显", (r.headers.get("x-request-id") or "").startswith("kf_req_"))
    r = client.post("/chat", json={"question": "你好"})  # 无 token → 401
    check("错误响应(401)也回显 X-Request-Id", bool(r.headers.get("x-request-id")))

print(f"\nP0.2 API 层测试：{passed} 通过 / {failed} 失败")
sys.exit(1 if failed else 0)
