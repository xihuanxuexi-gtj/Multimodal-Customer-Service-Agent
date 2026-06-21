"""
api/main.py — 多模态客服智能体 /chat RESTful 服务（P0.2 骨架）。

设计目标（对齐赛题《接口定义说明》，"零扣分"）：
  - 唯一核心端点 POST /chat，无状态 RESTful；
  - Bearer Token 鉴权（缺失/错误 → 401）；
  - 统一响应封装 {code, msg, data}，成功 code=0；各类错误有明确 code/msg；
  - 严格请求校验：question 必填且非空、images 0-3 张且每张 ≤5MB；
  - 启动时预热（加载模型 + 一次 dummy 推理），消除首请求冷启动延迟；
  - 引擎非线程安全 → 用互斥锁串行化，保证高并发下不串数据。

运行：
  cd multimodal-agent
  uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
import re
import sys
import time
import uuid
import base64
import threading
from contextlib import asynccontextmanager
from pathlib import Path

# 让 `from api.xxx import` 与 `from config.settings` 都可用
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from pydantic import ValidationError

from api.schemas import ChatRequest
from api import config
from config.settings import IMAGES_DIR

# ── 全局引擎与串行锁（引擎重模型，非线程安全）──
_engine = None
_engine_lock = threading.Lock()

# ── 多轮会话历史（P0.6）：session_id -> [{"q":..,"a":..}]，进程内存储 ──
#    读写都在 _engine_lock 临界区内完成（引擎本就串行），无需额外锁。
#    单实例部署足够；多实例可换 Redis（仅需替换 _SESSION_STORE 的存取）。
_SESSION_STORE: dict = {}
_MAX_HISTORY_TURNS = 5      # 每会话只保留最近 N 轮，防上下文膨胀
_MAX_SESSIONS = 2000       # 总会话上限，超出按插入序淘汰最旧，防内存无界增长


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动：加载常驻引擎 + 预热；关闭：无需清理。

    若 _engine 已被预先注入（如单元测试用 mock），则跳过真实加载。
    """
    global _engine
    if _engine is None:
        from api.engine import CSEngine
        _engine = CSEngine()
        # 预热：跑一次 dummy 推理，编译 CUDA kernel / 暖各级缓存，避免首个真实请求 ~50s
        try:
            t = time.time()
            _engine.answer("如何使用本产品？", qid="warmup")
            print(f"[api] 预热完成，耗时 {time.time() - t:.1f}s")
        except Exception as e:  # 预热失败不阻断服务启动
            print(f"[api] 预热失败（忽略）: {e}")
    yield


app = FastAPI(title=config.SERVICE_NAME, version=config.SERVICE_VERSION, lifespan=lifespan)


@app.middleware("http")
async def _trace_headers(request: Request, call_next):
    """对齐《接口定义》的可选请求头 X-Request-Id / X-Client-Type。

    - X-Request-Id（请求唯一标识，用于客服问题追溯）：有则透传、无则生成；
      统一回写到**所有**响应头（含错误响应），便于全链路追溯。
    - X-Client-Type（调用方终端，用于话术适配/统计）：记录到日志。
    响应体仍严格保持 {code,msg,data} 不变，标识只走响应头。
    """
    rid = request.headers.get("x-request-id") or f"kf_req_{uuid.uuid4().hex[:16]}"
    ctype = request.headers.get("x-client-type", "")
    response = await call_next(request)
    response.headers["X-Request-Id"] = rid
    try:
        print(f"[req] id={rid} client={ctype or '-'} "
              f"{request.method} {request.url.path} -> {response.status_code}")
    except Exception:
        pass
    return response


# ════════════════════════════════════════════════════════════
# 工具：统一响应封装 + 鉴权 + 图片校验
# ════════════════════════════════════════════════════════════

def _envelope(code: int, msg: str, data=None, http: int = 200) -> JSONResponse:
    """统一 {code, msg, data} 响应。http 为实际 HTTP 状态码。"""
    return JSONResponse(status_code=http, content={"code": code, "msg": msg, "data": data})


def _check_bearer(authorization: str) -> bool:
    """校验 `Authorization: Bearer <token>`，token 与配置一致才放行。"""
    if not authorization or not authorization.startswith("Bearer "):
        return False
    return authorization[len("Bearer "):].strip() == config.API_TOKEN


# 赛题规定的图片格式：data:image/{png|jpg|jpeg|webp};base64,<编码>
_IMAGE_DATA_URI_RE = re.compile(
    r"^data:image/(png|jpe?g|webp);base64,(.+)$", re.IGNORECASE | re.DOTALL)


def _validate_images(images: list) -> str | None:
    """校验图片数量、格式与大小（P0.4 完整解码校验），合法返回 None，否则返回错误描述。"""
    if len(images) > config.MAX_IMAGES:
        return f"images 数量超限：最多 {config.MAX_IMAGES} 张，收到 {len(images)} 张"
    for i, img in enumerate(images):
        if not isinstance(img, str) or not img.strip():
            return f"images[{i}] 为空或非字符串"
        # 1) 必须是带前缀的 data URI（赛题规定 data:image/{png|jpg|jpeg|webp};base64,...）
        m = _IMAGE_DATA_URI_RE.match(img.strip())
        if not m:
            return f"images[{i}] 格式非法：需为 data:image/{{png|jpg|jpeg|webp}};base64,<编码>"
        # 容忍 RFC2045 折行/空白：部分编码器按 76 列折行，去掉换行后再校验，避免误拒合法图
        b64 = re.sub(r"\s+", "", m.group(2))
        if not b64:
            return f"images[{i}] base64 内容为空"
        # 2) 快速大小预筛（按 base64 长度估算），先挡超大图，避免对大对象做解码
        if len(b64) * 3 // 4 > config.MAX_IMAGE_BYTES:
            return f"images[{i}] 超过大小上限 {config.MAX_IMAGE_BYTES // (1024*1024)}MB"
        # 3) 完整解码校验：必须是合法 base64，且解码后真实字节 ≤ 上限
        try:
            raw = base64.b64decode(b64, validate=True)
        except Exception:
            return f"images[{i}] base64 解码失败（非法编码）"
        if len(raw) > config.MAX_IMAGE_BYTES:
            return f"images[{i}] 超过大小上限 {config.MAX_IMAGE_BYTES // (1024*1024)}MB"
    return None


def _remember_turn(session_id: str, question: str, answer: str) -> None:
    """把本轮 Q/A 追加到会话历史（最近 N 轮 + 总会话数上限）。调用方须已持有 _engine_lock。"""
    turns = _SESSION_STORE.get(session_id)
    if turns is None:
        # 总会话数超限 → 淘汰最旧（dict 保持插入序）
        if len(_SESSION_STORE) >= _MAX_SESSIONS:
            _SESSION_STORE.pop(next(iter(_SESSION_STORE)), None)
        turns = _SESSION_STORE[session_id] = []
    turns.append({"q": question, "a": answer})
    if len(turns) > _MAX_HISTORY_TURNS:
        del turns[:-_MAX_HISTORY_TURNS]


# ════════════════════════════════════════════════════════════
# 端点
# ════════════════════════════════════════════════════════════

_CONSOLE_PATH = Path(__file__).resolve().parent / "console.html"


@app.get("/", response_class=HTMLResponse)
async def console():
    """浏览器在线验证台：评审无需任何工具，打开本地址即可测试 /chat（含图片、多轮）。"""
    try:
        return HTMLResponse(_CONSOLE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return HTMLResponse("<h1>多模态客服智能体</h1><p>核心端点：POST /chat</p>")


@app.get("/health")
async def health():
    """健康检查：引擎是否就绪。"""
    return _envelope(0, "success", {"ready": _engine is not None,
                                    "service": config.SERVICE_NAME,
                                    "version": config.SERVICE_VERSION})


# 图片 ID 白名单：字母数字 + 下划线（防路径穿越，如 ../、绝对路径）
_IMAGE_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")
_IMAGE_EXTS = [(".jpg", "image/jpeg"), (".jpeg", "image/jpeg"),
               (".png", "image/png"), (".webp", "image/webp")]


@app.get("/images/{image_id}")
async def get_image(image_id: str):
    """返回 <PIC> 对应的手册插图（data/images/），让评委直接在浏览器查看配图（P0.7）。

    image_id 为 /chat 答案末尾列表中的 ID（如 drill0_04 / Manual16_51），不含扩展名；
    依次匹配 .jpg/.jpeg/.png/.webp。无鉴权（仅手册公开插图，便于浏览器直接打开）；
    仅允许字母数字下划线，杜绝路径穿越。
    """
    if not _IMAGE_ID_RE.match(image_id or ""):
        return _envelope(400, "bad request: 非法 image_id（仅允许字母数字下划线）", None, http=400)
    for ext, media in _IMAGE_EXTS:
        f = IMAGES_DIR / f"{image_id}{ext}"
        if f.exists():
            return FileResponse(str(f), media_type=media)
    return _envelope(404, f"not found: 无对应图片 {image_id}", None, http=404)


@app.post("/chat")
async def chat(request: Request):
    """
    多模态客服对话核心端点。流程（顺序刻意如此，保证错误码语义清晰）：
      1) 鉴权（401）→ 2) 解析 JSON（400）→ 3) schema 校验（400）
      → 4) 图片限额（400）→ 5) 引擎推理（串行）→ 6) 统一封装返回。
    """
    # 1) 鉴权优先
    if not _check_bearer(request.headers.get("authorization", "")):
        return _envelope(401, "unauthorized: 缺失或无效的 Bearer Token", None, http=401)

    # 2) 解析 JSON 体
    try:
        body = await request.json()
    except Exception:
        return _envelope(400, "bad request: 请求体不是合法 JSON", None, http=400)
    if not isinstance(body, dict):
        return _envelope(400, "bad request: 请求体必须是 JSON 对象", None, http=400)

    # 3) schema 校验（question 必填非空等）
    try:
        req = ChatRequest(**body)
    except ValidationError as e:
        first = e.errors()[0] if e.errors() else {}
        field = ".".join(str(x) for x in first.get("loc", []))
        return _envelope(400, f"invalid request: 字段 {field} {first.get('msg', '校验失败')}",
                         None, http=400)
    if not req.question.strip():
        return _envelope(400, "invalid request: question 不能为空白", None, http=400)

    # 4) 图片限额校验
    img_err = _validate_images(req.images)
    if img_err:
        return _envelope(400, f"invalid request: {img_err}", None, http=400)

    # 5) 会话 ID：不传则自动生成（视为新会话）
    session_id = req.session_id or f"kf_session_{uuid.uuid4().hex[:12]}"

    # 6) 引擎推理（引擎非线程安全 → 串行）。
    #    P0.5：images 透传引擎，由 Qwen-VL 理解后融合进 RAG。
    #    P0.6：按 session_id 取历史 → 引擎做指代消解 → 答完写回历史（读写均在串行锁内）。
    try:
        with _engine_lock:
            history = _SESSION_STORE.get(session_id, [])
            result = _engine.answer(req.question, qid=session_id,
                                    images=req.images, history=history)
            answer = result.get("ret", "") or ""
            _remember_turn(session_id, req.question, answer)
    except Exception as e:
        return _envelope(500, f"internal error: {e}", None, http=500)

    return _envelope(0, "success", {
        "answer": answer,
        "session_id": session_id,
        "timestamp": int(time.time()),
    })
