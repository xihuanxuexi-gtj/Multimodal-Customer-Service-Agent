"""
api/ask.py — 手动评测客户端：像裁判一样向 /chat 提问（纯文本 / 带图片 / 多轮）。

它替你做掉麻烦事：把本地图片文件转成赛题要求的 base64 data-URI、带上 Bearer Token、
解析答案末尾的图片 ID 列表并打印 `GET /images/{id}` 链接（可一键在浏览器打开看配图）。

用法（在装了 httpx 的环境，如 agent；服务器需已用 uvicorn 起好）：
  # 纯文本一问
  python api/ask.py "如何清洁咖啡机的滤网？"
  # 带图片（自动转 base64）——模拟用户上传凭证/截图
  python api/ask.py "这个指示灯是什么意思？" --img D:\pics\light.jpg
  # 多轮交互：输入问题回车；:img <路径> 附图；:new 开新会话；:quit 退出
  python api/ask.py --chat
  # 指定服务器 / 令牌（默认 http://127.0.0.1:8000 与 sk_customer_20260304）
  python api/ask.py "..." --url http://192.168.1.10:8000 --token 你的KEY
  # --open 自动在浏览器打开返回的配图
"""
import os, sys, re, time, base64, argparse, mimetypes, webbrowser
import httpx

_EXT2MIME = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}


def encode_image(path: str) -> str:
    """本地图片文件 → data:image/...;base64,... （赛题要求的带前缀格式）。"""
    mime, _ = mimetypes.guess_type(path)
    if mime not in ("image/png", "image/jpeg", "image/webp"):
        ext = os.path.splitext(path)[1].lower().lstrip(".")
        mime = _EXT2MIME.get(ext)
    if not mime:
        raise ValueError(f"不支持的图片类型（仅 png/jpg/jpeg/webp）: {path}")
    with open(path, "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode()


def parse_image_ids(answer: str) -> list:
    """从答案末尾的 [\"id1\", \"id2\"] 提取图片 ID。"""
    m = re.search(r'\[([^\[\]]*)\]\s*$', answer.strip())
    return re.findall(r'"([^"]+)"', m.group(1)) if m else []


def ask(url, token, question, images, session_id):
    payload = {"question": question}
    if images:
        payload["images"] = images
    if session_id:
        payload["session_id"] = session_id
    t = time.time()
    # trust_env=False：忽略系统/环境里的 HTTP_PROXY 等代理设置，直连服务器。
    # 否则本机若开了 Clash/V2Ray 之类代理（如 127.0.0.1:7897），发往 localhost 的
    # 请求会被转发到代理而返回 502。直连同时兼顾本地与公网 IP 测试。
    with httpx.Client(trust_env=False, timeout=120) as client:
        r = client.post(f"{url.rstrip('/')}/chat", json=payload,
                        headers={"Authorization": f"Bearer {token}"})
    return r, time.time() - t


def show(r, dt, url, open_imgs):
    print(f"\n[HTTP {r.status_code}  {dt:.1f}s]")
    try:
        j = r.json()
    except Exception:
        print(r.text); return None
    if j.get("code") != 0:
        print(f"⛔ code={j.get('code')}  msg={j.get('msg')}"); return None
    data = j["data"]
    print("── 答案 " + "─" * 48)
    print(data["answer"])
    ids = parse_image_ids(data["answer"])
    if ids:
        print("\n── 配图（浏览器打开看图）" + "─" * 30)
        for i in ids:
            link = f"{url.rstrip('/')}/images/{i}"
            print(f"  {i}: {link}")
            if open_imgs:
                webbrowser.open(link)
    print(f"\nsession_id = {data['session_id']}")
    return data["session_id"]


def main():
    ap = argparse.ArgumentParser(description="像裁判一样测 /chat")
    ap.add_argument("question", nargs="?", help="问题；不带则进入多轮交互")
    ap.add_argument("--img", action="append", default=[], help="图片文件路径（可多次，最多 3）")
    ap.add_argument("--url", default=os.getenv("KAFU_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--token", default=os.getenv("KAFU_API_TOKEN", "sk_customer_20260304"))
    ap.add_argument("--session", default=None, help="指定 session_id（多轮续接）")
    ap.add_argument("--open", action="store_true", help="自动在浏览器打开返回配图")
    ap.add_argument("--chat", action="store_true", help="多轮交互模式")
    args = ap.parse_args()

    if args.chat or not args.question:
        sid = args.session
        pending = []
        print(f"多轮交互（服务器 {args.url}）。问题回车发送；:img <路径> 附图；:new 新会话；:quit 退出。")
        while True:
            try:
                line = input("\n你> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line in (":quit", ":q"):
                break
            if line == ":new":
                sid, pending = None, []; print("(已开新会话)"); continue
            if line.startswith(":img "):
                p = line[5:].strip().strip('"')
                try:
                    pending.append(encode_image(p)); print(f"(已附图 {p}，随下条问题发送)")
                except Exception as e:
                    print(f"(附图失败: {e})")
                continue
            r, dt = ask(args.url, args.token, line, pending, sid)
            sid = show(r, dt, args.url, args.open) or sid
            pending = []
        return

    imgs = [encode_image(p) for p in args.img]
    r, dt = ask(args.url, args.token, args.question, imgs, args.session)
    show(r, dt, args.url, args.open)


if __name__ == "__main__":
    main()
