"""一次性核验：/chat 的图片 base64 校验是否符合赛题《接口定义说明》各情形。"""
import sys, io, base64, textwrap
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.main import _validate_images
from PIL import Image

img = Image.new("RGB", (8, 8), (1, 2, 3))
buf = io.BytesIO(); img.save(buf, "PNG")
b64 = base64.b64encode(buf.getvalue()).decode()

cases = {
    "png  (data:image/png)":   f"data:image/png;base64,{b64}",
    "jpg  (data:image/jpg)":   f"data:image/jpg;base64,{b64}",
    "jpeg (data:image/jpeg)":  f"data:image/jpeg;base64,{b64}",
    "webp (data:image/webp)":  f"data:image/webp;base64,{b64}",
    "换行折叠的 base64(RFC2045)": "data:image/png;base64," + "\n".join(textwrap.wrap(b64, 76)),
    "缺 data:image 前缀":       b64,
    "非法 base64 编码":          "data:image/png;base64,@@@notb64@@@",
    "不支持的类型(gif)":         f"data:image/gif;base64,{b64}",
    "空字符串":                  "",
}
for name, v in cases.items():
    err = _validate_images([v])
    print(f"  {name:28} -> {'✅ 通过' if err is None else '⛔ 拒绝: ' + err}")
