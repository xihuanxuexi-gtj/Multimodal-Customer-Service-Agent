"""
api/config.py — /chat 服务的接口层配置（与赛题《接口定义说明》对齐）。

所有限额/令牌均可用环境变量覆盖，便于评测方按需配置而无需改代码。
"""
import os

# ── 鉴权：Bearer Token（赛题要求"认证方式：Bearer Token（必填）"）──
# 评测方在请求头携带 `Authorization: Bearer <API_TOKEN>`。
# 生产/评测时通过环境变量 KAFU_API_TOKEN 覆盖默认值。
API_TOKEN = os.getenv("KAFU_API_TOKEN", "sk_customer_20260304")

# ── 多模态图片限额（赛题：images 支持 0-3 张，每张 ≤ 5MB）──
MAX_IMAGES = int(os.getenv("KAFU_MAX_IMAGES", "3"))
MAX_IMAGE_BYTES = int(os.getenv("KAFU_MAX_IMAGE_BYTES", str(5 * 1024 * 1024)))  # 5MB

# ── 服务标识 ──
SERVICE_NAME = "多模态客服智能体"
SERVICE_VERSION = "0.2.0"
