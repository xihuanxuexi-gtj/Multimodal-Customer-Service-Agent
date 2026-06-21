"""
api/schemas.py — /chat 的请求/响应数据模型（Pydantic），严格对齐赛题《接口定义说明》。

请求体「极简字段 + 扩展字段」：
  question  必填，用户客服问题字符串，长度 ≥ 1
  images    可选，Base64 图片列表，0-3 张，每张 ≤ 5MB（带 data:image/...;base64, 前缀）
  session_id 可选，多轮会话 ID，不传则自动生成
  stream    可选，是否流式，默认 false（客服场景默认同步返回完整答案）

成功响应体：
  { "code": 0, "msg": "success",
    "data": { "answer": <答案>, "session_id": <会话ID>, "timestamp": <秒级时间戳> } }
"""
from typing import List, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """POST /chat 请求体。"""
    question: str = Field(..., min_length=1, description="用户客服问题，必填，长度≥1")
    images: List[str] = Field(default_factory=list, description="Base64 图片，0-3 张，每张≤5MB")
    session_id: Optional[str] = Field(default=None, description="会话ID，多轮对话用，不传自动生成")
    stream: bool = Field(default=False, description="是否流式响应，默认 false（同步）")


class ChatData(BaseModel):
    """成功响应的 data 字段。"""
    answer: str = Field(..., description="智能体返回的客服答案（正文 + <PIC> + 末尾图片ID列表）")
    session_id: str = Field(..., description="会话ID，用于多轮对话续接")
    timestamp: int = Field(..., description="响应时间戳（秒）")


class ChatResponse(BaseModel):
    """统一响应封装：成功 code=0/msg=success/data=...，失败 code≠0/data=null。"""
    code: int = 0
    msg: str = "success"
    data: Optional[ChatData] = None
