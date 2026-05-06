# 配置管理

import os
from typing import Optional, Dict, Any
from pydantic import BaseModel


# 配置类
class Config(BaseModel):
    default_model: str = "qwen-plus"
    default_provider: str = "qwen"
    temperature: float = 0.7
    max_tokens: Optional[int] = None

    debug: bool = False
    log_level: str = "INFO"

    max_history_len: int = 100

    # 从环境变量创建配置
    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            debug=os.getenv("DEBUG", "false").lower() == "true",
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            temperature=float(os.getenv("TEMPERATURE", "0.7")),
            max_tokens=int(os.getenv("MAX_TOKENS")) if os.getenv("MAX_TOKENS") else None,
        )

    # 转为字典
    def to_dict(self) -> Dict[str, Any]:
        return self.dict()