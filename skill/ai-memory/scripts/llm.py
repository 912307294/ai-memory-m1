"""最小 LLM 客户端（零依赖，只用 urllib）。

抽取器是唯一需要 LLM 的 M1 组件，走 OpenAI 兼容的 /v1/chat/completions。
环境变量：
    MEMORY_LLM_BASE  例如 https://api.deepseek.com/v1
    MEMORY_LLM_KEY
    MEMORY_LLM_MODEL 例如 deepseek-chat
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


def available() -> bool:
    return bool(os.environ.get("MEMORY_LLM_BASE") and os.environ.get("MEMORY_LLM_KEY")
                and os.environ.get("MEMORY_LLM_MODEL"))


def _env(name: str, *, required: bool = True) -> str:
    """读环境变量并做两件事：去掉误粘的引号/空白、拦下非 ASCII。

    不拦的话，中文占位符会在 http.client.putheader 里炸成
    `UnicodeEncodeError: 'latin-1' codec can't encode characters in position 7-8`——
    position 7-8 正好是 "Bearer " 之后，报错信息完全看不出是 key 填错了。
    """
    raw = os.environ.get(name, "")
    val = raw.strip().strip('"').strip("'").strip()
    if not val:
        if required:
            raise LLMError(f"环境变量 {name} 为空")
        return ""
    bad = [(i, c) for i, c in enumerate(val) if ord(c) > 127]
    if bad:
        hint = "很可能填了中文占位符（如「你的key」）或复制时带了全角字符"
        raise LLMError(
            f"{name} 含非 ASCII 字符（第 {bad[0][0]} 位是 {bad[0][1]!r}），{hint}。请换成真实值。"
        )
    return val


def chat(messages: list[dict], *, temperature: float = 0.0, timeout: int = 90,
         json_mode: bool = True) -> str:
    base = _env("MEMORY_LLM_BASE").rstrip("/")
    key = _env("MEMORY_LLM_KEY")
    model = _env("MEMORY_LLM_MODEL")
    if not base.startswith(("http://", "https://")):
        raise LLMError(f"MEMORY_LLM_BASE 必须以 http(s):// 开头，当前是 {base!r}")

    payload = {"model": model, "messages": messages, "temperature": temperature}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise LLMError(f"HTTP {e.code}: {e.read()[:300]!r}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"网络不可达: {e}") from e

    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as e:
        raise LLMError(f"响应结构异常: {str(data)[:300]}") from e
