"""Embedding 层。

设计选型是 bge-small-zh-v1.5（512 维，本地跑）。本文件提供三个实现：

1. BGEEmbedder        装了 sentence-transformers 就用它，真正的中文语义向量
2. APIEmbedder        走 OpenAI 兼容的 /v1/embeddings，只需 urllib
3. HashBigramEmbedder **零依赖兜底**：字符二元组哈希到 512 维

第 3 个不是为了上线，是为了让 M1 的建表/去重/冲突链路在没有模型、没有网络时
也能跑通并被测试覆盖。它的相似度是"字面重合度"代理，语义召回不达标——
M1 验收里的"20 条测试问题命中率"必须用 1 或 2，不能用它。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import urllib.request

import config


def _l2(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    if n == 0:
        return v
    return [x / n for x in v]


class HashBigramEmbedder:
    """字符 bigram 哈希 + 稳定桶。确定性、无依赖、512 维。"""

    name = "hash-bigram-512"
    dim = config.EMBED_DIM

    def encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        s = (text or "").strip().lower()
        if not s:
            return vec
        grams = [s[i:i + 2] for i in range(max(1, len(s) - 1))]
        for g in grams:
            h = int.from_bytes(hashlib.md5(g.encode("utf-8")).digest()[:8], "little")
            idx = h % self.dim
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[idx] += sign
        return _l2(vec)


class APIEmbedder:
    """OpenAI 兼容 /v1/embeddings。需要 EMBED_API_BASE / EMBED_API_KEY / EMBED_MODEL。"""

    def __init__(self, base_url: str, api_key: str, model: str, dim: int | None = None):
        for name, val in (("EMBED_API_BASE", base_url), ("EMBED_API_KEY", api_key),
                          ("EMBED_MODEL", model)):
            if any(ord(c) > 127 for c in val):
                raise ValueError(f"{name} 含非 ASCII 字符，多半是填了中文占位符")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.name = model

    def encode(self, text: str) -> list[float]:
        body = json.dumps({"model": self.model, "input": text}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read().decode("utf-8"))
        vec = data["data"][0]["embedding"]
        self.dim = len(vec)
        return _l2([float(x) for x in vec])


class BGEEmbedder:
    """sentence-transformers 本地模型。模型目录放非 C 盘。"""

    def __init__(self, model_path: str, dim: int = config.EMBED_DIM):
        from sentence_transformers import SentenceTransformer  # 延迟导入
        self.model = SentenceTransformer(model_path)
        self.dim = dim
        self.name = os.path.basename(model_path.rstrip("/\\")) or "bge-small-zh-v1.5"

    def encode(self, text: str) -> list[float]:
        v = self.model.encode([text], normalize_embeddings=True)[0]
        self.dim = len(v)
        return [float(x) for x in v]


def get_embedder():
    """按可用性降级：本地 bge → API → 哈希兜底。"""
    bge_path = os.environ.get("MEMORY_BGE_PATH")
    if bge_path:
        try:
            return BGEEmbedder(bge_path)
        except Exception:
            pass
    base, key, model = (
        os.environ.get("EMBED_API_BASE"),
        os.environ.get("EMBED_API_KEY"),
        os.environ.get("EMBED_MODEL"),
    )
    if base and key and model:
        return APIEmbedder(base, key, model)
    return HashBigramEmbedder()


# ---------------------------------------------------------------- 向量打包
def pack(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack(blob: bytes) -> list[float]:
    n = len(blob) // 4
    return list(struct.unpack(f"<{n}f", blob))


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
