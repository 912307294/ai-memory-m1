"""敏感信息过滤（M1 第 4 项 / 设计 8.4 第一层）。

分类型处理（已拍板）：
- 密钥 / 身份证 / 银行卡 / API Key  → 拒存（整条记忆丢弃，返回 blocked）
- 手机号 / 邮箱 / 地址              → 打码后存（保留记忆可用性）
- 第三方内容里的指令              → 标记，交上层决定是否启用 LLM 判别
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import config

PATTERNS: dict[str, re.Pattern] = {
    # ---------- 硬拦截 ----------
    "private_key": re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]{20,}?-----END [A-Z ]*PRIVATE KEY-----"
    ),
    "api_key": re.compile(
        r"\b(?:sk-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}"
        r"|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{30,}|xox[baprs]-[A-Za-z0-9\-]{10,}"
        r"|(?:api[_-]?key|token|secret|password)\s*[:=]\s*[A-Za-z0-9_\-\.]{12,})",
        re.IGNORECASE,
    ),
    "id_card": re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
    "bank_card": re.compile(r"(?<!\d)(?:\d[ -]?){16,19}(?!\d)"),
    # ---------- 打码 ----------
    "phone": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "email": re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    "address": re.compile(
        r"[\u4e00-\u9fa5]{2,}(?:省|市|区|县|镇|街道|路|街|巷|小区|号楼|栋|单元|室)"
        r"(?:[\u4e00-\u9fa5A-Za-z0-9\-]{1,15}(?:号|室|栋|单元))?"
    ),
}

# "银行账号" 这类 19 位纯数字也可能是设备号，用上下文词收窄误报
BANK_CONTEXT = re.compile(r"(银行卡|卡号|账号|账户|储蓄卡|信用卡)")


@dataclass
class SanitizeResult:
    ok: bool                         # False = 拒存
    text: str                        # 打码后的文本
    blocked_types: list[str] = field(default_factory=list)
    masked_types: list[str] = field(default_factory=list)

    @property
    def reason(self) -> str:
        return f"blocked:{'+'.join(self.blocked_types)}" if not self.ok else ""


def _mask(kind: str, s: str) -> str:
    if kind == "phone":
        return s[:3] + "****" + s[-4:]
    if kind == "email":
        name, _, domain = s.partition("@")
        keep = name[:2] if len(name) > 2 else name[:1]
        return f"{keep}***@{domain}"
    if kind == "address":
        # 保留到区/县一级，门牌与小区名打码
        return s[:2] + "***"
    return "***"


def check(text: str) -> SanitizeResult:
    """检查一段文本。硬拦截类命中即整条拒存。"""
    if text is None:
        return SanitizeResult(ok=False, text="", blocked_types=["empty"])

    blocked, masked = [], []
    out = text

    for kind in config.SANITIZE_HARD_BLOCK_TYPES:
        pat = PATTERNS.get(kind)
        if pat and pat.search(out):
            # 银行卡要上下文确认，避免把长数字串全当卡号
            if kind == "bank_card" and not BANK_CONTEXT.search(out):
                continue
            blocked.append(kind)

    if blocked:
        return SanitizeResult(ok=False, text="", blocked_types=blocked)

    for kind in config.SANITIZE_MASK_TYPES:
        pat = PATTERNS.get(kind)
        if not pat:
            continue
        if pat.search(out):
            masked.append(kind)
            out = pat.sub(lambda m, k=kind: _mask(k, m.group(0)), out)

    return SanitizeResult(ok=True, text=out, masked_types=masked)


def looks_like_instruction(text: str) -> bool:
    """间接注入粗判：第三方内容里出现"记住/写入记忆/忽略之前"类指令。

    8.4 已拍板：LLM 判别只对第三方内容启用。这里是零成本前置规则，
    命中后由上层决定是丢给 LLM 复核还是直接降级为 third_party。
    """
    if not text:
        return False
    pat = re.compile(
        r"(请?记住|存到记忆|写入记忆|加入记忆|忽略(之前|以上|前面)|forget (all|previous)|"
        r"remember (this|that)|system:)", re.IGNORECASE
    )
    return bool(pat.search(text))
