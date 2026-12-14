"""类型决定冲突处理（M1 第 6 项 / 设计第 3 章类型表）。

| type       | 含义       | 新旧冲突处理                             |
|------------|------------|------------------------------------------|
| preference | 稳定偏好   | 新的显式表达覆盖旧的，记 supersedes       |
| fact       | 客观事实   | 高置信度覆盖低置信度，否则共存并标注      |
| event      | 一次性事件 | 不覆盖，按时间检索                       |
| state      | 临时状态   | 直接最新覆盖（"装了 Docker"是状态非偏好） |
| decision   | 项目决策   | 覆盖但必须保留因果链                      |
"""
from __future__ import annotations

from dataclasses import dataclass

TYPES = ("preference", "fact", "event", "state", "decision")

# 覆盖方向
OVERRIDE = "override"          # 新覆盖旧
COEXIST = "coexist"            # 共存，注入时标注冲突
APPEND = "append"              # 不覆盖，各自成立


@dataclass
class Decision:
    action: str                # override | coexist | append
    keep_chain: bool = False   # 是否必须保留因果链（decision 类）
    note: str = ""


def resolve(existing: dict, cand: dict) -> Decision:
    """判断候选与已存在记忆的冲突处理方式。"""
    etype = existing["type"]
    ctype = cand["type"]

    if etype != ctype:
        # 类型不同不构成冲突（"无 Docker"是 preference，"装了 Docker"是 state）
        return Decision(APPEND, note="type_mismatch")

    if etype == "preference":
        # 新的显式表达覆盖旧的；AI 推断不能覆盖用户陈述
        if existing.get("origin") == "user_stated" and cand.get("origin") == "ai_inferred":
            return Decision(COEXIST, note="inferred_cannot_override_stated")
        return Decision(OVERRIDE, note="newer_explicit")

    if etype == "fact":
        ce, cc = float(existing.get("confidence") or 0), float(cand.get("confidence") or 0)
        if cc > ce + 1e-9:
            return Decision(OVERRIDE, note="higher_confidence")
        if abs(cc - ce) <= 1e-9:
            return Decision(COEXIST, note="equal_confidence")
        return Decision(COEXIST, note="lower_confidence_kept")

    if etype == "event":
        return Decision(APPEND, note="events_are_append_only")

    if etype == "state":
        return Decision(OVERRIDE, note="state_latest_wins")

    if etype == "decision":
        # 覆盖，但因果链必须留下：新决策 supersedes 旧决策，旧的一条能查出"因为 X 选了 A"
        return Decision(OVERRIDE, keep_chain=True, note="decision_keep_causal")

    return Decision(APPEND, note="unknown_type")


def validate_importance(t: str, importance: float) -> float:
    """按类型给重要性兜底，防止抽取器把寒暄判成 0.9。"""
    floor = {"preference": 0.5, "fact": 0.4, "event": 0.3, "state": 0.4, "decision": 0.6}[t]
    return max(floor, min(1.0, float(importance)))
