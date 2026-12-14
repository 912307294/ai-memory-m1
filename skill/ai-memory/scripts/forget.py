"""遗忘评分（设计 4.3，含本轮第 1、2 处修订）。

修正后的公式
------------
    recency  = 0.5 ** (days / HALF_LIFE_DAYS)          # HALF_LIFE_DAYS=90，真半衰期
    access   = 0.6 + 0.4 * min(1, ln(1+n) / ln(1+20))  # n=0 时 0.6，n>=20 时 1.0
    score    = importance * recency * access
    score < 0.15 → 归档

修订说明（对着旧公式）
----------------------
旧：score = importance * exp(-days/90) * log(1 + access_count)
1) access_count=0 时 log(1)=0，新记忆 score 恒为 0，当天就被淘汰 —— 致命。
   现改为带下限的 access 权重（ACCESS_FLOOR=0.6）。
2) exp(-days/90) 的时间常数是 90 天，半衰期只有 62.4 天，与文档"90 天半衰期"不符。
   现改为 0.5 ** (days/90)，半衰期就是 90 天。

置顶免衰减：pinned=1 的记忆不参与淘汰（7.7 "C 端置顶免衰减"）。
"""
from __future__ import annotations

import math

import config
import timeutil


def recency(days: float, half_life_days: float = config.HALF_LIFE_DAYS) -> float:
    return 0.5 ** (max(0.0, days) / half_life_days)


def access_weight(n: int, floor: float = config.ACCESS_FLOOR,
                  saturation: int = config.ACCESS_SATURATION) -> float:
    if n <= 0:
        return floor
    ratio = min(1.0, math.log1p(n) / math.log1p(saturation))
    return floor + (1.0 - floor) * ratio


def score(memory: dict, *, ref_time: str | None = None) -> float:
    if memory.get("pinned"):
        return float("inf")
    days = timeutil.days_since(memory["created_at"], ref=ref_time)
    return (float(memory["importance"])
            * recency(days)
            * access_weight(int(memory.get("access_count") or 0)))


def sweep(store, *, dry_run: bool = True, threshold: float = config.FORGET_THRESHOLD) -> list[dict]:
    """跑一遍淘汰。返回被（或将被）归档的条目及分数。"""
    plan = []
    for m in store.all_memories():
        s = score(m)
        if s < threshold:
            plan.append({"id": m["id"], "content": m["content"], "score": round(s, 4)})
            if not dry_run:
                store.archive(m["id"], reason="score_decayed", score=s)
    return plan
