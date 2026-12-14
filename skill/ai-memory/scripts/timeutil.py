"""时间戳规范化（M1 第 5 项 / 设计 8.3-4）。

七日窗口、时间衰减、"上周"解析全部依赖准确时间戳。写入端统一在这里过一遍：
- 一律转 UTC ISO8601（带 +00:00），存字符串便于 SQLite 比较排序
- 拒绝未来时间（时钟漂移）与非法值
- 时钟回拨检测：若本次 now 早于上次记录的 now，按上次时间 +1 微秒推进，保证单调
"""
from __future__ import annotations

import datetime as _dt
import os
import re

ISO_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,6}))?)?)?"
    r"(Z|[+-]\d{2}:?\d{2})?$"
)

_clock_state = {"last": None}


def now_utc() -> str:
    """当前时间（UTC，单调不减）。"""
    cur = _dt.datetime.now(_dt.timezone.utc)
    last = _clock_state["last"]
    if last is not None and cur <= last:
        # 时钟回拨：推进 1 微秒，保证 created_at 严格递增
        cur = last + _dt.timedelta(microseconds=1)
    _clock_state["last"] = cur
    return cur.isoformat(timespec="microseconds")


def normalize(value, *, default_to_now: bool = False) -> str:
    """把各种输入规范化为 UTC ISO8601 字符串。

    支持：datetime / date / 无时区的本地时间字符串 / 带 Z 或 ±hh:mm 的字符串。
    无时区输入按本机时区解释（宁可解释成用户本机时间，也不要当成 UTC 导致偏移 8 小时）。
    """
    if value is None:
        if default_to_now:
            return now_utc()
        raise ValueError("timestamp is None and default_to_now=False")

    if isinstance(value, _dt.datetime):
        dt = value
    elif isinstance(value, _dt.date):
        dt = _dt.datetime(value.year, value.month, value.day)
    elif isinstance(value, (int, float)):
        dt = _dt.datetime.fromtimestamp(float(value), _dt.timezone.utc)
        return dt.isoformat(timespec="microseconds")
    else:
        s = str(value).strip()
        if not ISO_RE.match(s):
            raise ValueError(f"unrecognized timestamp: {value!r}")
        s2 = s.replace(" ", "T")
        if s2.endswith("Z"):
            s2 = s2[:-1] + "+00:00"
        # 标准化 +0800 → +08:00
        m = re.search(r"([+-])(\d{2}):?(\d{2})$", s2)
        if m:
            s2 = s2[: m.start()] + f"{m.group(1)}{m.group(2)}:{m.group(3)}"
        dt = _dt.datetime.fromisoformat(s2)

    if dt.tzinfo is None:
        dt = dt.astimezone()          # 按本机时区补全
    dt = dt.astimezone(_dt.timezone.utc)

    # 未来时间超过 1 天视为时钟异常，钳到当前时间
    drift_limit = _dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(days=1)
    if dt > drift_limit:
        dt = _dt.datetime.now(_dt.timezone.utc)

    return dt.isoformat(timespec="microseconds")


def days_since(ts: str, *, ref: str | None = None) -> float:
    """距今多少天（用于衰减）。ref 缺省为当前时间。"""
    a = _dt.datetime.fromisoformat(normalize(ts))
    b = _dt.datetime.fromisoformat(normalize(ref, default_to_now=True))
    return max(0.0, (b - a).total_seconds() / 86400.0)


def set_clock_state(ts: str | None) -> None:
    """进程重启后从库里的最大 created_at 恢复单调基准。"""
    _clock_state["last"] = _dt.datetime.fromisoformat(normalize(ts)) if ts else None
