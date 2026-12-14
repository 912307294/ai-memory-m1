#!/usr/bin/env python3
"""mem.py — AI 记忆系统的命令行入口，供 agent 读写长期记忆。

设计原则
--------
1. 一条记忆 = 一个原子结论（一句话），不是对话原文。
2. 写入必过去重 + 冲突处理，同一条重复写不会长出新条目。
3. 检索用四路 RRF 融合（向量 / 全文 / 实体 / 七日窗口），不是单纯向量。
4. 默认输出人类可读；加 --json 输出结构化结果，便于 agent 解析。

退出码：0 成功 / 2 业务拒绝（敏感信息、非法类型）/ 3 环境错误
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

import config          # noqa: E402
import consolidate     # noqa: E402
import extractor       # noqa: E402
import forget          # noqa: E402
import llm             # noqa: E402
import sanitize        # noqa: E402
import storage         # noqa: E402
import type_rules      # noqa: E402

# Windows 控制台默认不是 UTF-8，中文输出会炸成 UnicodeEncodeError
for _s in (sys.stdout, sys.stderr):
    try:
        if (_s.encoding or "").lower() not in ("utf-8", "utf8"):
            _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

TYPE_DEFAULT_IMP = {"preference": 0.9, "decision": 0.8, "fact": 0.7,
                    "state": 0.5, "event": 0.6}

# 顺序即优先级：先判 decision，"我决定不要 X" 不能被 preference 抢走
_INFER_RULES = [
    ("decision", r"(决定|拍板|定了|就按|选定|采用|改用|换成|不选)"),
    ("preference", r"(不要|不许|不准|一律|必须|偏好|我喜欢|我倾向|禁止|别再)"),
    ("state", r"(已安装|已经装|目前|现在|暂时|当前|正在|还没)"),
    ("event", r"(报错|失败|崩了|跑通|成功了|完成了|提交了|解决了)"),
]

RRF_K = 60          # 标准 RRF 常数，越大越弱化各路名次差异

# 四路权重不等：recent 的用途是"保证近期上下文在视线内"，不是相关性信号。
# 等权会让它把七日内的全部记忆都当成命中——小库上四条结果分数会挤成 0.0226/0.0227，
# 排序被 created_at 决定而不是相关性。降到 0.25 只当微弱先验。
PATH_WEIGHTS = {"vec": 1.0, "fts": 1.1, "entity": 0.9, "recent": 0.25}


# ---------------------------------------------------------------- 输出
def _out(args, obj: dict, human: list[str] | None = None) -> None:
    if args.json:
        print(json.dumps(obj, ensure_ascii=False, indent=2))
    else:
        for line in (human or []):
            print(line)


def _fail(msg: str, code: int = 2, args=None) -> int:
    if getattr(args, "json", False):
        print(json.dumps({"ok": False, "error": msg}, ensure_ascii=False))
    else:
        print(f"错误：{msg}", file=sys.stderr)
    return code


# ---------------------------------------------------------------- 类型推断
def _infer_type(text: str) -> str:
    for t, pat in _INFER_RULES:
        if re.search(pat, text):
            return t
    return "fact"


# ---------------------------------------------------------------- 检索
def _entities_in_query(store: storage.Store, query: str) -> list[str]:
    """只用库里已有的实体名去匹配，不维护硬编码实体表。"""
    names = [r["name"] for r in store.conn.execute(
        "SELECT name FROM entities WHERE user_id=?", (store.user_id,))]
    q = (query or "").lower()
    return [n for n in names if n and n.lower() in q]


def _rrf(paths: dict[str, list[tuple[int, float]]], k: int) -> list[tuple[int, float, list[str]]]:
    scores: dict[int, float] = {}
    sources: dict[int, list[str]] = {}
    for name, hits in paths.items():
        w = PATH_WEIGHTS.get(name, 1.0)
        for rank, (mid, _sim) in enumerate(hits, start=1):
            scores[mid] = scores.get(mid, 0.0) + w / (RRF_K + rank)
            sources.setdefault(mid, []).append(name)
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:k]
    return [(mid, s, sources.get(mid, [])) for mid, s in ranked]


def retrieve(store: storage.Store, query: str, k: int = 8,
             type_filter: str | None = None) -> list[tuple[dict, float, list[str], float | None]]:
    """四路召回 + RRF 融合。这是 M1 级检索基线，不是 M2 的完整读取流水线。

    返回 (记忆行, RRF 分, 命中来源, 向量原始相似度)。相似度单独留着：
    RRF 分会把 4 条结果压成 0.022x 这种挤在一起的数，看不出"到底多像"。
    """
    pool = max(k * 4, 20)
    vec = store.embedder.encode(query)
    paths: dict[str, list[tuple[int, float]]] = {
        "vec": store.vec_search(vec, k=pool, type_filter=type_filter),
        "fts": store.fts_search(query, k=pool),
        "entity": store.by_entities(_entities_in_query(store, query), k=pool),
        "recent": store.recent_window(days=config.HOT_WINDOW_DAYS, k=pool),
    }
    if type_filter:
        # fts/entity/recent 三路不认类型，补一道过滤
        for name in ("fts", "entity", "recent"):
            kept = []
            for mid, sc in paths[name]:
                row = store.get(mid)
                if row and row["type"] == type_filter:
                    kept.append((mid, sc))
            paths[name] = kept

    out = []
    vec_sims = {mid: sim for mid, sim in paths["vec"]}
    for mid, score, srcs in _rrf(paths, k):
        row = store.get(mid)
        if row:
            out.append((row, score, srcs, vec_sims.get(mid)))
    return out


# ---------------------------------------------------------------- 子命令
def cmd_add(args, store: storage.Store) -> int:
    text = (args.content or "").strip()
    if not text:
        return _fail("内容为空", 2, args)

    chk = sanitize.check(text)
    if not chk.ok:
        return _fail(f"拒存：命中硬拦截敏感信息（{'+'.join(chk.blocked_types)}）", 2, args)
    if extractor._is_all_masked(chk.text):
        return _fail("拒存：内容是联系方式且已全部打码，存下来也检索不出信息", 2, args)

    mtype = (args.type or "").strip().lower() or _infer_type(chk.text)
    if mtype not in type_rules.TYPES:
        return _fail(f"非法 type={mtype!r}，只能是 {'/'.join(type_rules.TYPES)}", 2, args)

    imp = args.importance if args.importance is not None else TYPE_DEFAULT_IMP[mtype]
    imp = type_rules.validate_importance(mtype, float(imp))

    detail = ""
    if args.detail:
        dchk = sanitize.check(args.detail)
        detail = dchk.text if dchk.ok else ""

    ents = [e.strip() for e in (args.entities or "").split(",") if e.strip()]

    cand = extractor.Candidate(
        type=mtype, content=chk.text, importance=imp, detail=detail,
        confidence=float(args.confidence), origin=args.origin,
        entities=ents, source_session=args.session,
    )
    r = consolidate.consolidate(cand, store)
    if args.pin:
        store.update_memory(r["id"], pinned=1)

    row = store.get(r["id"]) or {}
    _out(args, {
        "ok": True, "action": r["action"], "id": r["id"], "type": mtype,
        "content": row.get("content", chk.text), "importance": row.get("importance", imp),
        "superseded": r.get("superseded"), "masked": chk.masked_types,
    }, [
        f"[{r['action']}] #{r['id']} {mtype} imp={imp}  {row.get('content', chk.text)}",
        *( [f"  打码：{','.join(chk.masked_types)}"] if chk.masked_types else [] ),
        *( [f"  已置顶（免淘汰）"] if args.pin else [] ),
    ])
    return 0


def cmd_search(args, store: storage.Store) -> int:
    q = (args.query or "").strip()
    if not q:
        return _fail("查询为空", 2, args)
    hits = retrieve(store, q, k=args.k, type_filter=args.type)
    if not hits:
        _out(args, {"ok": True, "count": 0, "results": []}, ["没有匹配的记忆。"])
        return 0

    store.bump_access([row["id"] for row, _, _, _ in hits])
    payload = [{
        "id": row["id"], "type": row["type"], "content": row["content"],
        "detail": row["detail"], "importance": row["importance"],
        "origin": row["origin"], "pinned": row["pinned"],
        "created_at": row["created_at"], "score": round(score, 5),
        "vec_similarity": None if sim is None else round(sim, 4),
        "matched_by": srcs,
        "entities": json.loads(row["entities"] or "[]"),
    } for row, score, srcs, sim in hits]

    human = []
    for i, item in enumerate(payload, start=1):
        pin = " 📌" if item["pinned"] else ""
        sim = "—" if item["vec_similarity"] is None else f"{item['vec_similarity']:.3f}"
        human.append(f"{i}. [{item['type']}] #{item['id']}{pin}  "
                     f"rrf={item['score']}  sim={sim}  ← {'+'.join(item['matched_by'])}")
        human.append(f"   {item['content']}")
        if item["detail"]:
            human.append(f"   细节：{item['detail']}")
    _out(args, {"ok": True, "count": len(payload), "results": payload}, human)
    return 0


def cmd_list(args, store: storage.Store) -> int:
    rows = store.all_memories()
    if args.type:
        rows = [r for r in rows if r["type"] == args.type]
    if args.pinned:
        rows = [r for r in rows if r["pinned"]]
    rows = rows[::-1][:args.k]
    payload = [{
        "id": r["id"], "type": r["type"], "content": r["content"],
        "detail": r["detail"], "importance": r["importance"],
        "origin": r["origin"], "pinned": r["pinned"],
        "created_at": r["created_at"], "access_count": r["access_count"],
    } for r in rows]
    human = [f"#{p['id']:<4} {p['type']:<10} imp={p['importance']:<4} "
             f"{'📌' if p['pinned'] else '  '} {p['content']}" for p in payload] or ["（空）"]
    _out(args, {"ok": True, "count": len(payload), "memories": payload}, human)
    return 0


def cmd_forget(args, store: storage.Store) -> int:
    plan = forget.sweep(store, dry_run=not args.apply)
    human = [f"{'已归档' if args.apply else '将归档'} {len(plan)} 条"
             f"（阈值 {config.FORGET_THRESHOLD}）"]
    for p in plan:
        human.append(f"  #{p['id']} score={p['score']}  {p['content'][:60]}")
    if not plan:
        human.append("  无 —— 新记忆有 score 下限，不会当天被清掉")
    _out(args, {"ok": True, "applied": bool(args.apply), "count": len(plan),
                "items": plan}, human)
    return 0


def cmd_pin(args, store: storage.Store) -> int:
    row = store.get(args.id)
    if not row:
        return _fail(f"没有 id={args.id} 的记忆", 2, args)
    store.update_memory(args.id, pinned=0 if args.unpin else 1)
    state = "取消置顶" if args.unpin else "置顶"
    _out(args, {"ok": True, "id": args.id, "pinned": 0 if args.unpin else 1},
         [f"#{args.id} 已{state}：{row['content']}"])
    return 0


def cmd_ingest(args, store: storage.Store) -> int:
    turns = _read_turns(args.path)
    if not turns:
        return _fail(f"没有从 {args.path} 读到任何对话轮次", 2, args)
    sid = args.session or os.path.splitext(os.path.basename(args.path))[0]
    for i, t in enumerate(turns, start=1):
        store.add_log(sid, i, t["role"], t["text"])

    ex = extractor.get_extractor(args.extractor)
    if isinstance(ex, extractor.LLMExtractor) and not llm.available():
        return _fail("需要 LLM 配置（MEMORY_LLM_BASE/KEY/MODEL），或改用 --extractor rule", 3, args)
    try:
        cands = ex.extract(store.recent_logs(session_id=sid, limit=len(turns)),
                           session_id=sid)
    except llm.LLMError as e:
        return _fail(f"抽取失败：{e}", 3, args)

    stats: dict[str, int] = {}
    items = []
    for c in cands:
        r = consolidate.consolidate(c, store)
        stats[r["action"]] = stats.get(r["action"], 0) + 1
        items.append({"type": c.type, "content": c.content, "action": r["action"],
                      "id": r["id"]})
    _out(args, {"ok": True, "turns": len(turns), "extracted": len(cands),
                "actions": stats, "items": items},
         [f"{len(turns)} 轮 → 抽到 {len(cands)} 条",
          f"动作统计：{stats}"]
         + [f"  [{i['type']:<10}] {i['content'][:50]} → {i['action']}" for i in items])
    return 0


def _read_turns(path: str) -> list[dict]:
    """支持两种输入：JSONL（role+text/content）和纯文本（每行一条用户发言）。"""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    turns = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                turns.append({"role": "user", "text": line})
                continue
            turns.append({"role": str(o.get("role", "user")),
                          "text": str(o.get("text") or o.get("content") or "")})
        else:
            turns.append({"role": "user", "text": line})
    return [t for t in turns if t["text"].strip()]


def cmd_stats(args, store: storage.Store) -> int:
    rows = store.all_memories()
    by_type: dict[str, int] = {}
    by_origin: dict[str, int] = {}
    for r in rows:
        by_type[r["type"]] = by_type.get(r["type"], 0) + 1
        by_origin[r["origin"]] = by_origin.get(r["origin"], 0) + 1
    archived = store.conn.execute("SELECT COUNT(*) AS c FROM archives").fetchone()["c"]
    pinned = sum(1 for r in rows if r["pinned"])
    payload = {"ok": True, "db": store.db_path, "total": len(rows), "by_type": by_type,
               "by_origin": by_origin, "pinned": pinned, "archived": archived,
               "embedder": store.embedder.name, "user": store.user_id}
    _out(args, payload, [
        f"库：{store.db_path}",
        f"记忆 {len(rows)} 条（置顶 {pinned}，归档 {archived}）",
        f"按类型：{by_type or '空'}",
        f"按来源：{by_origin or '空'}",
    ])
    return 0


def cmd_doctor(args, store: storage.Store) -> int:
    warns: list[str] = []
    info: dict = {"ok": True, "python": sys.version.split()[0],
                  "db": store.db_path, "db_exists": os.path.exists(store.db_path)}
    try:
        vec = store.embedder.encode("自检")
        info["embedder"] = store.embedder.name
        info["dim"] = len(vec)
        info["vec_ok"] = True
    except Exception as e:
        info["vec_ok"] = False
        warns.append(f"embedding 调用失败：{e}")

    if store.embedder.name.startswith("hash-bigram"):
        warns.append("当前是哈希兜底 embedding（字面 bigram），语义召回不达标。"
                     "配 EMBED_API_BASE/EMBED_API_KEY/EMBED_MODEL 后重建索引。")

    vers = {r["model_version"] for r in store.conn.execute(
        "SELECT DISTINCT model_version FROM memory_vectors")}
    info["indexed_model_versions"] = sorted(vers)
    if vers and store.embedder.name not in vers:
        warns.append(f"索引是 {sorted(vers)} 建的，当前 embedder 是 {store.embedder.name}，"
                     f"跨模型向量不可比较 → 向量检索会失效，需重建索引。")

    info["sqlite_vec"] = bool(getattr(store, "_has_vec", False))
    info["llm_configured"] = llm.available()
    if not info["llm_configured"]:
        warns.append("未配 LLM（MEMORY_LLM_*）：ingest 自动抽取不可用，但 add/search 不受影响。")

    try:
        store.conn.execute("SELECT rowid FROM memories_fts LIMIT 1").fetchone()
        info["fts5"] = True
    except Exception as e:
        info["fts5"] = False
        warns.append(f"FTS5 不可用：{e}")

    info["fts_rows"] = store.conn.execute("SELECT COUNT(*) AS c FROM memories_fts").fetchone()["c"]
    info["memories"] = len(store.all_memories())
    if info["fts_rows"] != info["memories"]:
        warns.append(f"FTS 行数 {info['fts_rows']} ≠ 记忆数 {info['memories']}，索引不同步。")

    info["warnings"] = warns
    human = [f"{k}：{v}" for k, v in info.items() if k != "warnings"]
    human += [f"⚠ {w}" for w in warns] or ["✓ 未发现问题"]
    _out(args, info, human)
    return 0


# ---------------------------------------------------------------- 入口
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="输出 JSON（agent 用）")
    common.add_argument("--db", default=config.DEFAULT_DB, help="数据库路径")
    common.add_argument("--user", default=config.DEFAULT_USER, help="用户标识")

    p = argparse.ArgumentParser(
        description="AI 记忆系统 CLI：写入、检索、遗忘长期记忆",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例：
  mem.py add "数据层用本地 SQLite" --type decision --entities SQLite
  mem.py search "数据层用什么" --json
  mem.py list --type decision
  mem.py forget            # 只看会淘汰谁
  mem.py forget --apply    # 实际归档
  mem.py doctor
""")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", parents=[common], help="写入一条记忆")
    a.add_argument("content")
    a.add_argument("--type", default="", help="preference/fact/event/state/decision，缺省按内容推断")
    a.add_argument("--importance", type=float, default=None)
    a.add_argument("--detail", default="")
    a.add_argument("--entities", default="", help="逗号分隔")
    a.add_argument("--origin", default="user_stated",
                   choices=["user_stated", "survey_baseline", "third_party", "ai_inferred"])
    a.add_argument("--confidence", type=float, default=0.9)
    a.add_argument("--session", default=None)
    a.add_argument("--pin", action="store_true", help="置顶，免衰减不淘汰")

    s = sub.add_parser("search", parents=[common], help="检索记忆")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=8)
    s.add_argument("--type", default=None)

    l = sub.add_parser("list", parents=[common], help="按时间列出记忆")
    l.add_argument("-k", type=int, default=20)
    l.add_argument("--type", default=None)
    l.add_argument("--pinned", action="store_true")

    f = sub.add_parser("forget", parents=[common], help="遗忘清扫（默认 dry-run）")
    f.add_argument("--apply", action="store_true", help="真归档，不加只看结果")

    pi = sub.add_parser("pin", parents=[common], help="置顶/取消置顶")
    pi.add_argument("id", type=int)
    pi.add_argument("--unpin", action="store_true")

    g = sub.add_parser("ingest", parents=[common], help="从对话文件批量抽取（需 LLM 或 rule）")
    g.add_argument("path")
    g.add_argument("--session", default=None)
    g.add_argument("--extractor", choices=["auto", "llm", "rule"], default="auto")

    sub.add_parser("stats", parents=[common], help="统计")
    sub.add_parser("doctor", parents=[common], help="环境自检")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        store = storage.Store(args.db, user_id=args.user)
    except Exception as e:
        return _fail(f"无法打开数据库 {args.db}：{e}", 3, args)

    handler = {
        "add": cmd_add, "search": cmd_search, "list": cmd_list,
        "forget": cmd_forget, "pin": cmd_pin, "ingest": cmd_ingest,
        "stats": cmd_stats, "doctor": cmd_doctor,
    }[args.cmd]
    try:
        return handler(args, store)
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
