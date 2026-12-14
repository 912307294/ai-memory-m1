"""存储层：SQLite + FTS5 + 向量检索（sqlite-vec 可选）。"""
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass, fields
from typing import Iterable, Sequence

import config
import embedding as emb
import timeutil

SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql")


@dataclass
class Memory:
    type: str
    content: str
    importance: float
    detail: str | None = None
    confidence: float = 0.8
    origin: str = "user_stated"
    entities: list[str] | None = None
    lineage_id: str | None = None
    source_session: str | None = None
    pinned: int = 0
    id: int | None = None
    created_at: str | None = None
    access_count: int = 0
    supersedes: int | None = None

    def as_row(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["entities"] = json.dumps(self.entities or [], ensure_ascii=False)
        return d


class Store:
    def __init__(self, db_path: str = config.DEFAULT_DB, user_id: str = config.DEFAULT_USER,
                 embedder=None):
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.db_path = db_path
        self.user_id = user_id
        self.embedder = embedder or emb.get_embedder()
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()
        self._has_vec = self._try_load_sqlite_vec()
        self._restore_clock()

    # ------------------------------------------------------------ 初始化
    def _init_schema(self) -> None:
        with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
            self.conn.executescript(f.read())
        self.conn.execute(
            "INSERT OR IGNORE INTO users(user_id, created_at) VALUES (?, ?)",
            (self.user_id, timeutil.now_utc()),
        )
        self.conn.commit()

    def _try_load_sqlite_vec(self) -> bool:
        try:
            import sqlite_vec  # noqa: F401
            self.conn.enable_load_extension(True)
            sqlite_vec.load(self.conn)
            self.conn.enable_load_extension(False)
        except Exception:
            return False
        try:
            self.conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0("
                f"memory_id integer primary key, embedding float[{self.embedder.dim}])"
            )
            self.conn.commit()
            return True
        except Exception:
            return False

    def _restore_clock(self) -> None:
        row = self.conn.execute(
            "SELECT MAX(created_at) AS m FROM memories WHERE user_id=?", (self.user_id,)
        ).fetchone()
        if row and row["m"]:
            timeutil.set_clock_state(row["m"])

    # ------------------------------------------------------------ 日志
    def add_log(self, session_id: str, turn: int, role: str, text: str,
                media_type: str = "text", attachment_id: str | None = None,
                analysis_level: str = "L1", created_at: str | None = None) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO session_logs"
            "(user_id, session_id, turn, role, text, attachment_id, media_type, analysis_level, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (self.user_id, session_id, turn, role, text, attachment_id, media_type,
             analysis_level, timeutil.normalize(created_at, default_to_now=True)),
        )
        self.conn.commit()

    def recent_logs(self, session_id: str | None = None, limit: int = 50) -> list[dict]:
        sql = "SELECT * FROM session_logs WHERE user_id=?"
        args: list = [self.user_id]
        if session_id:
            sql += " AND session_id=?"
            args.append(session_id)
        sql += " ORDER BY created_at DESC, turn DESC LIMIT ?"
        args.append(limit)
        return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    # ------------------------------------------------------------ 实体
    def register_entity(self, name: str, kind: str = "concept",
                        aliases: Sequence[str] | None = None) -> int:
        row = self.conn.execute(
            "SELECT id FROM entities WHERE user_id=? AND name=?", (self.user_id, name)
        ).fetchone()
        if row:
            return row["id"]
        cur = self.conn.execute(
            "INSERT INTO entities(user_id, name, kind, aliases) VALUES (?,?,?,?)",
            (self.user_id, name, kind, json.dumps(list(aliases or []), ensure_ascii=False)),
        )
        self.conn.commit()
        return cur.lastrowid

    # ------------------------------------------------------------ 写入
    def insert_memory(self, m: Memory) -> int:
        now = timeutil.now_utc()
        cur = self.conn.execute(
            """INSERT INTO memories
               (user_id, type, content, detail, importance, confidence, origin, lineage_id,
                entities, pinned, supersedes, source_session, extractor_version,
                embedding_model_version, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (self.user_id, m.type, m.content, m.detail, m.importance, m.confidence,
             m.origin, m.lineage_id, json.dumps(m.entities or [], ensure_ascii=False),
             m.pinned, m.supersedes, m.source_session, config.EXTRACTOR_VERSION,
             self.embedder.name, now, now),
        )
        mid = cur.lastrowid
        self._upsert_fts(mid, m.content, m.detail)
        self._upsert_vector(mid, m.content)
        for name in (m.entities or []):
            self.register_entity(name)
        self.conn.commit()
        return mid

    def update_memory(self, mid: int, *, content: str | None = None, detail: str | None = None,
                      importance: float | None = None, confidence: float | None = None,
                      supersedes: int | None = None, pinned: int | None = None,
                      origin: str | None = None) -> None:
        sets, args = ["updated_at=?"], [timeutil.now_utc()]
        for col, val in (("content", content), ("detail", detail), ("importance", importance),
                         ("confidence", confidence), ("supersedes", supersedes),
                         ("pinned", pinned), ("origin", origin)):
            if val is not None:
                sets.append(f"{col}=?")
                args.append(val)
        args.append(mid)
        self.conn.execute(f"UPDATE memories SET {', '.join(sets)} WHERE id=?", args)
        if content is not None:
            row = self.conn.execute("SELECT content, detail FROM memories WHERE id=?", (mid,)).fetchone()
            self._upsert_fts(mid, row["content"], row["detail"])
            self._upsert_vector(mid, row["content"])
        self.conn.commit()

    def _upsert_fts(self, mid: int, content: str, detail: str | None) -> None:
        self.conn.execute("DELETE FROM memories_fts WHERE rowid=?", (mid,))
        self.conn.execute(
            "INSERT INTO memories_fts(rowid, content, detail) VALUES (?,?,?)",
            (mid, content or "", detail or ""),
        )

    def _upsert_vector(self, mid: int, text: str) -> None:
        """双写：memory_vectors 是权威表（vec_search 只读它），memories_vec 是加速镜像。

        只写镜像会导致 vec_search 查空 → 去重永远不命中，这是必须防的坑。
        """
        vec = self.embedder.encode(text)
        blob = emb.pack(vec)
        self.conn.execute(
            "INSERT OR REPLACE INTO memory_vectors(memory_id, dim, model_version, vec)"
            " VALUES (?,?,?,?)",
            (mid, len(vec), self.embedder.name, blob),
        )
        if self._has_vec:
            try:
                self.conn.execute("DELETE FROM memories_vec WHERE memory_id=?", (mid,))
                self.conn.execute(
                    "INSERT INTO memories_vec(memory_id, embedding) VALUES (?,?)", (mid, blob)
                )
            except Exception:
                self._has_vec = False          # 镜像失效就彻底退回主表，不留半死状态

    # ------------------------------------------------------------ 检索
    def vec_search(self, vec: list[float], k: int = 5, type_filter: str | None = None,
                   user_id: str | None = None) -> list[tuple[int, float]]:
        uid = user_id or self.user_id
        sql = ("SELECT m.id AS id, v.vec AS vec FROM memories m "
               "JOIN memory_vectors v ON v.memory_id = m.id WHERE m.user_id = ?")
        args: list = [uid]
        if type_filter:
            sql += " AND m.type = ?"
            args.append(type_filter)
        rows = self.conn.execute(sql, args).fetchall()   # 先取完，避免边遍历边查询
        out = [(r["id"], emb.cosine(vec, emb.unpack(r["vec"]))) for r in rows]
        out.sort(key=lambda x: -x[1])
        return out[:k]

    def fts_search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        # FTS5 语法保护：引号包裹，避免用户输入里的 * : 被当成运算符
        q = '"' + query.replace('"', ' ') + '"'
        try:
            rows = self.conn.execute(
                "SELECT rowid, bm25(memories_fts) AS s FROM memories_fts"
                " WHERE memories_fts MATCH ? ORDER BY s LIMIT ?", (q, k)
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(r["rowid"], -float(r["s"])) for r in rows]

    def by_entities(self, names: Sequence[str], k: int = 5) -> list[tuple[int, float]]:
        if not names:
            return []
        out = []
        for name in names:
            like = f'%"{name}"%'
            for r in self.conn.execute(
                "SELECT id FROM memories WHERE user_id=? AND entities LIKE ? LIMIT ?",
                (self.user_id, like, k),
            ):
                out.append((r["id"], 1.0))
        seen, res = set(), []
        for mid, sc in out:
            if mid not in seen:
                seen.add(mid)
                res.append((mid, sc))
        return res[:k]

    def recent_window(self, days: int = config.HOT_WINDOW_DAYS, k: int = 5) -> list[tuple[int, float]]:
        rows = self.conn.execute(
            "SELECT id FROM memories WHERE user_id=? AND created_at >= ?"
            " ORDER BY created_at DESC LIMIT ?",
            (self.user_id, timeutil.normalize(
                _days_ago_iso(days)), k),
        ).fetchall()
        return [(r["id"], 0.5) for r in rows]

    def get(self, mid: int) -> dict | None:
        r = self.conn.execute("SELECT * FROM memories WHERE id=?", (mid,)).fetchone()
        return dict(r) if r else None

    def all_memories(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM memories WHERE user_id=? ORDER BY id", (self.user_id,)
        )]

    def bump_access(self, ids: Iterable[int]) -> None:
        now = timeutil.now_utc()
        for mid in ids:
            self.conn.execute(
                "UPDATE memories SET access_count=access_count+1, last_accessed=? WHERE id=?",
                (now, mid),
            )
        self.conn.commit()

    # ------------------------------------------------------------ 归档
    def archive(self, mid: int, reason: str, score: float | None = None) -> None:
        row = self.get(mid)
        if not row:
            return
        self.conn.execute(
            "INSERT INTO archives(memory_id, reason, score, archived_at, raw) VALUES (?,?,?,?,?)",
            (mid, reason, score, timeutil.now_utc(),
             json.dumps(row, ensure_ascii=False, default=str)),
        )
        self.conn.execute("DELETE FROM memories_fts WHERE rowid=?", (mid,))
        self.conn.execute("DELETE FROM memory_vectors WHERE memory_id=?", (mid,))
        if self._has_vec:
            try:
                self.conn.execute("DELETE FROM memories_vec WHERE memory_id=?", (mid,))
            except Exception:
                self._has_vec = False
        self.conn.execute("DELETE FROM memories WHERE id=?", (mid,))
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def _days_ago_iso(days: int) -> str:
    import datetime as dt
    return (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).isoformat(
        timespec="microseconds")
