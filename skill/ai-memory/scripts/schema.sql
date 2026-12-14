-- AI 记忆系统 · M1 Schema
-- 对应设计文档 v2 第 3 章（已含 8.4 / 8.6 字段合并与本轮三处修订）
-- 建表脚本可重复执行：全部 IF NOT EXISTS，无破坏性 DDL

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------- 用户
-- 单机自用阶段只有一行 'local'；多用户阶段检索必须先限定 user_id
CREATE TABLE IF NOT EXISTS users (
    user_id     TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL
);

-- ---------------------------------------------------------------- 核心记忆表
-- 每条 = 一个原子结论，不是原文
CREATE TABLE IF NOT EXISTS memories (
    id                        INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id                   TEXT NOT NULL,
    type                      TEXT NOT NULL
                              CHECK (type IN ('preference','fact','event','state','decision')),
    content                   TEXT NOT NULL,          -- 一句话结论（注入上下文的形态）
    detail                    TEXT,                   -- 补充细节（展开时才读）
    importance                REAL NOT NULL CHECK (importance >= 0 AND importance <= 1),
    confidence                REAL NOT NULL DEFAULT 0.8
                              CHECK (confidence >= 0 AND confidence <= 1),
    origin                    TEXT NOT NULL DEFAULT 'user_stated'
                              CHECK (origin IN ('user_stated','survey_baseline','third_party','ai_inferred')),
    lineage_id                TEXT,                   -- 同源链：同一会话/同一外部来源共享
    entities                  TEXT,                   -- JSON: ["实体规范名", ...]
    pinned                    INTEGER NOT NULL DEFAULT 0,  -- 1 = 用户确认/置顶，免衰减、不参与淘汰
    supersedes                INTEGER REFERENCES memories(id),
    source_session            TEXT,                   -- 溯源：可跳回冷层原文
    extractor_version         TEXT NOT NULL,          -- 抽取器版本（防表示漂移）
    embedding_model_version   TEXT NOT NULL,          -- embedding 模型版本（防索引漂移）
    created_at                TEXT NOT NULL,          -- UTC ISO8601，由 timeutil 规范化
    updated_at                TEXT NOT NULL,
    last_accessed             TEXT,
    access_count              INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_mem_user_type      ON memories(user_id, type);
CREATE INDEX IF NOT EXISTS idx_mem_user_created   ON memories(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_mem_lineage        ON memories(lineage_id);
CREATE INDEX IF NOT EXISTS idx_mem_supersedes     ON memories(supersedes);

-- ---------------------------------------------------------------- 实体表
-- 解决"关联不是相似"：Gradle 报错靠"记账本安卓版"这个实体找得到，纯向量做不到
CREATE TABLE IF NOT EXISTS entities (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT NOT NULL,
    name        TEXT NOT NULL,                        -- 规范名
    kind        TEXT NOT NULL CHECK (kind IN ('person','project','tool','concept')),
    aliases     TEXT,                                 -- JSON: ["记账本安卓版","记账本"]
    UNIQUE (user_id, name)
);

-- ---------------------------------------------------------------- 冷归档
-- 被淘汰的记忆不删除，退出热索引，仍可搜索、可恢复
CREATE TABLE IF NOT EXISTS archives (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id    INTEGER NOT NULL,
    reason       TEXT NOT NULL,                       -- score_decayed | manual | poisoned
    score        REAL,
    archived_at  TEXT NOT NULL,
    raw          TEXT NOT NULL                        -- 归档时的整行 JSON 快照，保证可恢复
);

CREATE INDEX IF NOT EXISTS idx_arch_memory ON archives(memory_id);

-- ---------------------------------------------------------------- 原始对话日志
-- 外存，永不进上下文；8.6 多模态字段在此，不再只靠文本
CREATE TABLE IF NOT EXISTS session_logs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    turn            INTEGER NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('user','assistant','system','tool')),
    text            TEXT,                             -- 多模态时可为 NULL
    attachment_id   TEXT,                             -- 8.6：附件原件在冷层的句柄
    media_type      TEXT,                             -- text | image | audio | file
    analysis_level  TEXT DEFAULT 'L0'                 -- L0 仅存档 / L1 转文本 / L2 进抽取
                    CHECK (analysis_level IN ('L0','L1','L2')),
    created_at      TEXT NOT NULL,
    UNIQUE (session_id, turn, role)
);

CREATE INDEX IF NOT EXISTS idx_log_user_session ON session_logs(user_id, session_id);
CREATE INDEX IF NOT EXISTS idx_log_created      ON session_logs(user_id, created_at);

-- ---------------------------------------------------------------- 全文索引
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content,
    detail,
    tokenize = 'unicode61'
);

-- ---------------------------------------------------------------- 向量存储
-- 默认落地到普通表 + 纯 Python 余弦（零依赖，本机可跑）
-- 检测到 sqlite-vec 时由 storage.py 额外建 memories_vec 虚拟表并优先使用
CREATE TABLE IF NOT EXISTS memory_vectors (
    memory_id     INTEGER PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
    dim           INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    vec           BLOB NOT NULL                       -- float32 little-endian 拼接
);
