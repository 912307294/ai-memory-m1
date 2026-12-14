---
name: ai-memory
version: 0.1.0
display_name: AI 长期记忆
display_name_en: AI Long-Term Memory
description: Persistent cross-session memory for AI agents, backed by a local SQLite store with deduplication, type-aware conflict resolution and decay-based forgetting. Use when the user asks to remember something ("记住", "以后都这样", "别忘"), asks what was decided or preferred earlier, or when a decision, constraint or project state must survive context compaction. Retrieval fuses vector, full-text and entity signals via reciprocal rank fusion.
description_zh: 跨会话长期记忆。用户说"记住/以后都这样/之前定的什么"时使用；也可在会话即将被压缩、或需要确认既有决策与约束时主动写入或检索。写入自动去重与冲突处理，检索为向量+全文+实体+近期四路 RRF 融合。
description_en: Cross-session memory with dedup, conflict resolution and decay. Write atomic one-line memories; retrieve with hybrid RRF search.
agent_created: true
---

# AI 长期记忆

跨会话保存「一句话结论」，不是对话原文。写入时去重、按类型处理冲突；检索时多路融合；
长期不用的记忆按半衰期衰减并归档（不删除，可恢复）。

## 何时使用

**写入**——出现下面任意一条：
- 用户明确要求记住（"记住这个""以后都这样""别忘"）
- 用户做出决策（选了 A 不选 B、改方案、定架构）
- 用户给出硬性约束（"不许…""一律…""必须…"，长期有效）
- 环境/状态事实（装了什么、路径在哪、版本多少），且以后还会用到

**检索**——出现下面任意一条：
- 用户问"之前定的什么""我们上次说的"
- 用户提到某个项目/工具，需要先确认既有决策与约束
- 会话被压缩、或你不确定某个前提是否仍然成立

**不要用**：
- 临时计算、一次性中间结果
- 能从代码或文件直接读到的内容（去读文件，别存记忆）
- 密钥、身份证、银行卡、密码（写入会被硬拦截，这是设计而非故障）

## 核心约定：你自己抽取，不要依赖内置抽取器

你本身就是语言模型，比内置抽取器多一个关键优势：**你能看到完整对话上下文**。

所以标准流程是——你判断该记什么，用 `add` 逐条写入，每条一个原子结论：

```bash
python scripts/mem.py add "数据层用本地 SQLite，Supabase 只做可选云同步" \
  --type decision --entities "SQLite,Supabase" --json
```

`ingest` 子命令是给"手里有一大段历史对话记录、又没有 agent 参与"的批量场景用的，
它需要额外配 LLM 或退回关键词规则。日常对话不要走它。

### 一条发言可以拆成多条

> "先不接模型，用规则统计就行。任何代码调整前必须先写设计文档给我审。"

拆成两条，因为它们是两类不同的东西，会被不同的规则覆盖：

```bash
mem.py add "预测模块先用规则统计，不接模型" --type decision
mem.py add "任何代码调整前必须先写设计文档并经用户审阅" --type preference --pin
```

### content 的写法

必须是**脱离上下文也能读懂的完整结论**。判据：三个月后单独看这一行，还知道在说什么。

| 差 | 好 | 原因 |
|---|---|---|
| 就按这个来 | 数据层选本地 SQLite | 有指代，脱离上下文失效 |
| 聊了数据库选型 | 数据层选本地 SQLite，Supabase 只做可选同步 | 这是过程，不是结论 |
| 用户不喜欢 Docker | 本机不装 Docker，依赖一律原生安装 | 补上了可执行的约束 |

## 五个类型怎么选

类型决定新旧冲突时怎么办，选错会导致该被覆盖的记忆一直留着。

| type | 含义 | 冲突处理 | 典型说法 |
|---|---|---|---|
| `preference` | 稳定偏好/硬性约束 | 新的显式表达覆盖旧的 | 不许、一律、必须、我习惯 |
| `decision` | 已拍板的项目决策 | 覆盖，但保留因果链（旧的仍可查） | 决定用 A、改用 B、就是这样 |
| `fact` | 客观事实（路径/版本/归属） | 高置信度覆盖低的，否则共存 | 在 E 盘、版本 3.13、属于 X |
| `state` | 会变的当前状态 | 最新直接覆盖 | 目前装了、正在做、还没 |
| `event` | 一次性发生的事 | 不覆盖，各自成立 | 上次报错、昨天跑通了 |

判断优先级：`decision` > `preference` > `state` > `event` > `fact`。
"我决定不要用 X" 是 decision，不是 preference——它会被后续决策覆盖，而偏好不会。

## 命令

所有命令都支持 `--json`（给 agent 解析）和人类可读两种输出。**agent 调用一律加 `--json`。**

| 命令 | 用途 |
|---|---|
| `mem.py add "内容" [--type T] [--entities a,b] [--detail D] [--pin]` | 写入一条。自动去重，返回 action |
| `mem.py search "查询" [-k 8] [--type T]` | 检索。返回 `vec_similarity` 判断相关度 |
| `mem.py list [-k 20] [--type T] [--pinned]` | 按时间倒序列出 |
| `mem.py pin <id> [--unpin]` | 置顶（免衰减、不参与淘汰） |
| `mem.py forget [--apply]` | 遗忘清扫。默认 dry-run，`--apply` 才真归档 |
| `mem.py ingest <file> [--extractor llm\|rule]` | 批量导入对话（需 LLM 或规则兜底） |
| `mem.py stats` | 条数、类型/来源分布、归档数 |
| `mem.py doctor` | 环境自检：embedding 是否可用、索引是否漂移 |
| `mem.py --db <path> ...` | 指定库（多项目隔离时用） |

### add 返回的 action 含义

| action | 含义 | 你该怎么做 |
|---|---|---|
| `inserted` | 新条目 | 正常 |
| `unchanged` | 内容完全相同，只刷新了分值 | 说明重复写了，不需要再写 |
| `updated` | 同类型同主题，旧内容被覆盖 | 正常，state/fact 类常见 |
| `supersede_causal` | decision 变更，新旧都保留成因果链 | 正常，这是要能查到"为什么改" |
| `coexist` | 冲突但无法判定谁对（如 AI 推断 vs 用户陈述） | 两条都在，需要向用户确认 |

## 配置

零依赖即可运行（Python 3.9+，仅标准库）。库默认落在 `~/.ai-memory/memory.db`。

**embedding 必须配，否则语义检索退化为字面匹配。** `doctor` 会明确告警。

```bash
# 推荐：本地 Ollama 跑 bge-m3（1024 维，免费，离线）
export EMBED_API_BASE=http://127.0.0.1:11434/v1
export EMBED_API_KEY=ollama
export EMBED_MODEL=bge-m3

# 或云 API（任何 OpenAI 兼容 /v1/embeddings）
export EMBED_API_BASE=https://api.siliconflow.cn/v1
export EMBED_API_KEY=sk-...
export EMBED_MODEL=BAAI/bge-m3
```

可选环境变量：`MEMORY_HOME`（库根目录）、`MEMORY_DB`（直接指定 .db）、
`MEMORY_USER`（多用户隔离，默认 `local`）。

`ingest` 自动抽取还需要 `MEMORY_LLM_BASE` / `MEMORY_LLM_KEY` / `MEMORY_LLM_MODEL`。
只做 `add` + `search` 时完全不需要。

**换 embedding 模型后必须重建索引**——不同模型的向量不可比较，旧向量会让向量检索静默失效。
`doctor` 会检测这种漂移并告警。

## 排错

| 现象 | 原因 | 处理 |
|---|---|---|
| `拒存：命中硬拦截敏感信息` | 内容含密钥/身份证/卡号 | 改写成不含敏感值的结论 |
| 搜索结果和查询毫不相关 | 用的哈希兜底 embedding | 配 `EMBED_API_*`，`doctor` 会告警 |
| 重复写同一条长了多个条目 | 表述差异大到向量没识别出来 | 正常取舍：宁可漏合并，不可错合并 |
| `拒存：内容是联系方式且全部打码` | 打码后没剩下可用信息 | 不要存联系方式本身，存"他的联系方式记录在某处" |
| 看到 `coexist` 却没有结论 | AI 推断和用户陈述冲突 | 问用户以哪个为准，再 `add` 一次 |

详细设计依据（冲突规则表、遗忘公式、去重阈值实测标定、安全三层）见
`references/design-notes.md`。
