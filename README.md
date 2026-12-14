# AI Memory System · M1

> 给 AI 助手做长期记忆：从对话里抽取该记的事，去重、打分、遗忘、按需注入。M1 是数据层与抽取层，零框架依赖。

设计文档与修订记录见 `design/` 目录（`设计修订-2026-10-30.md`、`设计修订-2026-11-01.md`）。

## 状态

| 项 | 状态 |
|---|---|
| 单元/集成测试 | **50/50 通过**（0.47s，Python 3.13 / Windows） |
| 端到端 demo | **通过**：10 轮抽 9 条，类型覆盖 decision/preference/state/event，打码联系方式整条丢弃 |
| 真 LLM 10 轮分类验收 | **通过（本地 qwen2.5:7b）**：见下方"实测结果" |
| 真 embedding 语义去重 | **通过（bge-m3）**：同义改写 0.83~0.91 可合并，阈值已重新标定 |

### 实测结果（2026-11-01，qwen2.5:7b + bge-m3，全部本机）

| 指标 | 结果 |
|---|---|
| 抽取条数 | 10 轮 → 9 条（首版 prompt 只有 4 条，见下） |
| 类型覆盖 | 4/5，缺 `fact`（demo 对话里确实没有纯客观事实，不算漏抽） |
| 重复灌入 | 9 → 9 条，无冗余 |
| 敏感信息 | API key 整条拒存；联系方式打码后整条丢弃 |
| 淘汰试算 | 0 条被归档（修订后的评分下限生效） |

### 这轮实测改掉的三处

1. **抽取器分批**：10 轮一次性喂给模型只抽到 4 条，`state/preference/event` 全漏。
   改成每 8 轮一批后覆盖到 4 类。`LLMExtractor.BATCH_TURNS = 8`。
2. **prompt 漏字段**：改写 prompt 时把 `type`/`content` 从"字段清单"里漏了，
   模型照样输出——但只有 detail 和分值，解析后 0 条。现在 7 个字段逐个列明 + 一个 JSON 样例。
3. **去重阈值重新标定**：设计文档的 0.92 是拍的，实测同义改写只有 0.75~0.92（avg 0.84），
   0.92 会大量漏合并。降到 0.80，并加"临界区实体互斥"闸门挡住字面相近但语义不同的对。

## 目录

| 文件 | 对应 M1 任务 | 说明 |
|---|---|---|
| `schema.sql` | 1 | 建表脚本，`IF NOT EXISTS` 全部幂等，可重复执行 |
| `storage.py` | 1 | SQLite + FTS5 + 向量存取；检测到 sqlite-vec 自动启用虚拟表 |
| `extractor.py` | 2 | LLM 抽取器（7 字段）+ 离线规则抽取器（仅供跑通链路） |
| `consolidate.py` | 3 | 同类型向量去重（阈值 0.80 + 临界区实体互斥）、按类型覆盖/共存、supersedes 链 |
| `sanitize.py` | 4 | 密钥/证件/卡号拒存；手机号/邮箱/地址打码 |
| `timeutil.py` | 5 | 统一 UTC ISO8601、拒绝未来时间、时钟回拨单调化 |
| `type_rules.py` | 6 | 五类各自的冲突处理规则 |
| `cost_estimate.py` | 7 | 单用户日均 token 核算 |
| `forget.py` | 附加 | 4.3 遗忘评分（含本轮两处公式修订） |
| `embedding.py` | 附加 | bge / API / 零依赖哈希兜底三级降级 |
| `run_m1.py` | — | 10 轮对话端到端演示 |
| `tests/test_m1.py` | — | 验收测试，零依赖 |

## 跑起来

**先注意一件事：cmd 的 `cd` 不切盘符。** 从 C 盘过去必须 `cd /d`，否则 `cd "D:\..."` 只改 D 盘的
目录记录、当前盘符还在 C，后面所有相对路径都按 `C:\Users\xxx\` 解析——会表现成
"`Start directory is not importable: 'tests'`" 或 "can't open file" 这类假故障。

```cmd
cd /d D:\path\to\ai-memory-m1

:: 无依赖即可跑（哈希 embedding + 规则抽取）
python run_m1.py --extractor rule --reset

:: 验收测试（tests/__init__.py 不能删，discover 要求起始目录可 import）
python -m unittest discover -s tests -t . -v

:: 备选：不管工作目录，直接指向文件（脚本自己会把父目录加进 sys.path）
python tests\test_m1.py

:: 成本核算
python cost_estimate.py --tokens-per-turn 350 --price 1.0
```

### 接本地模型（推荐，零成本，本机已验证）

Ollama 装在非系统盘，模型目录也放同一盘，不占 C 盘。

```cmd
:: 1. 起服务（窗口别关）
set OLLAMA_MODELS=D:\path\to\ollama\models
D:\path\to\ollama\ollama.exe serve

:: 2. 另开一个窗口，设环境变量
cd /d D:\path\to\ai-memory-m1
env_local.example.cmd
python run_m1.py --reset
```

`env_local.example.cmd` 里已经写好四组变量：`MEMORY_LLM_*`（qwen2.5:7b）+ `EMBED_API_*`（bge-m3），按自己的路径改一下再跑。

模型获取方式（按实测速度排序）：

| 途径 | 速度 | 说明 |
|---|---|---|
| ModelScope 下 GGUF 再 `ollama create` | ~11MB/s | 本机用的这条，4.7GB 约 7 分钟 |
| `ollama pull` 官方 registry | 1~6MB/s 波动 | 会卡住，bge-m3 拉了 12 分钟没动 |

分片 GGUF（`-00001-of-00002.gguf`）**导入会失败**，报
`invalid split GGUF: has 1 shards, expected 2`。要下不分片的单文件版。

### 接云 API（不想装本地模型时）

```bash
export MEMORY_LLM_BASE=https://api.deepseek.com/v1
export MEMORY_LLM_KEY=sk-...
export MEMORY_LLM_MODEL=deepseek-chat
python run_m1.py --reset          # --extractor auto 检测到配置即走 LLM
```

key 里绝不能有中文（占位符 `你的key` 会炸成 `UnicodeEncodeError: latin-1`，
位置 7-8 正好是 `Bearer ` 之后），代码已加校验并给出中文报错。

### 接真 embedding

```bash
# 方式一：Ollama 的 bge-m3（本机在用，1024 维）
export EMBED_API_BASE=http://127.0.0.1:11434/v1
export EMBED_API_KEY=ollama
export EMBED_MODEL=bge-m3

# 方式二：云 API
export EMBED_API_BASE=https://api.siliconflow.cn/v1
export EMBED_API_KEY=...
export EMBED_MODEL=BAAI/bge-m3

# 方式三：本地 sentence-transformers（要装 torch，几百 MB~2GB，本机没走这条）
export MEMORY_BGE_PATH=E:/models/bge-small-zh-v1.5
pip install sentence-transformers --no-cache-dir
```

### 可选：sqlite-vec

```bash
pip install sqlite-vec --no-cache-dir
```
`memory_vectors` 是权威表，`memories_vec` 只是加速镜像，两个都写、只读权威表——
只写镜像会让 `vec_search` 查空、去重永远不命中，这个坑已在代码里堵掉。
没装 sqlite-vec 时镜像表不存在，行为完全一致，只是数据量大时慢。

## 与设计文档的偏差（必须知道的三条）

1. **抽取器输出 7 个字段，不是 5 个也不是 6 个。**
   设计 4.1 的 prompt 是 6 字段（漏 origin），交接文档写"五字段"（漏 content/detail）。
   这里统一成 type/content/detail/entities/importance/confidence/origin。

2. **遗忘公式已改。**
   原 `importance × exp(-days/90) × log(1+access_count)` 在 `access_count=0` 时恒为 0，
   新记忆当天就被归档。现为 `importance × 0.5^(days/90) × (0.6 + 0.4·min(1, ln(1+n)/ln21))`，
   半衰期真为 90 天，且新记忆下限 0.6×importance。

3. **schema 已合并 8.4 / 8.6 的字段增量。**
   `memories` 补 origin / lineage_id / pinned / extractor_version / embedding_model_version；
   `session_logs` 补 attachment_id / media_type / analysis_level。

4. **去重阈值 0.92 → 0.80，并新增实体互斥闸门。**
   实测（各 6 对样本，bge-m3）：

   | | min | avg | max |
   |---|---|---|---|
   | 同义改写 | 0.7535 | 0.8408 | 0.9178 |
   | 不同记忆 | 0.4618 | 0.5439 | 0.8191 |

   两段有交叠，单点阈值切不开。0.92 → 漏合并大半；0.80 → 会把
   "Flutter SDK 放 E:/dev" 和 "Android SDK 放 E:/dev"（0.8191）合成一条。
   所以加一道闸门：相似度 < 0.90 且两侧实体都非空且完全不重叠 → 判为不同记忆。
   0.75~0.80 的灰区留给 M2 的 LLM 二次判定，M1 不处理。

5. **embedding 模型从 bge-small-zh-v1.5（512 维）换成 bge-m3（1024 维）。**
   原因是不想为它装 torch（几百 MB 起，且要占 C 盘）。bge-m3 走 Ollama 的
   `/v1/embeddings`，零额外依赖。维度变化对去重阈值有直接影响，已按上表重新标定。

## 已知未完成

- **`fact` 类没被验证到**：demo 对话里没有纯客观事实，这一类的分类质量还没有数据。
- **`sqlite-vec` 没装**：走的是内存余弦（`PRAGMA` 显示 `未启用`）。数据量小时行为一致，
  上万条之后要补。装法：`pip install sqlite-vec --no-cache-dir`，注意别把缓存写进 C 盘。
- **M1 不做的**：读取端多路检索与 RRF 融合（M2）、MCP Server（M3）、
  管理界面（M2 起）、习惯挖掘（M4+）。`storage.py` 里的检索方法只是 M1 去重与
  单测要用，不能当 M2 的读取流水线。
- **规则抽取器不是产品**：它按关键词分类，`fact` 规则会误吃大量句子，
  只用来在断网/无 key 时验证链路。验收数据必须来自 LLMExtractor。

## License

MIT
