"""全局参数。设计文档里散落的阈值集中在这里，便于 M1 实测后校准。"""
import os

# ---------------- 抽取 ----------------
EXTRACT_EVERY_N_TURNS = 6          # 4.1：每 N 轮或会话结束时触发
EXTRACTOR_VERSION = "m1-extractor-0.1.0"

# ---------------- 去重合并 ----------------
# 设计文档原值 0.92 是按 bge-small-zh-v1.5 估的，实测偏严：换成 bge-m3 后
# 同义改写只有 0.75~0.92（avg 0.84），0.92 会让大部分重复记忆漏合并。
# 实测分布（各 6 对同义/异义样本）：
#   同义改写  min 0.7535  avg 0.8408  max 0.9178
#   不同记忆  min 0.4618  avg 0.5439  max 0.8191
# 两段有交叠（"Flutter SDK 放 E:/dev" vs "Android SDK 放 E:/dev" = 0.8191），
# 没有能完美切开的单点阈值。取 0.80 提高召回，同时在 consolidate.py 里加一道
# 「临界区实体互斥」闸门（相似度 < 0.90 且两侧实体完全不重叠 → 不合并），
# 把那一类字面相近、语义不同的记忆挡在外面。
VEC_DEDUP_THRESHOLD = 0.80
VEC_TOPK = 3

# ---------------- 遗忘（本轮修订第 1、2 处） ----------------
FORGET_THRESHOLD = 0.15            # 4.3：score < 0.15 移入 archives
HALF_LIFE_DAYS = 90.0              # 半衰期真值；公式用 0.5 ** (days / HALF_LIFE_DAYS)
ACCESS_FLOOR = 0.6                 # 访问权重的下限，确保 access_count=0 不会把 score 打成 0
ACCESS_SATURATION = 20             # access_count 到 20 次即达满权重 1.0

# ---------------- 触发与注入 ----------------
INJECT_INDEX_BUDGET_TOKENS = 500   # 5.3：索引行总预算，超预算按 score 截断
INJECT_LINE_TOKEN = 15             # 每条索引行约 15 token
HOT_WINDOW_DAYS = 7                # 7.5：七日热窗口

# ---------------- 安全 ----------------
SANITIZE_HARD_BLOCK_TYPES = ("private_key", "id_card", "bank_card", "api_key")  # 一律拒存
SANITIZE_MASK_TYPES = ("phone", "email", "address")                              # 打码后存

# ---------------- 存储 ----------------
# 库落在用户目录，不落在 skill 安装目录：skill 被装到只读位置时也能正常写入。
# 可用 MEMORY_HOME 换根目录，或用 MEMORY_DB 直接指向某个 .db 文件。
MEMORY_HOME = os.environ.get("MEMORY_HOME") or os.path.join(os.path.expanduser("~"), ".ai-memory")
DEFAULT_DB = os.environ.get("MEMORY_DB") or os.path.join(MEMORY_HOME, "memory.db")
DEFAULT_USER = os.environ.get("MEMORY_USER", "local")

# ---------------- Embedding ----------------
EMBED_DIM = 512                    # bge-small-zh-v1.5 输出维度
EMBED_MODEL_VERSION = os.environ.get("MEMORY_EMBED_MODEL", "hash-bigram-512")
